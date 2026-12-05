// SPDX-License-Identifier: MIT OR Apache-2.0

//! Search costs on Connect Four: one batched expansion of the root's 7
//! children, and one PUCT call of 256 simulations (selection, batched
//! expansion, evaluation by a uniform evaluator, and backup) in a pool of
//! 1024 nodes and in one of 262144, the same call on a full tree of 1024
//! and of 16384 nodes under `Eviction::Oldest`, an expansion of 64
//! children whose plan needs 64 victims, and (#825) an 800-simulation
//! call with batches of 16, Gumbel roots of 4 and 7 considered actions,
//! and a call that fails and rolls back.

#![expect(clippy::unwrap_used, reason = "bench setup unwraps")]

use core::num::NonZeroU32;
use std::collections::VecDeque;
use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};
use tessera_rl_engine::{EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;
use tessera_rl_search::{
    Evaluator, EvaluatorError, Eviction, GumbelConfig, Mcts, NodeHandle, PuctConfig, RootSelection,
    SearchOptions, SearchPool,
};

struct Uniform;

/// Uniform priors; fails at batch `at` of a call (counted from 1).
struct FailAt {
    batches: u32,
    at: u32,
}

impl Evaluator<Connect4> for FailAt {
    fn evaluate(
        &mut self,
        leaves: &[Record<Connect4>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        self.batches += 1;
        if self.batches == self.at {
            return Err(EvaluatorError::Failed {
                reason: "injected".to_owned(),
            });
        }
        Uniform.evaluate(leaves, priors, values)
    }
}

impl Evaluator<Connect4> for Uniform {
    fn evaluate(
        &mut self,
        _: &[Record<Connect4>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        priors.fill(1.0 / 7.0);
        values.fill(0.0);
        Ok(())
    }
}

fn root() -> Record<Connect4> {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    p.snapshot(0).unwrap()
}

fn pool(capacity: u32, batch: u32) -> SearchPool<Connect4, Masked> {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = Eviction::Oldest;
    // The large pool of the capacity case is above the default budget.
    o.budget_bytes = 1 << 34;
    SearchPool::new(Connect4Config {}, o, &root(), EnvPool::with_masks).unwrap()
}

/// Edges of the fourth ply below the root (2401), and a pool of capacity
/// 2737 holding every node of the first three plies (held, so never
/// evicted) and all fourth-ply leaves but the last 64 (#823).
fn many_victims_pool() -> (SearchPool<Connect4, Masked>, Vec<(NodeHandle, u32)>) {
    let mut s = pool(2_737, 64);
    let children = |frontier: &[NodeHandle]| -> Vec<(NodeHandle, u32)> {
        frontier
            .iter()
            .flat_map(|&h| (0..7).map(move |a| (h, a)))
            .collect()
    };
    let mut frontier = vec![s.root()];
    for _ in 0..3 {
        let mut next = Vec::new();
        for chunk in children(&frontier).chunks(64) {
            let mut out = vec![s.root(); chunk.len()];
            s.expand(chunk, &mut out).unwrap();
            next.extend_from_slice(&out);
        }
        for &h in &next {
            s.hold(h).unwrap();
        }
        frontier = next;
    }
    let edges = children(&frontier);
    let (built, _) = edges.split_at(edges.len() - 64);
    for chunk in built.chunks(64) {
        let mut out = vec![s.root(); chunk.len()];
        s.expand(chunk, &mut out).unwrap();
    }
    (s, edges)
}

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("search");
    let mut s = pool(64, 7);
    let r = s.root();
    let requests: Vec<_> = (0..7).map(|a| (r, a)).collect();
    let mut out = vec![r; 7];
    group.bench_function("expand_7", |b| {
        b.iter(|| {
            s.clear().unwrap();
            s.expand(black_box(&requests), &mut out).unwrap();
            black_box(out.first().copied());
        });
    });
    let mut cfg = PuctConfig::default();
    cfg.simulations = 256;
    let start = root();
    // The call's fixed cost against the pool's capacity (#818): the same
    // search in a small pool and in one 256 times larger.
    for (name, capacity) in [("puct_256", 1_024), ("puct_256_cap_262144", 262_144)] {
        let mut m = Mcts::new(pool(capacity, 8), cfg).unwrap();
        group.bench_function(name, |b| {
            b.iter(|| {
                m.pool_mut().set_root(&start).unwrap();
                m.run(&mut Uniform).unwrap();
                black_box(m.select_action(0.0).unwrap());
            });
        });
    }
    // A full tree under Eviction::Oldest (#823): the tree persists across
    // iterations, so after the warm-up expansions evict.
    for capacity in [1_024u32, 16_384] {
        let mut m = Mcts::new(pool(capacity, 8), cfg).unwrap();
        m.pool_mut().set_root(&start).unwrap();
        // Warm-up: about twice the capacity in new nodes (up to 256 per
        // call), so the pool has filled and is evicting.
        for _ in 0..=(2 * capacity / 256) {
            m.run(&mut Uniform).unwrap();
        }
        group.bench_function(format!("puct_256_full_oldest_{capacity}"), |b| {
            b.iter(|| {
                m.run(&mut Uniform).unwrap();
                black_box(m.select_action(0.0).unwrap());
            });
        });
    }
    // Many victims per plan (#823): every inner node is held, so each
    // expansion of 64 children into a full pool evicts the 64 oldest
    // fourth-ply leaves, one slot each. The evicted leaves' edges are the
    // next iteration's requests, so the pool stays full and the plan
    // always needs 64 victims.
    let (mut s, edges) = many_victims_pool();
    let (built, rest) = edges.split_at(edges.len() - 64);
    let mut live: VecDeque<_> = built.iter().copied().collect();
    let mut pending: VecDeque<_> = rest.iter().copied().collect();
    live.reserve(64);
    pending.reserve(64);
    let mut requests = Vec::with_capacity(64);
    let mut out = vec![s.root(); 64];
    group.bench_function("expand_64_many_victims", |b| {
        b.iter(|| {
            requests.clear();
            requests.extend(pending.drain(..));
            s.expand(black_box(&requests), &mut out).unwrap();
            pending.extend(live.drain(..64));
            live.extend(requests.iter().copied());
            black_box(out.first().copied());
        });
    });
    group.finish();
}

/// ADR-0104 PR 1 (#825): setting the root alone and a call with it
/// untimed (the probe), B1 (a longer call with batches of 16), B4 (Gumbel
/// roots) and B5 (failing calls with their rollback).
fn bench_arena(c: &mut Criterion) {
    let mut group = c.benchmark_group("search");
    let mut cfg = PuctConfig::default();
    cfg.simulations = 256;
    let start = root();
    // The probe: setting the root alone, and the same 256-simulation call
    // with its set_root outside the timed region.
    let mut m = Mcts::new(pool(1_024, 8), cfg).unwrap();
    group.bench_function("set_root_1024", |b| {
        b.iter(|| {
            black_box(m.pool_mut().set_root(black_box(&start)).unwrap());
        });
    });
    group.bench_function("puct_256_run_only", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                m.pool_mut().set_root(&start).unwrap();
                let begun = Instant::now();
                m.run(&mut Uniform).unwrap();
                black_box(m.select_action(0.0).unwrap());
                total += begun.elapsed();
            }
            total
        });
    });
    // ADR-0104 PR 1 (#825): B1, a longer call with larger batches.
    let mut long_cfg = PuctConfig::default();
    long_cfg.simulations = 800;
    long_cfg.batch_size = 16;
    let mut m = Mcts::new(pool(4_096, 16), long_cfg).unwrap();
    group.bench_function("puct_800_b16", |b| {
        b.iter(|| {
            m.pool_mut().set_root(&start).unwrap();
            m.run(&mut Uniform).unwrap();
            black_box(m.select_action(0.0).unwrap());
        });
    });
    // B4: a Gumbel root considering 4 and all 7 actions.
    for considered in [4u32, 7] {
        let mut gumbel = GumbelConfig::default();
        gumbel.m = considered;
        let mut gumbel_cfg = PuctConfig::default();
        gumbel_cfg.simulations = 256;
        gumbel_cfg.root = RootSelection::Gumbel(gumbel);
        let mut m = Mcts::new(pool(1_024, 8), gumbel_cfg).unwrap();
        group.bench_function(format!("gumbel_256_m{considered}"), |b| {
            b.iter(|| {
                m.pool_mut().set_root(&start).unwrap();
                m.run(&mut Uniform).unwrap();
                black_box(m.select_action(0.0).unwrap());
            });
        });
    }
    // B5: a call whose evaluator fails at batch `fail_at` (cycling 1 to 4), with
    // its rollback, on a tree kept across calls.
    let mut m = Mcts::new(pool(1_024, 8), cfg).unwrap();
    m.pool_mut().set_root(&start).unwrap();
    m.run(&mut Uniform).unwrap();
    let mut fail_at = 0u32;
    group.bench_function("puct_256_rollback", |b| {
        b.iter(|| {
            fail_at = fail_at % 4 + 1;
            let failed = m.run(&mut FailAt {
                batches: 0,
                at: fail_at,
            });
            black_box(failed.is_err());
        });
    });
    // #872: set_root alone on a tree a call just grew (about 257 live
    // nodes: the walk at 262 144 slots, the scan at 1024), and on a full
    // pool (the scan, `set_root_full`), each timed apart from the untimed
    // call that grows it.
    let mut set_root_after = |name: String, mut m: Mcts<Connect4, Masked>| {
        group.bench_function(name, |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    m.run(&mut Uniform).unwrap();
                    let begun = Instant::now();
                    black_box(m.pool_mut().set_root(black_box(&start)).unwrap());
                    total += begun.elapsed();
                }
                total
            });
        });
    };
    for capacity in [1_024u32, 262_144] {
        let m = Mcts::new(pool(capacity, 8), cfg).unwrap();
        set_root_after(format!("set_root_after_run_{capacity}"), m);
    }
    for capacity in [1_024u32, 16_384] {
        let mut full_cfg = PuctConfig::default();
        full_cfg.simulations = capacity;
        let mut m = Mcts::new(pool(capacity, 8), full_cfg).unwrap();
        m.run(&mut Uniform).unwrap();
        // A call of `capacity` simulations under eviction fills the pool:
        // well above a sixteenth of the slots, so set_root scans.
        let live = u32::try_from(m.pool().live_nodes()).unwrap();
        assert!(
            live >= capacity / 2,
            "the pool is full ({live} of {capacity})"
        );
        set_root_after(format!("set_root_full_{capacity}"), m);
    }
    group.finish();
}

/// #884: reroot to a child and clear, against capacity, apart from
/// `bench_arena` so each stays within clippy's function length.
fn bench_reroot_clear(c: &mut Criterion) {
    let mut group = c.benchmark_group("search");
    let mut cfg = PuctConfig::default();
    cfg.simulations = 256;
    let start = root();
    // #884: reroot to a child and clear, each timed alone on the tree a
    // 256-simulation call grew (about 257 live nodes at every capacity);
    // the untimed set_root before each call gives every call the same tree.
    for capacity in [1_024u32, 16_384, 262_144] {
        let mut m = Mcts::new(pool(capacity, 8), cfg).unwrap();
        group.bench_function(format!("reroot_after_run_{capacity}"), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                let mut visits = [0u32; 7];
                for _ in 0..iters {
                    m.pool_mut().set_root(&start).unwrap();
                    m.run(&mut Uniform).unwrap();
                    m.root_visits(&mut visits);
                    let best = (0u32..)
                        .zip(visits)
                        .max_by_key(|&(a, v)| (v, core::cmp::Reverse(a)))
                        .map_or(0, |(a, _)| a);
                    let root = m.pool().root();
                    let child = m.pool().child(root, best).unwrap();
                    assert!(child.is_some(), "the most visited root action has a child");
                    let child = child.unwrap();
                    let begun = Instant::now();
                    let done = m.pool_mut().reroot(black_box(child));
                    total += begun.elapsed();
                    black_box(done).unwrap();
                }
                total
            });
        });
        group.bench_function(format!("clear_after_run_{capacity}"), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    m.pool_mut().set_root(&start).unwrap();
                    m.run(&mut Uniform).unwrap();
                    let begun = Instant::now();
                    let done = m.pool_mut().clear();
                    total += begun.elapsed();
                    black_box(done).unwrap();
                    assert_eq!(m.pool().live_nodes(), 1, "clear keeps only the root");
                }
                total
            });
        });
    }
    group.finish();
}

/// #884: reroot and clear on a full pool (`*_full_*`, the scan in every
/// build) and on the largest tree the walk still takes at 16 384 slots
/// (`*_near_16384`, a call of 1000 simulations: about 1001 live nodes,
/// times 16 below the capacity). Each iteration regrows the tree untimed
/// with `set_root` and a call, then times the one operation.
/// `reroot_*` reroots to the most visited root action whose child is live,
/// chosen untimed: on a full pool, the scan path to a live child.
fn bench_reroot_clear_sized(c: &mut Criterion) {
    let mut group = c.benchmark_group("search");
    let start = root();
    let cases = [
        ("full_1024", 1_024u32, 1_024u32),
        ("full_16384", 16_384, 16_384),
        ("near_16384", 16_384, 1_000),
    ];
    for (tag, capacity, simulations) in cases {
        let mut sized_cfg = PuctConfig::default();
        sized_cfg.simulations = simulations;
        let near = simulations < capacity;
        let mut m = Mcts::new(pool(capacity, 8), sized_cfg).unwrap();
        // Regrows the tree; a near tree must stay on the walk (live nodes
        // times 16 below the capacity), a full one fills at least half.
        let regrow = |m: &mut Mcts<Connect4, Masked>| {
            m.pool_mut().set_root(&start).unwrap();
            m.run(&mut Uniform).unwrap();
            let live = u32::try_from(m.pool().live_nodes()).unwrap();
            if near {
                assert!(
                    live.checked_mul(16).unwrap() < capacity,
                    "the near tree takes the walk ({live} of {capacity})"
                );
            } else {
                assert!(
                    live >= capacity / 2,
                    "the pool is full ({live} of {capacity})"
                );
            }
        };
        group.bench_function(format!("reroot_{tag}"), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                let mut visits = [0u32; 7];
                for _ in 0..iters {
                    regrow(&mut m);
                    m.root_visits(&mut visits);
                    // The most visited root action whose child is live: on a
                    // full pool eviction may have dropped the most visited
                    // one's child.
                    let root = m.pool().root();
                    let child = (0u32..)
                        .zip(visits)
                        .filter_map(|(a, v)| {
                            let c = m.pool().child(root, a).unwrap()?;
                            Some((v, core::cmp::Reverse(a), c))
                        })
                        .max_by_key(|&(v, a, _)| (v, a))
                        .map(|(_, _, c)| c);
                    assert!(child.is_some(), "some root action has a live child");
                    let child = child.unwrap();
                    let begun = Instant::now();
                    let done = m.pool_mut().reroot(black_box(child));
                    total += begun.elapsed();
                    black_box(done).unwrap();
                }
                total
            });
        });
        group.bench_function(format!("clear_{tag}"), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    regrow(&mut m);
                    let begun = Instant::now();
                    let done = m.pool_mut().clear();
                    total += begun.elapsed();
                    black_box(done).unwrap();
                }
                total
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench,
    bench_arena,
    bench_reroot_clear,
    bench_reroot_clear_sized
);
criterion_main!(benches);
