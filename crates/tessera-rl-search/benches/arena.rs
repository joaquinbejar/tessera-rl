// SPDX-License-Identifier: MIT OR Apache-2.0

//! ADR-0104's B2, B3 and B6 on the current layout (#826), the "before"
//! numbers of the compact edge arena:
//!
//! - B2 `lattice_362_l200` and `lattice_362_l50`: a PUCT call of 256
//!   simulations, batch 8, from a ply-0 `Lattice` root (`J = 362`, 200 or
//!   50 legal), pool capacity 4096. Size line at capacity 100 000.
//! - B3 `heads_4096_l40` and `heads_4096_l400`: the same call on `Heads`
//!   (`J = 4096`, 40 or 400 legal joints), budget 4 GiB. The size line's
//!   `max_nodes` is the B3 figure.
//! - B6 `lattice_game_drift`: one 200-move game per iteration, legal count
//!   drifting from 362 to 50, capacity 8192, `Eviction::Oldest`, a
//!   64-simulation call per move, then a reroot to the chosen child (or a
//!   fresh root from the real game when the child was evicted). It prints
//!   `live_peak_nodes`, the largest `live_nodes()` after a call.
//!
//! Each case prints one line `ARENA <case> bytes=<n> max_nodes=<m>` before
//! Criterion runs, from `pool_bytes`: the bytes `SearchPool::new` charges
//! against the budget. #826 changes only that helper (its `edge_capacity`
//! term), so before and after compare like with like.
//!
//! #826 (ADR-0104 PR 2, ADR-0107) adds `_lists` cases: the same searches
//! with an edge capacity of `legal` entries per node slot (every node's
//! block fits; A3, A4), their size lines at the same capacities, the
//! best-fit hit count after the timed runs (A8: 0 proves the control), and
//! B6 under an arena of 1.2 times the live peak of edge entries measured
//! on the slot-region game, then five games in one pool at 1.05 times
//! (A7), with `ARENA826` lines counting `EdgesExhausted`, edge evictions,
//! resets and the free entries at each failure.

#![expect(clippy::unwrap_used, reason = "bench setup unwraps")]

#[path = "../tests/support/heads.rs"]
mod heads;
#[path = "../tests/support/lattice.rs"]
mod lattice;

use core::num::NonZeroU32;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use heads::{Heads, HeadsConfig, JOINTS};
use lattice::{Lattice, LatticeConfig};
use tessera_rl_core::{AdaptiveValues, Environment, RecordLayout};
use tessera_rl_engine::{
    ActionInput, AutoReset, EnvPool, MaskProvider, Masked, PoolOptions, Record, Reseed,
};
use tessera_rl_num::identity::Seed;
use tessera_rl_search::{
    Evaluator, EvaluatorError, Eviction, Mcts, PuctConfig, SearchError, SearchOptions, SearchPool,
};

/// 4 GiB, the B3 budget and the `max_nodes` bound.
const GIB4: u64 = 4 << 30;

/// Uniform priors and zero values, for any environment.
struct Uniform;

impl<E: Environment> Evaluator<E> for Uniform {
    fn evaluate(
        &mut self,
        _: &[Record<E>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        // Priors must sum to 1 over all actions of each leaf.
        let per_leaf = priors.len() / values.len().max(1);
        priors.fill(1.0 / f64::from(u32::try_from(per_leaf).unwrap()));
        values.fill(0.0);
        Ok(())
    }
}

/// The bytes `SearchPool::<E, M>::new` charges against `budget_bytes` for
/// `capacity` slots and `actions` joints under `opts` (no frame stacks),
/// through `SearchPool::bytes_with_edges` (#826). An edge capacity in
/// `opts` is read per node slot of `opts.capacity` and scaled to
/// `capacity`, so `max_nodes` searches over pools of the same shape.
fn pool_bytes<E, M>(capacity: u32, actions: u32, opts: &SearchOptions) -> u64
where
    E: Environment<
            Config: Sync,
            State: Send,
            Header: Send + RecordLayout<Adaptive: AdaptiveValues<E::Config>>,
        >,
    M: MaskProvider<E>,
{
    let edges = opts.edge_capacity.and_then(|e| {
        let per_slot = e.get() / opts.capacity.get();
        NonZeroU32::new(capacity.saturating_mul(per_slot).max(actions))
    });
    SearchPool::<E, M>::bytes_with_edges(capacity, actions, edges, 0)
}

/// The largest capacity whose `pool_bytes` is at most `budget`, by binary
/// search on the helper (not by a closed formula, so it follows the helper).
fn max_nodes<E, M>(actions: u32, opts: &SearchOptions, budget: u64) -> u32
where
    E: Environment<
            Config: Sync,
            State: Send,
            Header: Send + RecordLayout<Adaptive: AdaptiveValues<E::Config>>,
        >,
    M: MaskProvider<E>,
{
    let (mut lo, mut hi) = (0u32, u32::MAX);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if pool_bytes::<E, M>(mid, actions, opts) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Prints the case's size line (the gate's record of the "before" numbers).
#[expect(
    clippy::print_stderr,
    reason = "bench output read by the gate script, as other gate output"
)]
fn size_line(case: &str, bytes: u64, max_nodes: u32) {
    eprintln!("ARENA {case} bytes={bytes} max_nodes={max_nodes}");
}

fn options(capacity: u32, batch: u32, eviction: Eviction, budget: u64) -> SearchOptions {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = eviction;
    o.budget_bytes = budget;
    o
}

/// `o` with an edge arena of `per_slot` entries per node slot.
fn with_lists(o: SearchOptions, per_slot: u32) -> SearchOptions {
    o.with_edge_capacity(NonZeroU32::new(o.capacity.get().checked_mul(per_slot).unwrap()).unwrap())
}

/// Prints an `ARENA826` line (the #826 gate's record).
#[expect(
    clippy::print_stderr,
    reason = "bench output read by the gate script, as other gate output"
)]
fn arena_line(case: &str, what: &str) {
    eprintln!("ARENA826 {case} {what}");
}

fn lattice_cfg(start: u16, end: u16) -> LatticeConfig {
    LatticeConfig {
        legal_start: start,
        legal_end: end,
        plies: 200,
    }
}

fn heads_cfg(legal: [u8; 3]) -> HeadsConfig {
    HeadsConfig {
        legal0: legal[0],
        legal1: legal[1],
        legal2: legal[2],
        plies: 200,
    }
}

/// A started one-instance game pool, auto-reset off.
macro_rules! game {
    ($env:ty, $cfg:expr) => {{
        let options = PoolOptions {
            auto_reset: AutoReset::Disabled,
            ..PoolOptions::new(NonZeroU32::MIN, Seed::new(1))
        };
        let mut p = EnvPool::<$env, Masked>::with_masks($cfg, options).unwrap();
        p.reset_all(Reseed::Keep).unwrap();
        p
    }};
}

fn puct(simulations: u32) -> PuctConfig {
    let mut c = PuctConfig::default();
    c.simulations = simulations;
    c
}

fn bench(crit: &mut Criterion) {
    let mut group = crit.benchmark_group("arena");
    // B2: J = 362, 200 and 50 legal.
    for legal in [200u16, 50] {
        let cfg = lattice_cfg(legal, legal);
        let case = format!("lattice_362_l{legal}");
        let size = options(100_000, 8, Eviction::Strict, u64::MAX);
        size_line(
            &case,
            pool_bytes::<Lattice, Masked>(100_000, 362, &size),
            max_nodes::<Lattice, Masked>(362, &size, GIB4),
        );
        let start = game!(Lattice, cfg.clone()).snapshot(0).unwrap();
        let opts = options(4_096, 8, Eviction::Strict, GIB4);
        let pool = SearchPool::new(cfg.clone(), opts, &start, EnvPool::with_masks).unwrap();
        let mut mcts = Mcts::new(pool, puct(256)).unwrap();
        group.bench_function(case.clone(), |bencher| {
            bencher.iter(|| {
                mcts.pool_mut().set_root(&start).unwrap();
                mcts.run(&mut Uniform).unwrap();
                black_box(mcts.select_action(0.0).unwrap());
            });
        });
        // #826: the same with `legal` edge entries per node slot.
        let lists = format!("{case}_lists");
        let size = with_lists(size, u32::from(legal));
        size_line(
            &lists,
            pool_bytes::<Lattice, Masked>(100_000, 362, &size),
            max_nodes::<Lattice, Masked>(362, &size, GIB4),
        );
        let opts = with_lists(opts, u32::from(legal));
        let pool = SearchPool::new(cfg, opts, &start, EnvPool::with_masks).unwrap();
        let mut mcts = Mcts::new(pool, puct(256)).unwrap();
        group.bench_function(lists.clone(), |bencher| {
            bencher.iter(|| {
                mcts.pool_mut().set_root(&start).unwrap();
                mcts.run(&mut Uniform).unwrap();
                black_box(mcts.select_action(0.0).unwrap());
            });
        });
        let stats = mcts.pool().arena_stats().unwrap();
        arena_line(&lists, &format!("best_fit_hits={}", stats.best_fit_hits));
    }
    group.finish();
}

/// B3 (ADR-0104): `Heads`, `J = 4096`.
fn bench_heads(crit: &mut Criterion) {
    let mut group = crit.benchmark_group("arena");
    // B3: J = 4096, 40 and 400 legal joints, budget 4 GiB.
    for (legal, joints) in [([2u8, 4, 5], 40), ([5, 8, 10], 400)] {
        let cfg = heads_cfg(legal);
        let case = format!("heads_4096_l{joints}");
        let opts = options(4_096, 8, Eviction::Strict, GIB4);
        size_line(
            &case,
            pool_bytes::<Heads, Masked>(4_096, JOINTS, &opts),
            max_nodes::<Heads, Masked>(JOINTS, &opts, GIB4),
        );
        let start = game!(Heads, cfg.clone()).snapshot(0).unwrap();
        let pool = SearchPool::new(cfg.clone(), opts, &start, EnvPool::with_masks).unwrap();
        let mut mcts = Mcts::new(pool, puct(256)).unwrap();
        group.bench_function(case.clone(), |bencher| {
            bencher.iter(|| {
                mcts.pool_mut().set_root(&start).unwrap();
                mcts.run(&mut Uniform).unwrap();
                black_box(mcts.select_action(0.0).unwrap());
            });
        });
        // #826: `joints` edge entries per node slot (at least J in all).
        let lists = format!("{case}_lists");
        let opts = with_lists(opts, joints);
        size_line(
            &lists,
            pool_bytes::<Heads, Masked>(4_096, JOINTS, &opts),
            max_nodes::<Heads, Masked>(JOINTS, &opts, GIB4),
        );
        let pool = SearchPool::new(cfg, opts, &start, EnvPool::with_masks).unwrap();
        let mut mcts = Mcts::new(pool, puct(256)).unwrap();
        group.bench_function(lists.clone(), |bencher| {
            bencher.iter(|| {
                mcts.pool_mut().set_root(&start).unwrap();
                mcts.run(&mut Uniform).unwrap();
                black_box(mcts.select_action(0.0).unwrap());
            });
        });
        let stats = mcts.pool().arena_stats().unwrap();
        arena_line(&lists, &format!("best_fit_hits={}", stats.best_fit_hits));
    }
    group.finish();
}

/// B6 (ADR-0104): whole games, so fewer samples.
fn bench_game(crit: &mut Criterion) {
    let mut group = crit.benchmark_group("arena_game");
    group.sample_size(10);
    let cfg = lattice_cfg(362, 50);
    let opts = options(8_192, 8, Eviction::Oldest, GIB4);
    size_line(
        "lattice_game_drift",
        pool_bytes::<Lattice, Masked>(8_192, 362, &opts),
        max_nodes::<Lattice, Masked>(362, &opts, GIB4),
    );
    let start = game!(Lattice, cfg.clone()).snapshot(0).unwrap();
    let pool = SearchPool::new(cfg.clone(), opts, &start, EnvPool::with_masks).unwrap();
    let mut mcts = Mcts::new(pool, puct(64)).unwrap();
    let mut real = game!(Lattice, cfg.clone());
    let mut live_peak = 0usize;
    // The largest live edge entry count of a game (#826, B6's arena size).
    let mut peak_entries = 0u64;
    let mut play = |search: &mut Mcts<Lattice, Masked>, live_peak: &mut usize| {
        // Every game starts from the same record, in the search and in the
        // real game (a reset would start a new episode with a new key).
        real.restore(0, &start).unwrap();
        search.pool_mut().set_root(&start).unwrap();
        for _ in 0..200 {
            search.run(&mut Uniform).unwrap();
            *live_peak = (*live_peak).max(search.pool().live_nodes());
            peak_entries = peak_entries.max(search.pool().live_edge_entries());
            let action = search.select_action(0.0).unwrap();
            real.step(ActionInput {
                discrete: &[i32::try_from(action).unwrap()],
                continuous: &[],
            })
            .unwrap();
            let pool = search.pool_mut();
            match pool.child(pool.root(), action).unwrap() {
                Some(child) => pool.reroot(child).unwrap(),
                None => {
                    pool.set_root(&real.snapshot(0).unwrap()).unwrap();
                }
            }
        }
    };
    // One game outside the timing, for the live peak line.
    play(&mut mcts, &mut live_peak);
    live_peak_line("lattice_game_drift", live_peak);
    group.bench_function("lattice_game_drift", |bencher| {
        bencher.iter(|| play(&mut mcts, &mut live_peak));
    });
    group.finish();
    arena_line(
        "lattice_game_drift",
        &format!("live_peak_entries={peak_entries}"),
    );
    b6_lists(&cfg, &start, peak_entries);
}

/// #826 B6 (A7) under an edge capacity sized from `peak_entries`, the
/// live peak of edge entries of the slot-region game.
fn b6_lists(cfg: &LatticeConfig, start: &Record<Lattice>, peak_entries: u64) {
    for (case, per_mille, games) in [
        ("lattice_game_drift_lists_120", 1_200u64, 1u32),
        ("lattice_game_drift_lists_105", 1_050, 5),
    ] {
        let entries = (peak_entries * per_mille).div_ceil(1_000).max(362);
        let mut opts = options(8_192, 8, Eviction::Oldest, GIB4);
        opts.edge_capacity = NonZeroU32::new(u32::try_from(entries).unwrap());
        let pool = SearchPool::new(cfg.clone(), opts, start, EnvPool::with_masks).unwrap();
        let mut search = Mcts::new(pool, puct(64)).unwrap();
        let mut real = game!(Lattice, cfg.clone());
        let mut counts = Counts::default();
        for _ in 0..games {
            play_lists(&mut search, &mut real, start, &mut counts).unwrap();
        }
        let stats = search.pool().arena_stats().unwrap();
        arena_line(
            case,
            &format!(
                "entries={entries} games={games} moves={} edges_exhausted={} exhausted_with_room={} edge_evictions={} resets={} best_fit_hits={} free_at_failures={:?}",
                counts.moves,
                counts.exhausted,
                counts.with_room,
                stats.edge_evictions,
                stats.resets,
                stats.best_fit_hits,
                counts.free_at_failures,
            ),
        );
    }
}

/// B6 counts under an edge capacity (#826).
#[derive(Default)]
struct Counts {
    moves: u32,
    /// Calls that failed with `EdgesExhausted`.
    exhausted: u32,
    /// Of those, the ones with free entries at least twice the request
    /// (A7: there must be none).
    with_room: u32,
    free_at_failures: Vec<u64>,
}

/// One B6 game under an edge capacity: a call that fails with
/// `EdgesExhausted` is counted, the tree is reset to the real game's
/// record, and the call is retried once.
fn play_lists(
    search: &mut Mcts<Lattice, Masked>,
    real: &mut EnvPool<Lattice, Masked>,
    start: &Record<Lattice>,
    counts: &mut Counts,
) -> Result<(), SearchError> {
    real.restore(0, start)?;
    search.pool_mut().set_root(start)?;
    for _ in 0..200 {
        if let Err(err) = search.run(&mut Uniform) {
            let SearchError::EdgesExhausted { needed, free } = err else {
                return Err(err);
            };
            counts.exhausted += 1;
            counts.with_room += u32::from(free >= 2 * u64::from(needed));
            counts.free_at_failures.push(free);
            search.pool_mut().set_root(&real.snapshot(0)?)?;
            search.run(&mut Uniform)?;
        }
        counts.moves += 1;
        let action = search.select_action(0.0)?;
        real.step(ActionInput {
            discrete: &[i32::try_from(action).unwrap()],
            continuous: &[],
        })?;
        let pool = search.pool_mut();
        match pool.child(pool.root(), action)? {
            Some(child) => pool.reroot(child)?,
            None => {
                pool.set_root(&real.snapshot(0)?)?;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::print_stderr,
    reason = "bench output read by the gate script, as other gate output"
)]
fn live_peak_line(case: &str, live_peak_nodes: usize) {
    eprintln!("ARENA {case} live_peak_nodes={live_peak_nodes}");
}

criterion_group!(benches, bench, bench_heads, bench_game);
criterion_main!(benches);
