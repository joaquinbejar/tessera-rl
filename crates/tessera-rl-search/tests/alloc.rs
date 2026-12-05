// SPDX-License-Identifier: MIT OR Apache-2.0

//! Expansion, eviction, re-rooting and clearing never allocate after
//! construction (ADR-0004, ADR-0043 section 1).
//!
//! The counting allocator of `support/counting.rs` attributes allocator
//! calls by thread (issue #43). This binary holds a single measuring test,
//! which runs each scenario (the former tests, by name) with its own
//! objects and windows, and reports every failing scenario together.

#![expect(
    clippy::unwrap_used,
    reason = "test scenarios: a failure is the assertion"
)]

#[path = "support/counting.rs"]
mod counting;
#[path = "support/picker.rs"]
mod picker;

use core::num::NonZeroU32;
use counting::window;

use tessera_rl_engine::{EnvPool, Masked, PoolOptions, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;
use tessera_rl_search::{Eviction, SearchOptions, SearchPool};

/// Allocation calls of the counted threads while `f` runs.
fn allocations(f: impl FnOnce()) -> u64 {
    window(f).1.calls
}

fn test_counter_detects_heap_use() {
    assert!(allocations(|| drop(std::hint::black_box(vec![1u8; 16]))) > 0);
}

fn test_search_expand_evict_reroot_and_clear_do_not_allocate() {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root_record = p.snapshot(0).unwrap();
    let mut o = SearchOptions::new(NonZeroU32::new(20).unwrap(), NonZeroU32::new(7).unwrap());
    o.eviction = Eviction::Oldest;
    let mut s = SearchPool::new(Connect4Config {}, o, &root_record, EnvPool::with_masks).unwrap();
    let root = s.root();
    let mut out = [root; 7];
    let mut requests = [(root, 0); 7];
    let n = allocations(|| {
        // Level one, then enough grandchildren to force evictions.
        for (a, r) in (0u32..).zip(requests.iter_mut()) {
            *r = (root, a);
        }
        s.expand(&requests, &mut out).unwrap();
        let children = out;
        for c in children {
            for (a, r) in (0u32..).zip(requests.iter_mut()) {
                *r = (c, a);
            }
            // Fails with a stale handle once c itself was evicted.
            let _ = s.expand(&requests, &mut out);
        }
        s.hold(root).unwrap();
        s.release(root).unwrap();
        let first = s.child(root, 6).unwrap().unwrap_or(root);
        s.reroot(first).unwrap();
        s.clear().unwrap();
        s.set_root(&root_record).unwrap();
        std::hint::black_box(s.tree_hash());
    });
    assert_eq!(n, 0, "the search pool allocated {n} times");
    assert_eq!(s.live_nodes(), 1);
}

struct Uniform;

impl tessera_rl_search::Evaluator<Connect4> for Uniform {
    fn evaluate(
        &mut self,
        _: &[tessera_rl_engine::Record<Connect4>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), tessera_rl_search::EvaluatorError> {
        priors.fill(1.0 / 7.0);
        values.fill(0.0);
        Ok(())
    }
}

fn test_search_mcts_run_with_eviction_and_noise_does_not_allocate() {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root = p.snapshot(0).unwrap();
    let mut o = SearchOptions::new(NonZeroU32::new(256).unwrap(), NonZeroU32::new(8).unwrap());
    o.eviction = Eviction::Oldest;
    let pool = SearchPool::new(Connect4Config {}, o, &root, EnvPool::with_masks).unwrap();
    let mut cfg = tessera_rl_search::PuctConfig::default();
    cfg.simulations = 600;
    cfg.noise = Some(tessera_rl_search::RootNoise {
        alpha: 0.3,
        epsilon: 0.25,
    });
    let mut m = tessera_rl_search::Mcts::new(pool, cfg).unwrap();
    let n = allocations(|| {
        for _ in 0..3 {
            m.run(&mut Uniform).unwrap();
            std::hint::black_box(m.select_action(1.0).unwrap());
            m.pool_mut().set_root(&root).unwrap();
        }
    });
    assert_eq!(n, 0, "a search call allocated {n} times");
}

/// `set_root` on a grown tree allocates nothing along either of its
/// paths (#872): the walk (a tree under a sixteenth of the slots) and the
/// scan (a full pool).
fn test_search_set_root_walk_and_scan_do_not_allocate() {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root = p.snapshot(0).unwrap();
    // (capacity, simulations, walk): 16 384 slots and ~65 live nodes
    // walk; 256 slots, full under eviction, scan.
    for (capacity, simulations, walk) in [(16_384u32, 64u32, true), (256, 600, false)] {
        let mut o = SearchOptions::new(
            NonZeroU32::new(capacity).unwrap(),
            NonZeroU32::new(8).unwrap(),
        );
        o.eviction = Eviction::Oldest;
        let pool = SearchPool::new(Connect4Config {}, o, &root, EnvPool::with_masks).unwrap();
        let mut cfg = tessera_rl_search::PuctConfig::default();
        cfg.simulations = simulations;
        let mut m = tessera_rl_search::Mcts::new(pool, cfg).unwrap();
        for _ in 0..3 {
            m.run(&mut Uniform).unwrap();
            let live = u32::try_from(m.pool().live_nodes()).unwrap();
            assert!(live > 1, "the tree grew");
            assert_eq!(live.checked_mul(16).unwrap() < capacity, walk, "{capacity}");
            let n = allocations(|| {
                m.pool_mut().set_root(&root).unwrap();
            });
            assert_eq!(n, 0, "set_root at capacity {capacity} allocated {n} times");
        }
    }
}

/// `reroot` and `clear` on the walk (#884) and on the scan allocate
/// nothing. A fresh pool retires no slot, so its used slots are its live
/// nodes: below a sixteenth of the capacity both calls walk, above it
/// they scan (`root_path`, `WALK_RATIO` 16).
fn test_search_reroot_and_clear_walk_and_scan_do_not_allocate() {
    let mut envs = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    envs.reset_all(Reseed::Keep).unwrap();
    let root = envs.snapshot(0).unwrap();
    // (capacity, simulations, walk): reroot's path, asserted before its
    // window; clear's path is read from the live count reroot left, before
    // its own window. 4096 slots and ~65 live nodes: both walk. 256 slots,
    // full under eviction: reroot scans, clear takes either path.
    for (capacity, simulations, walk) in [(4_096u32, 64u32, true), (256, 600, false)] {
        let mut opts = SearchOptions::new(
            NonZeroU32::new(capacity).unwrap(),
            NonZeroU32::new(8).unwrap(),
        );
        opts.eviction = Eviction::Oldest;
        let pool = SearchPool::new(Connect4Config {}, opts, &root, EnvPool::with_masks).unwrap();
        let mut cfg = tessera_rl_search::PuctConfig::default();
        cfg.simulations = simulations;
        let mut m = tessera_rl_search::Mcts::new(pool, cfg).unwrap();
        for _ in 0..3 {
            m.pool_mut().set_root(&root).unwrap();
            m.run(&mut Uniform).unwrap();
            let live = u32::try_from(m.pool().live_nodes()).unwrap();
            assert!(live > 1, "the tree grew");
            assert_eq!(live.checked_mul(16).unwrap() < capacity, walk, "{capacity}");
            let s = m.pool_mut();
            let top = s.root();
            let child = (0..7).find_map(|a| s.child(top, a).unwrap()).unwrap();
            let count = allocations(|| s.reroot(child).unwrap());
            assert_eq!(
                count, 0,
                "reroot at capacity {capacity} allocated {count} times"
            );
            // clear's path, pinned from the live count reroot left.
            let kept = u32::try_from(s.live_nodes()).unwrap();
            let clear_walks = kept.checked_mul(16).unwrap() < capacity;
            if walk {
                assert!(clear_walks, "clear after a walking reroot walks");
            }
            let count = allocations(|| s.clear().unwrap());
            assert_eq!(
                count, 0,
                "clear at capacity {capacity} (walk {clear_walks}) allocated {count} times"
            );
            assert_eq!(s.live_nodes(), 1);
        }
    }
}

/// The Gumbel root (draws, top-k, halving, completed Q, `pi'`, the root
/// re-evaluation after a reroot) allocates nothing per call.
#[expect(clippy::many_single_char_names, reason = "as the tests above")]
fn test_search_mcts_gumbel_run_with_reroot_does_not_allocate() {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root = p.snapshot(0).unwrap();
    let mut o = SearchOptions::new(NonZeroU32::new(256).unwrap(), NonZeroU32::new(8).unwrap());
    o.eviction = Eviction::Oldest;
    let pool = SearchPool::new(Connect4Config {}, o, &root, EnvPool::with_masks).unwrap();
    let mut cfg = tessera_rl_search::PuctConfig::default();
    cfg.simulations = 300;
    cfg.root = tessera_rl_search::RootSelection::Gumbel(tessera_rl_search::GumbelConfig::default());
    let mut m = tessera_rl_search::Mcts::new(pool, cfg).unwrap();
    let n = allocations(|| {
        for _ in 0..3 {
            m.run(&mut Uniform).unwrap();
            let a = m.select_action(0.0).unwrap();
            std::hint::black_box(m.improved_policy());
            let r = m.pool().root();
            let child = m.pool().child(r, a).unwrap().unwrap();
            m.pool_mut().reroot(child).unwrap();
            m.run(&mut Uniform).unwrap();
            m.pool_mut().set_root(&root).unwrap();
        }
    });
    assert_eq!(n, 0, "a Gumbel search call allocated {n} times");
}

/// A native evaluator on the batch path: it reads every observation and
/// mask (as a Python bridge would) and allocates nothing.
struct Reads;

impl tessera_rl_search::Evaluator<Connect4> for Reads {
    fn evaluate(
        &mut self,
        _: &[tessera_rl_engine::Record<Connect4>],
        _: &mut [f64],
        _: &mut [f64],
    ) -> Result<(), tessera_rl_search::EvaluatorError> {
        Err(tessera_rl_search::EvaluatorError::NoLegalMass { leaf: 0 })
    }

    fn evaluate_batch(
        &mut self,
        batch: &mut tessera_rl_search::LeafBatch<'_, Connect4>,
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), tessera_rl_search::EvaluatorError> {
        let ones = batch
            .observations()
            .iter()
            .map(|&b| u64::from(b))
            .sum::<u64>()
            + batch.legal().iter().map(|&l| u64::from(l)).sum::<u64>();
        std::hint::black_box(ones);
        priors.fill(1.0 / 7.0);
        values.fill(0.0);
        Ok(())
    }
}

#[expect(clippy::many_single_char_names, reason = "test setup")]
fn test_search_mcts_batch_evaluator_path_does_not_allocate_and_leaves_no_virtual_loss() {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root = p.snapshot(0).unwrap();
    let mut o = SearchOptions::new(NonZeroU32::new(128).unwrap(), NonZeroU32::new(8).unwrap());
    o.eviction = Eviction::Oldest;
    let pool = SearchPool::new(Connect4Config {}, o, &root, EnvPool::with_masks).unwrap();
    let mut cfg = tessera_rl_search::PuctConfig::default();
    cfg.simulations = 400;
    let mut m = tessera_rl_search::Mcts::new(pool, cfg).unwrap();
    let n = allocations(|| {
        for _ in 0..3 {
            m.run(&mut Reads).unwrap();
            m.pool_mut().set_root(&root).unwrap();
        }
        m.run(&mut Reads).unwrap();
    });
    assert_eq!(n, 0, "the batch evaluator path allocated {n} times");
    let r = m.pool().root();
    for a in 0..7 {
        assert_eq!(m.pool().edge_stats(r, a).unwrap().virtual_loss, 0);
    }
}

/// Uniform priors over Picker's 24 joints and a value of 0.5.
struct PickerUniform;

impl tessera_rl_search::Evaluator<picker::Picker> for PickerUniform {
    fn evaluate(
        &mut self,
        _: &[tessera_rl_engine::Record<picker::Picker>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), tessera_rl_search::EvaluatorError> {
        priors.fill(1.0 / f64::from(picker::NVEC.iter().product::<u32>()));
        values.fill(0.5);
        Ok(())
    }
}

/// `ValueMode::Returns` (ADR-0096) under PUCT and the Gumbel root, on a
/// one-agent environment: the discounted backup and the min-max are
/// scalars, so a call allocates nothing.
fn test_search_mcts_returns_mode_does_not_allocate() {
    let cfg = picker::PickerConfig::default();
    let mut p = EnvPool::<picker::Picker, Masked>::with_masks(
        cfg.clone(),
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root = p.snapshot(0).unwrap();
    for gumbel in [false, true] {
        let o = SearchOptions::new(NonZeroU32::new(256).unwrap(), NonZeroU32::new(8).unwrap());
        let pool = SearchPool::new(cfg.clone(), o, &root, EnvPool::with_masks).unwrap();
        let mut puct = tessera_rl_search::PuctConfig::default();
        puct.simulations = 64;
        puct.value = tessera_rl_search::ValueMode::Returns { discount: 0.5 };
        if gumbel {
            puct.root = tessera_rl_search::RootSelection::Gumbel(
                tessera_rl_search::GumbelConfig::default(),
            );
        }
        let mut m = tessera_rl_search::Mcts::new(pool, puct).unwrap();
        let n = allocations(|| {
            for _ in 0..3 {
                m.run(&mut PickerUniform).unwrap();
                std::hint::black_box(m.select_action(0.0).unwrap());
                m.pool_mut().set_root(&root).unwrap();
            }
        });
        assert_eq!(
            n, 0,
            "a Returns search call (gumbel {gumbel}) allocated {n} times"
        );
    }
}

/// The scenarios this binary runs.
const SCENARIOS: usize = 8;

#[test]
fn test_search_alloc_scenarios_do_not_allocate() {
    counting::scenarios(
        SCENARIOS,
        &[
            (
                "test_counter_detects_heap_use",
                test_counter_detects_heap_use,
            ),
            (
                "test_search_expand_evict_reroot_and_clear_do_not_allocate",
                test_search_expand_evict_reroot_and_clear_do_not_allocate,
            ),
            (
                "test_search_mcts_run_with_eviction_and_noise_does_not_allocate",
                test_search_mcts_run_with_eviction_and_noise_does_not_allocate,
            ),
            (
                "test_search_set_root_walk_and_scan_do_not_allocate",
                test_search_set_root_walk_and_scan_do_not_allocate,
            ),
            (
                "test_search_reroot_and_clear_walk_and_scan_do_not_allocate",
                test_search_reroot_and_clear_walk_and_scan_do_not_allocate,
            ),
            (
                "test_search_mcts_gumbel_run_with_reroot_does_not_allocate",
                test_search_mcts_gumbel_run_with_reroot_does_not_allocate,
            ),
            (
                "test_search_mcts_returns_mode_does_not_allocate",
                test_search_mcts_returns_mode_does_not_allocate,
            ),
            (
                "test_search_mcts_batch_evaluator_path_does_not_allocate_and_leaves_no_virtual_loss",
                test_search_mcts_batch_evaluator_path_does_not_allocate_and_leaves_no_virtual_loss,
            ),
        ],
    );
}
