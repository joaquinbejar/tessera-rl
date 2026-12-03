// SPDX-License-Identifier: MIT OR Apache-2.0

//! The free-list journal (#818): `begin` no longer copies the free list,
//! and rollback must restore the exact list, and the exact tree, that the
//! former full copy restored. Seeded property tests over random operation
//! sequences; the reference model is the former implementation (a copy
//! of the list taken at `begin`).

use core::num::NonZeroU32;

use tessera_rl_engine::{EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;

use crate::{Evaluator, EvaluatorError, Eviction, Mcts, PuctConfig, SearchOptions, SearchPool};

/// `SplitMix64`: a dependency-free generator for the seeded cases.
struct Mix(u64);

impl Mix {
    fn step(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.step() % n
    }
}

fn pool(capacity: u32, batch: u32) -> SearchPool<Connect4, Masked> {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(3)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = Eviction::Oldest;
    SearchPool::new(
        Connect4Config {},
        o,
        &p.snapshot(0).unwrap(),
        EnvPool::with_masks,
    )
    .unwrap()
}

/// Random pops and pushes of popped slots within one call. Returns
/// whether a pop lowered the journal's mark after a push of the same call
/// (the case the low-water mark exists for).
fn churn(s: &mut SearchPool<Connect4, Masked>, rng: &mut Mix, model: &mut Vec<u32>) -> bool {
    let mut held = Vec::new();
    let (mut pushed, mut hit) = (false, false);
    for _ in 0..rng.below(40) {
        if rng.below(2) == 0 {
            let below = s.journal.free_popped.len();
            let got = s.free_pop();
            assert_eq!(got, model.pop());
            hit |= pushed && s.journal.free_popped.len() > below;
            held.extend(got);
        } else if !held.is_empty() {
            let i = usize::try_from(rng.below(u64::try_from(held.len()).unwrap())).unwrap();
            let slot = held.swap_remove(i);
            s.free_push(slot);
            model.push(slot);
            pushed = true;
        }
        assert_eq!(&s.free, model);
    }
    hit
}

#[test]
fn test_journal_free_list_rollback_matches_full_copy() {
    let mut hits = 0u32;
    for seed in 0..512 {
        let mut rng = Mix(seed);
        let mut s = pool(16, 1);
        let mut model = s.free.clone();
        // Calls that commit move the list away from its initial order.
        for _ in 0..rng.below(4) {
            s.begin();
            let _ = churn(&mut s, &mut rng, &mut model);
            s.finish();
            assert_eq!(s.free, model, "seed {seed}: finish keeps the changes");
        }
        let reference = s.free.clone();
        let before = s.tree_hash();
        s.begin();
        hits += u32::from(churn(&mut s, &mut rng, &mut model));
        s.rollback();
        assert_eq!(s.free, reference, "seed {seed}: free list");
        assert_eq!(s.tree_hash(), before, "seed {seed}: tree");
    }
    // The cases are not trivial: pops crossed below the mark after a push.
    assert!(hits > 0, "no seed popped below the mark after a push");
}

/// Uniform priors; fails at the `at`-th evaluation of a call.
struct FailAt {
    calls: u32,
    at: u32,
}

impl Evaluator<Connect4> for FailAt {
    fn evaluate(
        &mut self,
        _: &[Record<Connect4>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        self.calls += 1;
        if self.calls == self.at {
            return Err(EvaluatorError::Failed {
                reason: "injected".to_owned(),
            });
        }
        priors.fill(1.0 / 7.0);
        values.fill(0.0);
        Ok(())
    }
}

#[test]
fn test_journal_failed_run_restores_bit_identical_tree() {
    // Small capacities evict inside the call (free-list pops and pushes
    // interleave); the large one never evicts.
    let mut crossed = 0u32;
    for (capacity, batch) in [(8, 2), (24, 4), (64, 8), (1_024, 8)] {
        for seed in 0..24 {
            let mut rng = Mix(seed ^ u64::from(capacity));
            let cfg = PuctConfig {
                simulations: 32,
                batch_size: batch,
                ..PuctConfig::default()
            };
            let mut m = Mcts::new(pool(capacity, batch), cfg).unwrap();
            for _ in 0..rng.below(3) {
                m.run(&mut FailAt { calls: 0, at: 0 }).unwrap();
            }
            let (before, free) = (m.pool().tree_hash(), m.pool().free.clone());
            let at = u32::try_from(rng.below(3)).unwrap() + 1;
            let failed = m.run(&mut FailAt { calls: 0, at });
            // `rollback` keeps the journal's record of the failed call.
            crossed += u32::from(!m.pool().journal.free_popped.is_empty());
            assert!(
                failed.is_err(),
                "cap {capacity} seed {seed}: injected at {at}"
            );
            assert_eq!(m.pool().free, free, "cap {capacity} seed {seed}: free list");
            assert_eq!(
                m.pool().tree_hash(),
                before,
                "cap {capacity} seed {seed}: tree"
            );
            // The journal is reusable: a later call commits normally.
            m.run(&mut FailAt { calls: 0, at: 0 }).unwrap();
        }
    }
    // Some failed calls had taken slots from the starting free list.
    assert!(crossed > 0, "no failed call popped below the mark");
}

/// A pool from the empty board, `Eviction::Oldest`, with an edge capacity
/// of `per_slot` entries per node slot, or slot regions for `None`.
fn pool_with(capacity: u32, batch: u32, per_slot: Option<u32>) -> SearchPool<Connect4, Masked> {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(3)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = Eviction::Oldest;
    o.edge_capacity = per_slot.map(|k| NonZeroU32::new(capacity * k).unwrap());
    SearchPool::new(
        Connect4Config {},
        o,
        &p.snapshot(0).unwrap(),
        EnvPool::with_masks,
    )
    .unwrap()
}

#[test]
fn test_journal_fresh_node_priors_write_adds_no_edge_entries() {
    // #849: inside a call, a node made in it writes its priors without
    // edge entries; a node from before the call journals each edge.
    for per_slot in [None, Some(7)] {
        let mut s = pool_with(16, 1, per_slot);
        let root = s.root();
        let mut out = [root];
        s.expand(&[(root, 3)], &mut out).unwrap();
        let older = s.resolve(out[0]).unwrap();
        let priors = [1.0 / 7.0; 7];
        s.begin();
        s.expand(&[(root, 4)], &mut out).unwrap();
        let fresh = s.resolve(out[0]).unwrap();
        assert!(s.node(fresh).unwrap().fresh, "{per_slot:?}");
        let before = s.journal.edges.len();
        s.write_block_priors(fresh, &priors);
        assert_eq!(s.journal.edges.len(), before, "{per_slot:?}: fresh");
        s.write_block_priors(older, &priors);
        assert_eq!(s.journal.edges.len(), before + 7, "{per_slot:?}: older");
        s.finish();
        // After the call the flag is stale: the next call journals it.
        s.begin();
        let before = s.journal.edges.len();
        s.write_block_priors(fresh, &priors);
        assert_eq!(s.journal.edges.len(), before + 7, "{per_slot:?}: stale");
        s.finish();
    }
}

#[test]
fn test_journal_failed_run_with_reused_slots_restores_bit_identical_tree() {
    // #849 (rev2): tight pools evict inside the call, so new nodes reuse
    // slots (slot regions) or blocks (an edge capacity) whose old edges
    // are committed state; such a node is not fresh and its priors write
    // is journalled. The failed call must restore the tree exactly.
    // Evicting plans (node or edge) inside failed calls: diagnostics that
    // a rollback does not restore, so their growth shows the reuse ran.
    let mut evicted = 0u64;
    for per_slot in [None, Some(3)] {
        for seed in 0..24u32 {
            let cfg = PuctConfig {
                simulations: 48,
                batch_size: 4,
                ..PuctConfig::default()
            };
            let mut m = Mcts::new(pool_with(20, 4, per_slot), cfg).unwrap();
            for _ in 0..=(seed % 3) {
                m.run(&mut FailAt { calls: 0, at: 0 }).unwrap();
            }
            let before = m.pool().tree_hash();
            let next = m.pool().next_alloc;
            let plans = |m: &Mcts<Connect4, Masked>| {
                let h = m.pool().victim_hist;
                h[1] + h[2] + h[3] + m.pool().arena_stats().map_or(0, |a| a.edge_evictions)
            };
            let plans_before = plans(&m);
            let at = seed % 5 + 2;
            assert!(m.run(&mut FailAt { calls: 0, at }).is_err());
            evicted += plans(&m) - plans_before;
            assert_eq!(m.pool().tree_hash(), before, "{per_slot:?} seed {seed}");
            assert_eq!(m.pool().next_alloc, next);
            m.run(&mut FailAt { calls: 0, at: 0 }).unwrap();
        }
    }
    assert!(evicted > 0, "no failed call evicted");
}
