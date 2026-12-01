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
