// SPDX-License-Identifier: MIT OR Apache-2.0

//! Eviction planning by heap (#823) against the former full scan per
//! victim: on seeded random trees, holds, planned parents and allocation
//! ties, both plans choose the same victims in the same order, doom the
//! same slots and fail the same way.

use core::num::NonZeroU32;

use tessera_rl_engine::{EnvPool, Masked, PoolOptions, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;

use crate::pool::Planned;
use crate::{Eviction, NodeHandle, SearchOptions, SearchPool};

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

    fn pick(&mut self, n: usize) -> usize {
        usize::try_from(self.below(u64::try_from(n).unwrap())).unwrap()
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

/// The live slots, ascending.
fn live(s: &SearchPool<Connect4, Masked>) -> Vec<u32> {
    (0u32..)
        .zip(&s.nodes)
        .filter(|(_, n)| n.live())
        .map(|(slot, _)| slot)
        .collect()
}

/// Grows a random tree through the public expansion (which evicts under
/// `Oldest` once full); failed expansions change nothing and are skipped.
fn grow(s: &mut SearchPool<Connect4, Masked>, rng: &mut Mix, steps: u64) {
    for _ in 0..steps {
        let slots = live(s);
        let slot = slots[rng.pick(slots.len())];
        let h: NodeHandle = s.handle_of(slot);
        let a = u32::try_from(rng.below(7)).unwrap();
        let mut out = [h];
        let _ = s.expand(&[(h, a)], &mut out);
    }
}

#[test]
fn test_evict_plan_by_heap_matches_scan() {
    // Plans by number of victims: 1 (the scan alone), 2, and more (the heap).
    let mut by_count = [0u32; 3];
    for (capacity, batch) in [(8u32, 2u32), (24, 4), (64, 8)] {
        for seed in 0..64u64 {
            let mut rng = Mix(seed ^ (u64::from(capacity) << 32));
            let mut s = pool(capacity, batch);
            let steps = u64::from(capacity) * 2 + rng.below(u64::from(capacity));
            grow(&mut s, &mut rng, steps);
            let slots = live(&s);
            // Random holds (the root is protected anyway).
            for _ in 0..rng.below(3) {
                let slot = slots[rng.pick(slots.len())];
                let h = s.handle_of(slot);
                s.hold(h).unwrap();
            }
            // Allocation ties: the scan breaks them to the lowest slot.
            if slots.len() > 2 && rng.below(2) == 0 {
                let (x, y) = (slots[rng.pick(slots.len())], slots[rng.pick(slots.len())]);
                let alloc = s.nodes[x as usize].alloc;
                s.nodes[y as usize].alloc = alloc;
            }
            // Planned parents, protected with their ancestors.
            s.planned.clear();
            for _ in 0..rng.below(u64::from(batch) + 1) {
                let parent = slots[rng.pick(slots.len())];
                s.planned.push(Planned {
                    parent,
                    action: 0,
                    agent: None,
                    first: None,
                    block_fresh: false,
                });
            }
            for need in 1..=usize::try_from(capacity).unwrap() {
                let by_scan = s.plan_evictions_by_scan(need);
                let (scan_roots, scan_doomed) = (s.evict_roots.clone(), s.doomed.clone());
                let by_heap = s.plan_evictions(need);
                let ctx = format!("cap {capacity} seed {seed} need {need}");
                assert_eq!(by_heap, by_scan, "{ctx}: result");
                assert_eq!(s.evict_roots, scan_roots, "{ctx}: victims");
                assert_eq!(s.doomed, scan_doomed, "{ctx}: doomed");
                assert!(s.evict_order.is_empty(), "{ctx}: scratch heap emptied");
                match s.evict_roots.len() {
                    0 => {}
                    1 => by_count[0] += 1,
                    2 => by_count[1] += 1,
                    _ => by_count[2] += 1,
                }
            }
        }
    }
    // The cases are not trivial: plans chose victims. Plans of exactly
    // 1, 2 and many victims are forced in the next test.
    assert!(
        by_count.iter().sum::<u32>() > 0,
        "victims per plan: {by_count:?}"
    );
}

/// A tree whose oldest unprotected nodes are leaves (every inner node is
/// held): each victim frees one slot, so a plan needs one victim per
/// missing slot, all drawn through the heap after the first.
#[test]
fn test_evict_plan_many_leaf_victims_matches_scan() {
    let mut s = pool(64, 8);
    let root = s.root();
    let mut level1 = [root; 7];
    let requests: Vec<_> = (0..7).map(|a| (root, a)).collect();
    s.expand(&requests, &mut level1).unwrap();
    for &h in &level1 {
        let mut out = [h; 7];
        let requests: Vec<_> = (0..7).map(|a| (h, a)).collect();
        s.expand(&requests, &mut out).unwrap();
        s.hold(h).unwrap();
    }
    // 1 + 7 + 49 = 57 live nodes, 7 free slots.
    assert_eq!(live(&s).len(), 57);
    s.planned.clear();
    // need 8 takes 1 victim and 9 takes 2 (both by scan); 10 and more use
    // the heap from the third victim on.
    for need in 8..=30 {
        let by_scan = s.plan_evictions_by_scan(need);
        let (scan_roots, scan_doomed) = (s.evict_roots.clone(), s.doomed.clone());
        let by_heap = s.plan_evictions(need);
        assert_eq!(by_heap, by_scan, "need {need}: result");
        assert_eq!(s.evict_roots, scan_roots, "need {need}: victims");
        assert_eq!(s.doomed, scan_doomed, "need {need}: doomed");
        assert_eq!(
            s.evict_roots.len(),
            need - 7,
            "need {need}: one leaf per slot"
        );
    }
}
