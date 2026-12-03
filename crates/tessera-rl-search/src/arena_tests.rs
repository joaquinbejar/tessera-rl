// SPDX-License-Identifier: MIT OR Apache-2.0

//! The edge-block allocator (ADR-0104 decisions 4 to 6, ADR-0107, #826):
//! list, bump and best-fit allocation, the reset, edge-driven eviction,
//! `EdgesExhausted`, and rollback of every allocator write.

use core::num::NonZeroU32;

use tessera_rl_engine::{EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;

use crate::pool::NONE;
use crate::{
    Evaluator, EvaluatorError, Eviction, Mcts, PuctConfig, SearchError, SearchOptions, SearchPool,
};

type Pool = SearchPool<Connect4, Masked>;

fn start() -> Record<Connect4> {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(3)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    p.snapshot(0).unwrap()
}

fn options(capacity: u32, batch: u32, eviction: Eviction, edges: Option<u32>) -> SearchOptions {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = eviction;
    o.edge_capacity = edges.map(|e| NonZeroU32::new(e).unwrap());
    o
}

fn pool(capacity: u32, batch: u32, eviction: Eviction, edges: Option<u32>) -> Pool {
    SearchPool::new(
        Connect4Config {},
        options(capacity, batch, eviction, edges),
        &start(),
        EnvPool::with_masks,
    )
    .unwrap()
}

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
        // Distinct priors, so visit counts depend on the tree's shape.
        for (k, p) in priors.iter_mut().enumerate() {
            *p = f64::from(u32::try_from(k % 7).unwrap() + 1) / 28.0;
        }
        values.fill(0.0);
        Ok(())
    }
}

fn ok() -> FailAt {
    FailAt { calls: 0, at: 0 }
}

/// Live blocks are disjoint, inside the arena, and the free entry count
/// is the arena minus the live entries.
fn check_arena(s: &Pool) {
    let lists = s.lists.as_ref().unwrap();
    let mut used = vec![false; lists.capacity as usize];
    let mut live = 0u64;
    for slot in 0..s.capacity {
        let n = *s.node(slot).unwrap();
        if !n.live() || n.len == 0 {
            continue;
        }
        live += u64::from(n.len);
        for i in n.first..n.first + u32::from(n.len) {
            assert!(!used[i as usize], "slot {slot}: entry {i} shared");
            used[i as usize] = true;
        }
    }
    assert_eq!(
        lists.scalars.free_entries,
        u64::from(lists.capacity) - live,
        "free entries"
    );
    assert_eq!(s.live_edge_entries(), live);
}

#[test]
fn test_arena_alloc_list_bump_and_best_fit_reuse_freed_blocks() {
    let mut s = pool(16, 1, Eviction::Strict, Some(64));
    // The root's block: the 7 columns of the empty board.
    assert_eq!(s.node(s.root).unwrap().first, 0);
    // (b) the bump pointer, to the end of the arena.
    assert_eq!(s.alloc_block(3), Some((7, false)));
    assert_eq!(s.alloc_block(5), Some((10, false)));
    assert_eq!(s.alloc_block(49), Some((15, false)));
    s.free_block(7, 3);
    // (c) best fit, with no list 2 and no room to bump: list 3 serves a
    // block of 2, its remainder goes to list 1.
    assert_eq!(s.alloc_block(2), Some((7, false)));
    assert_eq!(s.lists.as_ref().unwrap().best_fit_hits, 1);
    assert_eq!(s.lists.as_ref().unwrap().head(1), 9);
    // (a) the exact list.
    assert_eq!(s.alloc_block(1), Some((9, false)));
    assert_eq!(s.lists.as_ref().unwrap().head(1), NONE);
    // Nothing fits any more.
    assert_eq!(s.alloc_block(1), None);
    // A zero-length block takes nothing.
    assert_eq!(s.alloc_block(0), Some((NONE, false)));
}

#[test]
fn test_arena_reset_when_no_block_is_live_and_on_epoch_wrap() {
    let mut s = pool(16, 1, Eviction::Strict, Some(64));
    let root = *s.node(s.root).unwrap();
    let (a, _) = s.alloc_block(4).unwrap();
    s.free_block(a, 4);
    assert_eq!(s.lists.as_ref().unwrap().head(4), a);
    let resets = s.lists.as_ref().unwrap().resets;
    // Freeing the root's block leaves none live: every list empties.
    s.free_block(root.first, u32::from(root.len));
    let l = s.lists.as_ref().unwrap();
    assert_eq!(l.resets, resets + 1);
    assert_eq!((l.head(4), l.head(7), l.scalars.top), (NONE, NONE, 0));
    assert!(l.nonempty.iter().all(|&w| w == 0));
    assert_eq!(l.scalars.free_entries, 64);
    // An epoch wrap clears the stale epochs once and restarts at 1.
    let (b, _) = s.alloc_block(2).unwrap();
    s.lists.as_mut().unwrap().scalars.epoch = u32::MAX;
    s.free_block(b, 2);
    let l = s.lists.as_ref().unwrap();
    assert_eq!(l.scalars.epoch, 1);
    assert!(l.head_epoch.iter().all(|&e| e == 0));
    assert_eq!(l.head(2), NONE);
}

#[test]
fn test_arena_pop_then_push_same_length_rollback_restores_list() {
    // ADR-0104 decision 6, worked case: pop X from list L, free Y of the
    // same length into L, roll back.
    let mut s = pool(16, 1, Eviction::Strict, Some(64));
    let (block_x, _) = s.alloc_block(3).unwrap();
    let (block_y, _) = s.alloc_block(3).unwrap();
    let (block_z, _) = s.alloc_block(3).unwrap();
    s.free_block(block_z, 3);
    s.free_block(block_x, 3);
    let lists = |s: &Pool| {
        let mut walked = Vec::new();
        s.walk_lists(|len, first| walked.push((len, first)));
        walked
    };
    let (before, hash, scalars) = (lists(&s), s.tree_hash(), s.list_scalars());
    assert_eq!(before, vec![(3, block_x), (3, block_z)]);
    s.begin();
    assert_eq!(s.alloc_block(3).map(|(f, _)| f), Some(block_x));
    s.free_block(block_y, 3);
    assert_eq!(lists(&s), vec![(3, block_y), (3, block_z)]);
    s.rollback();
    assert_eq!(lists(&s), before);
    assert_eq!(s.tree_hash(), hash);
    assert_eq!(s.list_scalars(), scalars);
}

#[test]
fn test_arena_searches_keep_blocks_disjoint_and_legal_with_edge_evictions() {
    // 64 slots of up to 7 edges in 160 entries: blocks evict nodes long
    // before the slots run out.
    let mut m = Mcts::new(
        pool(64, 4, Eviction::Oldest, Some(160)),
        PuctConfig {
            simulations: 64,
            batch_size: 4,
            ..PuctConfig::default()
        },
    )
    .unwrap();
    for _ in 0..4 {
        m.run(&mut ok()).unwrap();
        check_arena(m.pool());
    }
    let stats = m.pool().arena_stats().unwrap();
    assert!(stats.edge_evictions > 0, "{stats:?}");
}

#[test]
fn test_arena_search_results_equal_slot_regions_with_ample_capacity() {
    let cfg = PuctConfig {
        simulations: 128,
        batch_size: 8,
        ..PuctConfig::default()
    };
    let mut dense = Mcts::new(pool(1_024, 8, Eviction::Oldest, None), cfg).unwrap();
    let mut lists = Mcts::new(pool(1_024, 8, Eviction::Oldest, Some(1_024 * 7)), cfg).unwrap();
    for _ in 0..3 {
        dense.run(&mut ok()).unwrap();
        lists.run(&mut ok()).unwrap();
        let (mut a, mut b) = ([0u32; 7], [0u32; 7]);
        dense.root_visits(&mut a);
        lists.root_visits(&mut b);
        assert_eq!(a, b);
        assert_eq!(
            dense.select_action(0.0).unwrap(),
            lists.select_action(0.0).unwrap()
        );
    }
    assert_eq!(lists.pool().arena_stats().unwrap().edge_evictions, 0);
}

#[test]
fn test_arena_strict_edges_exhausted_by_expand_leaves_tree_unchanged() {
    // The arena holds only the root's block (J entries).
    let mut s = pool(16, 1, Eviction::Strict, Some(7));
    let root = s.root();
    let (hash, scalars) = (s.tree_hash(), s.list_scalars());
    let mut out = [root];
    let err = s.expand(&[(root, 3)], &mut out).unwrap_err();
    assert_eq!(err, SearchError::EdgesExhausted { needed: 7, free: 0 });
    assert_eq!(s.tree_hash(), hash);
    // The hash does not cover the scalars (ADR-0104 decision 9).
    assert_eq!(s.list_scalars(), scalars);
    assert!(!s.journal.on());
}

#[test]
fn test_arena_edge_capacity_below_actions_is_refused() {
    let err = SearchPool::<Connect4, Masked>::new(
        Connect4Config {},
        options(16, 1, Eviction::Strict, Some(6)),
        &start(),
        EnvPool::with_masks,
    )
    .err()
    .unwrap();
    assert_eq!(
        err,
        SearchError::EdgeCapacity {
            requested: 6,
            min: 7,
            max: u32::MAX - 1
        }
    );
}

#[test]
fn test_arena_failed_run_restores_bit_identical_tree() {
    // Tight arenas: failed calls roll back pops, splits and edge evictions
    // (a call cannot reset the allocator: the root's block stays live;
    // the reset is rolled back in the direct journal test below). The
    // diagnostics are not rolled back, so their growth across failed
    // calls shows those paths ran.
    let mut exercised = 0u64;
    for (capacity, edges) in [(24u32, 84u32), (48, 168), (96, 336)] {
        for seed in 0..12u32 {
            let cfg = PuctConfig {
                simulations: 32,
                batch_size: 2,
                ..PuctConfig::default()
            };
            let mut m = Mcts::new(pool(capacity, 2, Eviction::Oldest, Some(edges)), cfg).unwrap();
            for _ in 0..seed % 3 {
                m.run(&mut ok()).unwrap();
            }
            let before = m.pool().tree_hash();
            let scalars = m.pool().list_scalars();
            let stats = m.pool().arena_stats().unwrap();
            let at = seed % 4 + 1;
            assert!(m.run(&mut FailAt { calls: 0, at }).is_err());
            let after = m.pool().arena_stats().unwrap();
            exercised += (after.edge_evictions - stats.edge_evictions)
                + (after.best_fit_hits - stats.best_fit_hits);
            assert_eq!(m.pool().tree_hash(), before, "cap {capacity} seed {seed}");
            assert_eq!(m.pool().list_scalars(), scalars);
            check_arena(m.pool());
            m.run(&mut ok()).unwrap();
            check_arena(m.pool());
        }
    }
    assert!(exercised > 0, "no failed call evicted for edges or split");
}

#[test]
fn test_arena_mid_batch_edges_exhausted_rolls_back_earlier_rows() {
    // Batches of 4 children of 7 edges each in an arena with room for
    // the root and two of them: rows 0 and 1 get blocks, row 2 fails.
    // Strict fails at once; Oldest finds nothing evictable (every node
    // is on a planned parent's path).
    for eviction in [Eviction::Strict, Eviction::Oldest] {
        let cfg = PuctConfig {
            simulations: 16,
            batch_size: 4,
            ..PuctConfig::default()
        };
        let mut m = Mcts::new(pool(64, 4, eviction, Some(21)), cfg).unwrap();
        let (hash, scalars) = (m.pool().tree_hash(), m.pool().list_scalars());
        let err = m.run(&mut ok()).unwrap_err();
        assert!(
            matches!(err, SearchError::EdgesExhausted { needed: 7, .. }),
            "{eviction:?}: {err:?}"
        );
        assert_eq!(m.pool().tree_hash(), hash, "{eviction:?}");
        assert_eq!(m.pool().list_scalars(), scalars, "{eviction:?}");
        check_arena(m.pool());
    }
}

#[test]
fn test_arena_reset_and_epoch_wrap_inside_a_call_roll_back() {
    // Unreachable from run and expand (the root's block stays live), so
    // the journal is driven directly: a listed block, then, inside a
    // call, freeing the root's block resets the allocator with an epoch
    // wrap, a block is allocated after it, and the call rolls back.
    let mut s = pool(16, 1, Eviction::Strict, Some(64));
    // The last epoch first, so the listed block is current under it.
    s.lists.as_mut().unwrap().scalars.epoch = u32::MAX;
    let (block, _) = s.alloc_block(3).unwrap();
    s.free_block(block, 3);
    let lists = |s: &Pool| {
        let mut walked = Vec::new();
        s.walk_lists(|len, first| walked.push((len, first)));
        walked
    };
    let root = *s.node(s.root).unwrap();
    let before = (lists(&s), s.tree_hash(), s.list_scalars());
    let epochs = s.lists.as_ref().unwrap().head_epoch.clone();
    assert_eq!(before.0, vec![(3, block)]);
    s.begin();
    s.free_block(root.first, u32::from(root.len));
    let l = s.lists.as_ref().unwrap();
    assert_eq!(
        (l.scalars.epoch, l.scalars.live_blocks, l.head(3)),
        (1, 0, NONE)
    );
    assert!(s.alloc_block(5).is_some());
    s.rollback();
    assert_eq!((lists(&s), s.tree_hash(), s.list_scalars()), before);
    assert_eq!(s.lists.as_ref().unwrap().head_epoch, epochs);
    assert_eq!(s.lists.as_ref().unwrap().scalars.epoch, u32::MAX);
}
