// SPDX-License-Identifier: MIT OR Apache-2.0

//! The full-row block write of `set_block` (#872): with slot regions, a
//! full legal row and nothing to journal, the block is written as two
//! slice fills; it must leave exactly the state the per-entry write
//! leaves, and every other case must keep the per-entry write.

use core::num::NonZeroU32;

use tessera_rl_engine::{ActionInput, AutoReset, EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;

use crate::pool::{Edge, block_fast_path};
use crate::{Eviction, NodeHandle, SearchOptions, SearchPool};

type Pool = SearchPool<Connect4, Masked>;

fn record(moves: &str) -> Record<Connect4> {
    let options = PoolOptions {
        auto_reset: AutoReset::Disabled,
        ..PoolOptions::new(NonZeroU32::MIN, Seed::new(9))
    };
    let mut p = EnvPool::<Connect4, Masked>::with_masks(Connect4Config {}, options).unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    for ch in moves.chars() {
        let me = p.state(0).unwrap().to_move();
        let mut act = [0, 0];
        act[me] = i32::try_from(ch.to_digit(10).unwrap()).unwrap();
        p.step(ActionInput {
            discrete: &act,
            continuous: &[],
        })
        .unwrap();
    }
    p.snapshot(0).unwrap()
}

/// A slot-region pool (no edge capacity) at `moves`.
fn pool(moves: &str) -> Pool {
    let mut o = SearchOptions::new(NonZeroU32::new(64).unwrap(), NonZeroU32::new(7).unwrap());
    o.eviction = Eviction::Oldest;
    SearchPool::new(Connect4Config {}, o, &record(moves), EnvPool::with_masks).unwrap()
}

/// Expands `actions` at the root; returns the children's slots in
/// request order (staged row `k` is child `k`).
fn expand_root(s: &mut Pool, actions: &[u32]) -> Vec<u32> {
    let r = s.root();
    let requests: Vec<(NodeHandle, u32)> = actions.iter().map(|&a| (r, a)).collect();
    let mut out = vec![r; requests.len()];
    s.expand(&requests, &mut out).unwrap();
    out.iter().map(|&h| s.resolve(h).unwrap()).collect()
}

/// Overwrites `slot`'s region and block fields with values no block
/// write leaves, so a write that skips a field shows.
fn poison(s: &mut Pool, slot: u32) {
    let base = s.block_base(slot);
    let j = usize::try_from(s.actions).unwrap();
    for e in &mut s.edges[base..base + j] {
        e.child = 123;
        e.visits = 5;
    }
    for a in &mut s.edge_actions[base..base + j] {
        *a = 99;
    }
    let n = &mut s.nodes[usize::try_from(slot).unwrap()];
    n.len = 0;
    n.evaluated = true;
}

/// The pool state a block write may touch: the arena, the nodes, the
/// tree hash, and the two legal-row buffers it reads (unchanged).
type State = (
    Vec<Edge>,
    Vec<u32>,
    Vec<crate::pool::Node>,
    u64,
    Vec<bool>,
    Vec<bool>,
);

fn state(s: &Pool) -> State {
    (
        s.edges.clone(),
        s.edge_actions.clone(),
        s.nodes.clone(),
        s.tree_hash(),
        s.root_legal.clone(),
        s.child_masks.clone(),
    )
}

#[test]
fn test_block_fast_path_condition_only_slot_regions_full_and_unjournalled_true() {
    for regions in [false, true] {
        for journal in [false, true] {
            for full in [false, true] {
                let reads = core::cell::Cell::new(0u32);
                let got = block_fast_path(regions, journal, || {
                    reads.set(reads.get() + 1);
                    full
                });
                assert_eq!(got, regions && !journal && full);
                // The row is read only when the cheap conditions hold.
                assert_eq!(reads.get(), u32::from(regions && !journal));
            }
        }
    }
}

/// (a) Pool A rewrites each child's poisoned block through `set_block`
/// (journal off, full row, slot regions: the fast path, asserted), pool B
/// through `write_block_entries` (the per-entry write, called directly).
/// Both must equal each other and the state the expand left.
#[test]
fn test_set_block_full_row_fast_and_entry_paths_same_state() {
    let all: Vec<u32> = (0..7).collect();
    let mut a = pool("");
    let mut b = pool("");
    let slots_a = expand_root(&mut a, &all);
    let slots_b = expand_root(&mut b, &all);
    assert_eq!(slots_a, slots_b);
    let reference = state(&a);
    assert_eq!(reference, state(&b));
    for (row, &slot) in slots_a.iter().enumerate() {
        assert!(a.row_is_full(Some(row)));
        assert!(block_fast_path(a.lists.is_none(), a.journal.on(), || true));
        poison(&mut a, slot);
        poison(&mut b, slot);
        a.set_block(slot, Some(row), false, None);
        let base = b.block_base(slot);
        b.write_block_entries(slot, base, Some(row), false);
    }
    assert_eq!(state(&a), state(&b));
    assert_eq!(state(&a), reference);
    let (edges, actions, nodes, ..) = reference;
    for &slot in &slots_a {
        let base = a.block_base(slot);
        assert_eq!(&actions[base..base + 7], &[0, 1, 2, 3, 4, 5, 6]);
        assert!(edges[base..base + 7].iter().all(|e| *e == Edge::EMPTY));
        let n = nodes[usize::try_from(slot).unwrap()];
        assert_eq!((n.len, n.evaluated), (7, false));
    }
    // The root (`child_row` `None`), journal off: A through `set_block`
    // (the fast path, asserted), B through the per-entry write.
    let root = a.resolve(a.root()).unwrap();
    assert!(a.row_is_full(None));
    assert!(block_fast_path(a.lists.is_none(), a.journal.on(), || true));
    poison(&mut a, root);
    poison(&mut b, root);
    a.set_block(root, None, true, None);
    let base = b.block_base(root);
    b.write_block_entries(root, base, None, true);
    let (sa, sb) = (state(&a), state(&b));
    assert_eq!(sa, sb);
    assert_eq!(&sa.1[base..base + 7], &[0, 1, 2, 3, 4, 5, 6]);
    assert!(sa.0[base..base + 7].iter().all(|e| *e == Edge::EMPTY));
    let reference = state(&pool(""));
    assert_eq!((&sa.4, &sa.5), (&reference.4, &reference.5));
}

/// (b) Column 0 full: the root and its children have six legal joints,
/// so the row is not full and the per-entry write runs; the block holds
/// columns 1 to 6, as before the change.
#[test]
fn test_set_block_partial_row_takes_entry_path_unchanged() {
    let mut s = pool("000000");
    let legal: Vec<u32> = (1..7).collect();
    let slots = expand_root(&mut s, &legal);
    for (row, &slot) in slots.iter().enumerate() {
        assert!(!s.row_is_full(Some(row)));
        assert!(!block_fast_path(s.lists.is_none(), false, || s.row_is_full(Some(row))));
        let base = s.block_base(slot);
        let n = s.nodes[usize::try_from(slot).unwrap()];
        assert_eq!((n.len, n.evaluated), (6, false));
        assert_eq!(&s.edge_actions[base..base + 6], &legal[..]);
        assert!(s.edges[base..base + 6].iter().all(|e| *e == Edge::EMPTY));
        let before = state(&s);
        poison(&mut s, slot);
        s.set_block(slot, Some(row), false, None);
        // A six-entry block leaves the region's seventh entry alone.
        assert_eq!(s.edge_actions[base + 6], 99);
        assert_eq!(s.edges[base + 6].child, 123);
        let after = state(&s);
        assert_eq!(after.2, before.2);
        assert_eq!(after.1[base..base + 6], before.1[base..base + 6]);
        assert_eq!(after.0[base..base + 6], before.0[base..base + 6]);
    }
}

/// (c) Journal on and a slot that was live when the call began (not
/// fresh): `set_block` must journal its writes (the per-entry path), so
/// a rollback restores the state before the call.
#[test]
fn test_set_block_journal_on_not_fresh_rolls_back_to_pre_call_state() {
    let mut s = pool("");
    let slots = expand_root(&mut s, &[0, 1, 2]);
    let slot = slots[1];
    let base = s.block_base(slot);
    s.edges[base + 3].visits = 7;
    s.edges[base + 3].value = 1.5;
    s.nodes[usize::try_from(slot).unwrap()].evaluated = true;
    let before = state(&s);
    s.begin();
    assert!(s.journal.on());
    assert!(s.row_is_full(Some(1)));
    assert!(!block_fast_path(s.lists.is_none(), s.journal.on(), || true));
    s.set_block(slot, Some(1), true, None);
    assert_eq!(s.edges[base + 3], Edge::EMPTY);
    assert!(!s.nodes[usize::try_from(slot).unwrap()].evaluated);
    assert!(!s.journal.edges.is_empty());
    s.rollback();
    assert_eq!(state(&s), before);
}

/// (d) The in-call fast path: the journal is on and `commit_staged`
/// passes `journal == false` for slots free when the call began. The
/// children's blocks must add no edge or action journal entries, and a
/// rollback must restore the tree as it was before the call.
#[test]
fn test_set_block_journal_on_fresh_slots_no_entries_and_rolls_back() {
    let mut s = pool("");
    let root = s.resolve(s.root()).unwrap();
    let before_nodes = s.nodes.clone();
    let before_free = s.free.clone();
    let before_hash = s.tree_hash();
    let root_base = s.block_base(root);
    let before_root_edges = s.edges[root_base..root_base + 7].to_vec();
    s.begin();
    assert!(s.journal.on());
    let all: Vec<u32> = (0..7).collect();
    let slots = expand_root(&mut s, &all);
    for (row, &slot) in slots.iter().enumerate() {
        assert!(s.row_is_full(Some(row)));
        // The slot came from the call's starting free list, so the caller
        // passes `journal == false` and the fast path runs although the
        // journal is on.
        let caller_journal = false;
        let must_journal = caller_journal && s.journal.on();
        assert!(block_fast_path(s.lists.is_none(), must_journal, || true));
        let base = s.block_base(slot);
        let block = base..base + 7;
        assert!(s.journal.edges.iter().all(|&(i, _)| !block.contains(&i)));
        assert!(s.journal.actions.iter().all(|&(i, _)| !block.contains(&i)));
        assert_eq!(&s.edge_actions[block.clone()], &[0, 1, 2, 3, 4, 5, 6]);
        assert!(s.edges[block].iter().all(|e| *e == Edge::EMPTY));
        let n = s.nodes[usize::try_from(slot).unwrap()];
        assert_eq!((n.len, n.evaluated, n.live), (7, false, true));
    }
    s.rollback();
    assert_eq!(s.nodes, before_nodes);
    assert_eq!(s.free, before_free);
    assert_eq!(s.tree_hash(), before_hash);
    assert_eq!(&s.edges[root_base..root_base + 7], &before_root_edges[..]);
}

/// (e) The root's block (`child_row` `None`, as `set_root` and the
/// constructors write it): with the journal off and a full root row the
/// fast path runs; it must equal the per-entry write and leave both
/// legal-row buffers unchanged.
#[test]
fn test_set_block_root_row_fast_path_same_state_and_rows_unchanged() {
    let mut a = pool("");
    let mut b = pool("");
    let root = a.resolve(a.root()).unwrap();
    assert_eq!(root, b.resolve(b.root()).unwrap());
    let reference = state(&a);
    let (root_legal, child_masks) = (a.root_legal.clone(), a.child_masks.clone());
    assert!(a.row_is_full(None));
    let caller_journal = true;
    let must_journal = caller_journal && a.journal.on();
    assert!(block_fast_path(a.lists.is_none(), must_journal, || true));
    poison(&mut a, root);
    poison(&mut b, root);
    a.set_block(root, None, true, None);
    let base = b.block_base(root);
    b.write_block_entries(root, base, None, true);
    assert_eq!(state(&a), state(&b));
    assert_eq!(state(&a), reference);
    assert_eq!(a.root_legal, root_legal);
    assert_eq!(a.child_masks, child_masks);
    assert_eq!(b.root_legal, root_legal);
    assert_eq!(b.child_masks, child_masks);
    // Through the public API: a new root gets the same full block.
    a.set_root(&record("")).unwrap();
    let r = a.resolve(a.root()).unwrap();
    let base = a.block_base(r);
    assert_eq!(&a.edge_actions[base..base + 7], &[0, 1, 2, 3, 4, 5, 6]);
    assert!(a.edges[base..base + 7].iter().all(|e| *e == Edge::EMPTY));
    let n = a.nodes[usize::try_from(r).unwrap()];
    assert_eq!((n.len, n.evaluated), (7, false));
    assert_eq!(a.root_legal, root_legal);
}

/// (f) The commit's case: journal on, a slot popped fresh in the call,
/// `set_block(slot, Some(row), false, None)` with a full row. The block
/// equals the per-entry block, the journal gains no edge or action entry,
/// and a rollback gives the pre-call tree hash.
#[test]
fn test_set_block_fresh_slot_in_call_matches_entry_path_and_rolls_back() {
    let mut a = pool("");
    let mut b = pool("");
    let hash = a.tree_hash();
    let free = a.free.clone();
    a.begin();
    b.begin();
    let (slot, fresh) = a.free_pop_fresh().unwrap();
    assert_eq!(b.free_pop_fresh().unwrap(), (slot, fresh));
    assert!(fresh);
    assert!(a.row_is_full(Some(0)));
    let (edges, actions) = (a.journal.edges.len(), a.journal.actions.len());
    a.set_block(slot, Some(0), false, None);
    let base = b.block_base(slot);
    b.write_block_entries(slot, base, Some(0), false);
    assert_eq!(state(&a), state(&b));
    assert_eq!(&a.edge_actions[base..base + 7], &[0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(
        (a.journal.edges.len(), a.journal.actions.len()),
        (edges, actions)
    );
    a.rollback();
    assert_eq!(a.tree_hash(), hash);
    assert_eq!(a.free, free);
}
