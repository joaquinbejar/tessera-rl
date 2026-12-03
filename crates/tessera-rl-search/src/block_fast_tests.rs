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

fn state(s: &Pool) -> (Vec<Edge>, Vec<u32>, Vec<crate::pool::Node>, u64) {
    (
        s.edges.clone(),
        s.edge_actions.clone(),
        s.nodes.clone(),
        s.tree_hash(),
    )
}

#[test]
fn test_block_fast_path_condition_only_slot_regions_full_and_unjournalled_true() {
    for regions in [false, true] {
        for journal in [false, true] {
            for full in [false, true] {
                assert_eq!(
                    block_fast_path(regions, journal, full),
                    regions && !journal && full
                );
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
        assert!(block_fast_path(a.lists.is_none(), a.journal.on(), true));
        poison(&mut a, slot);
        poison(&mut b, slot);
        a.set_block(slot, Some(row), false, None);
        let base = b.block_base(slot);
        b.write_block_entries(slot, base, Some(row), false);
    }
    assert_eq!(state(&a), state(&b));
    assert_eq!(state(&a), reference);
    let (edges, actions, nodes, _) = reference;
    for &slot in &slots_a {
        let base = a.block_base(slot);
        assert_eq!(&actions[base..base + 7], &[0, 1, 2, 3, 4, 5, 6]);
        assert!(edges[base..base + 7].iter().all(|e| *e == Edge::EMPTY));
        let n = nodes[usize::try_from(slot).unwrap()];
        assert_eq!((n.len, n.evaluated), (7, false));
    }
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
        assert!(!block_fast_path(
            s.lists.is_none(),
            false,
            s.row_is_full(Some(row))
        ));
        let base = s.block_base(slot);
        let n = s.nodes[usize::try_from(slot).unwrap()];
        assert_eq!((n.len, n.evaluated), (6, false));
        assert_eq!(&s.edge_actions[base..base + 6], &legal[..]);
        assert!(s.edges[base..base + 6].iter().all(|e| *e == Edge::EMPTY));
        let before = state(&s);
        poison(&mut s, slot);
        s.set_block(slot, Some(row), false, None);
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
    assert!(!block_fast_path(s.lists.is_none(), s.journal.on(), true));
    s.set_block(slot, Some(1), true, None);
    assert_eq!(s.edges[base + 3], Edge::EMPTY);
    assert!(!s.nodes[usize::try_from(slot).unwrap()].evaluated);
    assert!(!s.journal.edges.is_empty());
    s.rollback();
    assert_eq!(state(&s), before);
}
