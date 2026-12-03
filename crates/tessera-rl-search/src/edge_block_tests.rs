// SPDX-License-Identifier: MIT OR Apache-2.0

//! Edge blocks (ADR-0104 PR 1, ADR-0106, #825): every non-terminal node's
//! block is its legal joints, ascending, from its creation; terminal and
//! free nodes have none; the low-level API refuses or ignores the joints
//! outside a block.

use core::num::NonZeroU32;

use tessera_rl_core::RecordLayout;
use tessera_rl_engine::{ActionInput, AutoReset, EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;

use crate::{
    Evaluator, EvaluatorError, Eviction, Mcts, NodeHandle, PuctConfig, SearchError, SearchOptions,
    SearchPool,
};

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

fn pool(moves: &str, capacity: u32, batch: u32, eviction: Eviction) -> Pool {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = eviction;
    SearchPool::new(Connect4Config {}, o, &record(moves), EnvPool::with_masks).unwrap()
}

/// The legal columns of the player to move at `record`, read from a
/// fresh pool's masks (independent of the search pool).
fn legal_columns(record: &Record<Connect4>) -> Vec<u32> {
    let options = PoolOptions {
        auto_reset: AutoReset::Disabled,
        ..PoolOptions::new(NonZeroU32::MIN, Seed::new(9))
    };
    let mut p = EnvPool::<Connect4, Masked>::with_masks(Connect4Config {}, options).unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    p.restore_all(&[*record]).unwrap();
    let mover = record
        .header()
        .agents()
        .iter()
        .position(|r| r.acting.get())
        .unwrap();
    let masks = p.outputs().unwrap().masks().to_vec();
    (0..7u32)
        .filter(|&a| masks[mover * 7 + a as usize].get())
        .collect()
}

/// Every live node: a terminal one has no block, any other has exactly
/// its legal columns, ascending; a free slot has none.
fn check_blocks(s: &Pool) {
    for slot in 0..s.capacity {
        let n = *s.node(slot).unwrap();
        let (actions, edges) = s.block(slot);
        assert_eq!(actions.len(), edges.len());
        if !n.live() || n.terminal() {
            assert!(actions.is_empty(), "slot {slot}: no block");
            continue;
        }
        let record = s.records[slot as usize];
        assert_eq!(actions, legal_columns(&record).as_slice(), "slot {slot}");
    }
}

struct Uniform;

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

#[test]
fn test_edge_blocks_are_the_legal_joints_after_searches_with_eviction() {
    // "333333" fills column 3; small pools evict under Oldest; from
    // "010101" the searches reach terminal children (no block).
    for (moves, capacity) in [
        ("", 64u32),
        ("333333", 24),
        ("3333332", 1_024),
        ("010101", 64),
    ] {
        let mut m = Mcts::new(
            pool(moves, capacity, 4, Eviction::Oldest),
            PuctConfig {
                simulations: 64,
                batch_size: 4,
                ..PuctConfig::default()
            },
        )
        .unwrap();
        check_blocks(m.pool());
        for _ in 0..3 {
            m.run(&mut Uniform).unwrap();
            check_blocks(m.pool());
            // Every live non-terminal node of a search was evaluated.
            for slot in 0..m.pool().capacity {
                let n = *m.pool().node(slot).unwrap();
                if n.live() && !n.terminal() {
                    assert!(n.evaluated(), "{moves:?} slot {slot}");
                }
            }
        }
    }
}

#[test]
fn test_edge_blocks_low_level_api_on_unevaluated_and_illegal() {
    let mut s = pool("333333", 8, 2, Eviction::Strict);
    let root = s.root();
    // The root has its block from construction and is unevaluated.
    assert_eq!(s.block(root.slot()).0, &[0, 1, 2, 4, 5, 6]);
    assert!(!s.node(root.slot()).unwrap().evaluated());
    // Expansion and visits on an unevaluated node use its block.
    let mut out = [root];
    s.expand(&[(root, 0)], &mut out).unwrap();
    let [child] = out;
    s.add_visits(child, 1, 2, 0.5).unwrap();
    assert_eq!(s.edge_stats(child, 1).unwrap().visits, 2);
    check_blocks(&s);
    // A joint outside the block: reads give the empty edge, a write is
    // refused and changes nothing.
    let before = s.tree_hash();
    assert_eq!(s.edge_stats(root, 3).unwrap(), crate::EdgeStats::default());
    assert_eq!(s.child(root, 3).unwrap(), None::<NodeHandle>);
    assert_eq!(
        s.add_visits(root, 3, 1, 1.0).unwrap_err(),
        SearchError::IllegalAction { action: 3 }
    );
    assert_eq!(s.tree_hash(), before);
    // Priors: mass outside the block is ignored; the node is evaluated.
    let priors = [0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1];
    s.set_priors(root, &priors).unwrap();
    assert!(s.node(root.slot()).unwrap().evaluated());
    for a in 0..7u32 {
        let p = s.edge_stats(root, a).unwrap().prior;
        let want = if a == 3 { 0.0 } else { priors[a as usize] };
        assert_eq!(p.to_bits(), want.to_bits(), "action {a}");
    }
    // `clear` keeps the root's block and makes it unevaluated again.
    s.clear().unwrap();
    assert_eq!(s.block(root.slot()).0, &[0, 1, 2, 4, 5, 6]);
    assert!(!s.node(root.slot()).unwrap().evaluated());
    assert_eq!(s.edge_stats(root, 0).unwrap(), crate::EdgeStats::default());
}
