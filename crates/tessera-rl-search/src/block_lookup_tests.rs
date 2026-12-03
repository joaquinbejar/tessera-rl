// SPDX-License-Identifier: MIT OR Apache-2.0

//! #849: the full-block fast path of `edge_pos` and the block cursor give
//! the same edges as a binary search of the block, on searched trees with
//! full blocks (every column legal), partial ones (a full column) and
//! terminal ones (no block), with slot regions and with an edge capacity.

use core::num::NonZeroU32;

use tessera_rl_engine::{ActionInput, AutoReset, EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;

use crate::{Evaluator, EvaluatorError, Eviction, Mcts, PuctConfig, SearchOptions, SearchPool};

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

fn pool(moves: &str, capacity: u32, edges: Option<u32>) -> Pool {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(4).unwrap(),
    );
    o.eviction = Eviction::Oldest;
    o.edge_capacity = edges.map(|e| NonZeroU32::new(e).unwrap());
    SearchPool::new(Connect4Config {}, o, &record(moves), EnvPool::with_masks).unwrap()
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

/// For every slot and every action (and two past the last joint): the
/// fast-path `edge_pos` and the cursor (an ascending pass, then a
/// descending one) agree with a binary search of the block.
fn check_lookups(s: &Pool) -> (usize, usize) {
    let (mut full, mut partial) = (0, 0);
    for slot in 0..s.capacity {
        let (actions, _) = s.block(slot);
        let base = s.block_range(slot).start;
        let reference = |a: u32| actions.binary_search(&a).ok().map(|k| base + k);
        if actions.len() == s.actions as usize {
            full += 1;
        } else if !actions.is_empty() {
            partial += 1;
        }
        let cursor = s.cursor(slot);
        let edges = s.edges.as_slice();
        let order: Vec<u32> = (0..s.actions + 2).chain((0..s.actions + 2).rev()).collect();
        for a in order {
            assert_eq!(s.edge_pos(slot, a), reference(a), "slot {slot} action {a}");
            let by_cursor = cursor.get(a).map(|e| core::ptr::from_ref(e));
            let by_search = reference(a).map(|i| core::ptr::from_ref(&edges[i]));
            assert_eq!(by_cursor, by_search, "cursor: slot {slot} action {a}");
        }
    }
    (full, partial)
}

#[test]
fn test_block_lookup_fast_path_and_cursor_match_binary_search() {
    // "" has every column legal (full blocks); "333333" fills column 3
    // (partial blocks); "010101" reaches terminal children (no block).
    for edges in [None, Some(4_096)] {
        let (mut full, mut partial) = (0, 0);
        for (moves, capacity) in [("", 64u32), ("333333", 24), ("010101", 64)] {
            let mut m = Mcts::new(
                pool(moves, capacity, edges),
                PuctConfig {
                    simulations: 64,
                    batch_size: 4,
                    ..PuctConfig::default()
                },
            )
            .unwrap();
            for _ in 0..3 {
                m.run(&mut Uniform).unwrap();
                let (f, p) = check_lookups(m.pool());
                full += f;
                partial += p;
            }
        }
        // Both paths of `edge_pos` were exercised.
        assert!(
            full > 0 && partial > 0,
            "{edges:?}: {full} full, {partial} partial"
        );
    }
}
