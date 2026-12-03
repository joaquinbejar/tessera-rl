// SPDX-License-Identifier: MIT OR Apache-2.0

//! An edge lookup by action over one node's block, cheap when the actions
//! are asked in ascending order (#849).
//!
//! The root loops ask every action `0..J` in order (root visits, priors,
//! legality, the Gumbel root's statistics). A block holds its legal joints
//! ascending (ADR-0106), so one forward walk answers a whole pass in
//! `O(J + block)` instead of one binary search per action. A query for an
//! action below the previous one (a new pass) repositions with one binary
//! search; any order gives the same answers as [`slice::binary_search`].

use core::cell::Cell;

use crate::pool::Edge;

/// A lookup over one block: its actions (ascending) and their edges.
pub(crate) struct BlockCursor<'a> {
    actions: &'a [u32],
    edges: &'a [Edge],
    /// The next block position to compare; never past `actions.len()`.
    at: Cell<usize>,
}

impl<'a> BlockCursor<'a> {
    /// A cursor at the start of the block `(actions, edges)`.
    pub(crate) fn new(actions: &'a [u32], edges: &'a [Edge]) -> Self {
        debug_assert_eq!(actions.len(), edges.len(), "one edge per block action");
        Self {
            actions,
            edges,
            at: Cell::new(0),
        }
    }

    /// The edge of `action`, if it is in the block.
    #[must_use]
    pub(crate) fn get(&self, action: u32) -> Option<&'a Edge> {
        let mut k = self.at.get();
        let back = k
            .checked_sub(1)
            .and_then(|p| self.actions.get(p))
            .is_some_and(|&p| p >= action);
        if back || k > self.actions.len() {
            k = self.actions.partition_point(|&x| x < action);
        } else {
            while self.actions.get(k).is_some_and(|&x| x < action) {
                k += 1;
            }
        }
        let hit = self.actions.get(k) == Some(&action);
        self.at.set(if hit { k + 1 } else { k });
        if hit { self.edges.get(k) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::BlockCursor;
    use crate::pool::Edge;

    fn edges(n: usize) -> Vec<Edge> {
        (0..n)
            .map(|i| Edge {
                visits: u32::try_from(i).unwrap_or(0),
                ..Edge::EMPTY
            })
            .collect()
    }

    fn reference(actions: &[u32], e: &[Edge], a: u32) -> Option<u32> {
        actions
            .binary_search(&a)
            .ok()
            .and_then(|k| e.get(k))
            .map(|e| e.visits)
    }

    #[test]
    fn test_block_cursor_any_query_order_matches_binary_search() {
        let actions = [1u32, 2, 5, 9, 10, 31];
        let e = edges(actions.len());
        let c = BlockCursor::new(&actions, &e);
        // Two ascending passes, then a descending one and a scattered one.
        let mut queries: Vec<u32> = (0..34).chain(0..34).collect();
        queries.extend((0..34).rev());
        queries.extend([9, 1, 31, 0, 5, 5, 2, 40, 10]);
        for a in queries {
            assert_eq!(
                c.get(a).map(|e| e.visits),
                reference(&actions, &e, a),
                "{a}"
            );
        }
    }

    #[test]
    fn test_block_cursor_full_and_empty_blocks_answer_every_action() {
        let full: Vec<u32> = (0..8).collect();
        let e = edges(8);
        let c = BlockCursor::new(&full, &e);
        for a in 0..10 {
            assert_eq!(c.get(a).map(|e| e.visits), reference(&full, &e, a));
        }
        let none = BlockCursor::new(&[], &[]);
        assert!((0..4).all(|a| none.get(a).is_none()));
    }
}
