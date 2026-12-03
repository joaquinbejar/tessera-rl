// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic eviction on ring exhaustion (ADR-0043 section 1).
//!
//! Never evictable: the root, every held node (pending leaves are held),
//! every parent of the current requests, and every ancestor of those.
//! Among the rest, the node with the lowest allocation number goes first,
//! with its whole subtree; a subtree of an evictable node holds no
//! protected node, because protection climbs to every ancestor. Planning
//! only marks scratch flags; the tree changes at the commit.
//!
//! The first two victims are found by one scan each. Evicting a victim
//! frees its whole subtree, which is usually enough. Only when a plan
//! needs a third victim are the rest drawn from a min-heap of
//! `(alloc, slot)` over the remaining candidates (built once,
//! O(capacity)), popped in order and skipping
//! nodes doomed by an earlier victim's subtree: O(capacity + victims x
//! log capacity) for such a plan instead of one full scan per victim
//! (#823). The order is the scan's: the lowest `alloc`, ties to the lowest
//! slot. The heap is scratch storage of the plan (preallocated, reused,
//! never part of the tree), so it needs no journal entry and no snapshot.

use core::cmp::Reverse;
use std::collections::BinaryHeap;

use tessera_rl_core::{AdaptiveValues, Environment, RecordLayout};
use tessera_rl_engine::MaskProvider;

use crate::error::SearchError;
use crate::options::Eviction;
use crate::pool::{Edge, NONE, SearchPool};

impl<E, M> SearchPool<E, M>
where
    E: Environment<
            Config: Sync,
            State: Send,
            Header: Send + RecordLayout<Adaptive: AdaptiveValues<E::Config>>,
        >,
    M: MaskProvider<E>,
{
    /// Plans enough evictions for `need` new nodes into `evict_roots`.
    ///
    /// # Errors
    ///
    /// [`SearchError::CapacityExceeded`] in strict mode, or
    /// [`SearchError::Exhausted`] when too few nodes are evictable.
    pub(crate) fn plan_evictions(&mut self, need: usize) -> Result<(), SearchError> {
        let result = self.plan_evictions_inner(need);
        self.record_victims();
        result
    }

    /// Test only: counts the plan in `victim_hist` by its victims (#823).
    #[cfg(test)]
    fn record_victims(&mut self) {
        if let Some(bin) = self.victim_hist.get_mut(self.evict_roots.len().min(3)) {
            *bin += 1;
        }
    }

    #[cfg(not(test))]
    #[inline]
    #[expect(clippy::unused_self, reason = "the test build's counter; a no-op here")]
    const fn record_victims(&self) {}

    fn plan_evictions_inner(&mut self, need: usize) -> Result<(), SearchError> {
        self.evict_roots.clear();
        let available = self.free.len();
        if available >= need {
            return Ok(());
        }
        if self.eviction == Eviction::Strict {
            return Err(SearchError::CapacityExceeded {
                capacity: self.capacity,
            });
        }
        self.protected.fill(false);
        self.doomed.fill(false);
        self.protect_path(self.root);
        for slot in 0..self.capacity {
            if self.node(slot).is_some_and(|n| n.live() && n.holds > 0) {
                self.protect_path(slot);
            }
        }
        for i in 0..self.planned.len() {
            if let Some(p) = self.planned.get(i).map(|p| p.parent) {
                self.protect_path(p);
            }
        }
        // The first victim by one scan: evicting the oldest node frees its
        // whole subtree, so most plans need no second victim (#823).
        let Some(first) = self.oldest_evictable() else {
            return Err(SearchError::Exhausted);
        };
        let mut freed = available + self.doom_subtree(first);
        self.evict_roots.push(first);
        if freed >= need {
            return Ok(());
        }
        // A second victim by one more scan as well: building the heap over
        // every candidate costs more than a scan, so it pays only from the
        // third victim on.
        let Some(second) = self.oldest_evictable() else {
            return Err(SearchError::Exhausted);
        };
        freed += self.doom_subtree(second);
        self.evict_roots.push(second);
        if freed >= need {
            return Ok(());
        }
        // More victims: a heap of the remaining candidates, live,
        // unprotected and not doomed. Doomed flags only grow during the
        // plan, so a popped doomed node is skipped.
        let mut order = core::mem::take(&mut self.evict_order);
        order.clear();
        for (slot, n) in (0u32..).zip(&self.nodes) {
            let blocked = self.protected.get(slot as usize).copied().unwrap_or(true)
                || self.doomed.get(slot as usize).copied().unwrap_or(true);
            if n.live() && !blocked {
                order.push(Reverse((n.alloc, slot)));
            }
        }
        // In place: `From<Vec<T>>` heapifies the vector without allocating.
        let mut heap = BinaryHeap::from(order);
        let mut result = Ok(());
        while freed < need {
            let Some(Reverse((_, victim))) = heap.pop() else {
                result = Err(SearchError::Exhausted);
                break;
            };
            if self.doomed.get(victim as usize).copied().unwrap_or(true) {
                continue;
            }
            freed += self.doom_subtree(victim);
            self.evict_roots.push(victim);
        }
        let mut order = heap.into_vec();
        order.clear();
        self.evict_order = order;
        result
    }

    /// The scan this module used before #823, kept as the reference of
    /// the property test: [`Self::plan_evictions`] with one full scan
    /// ([`Self::oldest_evictable`]) per victim.
    #[cfg(test)]
    pub(crate) fn plan_evictions_by_scan(&mut self, need: usize) -> Result<(), SearchError> {
        self.evict_roots.clear();
        let available = self.free.len();
        if available >= need {
            return Ok(());
        }
        if self.eviction == Eviction::Strict {
            return Err(SearchError::CapacityExceeded {
                capacity: self.capacity,
            });
        }
        self.protected.fill(false);
        self.doomed.fill(false);
        self.protect_path(self.root);
        for slot in 0..self.capacity {
            if self.node(slot).is_some_and(|n| n.live() && n.holds > 0) {
                self.protect_path(slot);
            }
        }
        for i in 0..self.planned.len() {
            if let Some(p) = self.planned.get(i).map(|p| p.parent) {
                self.protect_path(p);
            }
        }
        let mut freed = available;
        while freed < need {
            let Some(victim) = self.oldest_evictable() else {
                return Err(SearchError::Exhausted);
            };
            freed += self.doom_subtree(victim);
            self.evict_roots.push(victim);
        }
        Ok(())
    }

    /// The live, unprotected, not yet doomed node with the lowest
    /// allocation number, ties to the lowest slot.
    fn oldest_evictable(&self) -> Option<u32> {
        let mut best: Option<(u64, u32)> = None;
        for (slot, n) in (0u32..).zip(&self.nodes) {
            let blocked = self.protected.get(slot as usize).copied().unwrap_or(true)
                || self.doomed.get(slot as usize).copied().unwrap_or(true);
            if n.live() && !blocked && best.is_none_or(|(a, _)| n.alloc < a) {
                best = Some((n.alloc, slot));
            }
        }
        best.map(|(_, slot)| slot)
    }

    /// Marks the subtree under `top` doomed; returns how many of its slots
    /// return to the free list (retiring slots do not).
    fn doom_subtree(&mut self, top: u32) -> usize {
        let mut usable = 0;
        self.stack.clear();
        self.stack.push(top);
        while let Some(slot) = self.stack.pop() {
            if let Some(flag) = self.doomed.get_mut(slot as usize) {
                *flag = true;
            }
            if self.node(slot).is_some_and(|n| n.generation != u32::MAX) {
                usable += 1;
            }
            for i in self.block_range(slot) {
                if let Some(&Edge { child, .. }) = self.edges.get(i)
                    && child != NONE
                {
                    self.stack.push(child);
                }
            }
        }
        usable
    }

    /// Frees the planned subtrees, in plan order.
    pub(crate) fn commit_evictions(&mut self) {
        for i in 0..self.evict_roots.len() {
            if let Some(&top) = self.evict_roots.get(i) {
                self.free_subtree(top);
            }
        }
    }

    /// Reserves the staged children's edge blocks under an edge capacity
    /// (ADR-0104 decision 5, ADR-0107 plan D3), after the step, so the
    /// commit stays infallible. The planned node evictions are committed
    /// first, so their blocks are free before anything is allocated. A
    /// block that does not fit evicts the oldest unprotected node and
    /// retries; each retry frees a live node, so the loop ends.
    ///
    /// Changes the tree: callers run it inside a journal.
    ///
    /// # Errors
    ///
    /// [`SearchError::EdgesExhausted`] when a block does not fit and the
    /// pool is strict or nothing is evictable.
    pub(crate) fn plan_blocks(&mut self) -> Result<(), SearchError> {
        self.commit_evictions();
        self.evict_roots.clear();
        let mut protected = false;
        for row in 0..self.planned.len() {
            if self.child_terminal.get(row).copied().unwrap_or(true) {
                continue;
            }
            let len = self.row_len(Some(row));
            let (first, fresh) = loop {
                if let Some(got) = self.alloc_block(len) {
                    break got;
                }
                if !protected {
                    self.protect_batch();
                    protected = true;
                }
                self.evict_for_edges(len)?;
            };
            if let Some(p) = self.planned.get_mut(row) {
                p.first = Some(first);
                p.block_fresh = fresh;
            }
        }
        Ok(())
    }

    /// The protected set of a batch: the root's path, held nodes and
    /// their paths, and every planned parent's path (each leaf's virtual
    /// loss and backup edges). A child already given a block is not a
    /// node yet: its block is off the lists, so it needs no flag.
    fn protect_batch(&mut self) {
        self.protected.fill(false);
        self.doomed.fill(false);
        self.protect_path(self.root);
        for slot in 0..self.capacity {
            if self.node(slot).is_some_and(|n| n.live() && n.holds > 0) {
                self.protect_path(slot);
            }
        }
        for i in 0..self.planned.len() {
            if let Some(p) = self.planned.get(i).map(|p| p.parent) {
                self.protect_path(p);
            }
        }
    }

    /// Frees the oldest unprotected node and its subtree for a block of
    /// `needed` entries (ADR-0104 decision 5, step d).
    fn evict_for_edges(&mut self, needed: u32) -> Result<(), SearchError> {
        let free = self.lists.as_ref().map_or(0, |l| l.scalars.free_entries);
        if self.eviction == Eviction::Strict {
            return Err(SearchError::EdgesExhausted { needed, free });
        }
        let Some(victim) = self.oldest_evictable() else {
            return Err(SearchError::EdgesExhausted { needed, free });
        };
        self.free_subtree(victim);
        if let Some(l) = self.lists.as_mut() {
            l.edge_evictions = l.edge_evictions.saturating_add(1);
        }
        Ok(())
    }
}
