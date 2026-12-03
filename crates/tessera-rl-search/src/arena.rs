// SPDX-License-Identifier: MIT OR Apache-2.0

//! The edge-block allocator of a pool with an explicit edge capacity
//! (ADR-0104 decisions 4 to 6, as amended by ADR-0107): one intrusive LIFO
//! list per block length, a bump pointer, a best-fit scan over a bitmap of
//! non-empty lists, and an O(1) reset when no block is live.
//!
//! A free block's first arena entry holds, in `edge_actions`, the `first`
//! of the next block on its list (or `NONE`). Every write goes through the
//! rollback journal: arena entries by `touch_action`, heads (with their
//! epoch) by `touch_head`, bitmap words by `touch_word`, and the scalars
//! are saved when a call begins.

use tessera_rl_core::{AdaptiveValues, Environment, RecordLayout};
use tessera_rl_engine::MaskProvider;

use crate::pool::{NONE, SearchPool};

/// The allocator's scalar state, saved whole when a journaled call begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ListScalars {
    /// Entries `[top, capacity)` were never handed out since the last
    /// reset.
    pub(crate) top: u32,
    /// A head is current only when its `head_epoch` equals this; a reset
    /// bumps it, emptying every list in O(1). Starts at 1, so a zeroed
    /// `head_epoch` reads empty.
    pub(crate) epoch: u32,
    /// Blocks handed out and not freed (zero-length blocks not counted).
    pub(crate) live_blocks: u32,
    /// Entries not in a live block: above `top` or on a list.
    pub(crate) free_entries: u64,
}

/// The free lists of an arena of `capacity` entries for blocks of length
/// `1..=J`.
#[derive(Debug, Clone)]
pub(crate) struct Lists {
    /// The arena size, `edge_capacity`.
    pub(crate) capacity: u32,
    /// `heads[len]`: the first block of list `len` (index 0 unused).
    pub(crate) heads: Vec<u32>,
    pub(crate) head_epoch: Vec<u32>,
    /// Bit `len` set when list `len` is current and non-empty.
    pub(crate) nonempty: Vec<u64>,
    pub(crate) scalars: ListScalars,
    /// Diagnostics, never rolled back or hashed: blocks served by the
    /// best-fit step (c), for A8 (ADR-0104 acceptance).
    pub(crate) best_fit_hits: u64,
    /// Diagnostics as `best_fit_hits`: nodes evicted for edges (B6).
    pub(crate) edge_evictions: u64,
    /// Diagnostics as `best_fit_hits`: allocator resets (B6).
    pub(crate) resets: u64,
}

/// Counters of a pool's edge allocator (ADR-0104 benches B2, B3, B6 and
/// acceptance A7, A8), from [`SearchPool::arena_stats`]. Diagnostics only:
/// they are not rolled back with a failed call and not in the tree hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ArenaStats {
    /// Entries in the arena (`edge_capacity`).
    pub capacity: u32,
    /// Entries not in a live block.
    pub free_entries: u64,
    /// Blocks served by the best-fit step.
    pub best_fit_hits: u64,
    /// Nodes evicted because an edge block did not fit.
    pub edge_evictions: u64,
    /// Allocator resets (no live block left).
    pub resets: u64,
}

impl Lists {
    /// Lists for blocks of `1..=actions` entries in an arena of `capacity`.
    #[must_use]
    pub(crate) fn new(capacity: u32, actions: u32) -> Self {
        let n = usize::try_from(actions).unwrap_or(0).saturating_add(1);
        Self {
            capacity,
            heads: vec![NONE; n],
            head_epoch: vec![0; n],
            nonempty: vec![0; n.div_ceil(64)],
            scalars: ListScalars {
                top: 0,
                epoch: 1,
                live_blocks: 0,
                free_entries: u64::from(capacity),
            },
            best_fit_hits: 0,
            edge_evictions: 0,
            resets: 0,
        }
    }

    /// The head of list `len` under the epoch rule.
    #[must_use]
    pub(crate) fn head(&self, len: usize) -> u32 {
        match (self.heads.get(len), self.head_epoch.get(len)) {
            (Some(&h), Some(&e)) if e == self.scalars.epoch => h,
            _ => NONE,
        }
    }

    /// The smallest non-empty list longer than `len`.
    #[must_use]
    pub(crate) fn next_nonempty_above(&self, len: usize) -> Option<usize> {
        let from = len.checked_add(1)?;
        let mut w = from / 64;
        let mut bits = self.nonempty.get(w)? & (u64::MAX << (from % 64));
        loop {
            if bits != 0 {
                return w
                    .checked_mul(64)?
                    .checked_add(bits.trailing_zeros() as usize);
            }
            w = w.checked_add(1)?;
            bits = *self.nonempty.get(w)?;
        }
    }
}

fn idx(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

impl<E, M> SearchPool<E, M>
where
    E: Environment<
            Config: Sync,
            State: Send,
            Header: Send + RecordLayout<Adaptive: AdaptiveValues<E::Config>>,
        >,
    M: MaskProvider<E>,
{
    /// Writes head `len` (and its epoch), journaled.
    fn set_head(&mut self, len: usize, first: u32) {
        self.touch_head(len);
        if let Some(l) = self.lists.as_mut() {
            let epoch = l.scalars.epoch;
            if let (Some(h), Some(e)) = (l.heads.get_mut(len), l.head_epoch.get_mut(len)) {
                *h = first;
                *e = epoch;
            }
        }
    }

    /// Sets or clears bit `len` of the bitmap, journaled.
    fn set_nonempty(&mut self, len: usize, on: bool) {
        self.touch_word(len / 64);
        if let Some(w) = self
            .lists
            .as_mut()
            .and_then(|l| l.nonempty.get_mut(len / 64))
        {
            let bit = 1u64 << (len % 64);
            if on {
                *w |= bit;
            } else {
                *w &= !bit;
            }
        }
    }

    /// Pops the first block of list `len`.
    fn pop_list(&mut self, len: usize) -> Option<u32> {
        let first = self.lists.as_ref()?.head(len);
        if first == NONE {
            return None;
        }
        let next = self.edge_actions.get(idx(first)).copied().unwrap_or(NONE);
        self.set_head(len, next);
        if next == NONE {
            self.set_nonempty(len, false);
        }
        Some(first)
    }

    /// Pushes the block at `first` onto list `len`.
    fn push_list(&mut self, first: u32, len: usize) {
        let Some(head) = self.lists.as_ref().map(|l| l.head(len)) else {
            return;
        };
        self.touch_action(idx(first));
        if let Some(x) = self.edge_actions.get_mut(idx(first)) {
            *x = head;
        }
        self.set_head(len, first);
        self.set_nonempty(len, true);
    }

    /// Allocates a block of `len` entries (ADR-0104 decision 5, steps a to
    /// c): an exact list, then the bump pointer, then the best fit. Returns
    /// its first entry and whether it is fresh: served by the bump pointer
    /// at or above the `top` the journaled call began with, so its entries
    /// hold nothing a rollback needs and are written without journal
    /// entries (ADR-0107 plan D5; such an entry is dead in the state the
    /// call started from, also after a reset inside the call). `None`
    /// when nothing fits; `Some((NONE, false))` for `len` 0.
    pub(crate) fn alloc_block(&mut self, len: u32) -> Option<(u32, bool)> {
        if len == 0 {
            return Some((NONE, false));
        }
        let n = idx(len);
        let (first, fresh) = if let Some(first) = self.pop_list(n) {
            (first, false)
        } else if let Some(first) = self.bump(len) {
            let fresh = self.journal.lists_at_begin.is_some_and(|s| first >= s.top);
            (first, fresh)
        } else {
            let longer = self.lists.as_ref()?.next_nonempty_above(n)?;
            // Both checks before the pop, so a failure cannot leak a block
            // (`longer > n`, and a listed block lies inside the arena).
            let rest = longer.checked_sub(n)?;
            let head = self.lists.as_ref()?.head(longer);
            let split = head.checked_add(len)?;
            let first = self.pop_list(longer)?;
            debug_assert_eq!(first, head, "pop_list returns the head");
            self.push_list(split, rest);
            if let Some(l) = self.lists.as_mut() {
                l.best_fit_hits = l.best_fit_hits.saturating_add(1);
            }
            (first, false)
        };
        if let Some(l) = self.lists.as_mut() {
            // Checked: a wrong count is a bug (a double allocation), which
            // a debug build stops at; release keeps the old value.
            let live = l.scalars.live_blocks.checked_add(1);
            let free = l.scalars.free_entries.checked_sub(u64::from(len));
            debug_assert!(live.is_some() && free.is_some(), "allocator counts");
            l.scalars.live_blocks = live.unwrap_or(l.scalars.live_blocks);
            l.scalars.free_entries = free.unwrap_or(l.scalars.free_entries);
        }
        Some((first, fresh))
    }

    /// Bumps `top` by `len` if the arena has room.
    fn bump(&mut self, len: u32) -> Option<u32> {
        let l = self.lists.as_mut()?;
        let first = l.scalars.top;
        let end = first.checked_add(len)?;
        if end > l.capacity {
            return None;
        }
        l.scalars.top = end;
        Some(first)
    }

    /// Returns the block at `first` of `len` entries to its list; resets
    /// the allocator when it was the last live block (ADR-0104 decision 5
    /// step e).
    pub(crate) fn free_block(&mut self, first: u32, len: u32) {
        if len == 0 || first == NONE || self.lists.is_none() {
            return;
        }
        self.push_list(first, idx(len));
        let empty = self.lists.as_mut().is_some_and(|l| {
            // Checked: a wrong count is a bug (a double free), which a
            // debug build stops at; release keeps the old value.
            let live = l.scalars.live_blocks.checked_sub(1);
            let free = l.scalars.free_entries.checked_add(u64::from(len));
            debug_assert!(live.is_some() && free.is_some(), "allocator counts");
            l.scalars.live_blocks = live.unwrap_or(l.scalars.live_blocks);
            l.scalars.free_entries = free.unwrap_or(l.scalars.free_entries);
            l.scalars.live_blocks == 0
        });
        if empty {
            self.reset_lists();
        }
    }

    /// Empties every list and the bump region in O(1) (`J + 1` journaled
    /// writes when the epoch wraps), with no live block.
    pub(crate) fn reset_lists(&mut self) {
        let words = self.lists.as_ref().map_or(0, |l| l.nonempty.len());
        for w in 0..words {
            if self
                .lists
                .as_ref()
                .and_then(|l| l.nonempty.get(w))
                .is_some_and(|&x| x != 0)
            {
                self.touch_word(w);
                if let Some(x) = self.lists.as_mut().and_then(|l| l.nonempty.get_mut(w)) {
                    *x = 0;
                }
            }
        }
        let wraps = self
            .lists
            .as_ref()
            .is_some_and(|l| l.scalars.epoch == u32::MAX);
        if wraps {
            let heads = self.lists.as_ref().map_or(0, |l| l.heads.len());
            for len in 0..heads {
                self.touch_head(len);
                if let Some(e) = self.lists.as_mut().and_then(|l| l.head_epoch.get_mut(len)) {
                    *e = 0;
                }
            }
        }
        if let Some(l) = self.lists.as_mut() {
            l.scalars.top = 0;
            // `wraps` covers `u32::MAX`, so the add cannot fail.
            l.scalars.epoch = if wraps {
                1
            } else {
                l.scalars.epoch.checked_add(1).unwrap_or(1)
            };
            l.scalars.free_entries = u64::from(l.capacity);
            l.resets = l.resets.saturating_add(1);
        }
    }

    /// The first `first` of each current list in ascending length, walked
    /// from its head, for the logical tree hash (ADR-0104 decision 9):
    /// calls `f(len, first)` per block, bounded by the arena size.
    pub(crate) fn walk_lists(&self, mut f: impl FnMut(usize, u32)) {
        let Some(l) = self.lists.as_ref() else {
            return;
        };
        let mut len = 0usize;
        while let Some(n) = l.next_nonempty_above(len) {
            let mut first = l.head(n);
            let mut steps = 0u32;
            while first != NONE && steps < l.capacity {
                f(n, first);
                first = self.edge_actions.get(idx(first)).copied().unwrap_or(NONE);
                let Some(next) = steps.checked_add(1) else {
                    break;
                };
                steps = next;
            }
            len = n;
        }
    }

    /// The edge allocator's counters; `None` without an edge capacity.
    #[must_use]
    pub fn arena_stats(&self) -> Option<ArenaStats> {
        self.lists.as_ref().map(|l| ArenaStats {
            capacity: l.capacity,
            free_entries: l.scalars.free_entries,
            best_fit_hits: l.best_fit_hits,
            edge_evictions: l.edge_evictions,
            resets: l.resets,
        })
    }

    /// Arena entries in the blocks of live nodes (B6's live peak).
    #[must_use]
    pub fn live_edge_entries(&self) -> u64 {
        self.nodes
            .iter()
            .filter(|n| n.live())
            .map(|n| u64::from(n.len))
            .sum()
    }

    /// Test and diagnostics: the allocator's scalars, if it exists.
    #[cfg(test)]
    pub(crate) fn list_scalars(&self) -> Option<ListScalars> {
        self.lists.as_ref().map(|l| l.scalars)
    }
}
