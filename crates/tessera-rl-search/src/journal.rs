// SPDX-License-Identifier: MIT OR Apache-2.0

//! The rollback journal of a search call (ADR-0043 section 3b): a failed
//! call restores the tree exactly as it was before the call.
//!
//! While a call runs, the first write to a node slot saves the node, its
//! record and its rewards (its node holds its edge block's length and
//! evaluated flag), and the first write to an edge-arena entry saves the
//! edge or the joint index (copy on write, ADR-0104 decision 6); the root and the allocation counter are saved when the
//! call starts. The free list is a stack changed only by
//! `free_push` and `free_pop`: the journal
//! keeps its low-water mark and the slots popped below the length it had
//! at the start, so `begin` is O(1) and rollback is O(operations of the
//! call), not O(capacity) (#818). The journal holds at most one copy of
//! each slot and edge, so its storage is bounded by the tree's own and is
//! allocated at construction (it is counted in the memory budget).

use tessera_rl_core::{AdaptiveValues, Environment, RecordLayout};
use tessera_rl_engine::{MaskProvider, Record};

use crate::arena::ListScalars;
use crate::pool::{Edge, Node, SearchPool};

/// [`Journal::free_low`] when no call is journaled. A free list never
/// reaches it: its length is at most the capacity, below `u32::MAX`.
const OFF: u32 = u32::MAX;

/// Saved state of one call.
pub(crate) struct Journal<E: Environment> {
    pub(crate) node_saved: Vec<bool>,
    pub(crate) nodes: Vec<(u32, Node, Record<E>)>,
    /// Rewards of the saved nodes, `agents` per entry, in `nodes` order.
    pub(crate) rewards: Vec<f32>,
    /// The saved nodes' frame-stack bytes (ADR-0078 item 7), in `nodes`
    /// order; empty without frame stacks.
    pub(crate) stacks: Vec<u8>,
    pub(crate) edge_saved: Vec<bool>,
    pub(crate) edges: Vec<(usize, Edge)>,
    /// First-write copies of the arena's joint indices (ADR-0104 decision
    /// 6), by arena position.
    pub(crate) action_saved: Vec<bool>,
    pub(crate) actions: Vec<(usize, u32)>,
    /// The free list's lowest length during the call: its prefix up to
    /// here is the one the call started with. [`OFF`] outside a call, so
    /// it also says whether the journal is on (a `u32` and no separate
    /// flag keep the journal, held inline per tree, as large as before
    /// #818: the group memory bound counts it in its fixed headroom).
    pub(crate) free_low: u32,
    /// Slots of the starting free list popped below `free_low`, in pop
    /// order (top of the stack first).
    pub(crate) free_popped: Vec<u32>,
    pub(crate) root: u32,
    pub(crate) next_alloc: u64,
    /// The block allocator's scalars when the call began (ADR-0104
    /// decision 6); `None` without an allocator or outside a call.
    pub(crate) lists_at_begin: Option<ListScalars>,
    /// First-write copies of free-list heads, `(len, head, head_epoch)`,
    /// and of bitmap words; empty without an allocator.
    pub(crate) head_saved: Vec<bool>,
    pub(crate) heads: Vec<(usize, u32, u32)>,
    pub(crate) word_saved: Vec<bool>,
    pub(crate) words: Vec<(usize, u64)>,
}

impl<E: Environment> Journal<E> {
    /// Whether a call is being journaled.
    pub(crate) const fn on(&self) -> bool {
        self.free_low != OFF
    }

    /// Reserves the frame-stack copies (construction only).
    pub(crate) fn reserve_stacks(&mut self, bytes: usize) {
        self.stacks.reserve_exact(bytes);
    }

    pub(crate) fn new(capacity: usize, edges: usize, agents: usize) -> Self {
        Self {
            node_saved: vec![false; capacity],
            nodes: Vec::with_capacity(capacity),
            rewards: Vec::with_capacity(capacity.saturating_mul(agents)),
            stacks: Vec::new(),
            edge_saved: vec![false; edges],
            edges: Vec::with_capacity(edges),
            action_saved: vec![false; edges],
            actions: Vec::with_capacity(edges),
            free_low: OFF,
            free_popped: Vec::with_capacity(capacity),
            root: 0,
            next_alloc: 0,
            lists_at_begin: None,
            head_saved: Vec::new(),
            heads: Vec::new(),
            word_saved: Vec::new(),
            words: Vec::new(),
        }
    }

    /// Sizes the allocator's copies for `heads` lists and `words` bitmap
    /// words (construction only, with an edge capacity).
    pub(crate) fn reserve_lists(&mut self, heads: usize, words: usize) {
        self.head_saved = vec![false; heads];
        self.heads = Vec::with_capacity(heads);
        self.word_saved = vec![false; words];
        self.words = Vec::with_capacity(words);
    }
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
    /// Starts journaling a call.
    pub(crate) fn begin(&mut self) {
        let j = &mut self.journal;
        j.nodes.clear();
        j.rewards.clear();
        j.stacks.clear();
        j.edges.clear();
        j.actions.clear();
        // The free list holds at most `capacity < u32::MAX` slots.
        j.free_low = u32::try_from(self.free.len()).unwrap_or(OFF - 1);
        j.free_popped.clear();
        j.root = self.root;
        j.next_alloc = self.next_alloc;
        j.heads.clear();
        j.words.clear();
        j.lists_at_begin = self.lists.as_ref().map(|l| l.scalars);
    }

    /// Ends a successful call: the changes stay.
    pub(crate) fn finish(&mut self) {
        let j = &mut self.journal;
        for &(slot, ..) in &j.nodes {
            if let Some(f) = j.node_saved.get_mut(slot as usize) {
                *f = false;
            }
        }
        for &(i, _) in &j.actions {
            if let Some(f) = j.action_saved.get_mut(i) {
                *f = false;
            }
        }
        for &(i, _) in &j.edges {
            if let Some(f) = j.edge_saved.get_mut(i) {
                *f = false;
            }
        }
        for &(len, ..) in &j.heads {
            if let Some(f) = j.head_saved.get_mut(len) {
                *f = false;
            }
        }
        for &(w, _) in &j.words {
            if let Some(f) = j.word_saved.get_mut(w) {
                *f = false;
            }
        }
        j.lists_at_begin = None;
        j.free_low = OFF;
    }

    /// Ends a failed call: everything written since `begin` is restored.
    pub(crate) fn rollback(&mut self) {
        let agents = self.agents;
        let j = &mut self.journal;
        for (k, &(slot, node, record)) in j.nodes.iter().enumerate() {
            let s = slot as usize;
            if let Some(n) = self.nodes.get_mut(s) {
                *n = node;
            }
            if let Some(r) = self.records.get_mut(s) {
                *r = record;
            }
            let (from, to) = (s * agents, s * agents + agents);
            if let (Some(dst), Some(src)) = (
                self.rewards.get_mut(from..to),
                j.rewards.get(k * agents..k * agents + agents),
            ) {
                dst.copy_from_slice(src);
            }
            let per = self.stacks.per;
            if per > 0
                && let Some(src) = j.stacks.get(k * per..(k + 1) * per)
            {
                self.stacks.set_slot(s, src);
            }
        }
        for &(i, a) in &j.actions {
            if let Some(x) = self.edge_actions.get_mut(i) {
                *x = a;
            }
        }
        for &(i, edge) in &j.edges {
            if let Some(e) = self.edges.get_mut(i) {
                *e = edge;
            }
        }
        // The prefix below the low-water mark is untouched; above it the
        // starting list is the popped slots in reverse pop order.
        self.free
            .truncate(usize::try_from(j.free_low).unwrap_or(usize::MAX));
        self.free.extend(j.free_popped.iter().rev());
        if let Some(l) = self.lists.as_mut() {
            for &(len, head, epoch) in &j.heads {
                if let (Some(h), Some(e)) = (l.heads.get_mut(len), l.head_epoch.get_mut(len)) {
                    *h = head;
                    *e = epoch;
                }
            }
            for &(w, word) in &j.words {
                if let Some(x) = l.nonempty.get_mut(w) {
                    *x = word;
                }
            }
            if let Some(s) = j.lists_at_begin {
                l.scalars = s;
            }
        }
        self.root = j.root;
        self.next_alloc = j.next_alloc;
        self.finish();
    }

    /// Saves slot `slot` before its first write in a call.
    pub(crate) fn touch_node(&mut self, slot: u32) {
        let j = &mut self.journal;
        let s = slot as usize;
        if !j.on() || j.node_saved.get(s).copied().unwrap_or(true) {
            return;
        }
        if let (Some(&node), Some(&record)) = (self.nodes.get(s), self.records.get(s)) {
            j.nodes.push((slot, node, record));
            if let Some(row) = self
                .rewards
                .get(s * self.agents..s * self.agents + self.agents)
            {
                j.rewards.extend_from_slice(row);
            }
            j.stacks.extend_from_slice(self.stacks.slot(s));
            if let Some(f) = j.node_saved.get_mut(s) {
                *f = true;
            }
        }
    }

    /// Saves edge `i` before its first write in a call.
    pub(crate) fn touch_edge(&mut self, i: usize) {
        let j = &mut self.journal;
        if !j.on() || j.edge_saved.get(i).copied().unwrap_or(true) {
            return;
        }
        if let Some(&edge) = self.edges.get(i) {
            j.edges.push((i, edge));
            if let Some(f) = j.edge_saved.get_mut(i) {
                *f = true;
            }
        }
    }

    /// Returns `slot` to the free list. A push needs no journal entry:
    /// rollback truncates to the low-water mark.
    pub(crate) fn free_push(&mut self, slot: u32) {
        self.free.push(slot);
    }

    /// Takes the next free slot, journaling it when it came from the list
    /// the call started with.
    pub(crate) fn free_pop(&mut self) -> Option<u32> {
        self.free_pop_fresh().map(|(slot, _)| slot)
    }

    /// [`Self::free_pop`], also telling whether the slot was free when
    /// the journaled call began (it came from the starting list). A
    /// rollback returns such a slot to the free list with an empty block,
    /// so writes to its edge block need no journal entry (#825).
    pub(crate) fn free_pop_fresh(&mut self) -> Option<(u32, bool)> {
        let slot = self.free.pop()?;
        let j = &mut self.journal;
        let fresh = j.on() && self.free.len() < usize::try_from(j.free_low).unwrap_or(0);
        if fresh {
            j.free_low = u32::try_from(self.free.len()).unwrap_or(OFF - 1);
            j.free_popped.push(slot);
        }
        Some((slot, fresh))
    }

    /// Sizes the journal's allocator copies (construction only; no-op
    /// with slot regions).
    pub(crate) fn reserve_list_journal(&mut self) {
        if let Some((heads, words)) = self
            .lists
            .as_ref()
            .map(|l| (l.heads.len(), l.nonempty.len()))
        {
            self.journal.reserve_lists(heads, words);
        }
    }

    /// Saves free-list head `len` (with its epoch) before its first write
    /// in a call.
    pub(crate) fn touch_head(&mut self, len: usize) {
        let j = &mut self.journal;
        if !j.on() || j.head_saved.get(len).copied().unwrap_or(true) {
            return;
        }
        if let Some(l) = self.lists.as_ref()
            && let (Some(&h), Some(&e)) = (l.heads.get(len), l.head_epoch.get(len))
        {
            j.heads.push((len, h, e));
            if let Some(f) = j.head_saved.get_mut(len) {
                *f = true;
            }
        }
    }

    /// Saves bitmap word `w` before its first write in a call.
    pub(crate) fn touch_word(&mut self, w: usize) {
        let j = &mut self.journal;
        if !j.on() || j.word_saved.get(w).copied().unwrap_or(true) {
            return;
        }
        if let Some(&x) = self.lists.as_ref().and_then(|l| l.nonempty.get(w)) {
            j.words.push((w, x));
            if let Some(f) = j.word_saved.get_mut(w) {
                *f = true;
            }
        }
    }

    /// Saves the joint index at arena position `i` before its first write
    /// in a call (ADR-0104 decision 6).
    pub(crate) fn touch_action(&mut self, i: usize) {
        let j = &mut self.journal;
        if !j.on() || j.action_saved.get(i).copied().unwrap_or(true) {
            return;
        }
        if let Some(&a) = self.edge_actions.get(i) {
            j.actions.push((i, a));
            if let Some(f) = j.action_saved.get_mut(i) {
                *f = true;
            }
        }
    }
}
