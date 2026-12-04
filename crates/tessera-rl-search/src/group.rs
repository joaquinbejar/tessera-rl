// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`SearchGroup`]: independent [`Mcts`] trees whose leaves share one
//! evaluator batch per round (ADR-0045).
//!
//! A group call runs one ADR-0043 call on every active slot, interleaved
//! in slot order: one root batch, then each slot's root noise, then rounds
//! of collection, one evaluator call on the concatenated batch, validation
//! of every slot's rows, and each slot's commit and backup. The call is all
//! or nothing over its participants: any failure rolls every one of them
//! back through its journal.

use core::num::NonZeroU32;

use tessera_rl_core::space::Space;
use tessera_rl_core::{AdaptiveValues, Environment, RecordLayout};
use tessera_rl_engine::{MaskProvider, Record, Transforms};
use tessera_rl_num::rng::StepRng;
use thiserror::Error;

use crate::error::SearchError;
use crate::evaluator::{Evaluator, LeafBatch};
use crate::gumbel::{GUMBEL_BYTES_PER_ACTION, RootSelection};
use crate::mcts::{CallStart, Mcts, PuctConfig};
use crate::options::SearchOptions;
use crate::pool::SearchPool;

/// The most trees a group may hold.
pub const MAX_TREES: usize = 4_096;

/// Default bound on a group's aggregate memory: 16 GiB.
pub const DEFAULT_GROUP_BUDGET: u64 = 16 << 30;

/// Bytes per node slot beyond [`SearchPool::bytes_per_node`]: the pool's
/// per-slot flags, traversal stack, eviction roots and free list, with
/// headroom.
pub const CAPACITY_EXTRA: u64 = 32;

/// Fixed bytes per tree: the allocations that do not scale with the
/// capacity or the batch (vector bookkeeping, the scratch pool's own
/// tables), with headroom.
pub const FIXED_PER_TREE: u64 = 16 << 10;

/// Bytes per batch row of one tree: the scratch pool's record,
/// observations and masks (twice, for the pool and its outputs), the
/// staged child's record, mask and rewards, and the search's batch
/// buffers (observation, legal actions, priors and value), each with
/// twice the headroom.
fn row_bytes<E: Environment>(actions: usize, obs: usize, agents: usize) -> Option<u64> {
    let record = size_of::<Record<E>>();
    let scratch = record
        .checked_add(obs.checked_mul(agents)?)?
        .checked_add(actions.checked_mul(agents)?)?
        .checked_add(agents.checked_mul(size_of::<f32>() * 4)?)?
        .checked_mul(2)?;
    let staged = record
        .checked_add(actions)?
        .checked_add(agents.checked_mul(size_of::<f32>())?)?
        .checked_add(size_of::<u64>() * 4)?;
    let search = obs
        .checked_add(actions.checked_mul(size_of::<f64>() + size_of::<bool>())?)?
        .checked_add(record)?
        .checked_add(size_of::<f64>() + size_of::<u64>() * 6)?;
    u64::try_from(
        scratch
            .checked_add(staged)?
            .checked_add(search)?
            .checked_mul(2)?,
    )
    .ok()
}

/// Bytes of one row of the group batch: the movers' observations, the
/// legal actions and priors, the value, the record and the pick.
fn group_row_bytes<E: Environment>(actions: usize, obs: usize, agents: usize) -> Option<usize> {
    obs.checked_mul(agents)?
        .checked_add(actions.checked_mul(size_of::<bool>() + size_of::<f64>())?)?
        .checked_add(size_of::<f64>() + size_of::<Record<E>>() + size_of::<(usize, usize)>())
}

/// Bytes of one slot's call state in the group (the tree itself is
/// counted apart): active flag, range, call start, stream, counters, and
/// (ADR-0096) the value mode, the call's min-max and the Gumbel root's
/// copy.
const fn slot_call_bytes() -> usize {
    size_of::<bool>()
        + size_of::<(usize, usize)>()
        + size_of::<Option<CallStart>>()
        + size_of::<Option<StepRng>>()
        + 3 * size_of::<u32>()
        + size_of::<usize>()
        + size_of::<crate::value::ValueMode>()
        + 2 * size_of::<crate::value::MinMax>()
}

/// Bytes of one agent's observation in a space: a `Set` exports its item
/// leaves `[max, ...]` and a `bool` mask `[max]` (ADR-0082 point 2).
fn space_bytes(space: &Space) -> Option<usize> {
    let product = |shape: &[u32]| {
        shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
    };
    match space {
        Space::Discrete { .. } => Some(size_of::<i64>()),
        Space::MultiDiscrete { nvec } => nvec.len().checked_mul(size_of::<i64>()),
        Space::MultiBinary { shape } => product(shape),
        Space::Box { shape, dtype, .. } => product(shape)?.checked_mul(dtype.size()),
        Space::Dict(items) => items
            .iter()
            .try_fold(0usize, |acc, (_, s)| acc.checked_add(space_bytes(s)?)),
        Space::Tuple(items) => items
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(space_bytes(s)?)),
        Space::Set { inner, max } => {
            let max = usize::try_from(*max).ok()?;
            space_bytes(inner)?.checked_mul(max)?.checked_add(max)
        }
    }
}

/// A failed group call: the error, and the slot it belongs to (`None`
/// for an evaluator failure or an interruption, which belong to no slot).
#[derive(Debug, Clone, PartialEq, Error)]
#[error("{}{error}", slot.map_or_else(String::new, |s| format!("slot {s}: ")))]
pub struct GroupError {
    /// The slot that failed, if any.
    pub slot: Option<usize>,
    /// What failed.
    pub error: SearchError,
}

/// The record of the last failed call, frozen when it failed and cleared
/// at the start of every call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupFailure {
    /// The slot that failed, if any.
    pub slot: Option<usize>,
    /// The failure's message.
    pub message: String,
}

fn at(slot: usize) -> impl Fn(SearchError) -> GroupError {
    move |error| GroupError {
        slot: Some(slot),
        error,
    }
}

fn unslotted(error: SearchError) -> GroupError {
    GroupError { slot: None, error }
}

/// Independent PUCT trees sharing evaluator batches (ADR-0045).
pub struct SearchGroup<E: Environment, M: MaskProvider<E>> {
    slots: Vec<Mcts<E, M>>,
    active: Vec<bool>,
    actions: usize,
    obs_bytes: usize,
    /// Group batch: records, picks (unused once filled), observations,
    /// legal actions, responses, and each slot's row range.
    records: Vec<Record<E>>,
    picks: Vec<(usize, usize)>,
    obs: Vec<u8>,
    legal: Vec<bool>,
    raw: Vec<f64>,
    values: Vec<f64>,
    ranges: Vec<(usize, usize)>,
    /// Per call: the participants, their starts, streams, leaves of the
    /// round and simulations done.
    participants: Vec<usize>,
    starts: Vec<Option<CallStart>>,
    rngs: Vec<Option<StepRng>>,
    collected: Vec<u32>,
    done: Vec<u32>,
    last_failure: Option<GroupFailure>,
    /// The aggregate memory bound checked at construction.
    memory_bytes: u64,
}

impl<E, M> SearchGroup<E, M>
where
    E: Environment<
            Config: Sync,
            State: Send,
            Header: Send + RecordLayout<Adaptive: AdaptiveValues<E::Config>>,
        >,
    M: MaskProvider<E>,
{
    /// The aggregate memory bound of a group of trees with these
    /// `shapes` (each slot's pool options and configuration), in bytes, or
    /// `None` on overflow or an unsupported space. It is computed from the
    /// configuration alone, so it can be checked before anything is
    /// allocated; [`Self::new`] checks the same value.
    ///
    /// Per slot it counts:
    /// - the node storage of [`SearchPool::bytes_per_node`] times the
    ///   capacity;
    /// - [`CAPACITY_EXTRA`] bytes per node slot for the pool's per-slot
    ///   flags, stacks and free list;
    /// - per row of the larger of the pool's and the search's batch,
    ///   the row bytes: the scratch pool's records, observations and masks,
    ///   the staged children and the search's batch and response buffers,
    ///   each counted with headroom;
    /// - [`FIXED_PER_TREE`] for fixed allocations (vector and pool
    ///   bookkeeping).
    /// - for a Gumbel root only, [`GUMBEL_BYTES_PER_ACTION`] per action
    ///   (its draws, logits, survivors and policies).
    ///
    /// Then come the group batch for the rows of every slot, and the
    /// per-slot call state, which includes the tree itself
    /// (`size_of::<Mcts<E, M>>()`: the group holds its trees inline in a
    /// `Vec`, so their struct bytes are heap too, #831). A counting-allocator test checks that this is
    /// an upper bound of the retained heap.
    ///
    /// # Errors
    ///
    /// `None` for an action space that is not discrete or an observation
    /// space of unsupported shape, or on overflow.
    #[must_use]
    pub fn bound_bytes(cfg: &E::Config, shapes: &[(SearchOptions, PuctConfig)]) -> Option<u64> {
        Self::bound_bytes_with(cfg, shapes, &Transforms::new())
    }

    /// [`Self::bound_bytes`] for scratch pools with `transforms`
    /// (ADR-0078 item 7.5): the exported observation sizes the rows, and
    /// every node, load row and child row also holds `S` frame-stack
    /// bytes.
    ///
    /// # Errors
    ///
    /// As [`Self::bound_bytes`], and `None` for transforms the observation
    /// space does not allow.
    #[must_use]
    pub fn bound_bytes_with(
        cfg: &E::Config,
        shapes: &[(SearchOptions, PuctConfig)],
        transforms: &Transforms,
    ) -> Option<u64> {
        let actions = usize::try_from(crate::pool::joint_heads::<E, M>(cfg).ok()?.joint()).ok()?;
        let (exported, stack) = transforms
            .exported(&E::observation_space(cfg).ok()?, E::MAX_AGENTS)
            .ok()?;
        let obs = space_bytes(&exported)?;
        let agents = E::MAX_AGENTS.max(1);
        let row = row_bytes::<E>(actions, obs, agents)?
            .checked_add(u64::try_from(stack.checked_mul(2)?).ok()?)?;
        let joints = u32::try_from(actions).ok()?;
        let mut bytes = 0u64;
        let mut rows = 0usize;
        for (options, puct) in shapes {
            let cap = u64::from(options.capacity.get());
            let batch = options.batch.get().max(puct.batch_size).max(1);
            // The pool's own charge (edge capacity included, ADR-0107).
            let nodes = SearchPool::<E, M>::bytes_with_edges(
                options.capacity.get(),
                joints,
                options.edge_capacity,
                stack,
            );
            let slot = CAPACITY_EXTRA
                .checked_mul(cap)?
                .checked_add(nodes)?
                .checked_add(row.checked_mul(u64::from(batch))?)?
                .checked_add(FIXED_PER_TREE)?;
            let slot = if matches!(puct.root, RootSelection::Gumbel(_)) {
                slot.checked_add(
                    GUMBEL_BYTES_PER_ACTION.checked_mul(u64::try_from(actions).ok()?)?,
                )?
            } else {
                slot
            };
            bytes = bytes.checked_add(slot)?;
            rows = rows.checked_add(usize::try_from(puct.batch_size).ok()?.max(1))?;
        }
        let per_row = group_row_bytes::<E>(actions, obs, agents)?;
        // The tree itself, held inline in the slots' `Vec` (#831), and its
        // call state.
        let per_slot = size_of::<Mcts<E, M>>() + slot_call_bytes();
        bytes
            .checked_add(u64::try_from(rows.checked_mul(per_row)?).ok()?)?
            .checked_add(u64::try_from(shapes.len().checked_mul(per_slot)?).ok()?)
    }

    /// A group of `slots`, every slot active once it has a root (a slot
    /// is built with one). `budget_bytes` bounds the aggregate memory.
    ///
    /// # Errors
    ///
    /// [`SearchError::Options`] for 0 or more than [`MAX_TREES`] slots, or
    /// slots of different action counts or observation sizes;
    /// [`SearchError::Budget`] when the aggregate memory (computed with
    /// checked arithmetic) exceeds `budget_bytes`.
    pub fn new(
        cfg: &E::Config,
        mut slots: Vec<Mcts<E, M>>,
        budget_bytes: u64,
    ) -> Result<Self, SearchError> {
        // The bound counts `len` inline trees (#831): drop any spare
        // capacity the caller's vector carries (construction time).
        slots.shrink_to_fit();
        let t = slots.len();
        if t == 0 || t > MAX_TREES {
            return Err(SearchError::Options {
                option: "trees",
                reason: "must be in 1..=4096",
            });
        }
        let first = slots.first().ok_or(SearchError::Options {
            option: "trees",
            reason: "must be at least 1",
        })?;
        let actions = usize::try_from(first.pool().actions()).unwrap_or(usize::MAX);
        let obs_bytes = first.obs_bytes();
        let identity = first.pool().transform_identity();
        if slots.iter().any(|m| {
            usize::try_from(m.pool().actions()).ok() != Some(actions)
                || m.obs_bytes() != obs_bytes
                || m.pool().transform_identity() != identity
        }) {
            return Err(SearchError::Options {
                option: "trees",
                reason: "every slot needs the same actions, observation size and transforms",
            });
        }
        let transforms = first.pool().transforms();
        // Rows: every slot's batch, at least one (its root).
        let rows = slots.iter().try_fold(0usize, |acc, m| {
            acc.checked_add(usize::try_from(m.config().batch_size).ok()?.max(1))
        });
        let shapes: Vec<_> = slots
            .iter()
            .map(|m| {
                let pool = m.pool();
                let mut options = SearchOptions::new(
                    NonZeroU32::new(pool.capacity()).unwrap_or(NonZeroU32::MIN),
                    NonZeroU32::new(pool.batch()).unwrap_or(NonZeroU32::MIN),
                );
                options.edge_capacity = pool.edge_capacity();
                (options, *m.config())
            })
            .collect();
        let bytes = Self::bound_bytes_with(cfg, &shapes, &transforms);
        let (Some(rows), Some(bytes)) = (rows, bytes) else {
            return Err(SearchError::Budget {
                bytes: u64::MAX,
                per_node: 0,
                budget: budget_bytes,
            });
        };
        if bytes > budget_bytes {
            let per_node = slots.first().map_or(0, |m| {
                SearchPool::<E, M>::bytes_per_node_with(
                    m.pool().actions(),
                    m.pool().transform_state_bytes(),
                )
            });
            return Err(SearchError::Budget {
                bytes,
                per_node,
                budget: budget_bytes,
            });
        }
        Ok(Self {
            active: vec![true; t],
            actions,
            obs_bytes,
            records: Vec::with_capacity(rows),
            picks: Vec::with_capacity(rows),
            obs: vec![0; rows.saturating_mul(obs_bytes)],
            legal: vec![false; rows.saturating_mul(actions)],
            raw: vec![0.0; rows.saturating_mul(actions)],
            values: vec![0.0; rows],
            ranges: vec![(0, 0); t],
            participants: Vec::with_capacity(t),
            starts: vec![None; t],
            rngs: vec![None; t],
            collected: vec![0; t],
            done: vec![0; t],
            last_failure: None,
            memory_bytes: bytes,
            slots,
        })
    }

    /// The aggregate memory bound of this group, in bytes (see
    /// [`Self::bound_bytes`]), as checked at construction.
    #[must_use]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Slots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the group has no slot (never: construction needs one).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Slot `i`'s tree.
    #[must_use]
    pub fn slot(&self, i: usize) -> Option<&Mcts<E, M>> {
        self.slots.get(i)
    }

    /// Slot `i`'s tree, to re-root it or select an action between calls
    /// (never during [`Self::run`], which holds the group).
    pub fn slot_mut(&mut self, i: usize) -> Option<&mut Mcts<E, M>> {
        self.slots.get_mut(i)
    }

    /// Whether slot `i` takes part in the next call.
    #[must_use]
    pub fn active(&self, i: usize) -> Option<bool> {
        self.active.get(i).copied()
    }

    /// Sets whether slot `i` takes part in the next call; `false` if `i`
    /// is out of range.
    pub fn set_active(&mut self, i: usize, flag: bool) -> bool {
        self.active.get_mut(i).map(|a| *a = flag).is_some()
    }

    /// The last failed call, cleared at the start of every call.
    #[must_use]
    pub const fn last_failure(&self) -> Option<&GroupFailure> {
        self.last_failure.as_ref()
    }

    /// One group call (ADR-0045 section 2), under the canonical
    /// floating-point controls.
    ///
    /// # Errors
    ///
    /// The first failure, with its slot (see [`GroupError`]); every
    /// participant is then exactly as before the call.
    pub fn run(&mut self, evaluator: &mut impl Evaluator<E>) -> Result<(), GroupError> {
        self.last_failure = None;
        let result = tessera_rl_num::fp::with_canonical(|| self.run_canonical(evaluator));
        if let Err(e) = &result {
            self.last_failure = Some(GroupFailure {
                slot: e.slot,
                message: e.error.to_string(),
            });
        }
        result
    }

    fn run_canonical(&mut self, evaluator: &mut impl Evaluator<E>) -> Result<(), GroupError> {
        self.participants.clear();
        self.participants.extend(
            (0..self.slots.len()).filter(|&i| self.active.get(i).copied().unwrap_or(false)),
        );
        if self.participants.is_empty() {
            return Ok(());
        }
        // Checks that change nothing, in slot order.
        for &i in &self.participants {
            if self.slots.get(i).is_some_and(Mcts::root_terminal) {
                return Err(at(i)(SearchError::TerminalNode));
            }
        }
        // Every journal is opened before any mutation of the trees.
        for p in 0..self.participants.len() {
            let i = self.participants.get(p).copied().unwrap_or(0);
            let begun = self.slots.get_mut(i).map(Mcts::call_begin);
            match begun {
                Some(Ok(start)) => {
                    if let Some(s) = self.starts.get_mut(i) {
                        *s = Some(start);
                    }
                }
                Some(Err(e)) => {
                    self.rollback(p);
                    return Err(at(i)(e));
                }
                None => {
                    self.rollback(p);
                    return Err(at(i)(SearchError::TerminalNode));
                }
            }
        }
        match self.call(evaluator) {
            Ok(()) => {
                for &i in &self.participants {
                    let start = self.starts.get_mut(i).and_then(Option::take);
                    let rng = self.rngs.get_mut(i).and_then(Option::take);
                    if let (Some(m), Some(start), Some(rng)) = (self.slots.get_mut(i), start, rng) {
                        m.call_commit(start.calls, rng);
                    }
                }
                Ok(())
            }
            Err(e) => {
                self.rollback(self.participants.len());
                Err(e)
            }
        }
    }

    /// Rolls back the first `begun` participants.
    fn rollback(&mut self, begun: usize) {
        for p in 0..begun {
            let i = self.participants.get(p).copied().unwrap_or(0);
            if let Some(m) = self.slots.get_mut(i) {
                m.call_rollback();
            }
            if let Some(s) = self.starts.get_mut(i) {
                *s = None;
            }
            if let Some(r) = self.rngs.get_mut(i) {
                *r = None;
            }
        }
    }

    fn call(&mut self, evaluator: &mut impl Evaluator<E>) -> Result<(), GroupError> {
        self.prologue(evaluator)?;
        while self.round(evaluator)? {}
        for &i in &self.participants {
            if let Some(m) = self.slots.get_mut(i) {
                m.finish_root().map_err(at(i))?;
            }
        }
        Ok(())
    }

    /// The poll, the root batch and each slot's root noise.
    fn prologue(&mut self, evaluator: &mut impl Evaluator<E>) -> Result<(), GroupError> {
        evaluator.check().map_err(|e| unslotted(e.into()))?;
        // One root batch, in slot order.
        let mut any_root = false;
        for p in 0..self.participants.len() {
            let i = self.participants.get(p).copied().unwrap_or(0);
            let Some(m) = self.slots.get_mut(i) else {
                continue;
            };
            let unevaluated = m.root_needs_eval();
            if unevaluated {
                m.load_root().map_err(at(i))?;
                any_root = true;
            }
            if let Some(r) = self.ranges.get_mut(i) {
                *r = (0, usize::from(unevaluated));
            }
        }
        if any_root {
            self.evaluate_group(evaluator)?;
            for p in 0..self.participants.len() {
                let i = self.participants.get(p).copied().unwrap_or(0);
                let (from, k) = self.ranges.get(i).copied().unwrap_or((0, 0));
                if k == 0 {
                    continue;
                }
                self.route(i, from, k);
                if let Some(m) = self.slots.get_mut(i) {
                    m.store_root().map_err(at(i))?;
                }
            }
        }
        // Each slot's root noise, from its own stream, in slot order.
        for p in 0..self.participants.len() {
            let i = self.participants.get(p).copied().unwrap_or(0);
            let rng = self
                .starts
                .get(i)
                .and_then(|s| s.as_ref())
                .map(|s| s.rng.clone());
            if let (Some(m), Some(mut rng)) = (self.slots.get_mut(i), rng) {
                m.prepare_noise(&mut rng);
                if let Some(r) = self.rngs.get_mut(i) {
                    *r = Some(rng);
                }
            }
            if let Some(d) = self.done.get_mut(i) {
                *d = 0;
            }
        }
        Ok(())
    }

    /// One round; `false` when every participant's budget is spent.
    fn round(&mut self, evaluator: &mut impl Evaluator<E>) -> Result<bool, GroupError> {
        let pending = self.participants.iter().any(|&i| {
            let done = self.done.get(i).copied().unwrap_or(u32::MAX);
            self.slots.get(i).and_then(|m| m.want(done)).is_some()
        });
        if !pending {
            return Ok(false);
        }
        evaluator.check().map_err(|e| unslotted(e.into()))?;
        let mut rows = 0usize;
        for p in 0..self.participants.len() {
            let i = self.participants.get(p).copied().unwrap_or(0);
            let done = self.done.get(i).copied().unwrap_or(u32::MAX);
            let Some(m) = self.slots.get_mut(i) else {
                continue;
            };
            let (n, k) = match m.want(done) {
                Some(want) => (m.collect_and_stage(want).map_err(at(i))?, m.eval_len()),
                None => (0, 0),
            };
            if let Some(c) = self.collected.get_mut(i) {
                *c = n;
            }
            if let Some(r) = self.ranges.get_mut(i) {
                *r = (0, k);
            }
            rows = rows.saturating_add(k);
        }
        if rows > 0 {
            self.evaluate_group(evaluator)?;
        }
        // Every slot's rows are validated before any slot commits.
        for p in 0..self.participants.len() {
            let i = self.participants.get(p).copied().unwrap_or(0);
            let (from, k) = self.ranges.get(i).copied().unwrap_or((0, 0));
            if k == 0 {
                continue;
            }
            self.route(i, from, k);
            if let Some(m) = self.slots.get_mut(i) {
                m.validate_staged(k).map_err(at(i))?;
            }
        }
        for p in 0..self.participants.len() {
            let i = self.participants.get(p).copied().unwrap_or(0);
            let done = self.done.get(i).copied().unwrap_or(u32::MAX);
            let Some(m) = self.slots.get_mut(i) else {
                continue;
            };
            if m.want(done).is_none() {
                continue;
            }
            let k = self.ranges.get(i).map_or(0, |r| r.1);
            m.commit_and_backup(k).map_err(at(i))?;
            m.advance_phase().map_err(at(i))?;
            let n = self.collected.get(i).copied().unwrap_or(0);
            if let Some(d) = self.done.get_mut(i) {
                *d = d.saturating_add(n.max(1));
            }
        }
        Ok(true)
    }

    /// Composes the group batch from each participant's gathered leaves
    /// (their `ranges` hold the counts; this sets the offsets), in slot
    /// order, and evaluates it in one call.
    fn evaluate_group(&mut self, evaluator: &mut impl Evaluator<E>) -> Result<(), GroupError> {
        let (ob, width) = (self.obs_bytes, self.actions);
        self.records.clear();
        self.picks.clear();
        let mut off = 0usize;
        let mut source = None;
        for p in 0..self.participants.len() {
            let i = self.participants.get(p).copied().unwrap_or(0);
            let k = self.ranges.get(i).map_or(0, |r| r.1);
            if let Some(r) = self.ranges.get_mut(i) {
                *r = (off, k);
            }
            if k == 0 {
                continue;
            }
            let Some(m) = self.slots.get(i) else { continue };
            let g = m.gathered().map_err(at(i))?;
            source.get_or_insert(g.source);
            self.records.extend_from_slice(g.records);
            self.picks.extend_from_slice(g.picks);
            if let (Some(dst), Some(src)) = (
                self.legal.get_mut(off * width..(off + k) * width),
                g.legal.get(..k * width),
            ) {
                dst.copy_from_slice(src);
            }
            // The slot copies its own observations into its rows.
            let mut slot_batch = LeafBatch::new(
                g.records,
                g.source,
                g.picks,
                self.obs
                    .get_mut(off * ob..(off + k) * ob)
                    .unwrap_or(&mut []),
                ob,
                g.legal,
                width,
            );
            let _ = slot_batch.observations();
            off += k;
        }
        let Some(source) = source else {
            return Ok(());
        };
        let mut batch = LeafBatch::prefilled(
            &self.records,
            source,
            &self.picks,
            self.obs.get_mut(..off * ob).unwrap_or(&mut []),
            ob,
            self.legal.get(..off * width).unwrap_or(&[]),
            width,
        );
        let (raw, values) = (
            self.raw.get_mut(..off * width).unwrap_or(&mut []),
            self.values.get_mut(..off).unwrap_or(&mut []),
        );
        evaluator
            .evaluate_batch(&mut batch, raw, values)
            .map_err(|e| unslotted(e.into()))
    }

    /// Copies rows `from..from + k` of the group response into slot `i`.
    fn route(&mut self, i: usize, from: usize, k: usize) {
        let width = self.actions;
        let raw = self
            .raw
            .get(from * width..(from + k) * width)
            .unwrap_or(&[]);
        let values = self.values.get(from..from + k).unwrap_or(&[]);
        if let Some(m) = self.slots.get_mut(i) {
            m.put_response(raw, values);
        }
    }
}

#[cfg(test)]
#[path = "group_gumbel_tests.rs"]
mod gumbel_tests;

#[cfg(test)]
mod bound_tests {
    use core::num::NonZeroU32;

    use tessera_rl_core::Environment;
    use tessera_rl_engine::{Masked, Transforms};
    use tessera_rl_games::{Connect4, Connect4Config};

    use tessera_rl_engine::{EnvPool, PoolOptions, Reseed};
    use tessera_rl_num::identity::Seed;

    use super::{
        CAPACITY_EXTRA, FIXED_PER_TREE, SearchGroup, group_row_bytes, row_bytes, slot_call_bytes,
        space_bytes,
    };
    use crate::{DEFAULT_GROUP_BUDGET, Mcts, PuctConfig, SearchOptions, SearchPool};

    /// Each slot adds exactly its node storage, one batch row (the pool's
    /// and the group's), the fixed headroom, its call state and its tree
    /// struct, held inline in the group's `Vec` (#831): growing the inline
    /// tree state grows the bound with it.
    #[test]
    fn test_bound_bytes_counts_the_inline_tree_per_slot() {
        let o = SearchOptions::new(NonZeroU32::new(64).unwrap(), NonZeroU32::MIN);
        let p = PuctConfig {
            batch_size: 1,
            ..PuctConfig::default()
        };
        let bound = |n: usize| {
            SearchGroup::<Connect4, Masked>::bound_bytes(&Connect4Config {}, &vec![(o, p); n])
                .unwrap()
        };
        let space = Connect4::observation_space(&Connect4Config {}).unwrap();
        let obs = space_bytes(&space).unwrap();
        let agents = Connect4::MAX_AGENTS.max(1);
        let node = SearchPool::<Connect4, Masked>::bytes_per_node(7) + CAPACITY_EXTRA;
        let row = row_bytes::<Connect4>(7, obs, agents).unwrap();
        let group_row =
            u64::try_from(group_row_bytes::<Connect4>(7, obs, agents).unwrap()).unwrap();
        let inline = u64::try_from(size_of::<Mcts<Connect4, Masked>>()).unwrap();
        let call = u64::try_from(slot_call_bytes()).unwrap();
        let slot = 64 * node + row + FIXED_PER_TREE + group_row + call + inline;
        assert_eq!(bound(2) - bound(1), slot);
        assert_eq!(bound(3) - bound(2), slot);
    }

    /// The group keeps exactly `len` trees inline, whatever the caller's
    /// vector capacity (#831): the bound counts `len` of them.
    #[test]
    fn test_group_new_drops_the_spare_slot_capacity() {
        let mut p = EnvPool::<Connect4, Masked>::with_masks(
            Connect4Config {},
            PoolOptions::new(NonZeroU32::MIN, Seed::new(3)),
        )
        .unwrap();
        p.reset_all(Reseed::Keep).unwrap();
        let root = p.snapshot(0).unwrap();
        let mut slots = Vec::with_capacity(8);
        for _ in 0..2 {
            let o = SearchOptions::new(NonZeroU32::new(16).unwrap(), NonZeroU32::MIN);
            let pool = SearchPool::new(Connect4Config {}, o, &root, EnvPool::with_masks).unwrap();
            let cfg = PuctConfig {
                batch_size: 1,
                ..PuctConfig::default()
            };
            slots.push(Mcts::new(pool, cfg).unwrap());
        }
        assert!(slots.capacity() > slots.len());
        let g = SearchGroup::new(&Connect4Config {}, slots, DEFAULT_GROUP_BUDGET).unwrap();
        assert_eq!(g.slots.capacity(), g.slots.len());
    }

    /// Each extra node and batch row of a stacked tree adds exactly its
    /// frame-stack bytes (ADR-0078 item 7.5).
    #[test]
    fn test_bound_bytes_with_counts_stacks_per_node_and_per_row() {
        let t = Transforms::new().frame_stack("board", 4);
        let space = Connect4::observation_space(&Connect4Config {}).unwrap();
        let (exported, stack) = t.exported(&space, 2).unwrap();
        let bound = |cap: u32, batch: u32| {
            let o = SearchOptions::new(
                NonZeroU32::new(cap).unwrap(),
                NonZeroU32::new(batch).unwrap(),
            );
            let p = PuctConfig {
                batch_size: 1,
                ..PuctConfig::default()
            };
            SearchGroup::<Connect4, Masked>::bound_bytes_with(&Connect4Config {}, &[(o, p)], &t)
                .unwrap()
        };
        let node = SearchPool::<Connect4, Masked>::bytes_per_node_with(7, stack) + CAPACITY_EXTRA;
        assert_eq!(bound(64, 4) - bound(32, 4), 32 * node);
        let row = row_bytes::<Connect4>(7, space_bytes(&exported).unwrap(), 2).unwrap()
            + 2 * u64::try_from(stack).unwrap();
        assert_eq!(bound(64, 8) - bound(64, 4), 4 * row);
    }

    /// A `Set` counts its item leaves `[max, ...]` and its `bool` mask
    /// `[max]` (ADR-0082 point 2, #490): Gather's `agent` (2 x i32), `items`
    /// (8 x 2 x i32) and `items_mask` (8 x bool).
    #[test]
    fn test_space_bytes_counts_set_items_and_mask() {
        let space = tessera_rl_classic::Gather::observation_space(
            &tessera_rl_classic::GatherConfig::default(),
        )
        .unwrap();
        assert_eq!(space_bytes(&space), Some(2 * 4 + 8 * 2 * 4 + 8));
    }
}
