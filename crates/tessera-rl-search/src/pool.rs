// SPDX-License-Identifier: MIT OR Apache-2.0

//! The bounded search pool (ADR-0043 section 1): a fixed arena of node
//! records and edges, expanded in batch through a scratch engine pool.
//!
//! Expansion is plan, step, commit: the plan validates every request and
//! computes the evictions without touching the tree; the scratch pool then
//! steps the children; only then is the tree changed. An error at any
//! point before the commit leaves the tree and its counters unchanged.

use core::mem::size_of;
use core::num::NonZeroU32;

use tessera_rl_core::encoding::{Encoder, HashSink};
use tessera_rl_core::space::{JointError, JointHeads, Space};
use tessera_rl_core::{AdaptiveValues, Bool8, Environment, PolicyGroup, RecordLayout};
use tessera_rl_engine::{
    ActionInput, AutoReset, EngineError, EnvPool, MaskProvider, Outputs, PoolOptions, Record,
    Reseed,
};
use tessera_rl_num::identity::Seed;

use crate::block_cursor::BlockCursor;
use crate::error::SearchError;
use crate::handle::{EdgeStats, NodeHandle};
use crate::options::{Eviction, SearchOptions};

/// No node: an unexpanded edge, or the root's parent.
pub(crate) const NONE: u32 = u32::MAX;

/// Most joint actions of a `MultiDiscrete` action space (ADR-0086): the
/// product of its head sizes. A `Discrete` space is not capped.
pub const MAX_JOINT_ACTIONS: u32 = 4096;

/// The joint index of the action space of `cfg` (ADR-0086): a `Discrete`
/// head, or the heads of a `MultiDiscrete` space with their parents and
/// activity from `M`.
pub(crate) fn joint_heads<E: Environment, M: MaskProvider<E>>(
    cfg: &E::Config,
) -> Result<JointHeads, SearchError> {
    let (sizes, max) = match E::action_space(cfg) {
        Ok(Space::Discrete { n }) => (vec![n], u32::MAX),
        Ok(Space::MultiDiscrete { nvec }) => (nvec, MAX_JOINT_ACTIONS),
        _ => return Err(SearchError::UnsupportedActions),
    };
    if M::entity_group_heads(cfg).is_some() {
        return Err(SearchError::UnsupportedActions);
    }
    let parents: Vec<[Option<u16>; 2]> =
        (0..sizes.len()).map(|h| M::head_parents(cfg, h)).collect();
    JointHeads::new(&sizes, &parents, max, |h, p| M::head_active(cfg, h, p)).map_err(|e| match e {
        JointError::TooMany { joint, max } => SearchError::TooManyJointActions { joint, max },
        JointError::Invalid { .. } => SearchError::UnsupportedActions,
    })
}

/// Writes the legal joints of one agent into `out` (ADR-0086): from its
/// mask row starting at `row` in `masks`, or every canonical joint when
/// there is no row (no masks, or no single acting agent).
pub(crate) fn fill_legal(
    joint: &JointHeads,
    masks: &[Bool8],
    row: Option<usize>,
    out: &mut [bool],
) {
    for (j, legal) in (0..joint.joint()).zip(out.iter_mut()) {
        *legal = match row {
            Some(base) if !masks.is_empty() => joint.is_legal(j, |at| {
                base.checked_add(at)
                    .and_then(|i| masks.get(i))
                    .is_some_and(|m| m.get())
            }),
            _ => joint.is_canonical(j),
        };
    }
}

/// One node slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "four independent node flags; packing them gains no size (#849: the node stays 40 bytes)"
)]
pub(crate) struct Node {
    /// The parent slot, `NONE` for the root.
    pub(crate) parent: u32,
    /// The parent's action that leads here.
    pub(crate) action: u32,
    /// Bumped when the slot is freed; `u32::MAX` retires the slot.
    pub(crate) generation: u32,
    /// Allocation number: the eviction order.
    pub(crate) alloc: u64,
    /// Handles held on the node (pending leaves included).
    pub(crate) holds: u32,
    pub(crate) live: bool,
    /// The step that made the node ended the episode.
    pub(crate) terminal: bool,
    /// Edges in the node's block: its legal joints at creation, ascending
    /// (ADR-0104 decisions 1 and 2, ADR-0106). 0 for a terminal or free
    /// node.
    pub(crate) len: u32,
    /// The node's priors were written (ADR-0104 decision 3 as amended by
    /// ADR-0106): only then do its block's edges count as legal.
    pub(crate) evaluated: bool,
    /// The index of the edge leading here in the parent's block, so path
    /// walks index the arena directly (#825); 0 for a root.
    pub(crate) parent_k: u32,
    /// The block's first arena entry under an edge capacity (ADR-0107
    /// decision 3); `NONE` without a block, unused with slot regions.
    pub(crate) first: u32,
    /// Made in the journaled call that `alloc` dates (#849): its slot (slot
    /// regions) or block (an edge capacity) was free when that call began,
    /// so a rollback leaves its edges dead and their writes need no journal
    /// entries. Meaningful only while `alloc >= Journal::next_alloc`.
    pub(crate) fresh: bool,
}

impl Node {
    const FREE: Self = Self {
        parent: NONE,
        action: 0,
        generation: 0,
        alloc: 0,
        holds: 0,
        live: false,
        terminal: false,
        len: 0,
        evaluated: false,
        parent_k: 0,
        first: NONE,
        fresh: false,
    };
}

/// One edge: a legal action of its node (the joint index is kept apart,
/// in `SearchPool::edge_actions`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Edge {
    pub(crate) child: u32,
    pub(crate) visits: u32,
    pub(crate) virtual_loss: u32,
    pub(crate) value: f64,
    pub(crate) prior: f64,
}

impl Edge {
    pub(crate) const EMPTY: Self = Self {
        child: NONE,
        visits: 0,
        virtual_loss: 0,
        value: 0.0,
        prior: 0.0,
    };
}

/// A planned child: its parent slot, action and acting agent.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Planned {
    pub(crate) parent: u32,
    pub(crate) action: u32,
    /// The agent whose action the step takes; `None` at a node where the
    /// searcher is not acting (ADR-0093 decision 4: one edge, joint 0).
    pub(crate) agent: Option<usize>,
    /// The child's block under an edge capacity, reserved by `stage`
    /// (ADR-0107 plan D3), and whether it is fresh (no journal entries).
    pub(crate) first: Option<u32>,
    pub(crate) block_fresh: bool,
}

/// A bounded tree of environment records for search (ADR-0043).
///
/// Every node holds the full record of its instance; its children are
/// made by restoring it into a scratch pool and stepping one action. The
/// scratch pool runs with [`AutoReset::Disabled`], so a child whose step
/// ends the episode keeps its terminal state: it is marked terminal and
/// cannot be expanded.
///
/// A failed scratch step (a kernel panic the engine contains, or a turn
/// order violation) poisons the scratch pool. The expansion fails and the
/// tree is unchanged; the next expansion reloads every scratch row with
/// `restore_all`, which recovers the scratch pool.
pub struct SearchPool<E: Environment, M: MaskProvider<E>> {
    pub(crate) records: Vec<Record<E>>,
    pub(crate) nodes: Vec<Node>,
    /// The edge arena (ADR-0104): node slot `s` owns entries
    /// `[s * J, s * J + len)`, its legal joints in ascending order. With
    /// `edge_capacity` unset (the only sizing before #826) each slot's
    /// region has room for all `J` joints, so a block never fails to fit.
    pub(crate) edges: Vec<Edge>,
    /// The joint index of each arena entry, parallel to `edges`.
    pub(crate) edge_actions: Vec<u32>,
    /// The block allocator of an explicit `edge_capacity` (ADR-0104
    /// decisions 4 to 6, ADR-0107); `None` keeps the slot regions.
    pub(crate) lists: Option<crate::arena::Lists>,
    /// The root's legal row, computed by a scratch restore before the
    /// root is set (ADR-0106 decision 1); `J` entries.
    pub(crate) root_legal: Vec<bool>,
    /// Rewards of the step that made each node, `[capacity, agents]`.
    pub(crate) rewards: Vec<f32>,
    /// Free slots; the next allocation pops the last.
    pub(crate) free: Vec<u32>,
    pub(crate) root: u32,
    pub(crate) next_alloc: u64,
    pub(crate) actions: u32,
    /// The joint index of the action heads (ADR-0086).
    pub(crate) joint: JointHeads,
    /// The searcher slot of a pool with heuristic slots (ADR-0093); `None`
    /// for the default policy map (ADR-0043's single mover).
    pub(crate) searcher: Option<usize>,
    /// The scratch pool's policy groups, read at construction (ADR-0093).
    pub(crate) groups: Vec<PolicyGroup>,
    /// Whether `PrivilegedHeuristic` opponents are allowed (privileged
    /// search).
    pub(crate) privileged_opponents: bool,
    pub(crate) agents: usize,
    pub(crate) capacity: u32,
    pub(crate) batch: u32,
    pub(crate) eviction: Eviction,
    pub(crate) scratch: EnvPool<E, M>,
    /// Bytes of one agent's observation, a shape fixed at construction.
    obs_row_bytes: usize,
    /// The exported leaves of an observation row, and its sets (#490).
    obs_leaves: Vec<crate::obs_layout::LeafLayout>,
    obs_sets: Vec<crate::obs_layout::SetLayout>,
    // Per-call working storage, allocated at construction.
    pub(crate) protected: Vec<bool>,
    pub(crate) doomed: Vec<bool>,
    pub(crate) stack: Vec<u32>,
    /// Eviction roots, and the slots of the root's tree that
    /// `replace_root`'s walk collects (#872); `capacity` entries. It may
    /// hold the last plan between calls: every use starts from a clear.
    pub(crate) evict_roots: Vec<u32>,
    /// Scratch heap storage of eviction planning, `capacity` entries.
    pub(crate) evict_order: Vec<core::cmp::Reverse<(u64, u32)>>,
    /// Test only: plans by victims chosen, `[0, 1, 2, 3+]` (#823).
    #[cfg(test)]
    pub(crate) victim_hist: [u64; 4],
    /// Test only: the path `replace_root` takes, instead of the guard's
    /// choice (#872).
    #[cfg(test)]
    pub(crate) force_root_path: Option<RootPath>,
    pub(crate) planned: Vec<Planned>,
    pub(crate) act_buf: Vec<i32>,
    /// The stepped children's records, taken before the commit.
    pub(crate) child_records: Vec<Record<E>>,
    /// The parents loaded into the scratch pool, one per row.
    pub(crate) load_records: Vec<Record<E>>,
    /// Per child row: terminal, then the rewards and the mask of its
    /// acting agent are read from the scratch outputs before the commit.
    pub(crate) child_terminal: Vec<bool>,
    pub(crate) child_rewards: Vec<f32>,
    pub(crate) child_masks: Vec<bool>,
    pub(crate) journal: crate::journal::Journal<E>,
    /// How the root was made (ADR-0035, ADR-0046).
    pub(crate) mode: crate::determinize::RootMode,
    /// The frame-stack bytes of every node (ADR-0078 item 7).
    pub(crate) stacks: crate::stacks::Stacks,
}

/// The joint's mask offsets must be the scratch pool's (SPEC 11.3).
fn check_mask_offsets<E: Environment, M: MaskProvider<E>>(
    scratch: &EnvPool<E, M>,
    joint: &JointHeads,
    heads: usize,
) -> Result<(), SearchError> {
    if M::ENABLED
        && (0..heads).any(|h| scratch.mask_head_shape(h).map(|m| m.offset) != joint.mask_offset(h))
    {
        return Err(SearchError::UnsupportedActions);
    }
    Ok(())
}

/// An explicit `edge_capacity` must hold the root's block and leave
/// `NONE` reserved (ADR-0104 decision 5).
fn check_edge_capacity(
    edge_capacity: Option<NonZeroU32>,
    actions: u32,
) -> Result<Option<u32>, SearchError> {
    match edge_capacity {
        None => Ok(None),
        Some(e) if e.get() < actions || e.get() == NONE => Err(SearchError::EdgeCapacity {
            requested: e.get(),
            min: actions,
            max: NONE - 1,
        }),
        Some(e) => Ok(Some(e.get())),
    }
}

fn options_error(option: &'static str, reason: &'static str) -> SearchError {
    SearchError::Options { option, reason }
}

fn idx(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// How `replace_root` finds the slots it frees (#872).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootPath {
    /// A walk of the root's tree and a sort: `O(live log live)`.
    Walk,
    /// A scan of every slot: `O(capacity)`, sequential.
    Scan,
}

/// `replace_root` walks when the used slots (live plus retired, an upper
/// bound on the live nodes) times this ratio stay below the capacity, and
/// scans otherwise. Measured by the #872 p2 probe: the walk wins at 16x
/// the tree on trees of 257 and 16 385 nodes, while at 8x it lost on the
/// larger tree.
pub(crate) const WALK_RATIO: u64 = 16;

/// The path for a pool of `capacity` slots with `free` of them free. Wide
/// arithmetic: no overflow near `u32::MAX`.
#[must_use]
pub(crate) fn root_path(capacity: u32, free: usize) -> RootPath {
    let walked = u64::try_from(free)
        .ok()
        .and_then(|f| u64::from(capacity).checked_sub(f))
        .and_then(|used| used.checked_mul(WALK_RATIO));
    match walked {
        Some(w) if w < u64::from(capacity) => RootPath::Walk,
        _ => RootPath::Scan,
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
    /// Bytes of node storage per slot: the record, the node and one reward
    /// per agent, twice (the tree and its rollback journal, which holds at
    /// most one copy of each); one arena entry per action with its journal
    /// copy (ADR-0104); the per-call flags and the eviction planner's heap
    /// entry (#823).
    #[must_use]
    pub fn bytes_per_node(actions: u32) -> u64 {
        Self::bytes_per_node_with(actions, 0)
    }

    /// [`Self::bytes_per_node`] for a scratch pool with `stack_bytes` of
    /// frame stacks per instance (ADR-0078 item 7.5): each node also keeps
    /// them, twice (the tree and the journal).
    #[must_use]
    pub fn bytes_per_node_with(actions: u32, stack_bytes: usize) -> u64 {
        // Per joint: the arena entry (edge and joint index), and in the
        // journal its saved copies with their arena positions (ADR-0104
        // decision 5 with `edge_capacity` unset: `J` entries per node).
        let per_joint = size_of::<Edge>()
            + size_of::<u32>()
            + size_of::<(usize, Edge)>()
            + size_of::<(usize, u32)>();
        let once = stack_bytes
            + size_of::<Record<E>>()
            + size_of::<Node>()
            + size_of::<u32>()
            + E::MAX_AGENTS.saturating_mul(size_of::<f32>());
        // The journal's per-entry saved flags: node, protected, doomed,
        // and one per edge and per joint index.
        let flags = 3 + 2 * idx(actions);
        // Plan scratch, not journalled: counted once.
        let heap = size_of::<core::cmp::Reverse<(u64, u32)>>();
        u64::try_from(
            once.saturating_mul(2)
                .saturating_add(idx(actions).saturating_mul(per_joint))
                .saturating_add(flags)
                .saturating_add(heap),
        )
        .unwrap_or(u64::MAX)
    }

    /// A pool rooted at `root`, a record of an instance with config `cfg`.
    /// `build` makes the scratch pool from the options it is given (for
    /// example `EnvPool::with_masks`).
    ///
    /// # Errors
    ///
    /// [`SearchError::ImperfectInformation`] when the environment does
    /// not have perfect information (ADR-0035); a non-discrete action
    /// space; a budget overrun (the error names the bytes per node); a
    /// scratch pool error. `Set` observations are accepted (ADR-0082 point 7
    /// as amended, #490): their item and mask leaves are ordinary leaves of
    /// the evaluator's rows, see [`Self::observation_sets`].
    pub fn new(
        cfg: E::Config,
        options: SearchOptions,
        root: &Record<E>,
        build: impl FnOnce(E::Config, PoolOptions) -> Result<EnvPool<E, M>, EngineError>,
    ) -> Result<Self, SearchError> {
        if !E::PERFECT_INFORMATION {
            return Err(SearchError::ImperfectInformation);
        }
        let mut pool = Self::build_pool(cfg, options, root, &[], build)?;
        pool.resolve_searcher(root, options.searcher, None, false)?;
        pool.attach_root_block(root)?;
        Ok(pool)
    }

    /// [`Self::new`] on a scratch pool with frame stacks: `build` sets the
    /// live pool's transforms (`EnvPool::with_transforms`) and `root_bytes`
    /// are the root's frame stacks (`EnvPool::snapshot_transforms`),
    /// ADR-0078 item 7.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], and [`SearchError::StackedRoot`] for root bytes
    /// of the wrong length.
    pub fn new_with_transforms(
        cfg: E::Config,
        options: SearchOptions,
        root: &Record<E>,
        root_bytes: &[u8],
        build: impl FnOnce(E::Config, PoolOptions) -> Result<EnvPool<E, M>, EngineError>,
    ) -> Result<Self, SearchError> {
        if !E::PERFECT_INFORMATION {
            return Err(SearchError::ImperfectInformation);
        }
        let mut pool = Self::build_pool(cfg, options, root, root_bytes, build)?;
        pool.resolve_searcher(root, options.searcher, None, false)?;
        pool.attach_root_block(root)?;
        Ok(pool)
    }

    /// [`Self::new`] without the information check: the shared body of
    /// every constructor.
    pub(crate) fn build_pool(
        cfg: E::Config,
        options: SearchOptions,
        root: &Record<E>,
        root_bytes: &[u8],
        build: impl FnOnce(E::Config, PoolOptions) -> Result<EnvPool<E, M>, EngineError>,
    ) -> Result<Self, SearchError> {
        let joint = joint_heads::<E, M>(&cfg)?;
        let actions = joint.joint();
        let heads = joint.heads();
        if options.capacity.get() == NONE {
            return Err(options_error("capacity", "must be below u32::MAX"));
        }
        let capacity = options.capacity.get();
        let batch = options.batch.get();
        if batch > capacity {
            return Err(options_error("batch", "must not exceed the capacity"));
        }
        let pool_options = PoolOptions {
            auto_reset: AutoReset::Disabled,
            ..PoolOptions::new(
                NonZeroU32::new(batch).unwrap_or(NonZeroU32::MIN),
                Seed::new(0),
            )
        };
        let mut scratch = build(cfg, pool_options)?;
        refuse_privileged(&scratch)?;
        check_mask_offsets(&scratch, &joint, heads)?;
        // The scratch pool never learns statistics (ADR-0078 item 7.2).
        scratch.freeze_normalization(true);
        let stack = scratch.transform_state_bytes();
        if root_bytes.len() != stack {
            return Err(SearchError::StackedRoot {
                expected: stack,
                found: root_bytes.len(),
            });
        }
        let edge_capacity = Self::check_budget(&options, actions, stack)?;
        scratch.reset_all(Reseed::Keep)?;
        let cap = idx(capacity);
        let agents = E::MAX_AGENTS;
        let rows = idx(batch).saturating_mul(agents).max(1);
        let outputs = scratch.outputs()?;
        let obs_row_bytes = (0..tessera_rl_engine::MAX_LEAVES)
            .map_while(|l| outputs.observation(l).map(<[u8]>::len))
            .map(|len| len / rows)
            .sum();
        let (obs_leaves, obs_sets) = scratch
            .observation_space()
            .ok()
            .and_then(|s| crate::obs_layout::observation_layout(&s))
            .unwrap_or_default();
        let entries = edge_capacity.map_or(cap.saturating_mul(idx(actions)), idx);
        let mut pool = Self {
            obs_row_bytes,
            obs_leaves,
            obs_sets,
            records: vec![*root; cap],
            nodes: vec![Node::FREE; cap],
            edges: vec![Edge::EMPTY; entries],
            edge_actions: vec![0; entries],
            lists: edge_capacity.map(|e| crate::arena::Lists::new(e, actions)),
            root_legal: vec![false; idx(actions)],
            rewards: vec![0.0; cap.saturating_mul(agents)],
            free: (0..capacity).rev().collect(),
            root: NONE,
            next_alloc: 0,
            actions,
            joint,
            searcher: None,
            groups: Vec::new(),
            privileged_opponents: false,
            agents,
            capacity,
            batch,
            eviction: options.eviction,
            scratch,
            protected: vec![false; cap],
            doomed: vec![false; cap],
            stack: Vec::with_capacity(cap),
            evict_roots: Vec::with_capacity(cap),
            evict_order: Vec::with_capacity(cap),
            #[cfg(test)]
            victim_hist: [0; 4],
            #[cfg(test)]
            force_root_path: None,
            planned: Vec::with_capacity(idx(batch)),
            act_buf: vec![0; idx(batch).saturating_mul(agents).saturating_mul(heads)],
            child_records: vec![*root; idx(batch)],
            load_records: vec![*root; idx(batch)],
            child_terminal: vec![false; idx(batch)],
            child_rewards: vec![0.0; idx(batch).saturating_mul(agents)],
            child_masks: vec![true; idx(batch).saturating_mul(idx(actions))],
            journal: crate::journal::Journal::new(cap, entries, agents),
            mode: crate::determinize::RootMode::Full,
            stacks: crate::stacks::Stacks::new(stack, cap, idx(batch)),
        };
        pool.journal.reserve_stacks(stack.saturating_mul(cap));
        pool.reserve_list_journal();
        pool.replace_root(root)?;
        pool.stacks.set_slot(idx(pool.root), root_bytes);
        Ok(pool)
    }

    /// The exported leaves of one agent's evaluator row, in row order, with
    /// their byte offsets (#490); empty for an observation space that is
    /// not boxes, dicts and sets.
    #[must_use]
    pub fn observation_leaves(&self) -> &[crate::obs_layout::LeafLayout] {
        &self.obs_leaves
    }

    /// The `Set`s of the observation (ADR-0082 point 6): each set's item
    /// leaves and mask leaf, as indices into [`Self::observation_leaves`].
    #[must_use]
    pub fn observation_sets(&self) -> &[crate::obs_layout::SetLayout] {
        &self.obs_sets
    }

    /// Node slots, the root included.
    #[must_use]
    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Children stepped per expansion call.
    #[must_use]
    pub const fn batch(&self) -> u32 {
        self.batch
    }

    /// Actions per node.
    #[must_use]
    pub const fn actions(&self) -> u32 {
        self.actions
    }

    /// Live nodes, the root included. It scans every slot (`O(capacity)`):
    /// for tests, reports and debug checks, not for the hot path.
    #[must_use]
    pub fn live_nodes(&self) -> usize {
        self.nodes.iter().filter(|n| n.live).count()
    }

    /// The root.
    #[must_use]
    pub fn root(&self) -> NodeHandle {
        NodeHandle {
            slot: self.root,
            generation: self.node(self.root).map_or(0, |n| n.generation),
        }
    }

    #[inline]
    pub(crate) fn node(&self, slot: u32) -> Option<&Node> {
        self.nodes.get(idx(slot))
    }

    fn node_mut(&mut self, slot: u32) -> Option<&mut Node> {
        self.touch_node(slot);
        self.nodes.get_mut(idx(slot))
    }

    /// Bytes `SearchPool::new` charges against the budget for `capacity`
    /// node slots with `J = actions` (ADR-0104 decision 5, ADR-0107). With
    /// `edge_capacity` unset, `capacity * bytes_per_node_with(actions,
    /// stack_bytes)`; with it, the nodes without edges, plus per arena
    /// entry the edge, its joint index, their journal copies and saved
    /// flags, plus the free-list heads, their epochs and the bitmap with
    /// their journal copies and flags.
    #[must_use]
    pub fn bytes_with_edges(
        capacity: u32,
        actions: u32,
        edge_capacity: Option<NonZeroU32>,
        stack_bytes: usize,
    ) -> u64 {
        let Some(entries) = edge_capacity else {
            return Self::bytes_per_node_with(actions, stack_bytes)
                .saturating_mul(u64::from(capacity));
        };
        let nodes = Self::bytes_per_node_with(0, stack_bytes).saturating_mul(u64::from(capacity));
        let per_entry = size_of::<Edge>()
            + size_of::<u32>()
            + size_of::<(usize, Edge)>()
            + size_of::<(usize, u32)>()
            + 2;
        let heads = idx(actions).saturating_add(1);
        let words = heads.div_ceil(64);
        let per_head = 2 * size_of::<u32>() + size_of::<(usize, u32, u32)>() + 1;
        let per_word = size_of::<u64>() + size_of::<(usize, u64)>() + 1;
        let lists = heads
            .saturating_mul(per_head)
            .saturating_add(words.saturating_mul(per_word));
        let arena = idx(entries.get())
            .saturating_mul(per_entry)
            .saturating_add(lists);
        nodes.saturating_add(u64::try_from(arena).unwrap_or(u64::MAX))
    }

    /// The edge arena's size when the pool was built with an
    /// `edge_capacity` (ADR-0107); `None` with slot regions.
    #[must_use]
    pub fn edge_capacity(&self) -> Option<NonZeroU32> {
        self.lists
            .as_ref()
            .and_then(|l| NonZeroU32::new(l.capacity))
    }

    /// Checks the edge capacity and the budget of `options` for `J =
    /// actions` and `stack` bytes of frame stacks; returns the edge
    /// capacity.
    ///
    /// # Errors
    ///
    /// [`SearchError::EdgeCapacity`] or [`SearchError::Budget`].
    fn check_budget(
        options: &SearchOptions,
        actions: u32,
        stack: usize,
    ) -> Result<Option<u32>, SearchError> {
        let edge_capacity = check_edge_capacity(options.edge_capacity, actions)?;
        // With an edge capacity the edges are charged per arena entry.
        let joints = if edge_capacity.is_some() { 0 } else { actions };
        let per_node = Self::bytes_per_node_with(joints, stack);
        let bytes = Self::bytes_with_edges(
            options.capacity.get(),
            actions,
            options.edge_capacity,
            stack,
        );
        if bytes > options.budget_bytes {
            return Err(SearchError::Budget {
                bytes,
                per_node,
                budget: options.budget_bytes,
            });
        }
        Ok(edge_capacity)
    }

    /// The first arena entry of `slot`'s block: its region's start with
    /// slot regions, the node's `first` with an edge capacity (ADR-0107).
    #[inline]
    pub(crate) fn block_base(&self, slot: u32) -> usize {
        if self.lists.is_some() {
            return self.node(slot).map_or(usize::MAX, |n| idx(n.first));
        }
        idx(slot).saturating_mul(idx(self.actions))
    }

    /// The arena range of `slot`'s block (empty without one): one node
    /// read, the layout checked once.
    #[inline]
    pub(crate) fn block_range(&self, slot: u32) -> core::ops::Range<usize> {
        let Some(n) = self.node(slot) else {
            return 0..0;
        };
        let base = if self.lists.is_none() {
            idx(slot).saturating_mul(idx(self.actions))
        } else {
            idx(n.first)
        };
        base..base.saturating_add(idx(n.len))
    }

    /// `slot`'s block: its legal joints, ascending, and their edges.
    #[inline]
    pub(crate) fn block(&self, slot: u32) -> (&[u32], &[Edge]) {
        let r = self.block_range(slot);
        (
            self.edge_actions.get(r.clone()).unwrap_or(&[]),
            self.edges.get(r).unwrap_or(&[]),
        )
    }

    /// The arena entry of edge `(slot, action)`, if the action is in the
    /// node's block.
    #[inline]
    ///
    /// A block that holds every joint (`len == J`) holds `0..J`, so its
    /// entry is `base + action` with no search (#849); any other block is
    /// searched (its actions are ascending, ADR-0106).
    pub(crate) fn edge_pos(&self, slot: u32, action: u32) -> Option<usize> {
        let r = self.block_range(slot);
        if r.len() == idx(self.actions) {
            let i = r.start.checked_add(idx(action)).filter(|&i| i < r.end)?;
            debug_assert_eq!(
                self.edge_actions.get(i),
                Some(&action),
                "a full block holds every joint in order"
            );
            return Some(i);
        }
        let actions = self.edge_actions.get(r.clone())?;
        actions
            .binary_search(&action)
            .ok()
            .map(|k| r.start.saturating_add(k))
    }

    /// A lookup by action over `slot`'s block, cheap for ascending queries
    /// (the root loops, #849).
    #[inline]
    pub(crate) fn cursor(&self, slot: u32) -> BlockCursor<'_> {
        let (actions, edges) = self.block(slot);
        BlockCursor::new(actions, edges)
    }

    #[inline]
    pub(crate) fn edge(&self, slot: u32, action: u32) -> Option<&Edge> {
        self.edge_pos(slot, action).and_then(|i| self.edges.get(i))
    }

    #[inline]
    pub(crate) fn edge_mut(&mut self, slot: u32, action: u32) -> Option<&mut Edge> {
        let i = self.edge_pos(slot, action)?;
        self.touch_edge(i);
        self.edges.get_mut(i)
    }

    /// The edge at arena position `i`, journalled before the write.
    #[inline]
    pub(crate) fn edge_at_mut(&mut self, i: usize) -> Option<&mut Edge> {
        self.touch_edge(i);
        self.edges.get_mut(i)
    }

    /// The arena position of edge `(slot, action)` on a path walk: from
    /// `from`'s `parent_k` when `from` is `slot`'s child through it (no
    /// search), else by searching `slot`'s block.
    #[inline]
    pub(crate) fn path_pos(&self, slot: u32, action: u32, from: u32) -> Option<usize> {
        match self.node(from) {
            Some(n) if n.live && n.parent == slot && n.action == action => {
                Some(self.block_base(slot).saturating_add(idx(n.parent_k)))
            }
            _ => self.edge_pos(slot, action),
        }
    }

    /// Takes the legal row of `J` flags out of its buffer: the root's
    /// (`child_row` `None`) or staged child row `row`, with the buffer it
    /// came from, so the caller can write the arena while reading it and
    /// put it back with [`Self::put_row`] (an O(1) move, no allocation).
    fn take_row(&mut self, child_row: Option<usize>) -> (Vec<bool>, core::ops::Range<usize>) {
        let width = idx(self.actions);
        match child_row {
            None => (core::mem::take(&mut self.root_legal), 0..width),
            Some(row) => {
                let from = row.saturating_mul(width);
                (
                    core::mem::take(&mut self.child_masks),
                    from..from.saturating_add(width),
                )
            }
        }
    }

    /// Returns a row buffer taken by [`Self::take_row`].
    fn put_row(&mut self, child_row: Option<usize>, buf: Vec<bool>) {
        match child_row {
            None => self.root_legal = buf,
            Some(_) => self.child_masks = buf,
        }
    }

    /// The legal joints in a row: the length of its block.
    pub(crate) fn row_len(&self, child_row: Option<usize>) -> u32 {
        let width = idx(self.actions);
        let row = match child_row {
            None => self.root_legal.get(..width),
            Some(row) => {
                let from = row.saturating_mul(width);
                self.child_masks.get(from..from.saturating_add(width))
            }
        };
        let n = row.map_or(0, |r| r.iter().filter(|&&legal| legal).count());
        u32::try_from(n).unwrap_or(0)
    }

    /// Writes `slot`'s block from a legal row of `J` flags (ADR-0106): the
    /// root's (`root_legal`) or a staged child's (`child_masks` row
    /// `row`). The entries are journalled when `journal` is set: a slot
    /// that was free when the call began needs none (`free_pop_fresh`).
    /// The node is left unevaluated.
    ///
    /// With an edge capacity the block goes at `reserved` (a staged
    /// child's, allocated by `stage`), or, for a root (`reserved` `None`),
    /// the node's old block is freed and a new one allocated; a root's
    /// block always fits, since the tree holds only the root then and the
    /// arena has at least `J` entries (ADR-0104 decision 5).
    pub(crate) fn set_block(
        &mut self,
        slot: u32,
        child_row: Option<usize>,
        journal: bool,
        reserved: Option<u32>,
    ) {
        let mut journal = journal;
        let base = if self.lists.is_none() {
            self.block_base(slot)
        } else {
            let first = if let Some(first) = reserved {
                first
            } else {
                if let Some(&Node { first, len, .. }) = self.node(slot) {
                    self.free_block(first, len);
                }
                let len = self.row_len(child_row);
                let got = self.alloc_block(len);
                debug_assert!(got.is_some(), "a root's block always fits");
                let (first, fresh) = got.unwrap_or((NONE, false));
                journal = journal && !fresh;
                first
            };
            if let Some(n) = self.node_mut(slot) {
                n.first = first;
            }
            idx(first)
        };
        let (buf, range) = self.take_row(child_row);
        let row = buf.get(range).unwrap_or(&[]);
        let mut len = 0usize;
        for (a, _) in (0u32..).zip(row).filter(|&(_, &legal)| legal) {
            let i = base.saturating_add(len);
            if journal {
                self.touch_edge(i);
                self.touch_action(i);
            }
            if let Some(e) = self.edges.get_mut(i) {
                *e = Edge::EMPTY;
            }
            if let Some(x) = self.edge_actions.get_mut(i) {
                *x = a;
            }
            len += 1;
        }
        self.put_row(child_row, buf);
        if let Some(n) = self.node_mut(slot) {
            n.len = u32::try_from(len).unwrap_or(0);
            n.evaluated = false;
        }
    }

    /// Resets the edges of `slot`'s block and marks it unevaluated (its
    /// legal joints are kept).
    fn clear_block(&mut self, slot: u32) {
        for i in self.block_range(slot) {
            self.touch_edge(i);
            if let Some(e) = self.edges.get_mut(i) {
                *e = Edge::EMPTY;
            }
        }
        if let Some(n) = self.node_mut(slot) {
            n.evaluated = false;
        }
    }

    /// Computes `root_legal` for `record` (ADR-0106 decision 1): one
    /// scratch restore of the record into every load row, then the legal
    /// joints of its actor. A terminal record has none. Changes no tree
    /// state, so callers run it before any tree change.
    ///
    /// # Errors
    ///
    /// A scratch pool error.
    pub(crate) fn compute_root_legal(&mut self, record: &Record<E>) -> Result<(), SearchError> {
        self.root_legal.fill(false);
        if record.header().engine().pending_reset.get() {
            return Ok(());
        }
        self.load_records.fill(*record);
        self.restore_rows()?;
        let actor = self.actor(record);
        let masks = self.scratch.outputs()?.masks();
        let width = self.joint.mask_len();
        Self::legal_at(
            &self.joint,
            &actor,
            masks,
            |k| k * width,
            &mut self.root_legal,
        );
        Ok(())
    }

    /// The live slot of `h`.
    ///
    /// # Errors
    ///
    /// [`SearchError::StaleHandle`] if the slot was freed or reused.
    pub fn resolve(&self, h: NodeHandle) -> Result<u32, SearchError> {
        match self.node(h.slot) {
            Some(n) if n.live && n.generation == h.generation => Ok(h.slot),
            _ => Err(SearchError::StaleHandle {
                slot: h.slot,
                generation: h.generation,
            }),
        }
    }

    fn check_action(&self, action: u32) -> Result<(), SearchError> {
        if action >= self.actions {
            return Err(SearchError::ActionOutOfRange {
                action,
                actions: self.actions,
            });
        }
        Ok(())
    }

    pub(crate) fn handle_of(&self, slot: u32) -> NodeHandle {
        NodeHandle {
            slot,
            generation: self.node(slot).map_or(0, |n| n.generation),
        }
    }

    /// The record of node `h`.
    ///
    /// # Errors
    ///
    /// A stale handle.
    pub fn record(&self, h: NodeHandle) -> Result<&Record<E>, SearchError> {
        let slot = self.resolve(h)?;
        self.records.get(idx(slot)).ok_or(SearchError::StaleHandle {
            slot: h.slot,
            generation: h.generation,
        })
    }

    /// Whether the step that made `h` ended the episode (a terminal node
    /// has no children).
    ///
    /// # Errors
    ///
    /// A stale handle.
    pub fn is_terminal(&self, h: NodeHandle) -> Result<bool, SearchError> {
        let slot = self.resolve(h)?;
        Ok(self.node(slot).is_some_and(|n| n.terminal))
    }

    /// The rewards of the step that made `h`, one per agent (zero for the
    /// root).
    ///
    /// # Errors
    ///
    /// A stale handle.
    pub fn rewards(&self, h: NodeHandle) -> Result<&[f32], SearchError> {
        let slot = self.resolve(h)?;
        let from = idx(slot).saturating_mul(self.agents);
        Ok(self
            .rewards
            .get(from..from.saturating_add(self.agents))
            .unwrap_or(&[]))
    }

    /// The parent of `h` and the action that leads to `h`; `None` for the
    /// root.
    ///
    /// # Errors
    ///
    /// A stale handle.
    pub fn parent(&self, h: NodeHandle) -> Result<Option<(NodeHandle, u32)>, SearchError> {
        let slot = self.resolve(h)?;
        Ok(self
            .node(slot)
            .filter(|n| n.parent != NONE)
            .map(|n| (self.handle_of(n.parent), n.action)))
    }

    /// The child of `h` through `action`, if expanded.
    ///
    /// # Errors
    ///
    /// A stale handle or an action out of range.
    pub fn child(&self, h: NodeHandle, action: u32) -> Result<Option<NodeHandle>, SearchError> {
        let slot = self.resolve(h)?;
        self.check_action(action)?;
        Ok(self
            .edge(slot, action)
            .filter(|e| e.child != NONE)
            .map(|e| self.handle_of(e.child)))
    }

    /// The statistics of edge `(h, action)`.
    ///
    /// # Errors
    ///
    /// A stale handle or an action out of range.
    pub fn edge_stats(&self, h: NodeHandle, action: u32) -> Result<EdgeStats, SearchError> {
        let slot = self.resolve(h)?;
        self.check_action(action)?;
        Ok(self
            .edge(slot, action)
            .map(|e| EdgeStats {
                visits: e.visits,
                value: e.value,
                virtual_loss: e.virtual_loss,
                prior: e.prior,
                expanded: e.child != NONE,
            })
            .unwrap_or_default())
    }

    /// Adds `visits` and `value` to edge `(h, action)`: the backup
    /// primitive of the search helper. The `f64` addition runs under the
    /// canonical floating-point controls (ADR-0037, ADR-0043 section 2),
    /// whatever the caller's.
    ///
    /// # Errors
    ///
    /// A stale handle, an action out of range, an action that is not one
    /// of the node's legal joints ([`SearchError::IllegalAction`], ADR-0106
    /// decision 3), a value that is not finite, or a visit count that would
    /// overflow (nothing is changed).
    pub fn add_visits(
        &mut self,
        h: NodeHandle,
        action: u32,
        visits: u32,
        value: f64,
    ) -> Result<(), SearchError> {
        tessera_rl_num::fp::with_canonical(|| self.add_visits_canonical(h, action, visits, value))
    }

    fn add_visits_canonical(
        &mut self,
        h: NodeHandle,
        action: u32,
        visits: u32,
        value: f64,
    ) -> Result<(), SearchError> {
        let slot = self.resolve(h)?;
        self.check_action(action)?;
        if !value.is_finite() {
            return Err(SearchError::NonFiniteValue);
        }
        // Only the node's legal joints have edges (ADR-0106 decision 3).
        let i = self
            .edge_pos(slot, action)
            .ok_or(SearchError::IllegalAction { action })?;
        let current = self.edges.get(i).map_or(0, |e| e.visits);
        let next = current
            .checked_add(visits)
            .ok_or(SearchError::VisitsExhausted)?;
        self.touch_edge(i);
        if let Some(e) = self.edges.get_mut(i) {
            e.visits = next;
            e.value += value;
        }
        Ok(())
    }

    /// Sets the priors of `h`'s edges, one per action (the values of joints
    /// outside the node's block, its illegal joints, are ignored), and
    /// marks the node evaluated.
    ///
    /// A primitive: it stores the values as given, without validation. The
    /// evaluator contract (no NaN or negative priors, a sum of 1 over all
    /// actions, renormalization over the legal actions, a legal mass above
    /// 0) is enforced by the search helper before it calls this (ADR-0043
    /// section 3).
    ///
    /// # Errors
    ///
    /// A stale handle, or a slice that is not one prior per action.
    pub fn set_priors(&mut self, h: NodeHandle, priors: &[f64]) -> Result<(), SearchError> {
        let slot = self.resolve(h)?;
        if priors.len() != idx(self.actions) {
            return Err(SearchError::OutputLength {
                expected: idx(self.actions),
                got: priors.len(),
            });
        }
        self.write_block_priors(slot, priors);
        Ok(())
    }

    /// Writes `priors` (one per joint) into `slot`'s block and marks the
    /// node evaluated: only the block's joints take a prior, mass
    /// elsewhere is ignored (ADR-0104 decision 10).
    pub(crate) fn write_block_priors(&mut self, slot: u32, priors: &[f64]) {
        // A node made in this journaled call needs no edge entries: a
        // rollback frees it with its block (#849, the rule of #848's
        // `set_block` skip). `alloc >= next_alloc` (the counter at `begin`)
        // confines the flag to that call, so a stale one is harmless.
        let journal = !self.journal.on()
            || !self
                .node(slot)
                .is_some_and(|n| n.fresh && n.alloc >= self.journal.next_alloc);
        for i in self.block_range(slot) {
            let a = self.edge_actions.get(i).copied().unwrap_or(0);
            let p = priors.get(idx(a)).copied().unwrap_or(0.0);
            if journal {
                self.touch_edge(i);
            }
            if let Some(e) = self.edges.get_mut(i) {
                e.prior = p;
            }
        }
        if let Some(n) = self.node_mut(slot) {
            n.evaluated = true;
        }
    }

    /// Holds `h`: a held node, its subtree's holders and its ancestors are
    /// never evicted. Pending leaves are held.
    ///
    /// # Errors
    ///
    /// A stale handle, or a hold count that would overflow.
    pub fn hold(&mut self, h: NodeHandle) -> Result<(), SearchError> {
        let slot = self.resolve(h)?;
        let n = self.node_mut(slot).ok_or(SearchError::HoldsExhausted)?;
        n.holds = n.holds.checked_add(1).ok_or(SearchError::HoldsExhausted)?;
        Ok(())
    }

    /// Releases one hold of `h`.
    ///
    /// # Errors
    ///
    /// A stale handle, or a node that is not held.
    pub fn release(&mut self, h: NodeHandle) -> Result<(), SearchError> {
        let slot = self.resolve(h)?;
        let n = self.node_mut(slot).ok_or(SearchError::NotHeld)?;
        n.holds = n.holds.checked_sub(1).ok_or(SearchError::NotHeld)?;
        Ok(())
    }

    /// Frees one slot: its edges are cleared, its generation bumped, and
    /// it returns to the free list unless the generation is exhausted,
    /// which retires it.
    pub(crate) fn free_slot(&mut self, slot: u32) {
        // `Node::FREE` has no block (`len` 0): the region's entries are
        // dead until the slot gets a new one. With an edge capacity the
        // block returns to its free list first.
        let Some(&Node {
            first,
            len,
            generation,
            ..
        }) = self.node(slot)
        else {
            return;
        };
        if self.lists.is_some() {
            self.free_block(first, len);
        }
        let retired = generation == u32::MAX;
        if let Some(n) = self.node_mut(slot) {
            *n = Node {
                generation: generation.saturating_add(1),
                ..Node::FREE
            };
        }
        if !retired {
            self.free_push(slot);
        }
    }

    /// Frees the subtree under `top` (with `top`) and reverts its parent
    /// edge to unexpanded, keeping the edge's statistics.
    pub(crate) fn free_subtree(&mut self, top: u32) {
        if let Some(&Node { parent, action, .. }) = self.node(top)
            && parent != NONE
            && let Some(e) = self.edge_mut(parent, action)
        {
            e.child = NONE;
        }
        self.stack.clear();
        self.stack.push(top);
        while let Some(slot) = self.stack.pop() {
            for i in self.block_range(slot) {
                if let Some(&Edge { child, .. }) = self.edges.get(i)
                    && child != NONE
                {
                    self.stack.push(child);
                }
            }
            self.free_slot(slot);
        }
    }

    /// Marks `slot` and its ancestors protected.
    pub(crate) fn protect_path(&mut self, slot: u32) {
        let mut s = slot;
        while let Some(flag) = self.protected.get_mut(idx(s)) {
            if *flag {
                break;
            }
            *flag = true;
            s = self.nodes.get(idx(s)).map_or(NONE, |n| n.parent);
        }
    }

    /// The first held live node outside the protected set, if any.
    fn held_outside(&self) -> Option<u32> {
        self.nodes
            .iter()
            .zip(&self.protected)
            .position(|(n, &keep)| n.live && n.holds > 0 && !keep)
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Frees every live node outside the protected set, in slot order.
    fn free_unprotected(&mut self) {
        for slot in 0..self.capacity {
            let live = self.node(slot).is_some_and(|n| n.live);
            let keep = self.protected.get(idx(slot)).copied().unwrap_or(true);
            if live && !keep {
                self.free_slot(slot);
            }
        }
    }

    fn mark_subtree(&mut self, top: u32) {
        self.protected.fill(false);
        self.stack.clear();
        self.stack.push(top);
        while let Some(slot) = self.stack.pop() {
            if let Some(flag) = self.protected.get_mut(idx(slot)) {
                *flag = true;
            }
            for i in self.block_range(slot) {
                if let Some(&Edge { child, .. }) = self.edges.get(i)
                    && child != NONE
                {
                    self.stack.push(child);
                }
            }
        }
    }

    /// Makes `h` the root, keeping its subtree (subtree reuse) and freeing
    /// every other node.
    ///
    /// Cost: when fewer than a sixteenth of the slots are in use, a walk of
    /// the freed part of the tree (`O(freed log freed)`); otherwise a scan of
    /// every slot (`O(capacity)`). Both free the same slots in the same
    /// order (#884).
    ///
    /// # Errors
    ///
    /// A stale handle, or a held node outside the subtree (nothing is
    /// freed).
    pub fn reroot(&mut self, h: NodeHandle) -> Result<(), SearchError> {
        let slot = self.resolve(h)?;
        if self.mode == crate::determinize::RootMode::Determinized {
            return Err(SearchError::DeterminizedReroot);
        }
        #[cfg(debug_assertions)]
        self.debug_check_between_calls();
        match self.tree_path() {
            RootPath::Walk => {
                // The tree without `h`'s subtree: exactly the slots the scan
                // leaves unprotected.
                self.collect_tree_except(slot);
                if let Some(held) = self.collected_held() {
                    self.evict_roots.clear();
                    return Err(SearchError::Held { slot: held });
                }
                self.free_collected();
            }
            RootPath::Scan => {
                self.mark_subtree(slot);
                if let Some(held) = self.held_outside() {
                    return Err(SearchError::Held { slot: held });
                }
                self.free_unprotected();
            }
        }
        if let Some(n) = self.node_mut(slot) {
            n.parent = NONE;
            n.action = 0;
        }
        self.root = slot;
        Ok(())
    }

    /// Frees every node but the root and clears the root's edges.
    ///
    /// Cost: as [`Self::reroot`], a walk of the tree below the root when
    /// fewer than a sixteenth of the slots are in use, else a scan of every
    /// slot; both free the same slots in the same order (#884).
    ///
    /// # Errors
    ///
    /// A held node other than the root (nothing is freed).
    pub fn clear(&mut self) -> Result<(), SearchError> {
        #[cfg(debug_assertions)]
        self.debug_check_between_calls();
        match self.tree_path() {
            RootPath::Walk => {
                // The walk pushes the root first: drop it, keep the rest.
                self.collect_tree_except(NONE);
                debug_assert_eq!(self.evict_roots.first(), Some(&self.root));
                if !self.evict_roots.is_empty() {
                    self.evict_roots.swap_remove(0);
                }
                if let Some(held) = self.collected_held() {
                    self.evict_roots.clear();
                    return Err(SearchError::Held { slot: held });
                }
                self.free_collected();
            }
            RootPath::Scan => {
                self.protected.fill(false);
                if let Some(flag) = self.protected.get_mut(idx(self.root)) {
                    *flag = true;
                }
                if let Some(held) = self.held_outside() {
                    return Err(SearchError::Held { slot: held });
                }
                self.free_unprotected();
            }
        }
        self.clear_block(self.root);
        Ok(())
    }

    /// Replaces the whole tree by a new root.
    ///
    /// Cost: when fewer than a sixteenth of the slots are in use, a walk of the
    /// tree (`O(live log live)`); otherwise a scan of every slot
    /// (`O(capacity)`). Both free the same slots in the same order (#872).
    ///
    /// # Errors
    ///
    /// [`SearchError::DeterminizedPool`] on a pool made by
    /// `new_determinized`, whose roots come only from
    /// `set_root_determinized`; a held node, an exhausted allocation
    /// counter, or no usable slot (nothing is changed).
    pub fn set_root(&mut self, record: &Record<E>) -> Result<NodeHandle, SearchError> {
        if self.mode == crate::determinize::RootMode::Determinized {
            return Err(SearchError::DeterminizedPool);
        }
        // A stacked scratch pool needs the root's frame stacks (ADR-0078
        // item 7.4): `set_root_with_transforms`.
        self.check_root_bytes(0)?;
        self.compute_root_legal(record)?;
        self.replace_root(record)
    }

    /// Gives the root its block from `record`'s legal row (ADR-0106
    /// decision 1), for constructors: once the searcher is resolved, so
    /// the row is the one an evaluation of the root reads.
    ///
    /// # Errors
    ///
    /// A scratch pool error.
    pub(crate) fn attach_root_block(&mut self, record: &Record<E>) -> Result<(), SearchError> {
        self.compute_root_legal(record)?;
        let root = self.root;
        if self.node(root).is_some_and(|n| !n.terminal) {
            self.set_block(root, None, true, None);
        }
        Ok(())
    }

    /// Collects every slot of the root's tree into `evict_roots`, through
    /// the blocks' children; empty without a live root (#872).
    fn collect_tree(&mut self) {
        self.evict_roots.clear();
        self.stack.clear();
        if self.node(self.root).is_some_and(|n| n.live) {
            self.stack.push(self.root);
        }
        while let Some(slot) = self.stack.pop() {
            self.evict_roots.push(slot);
            for i in self.block_range(slot) {
                if let Some(&Edge { child, .. }) = self.edges.get(i)
                    && child != NONE
                {
                    self.stack.push(child);
                }
            }
        }
    }

    /// The walk of `reroot` and `clear` (#884): [`Self::collect_tree`]'s
    /// collection, the root first, without the subtree under `skip` (with
    /// `skip`). `NONE` skips nothing; the root skips everything. Kept apart
    /// from `collect_tree` so `set_root`'s walk stays as it was (#884 step
    /// 2b).
    fn collect_tree_except(&mut self, skip: u32) {
        self.evict_roots.clear();
        self.stack.clear();
        if self.root != skip && self.node(self.root).is_some_and(|n| n.live) {
            self.stack.push(self.root);
        }
        while let Some(slot) = self.stack.pop() {
            self.evict_roots.push(slot);
            for i in self.block_range(slot) {
                if let Some(&Edge { child, .. }) = self.edges.get(i)
                    && child != NONE
                    && child != skip
                {
                    self.stack.push(child);
                }
            }
        }
    }

    /// `reroot` and `clear` only: the lowest held slot of `evict_roots`, as
    /// the scan's [`Self::held_outside`] reports the first in slot order.
    fn collected_held(&self) -> Option<u32> {
        self.evict_roots
            .iter()
            .copied()
            .filter(|&s| self.node(s).is_some_and(|n| n.holds > 0))
            .min()
    }

    /// `reroot` and `clear` only: frees `evict_roots` in ascending slot
    /// order, as `free_unprotected` frees: the free list and the block lists end as the scan leaves
    /// them. Leaves `evict_roots` empty.
    fn free_collected(&mut self) {
        self.evict_roots.sort_unstable();
        for i in 0..self.evict_roots.len() {
            if let Some(&slot) = self.evict_roots.get(i) {
                self.free_slot(slot);
            }
        }
        self.evict_roots.clear();
    }

    /// The path of `reroot` and `clear`: [`root_path`], or the test
    /// override.
    fn tree_path(&self) -> RootPath {
        #[cfg(test)]
        if let Some(path) = self.force_root_path {
            return path;
        }
        root_path(self.capacity, self.free.len())
    }

    /// Debug builds, on entry to `reroot` and `clear`: every live node is
    /// in the root's tree (the walk's invariant) and no call's journal is
    /// open (both run between calls, #884).
    #[cfg(debug_assertions)]
    fn debug_check_between_calls(&mut self) {
        debug_assert!(!self.journal.on(), "reroot or clear inside a call");
        self.debug_check_tree_holds_every_live_node();
    }

    /// Test only: [`Self::collect_tree`].
    #[cfg(test)]
    pub(crate) fn collect_tree_for_test(&mut self) {
        self.collect_tree();
    }

    /// Debug builds: every live node is in the root's tree (#872), the
    /// invariant that lets `replace_root` walk instead of scan. Checked
    /// before either path, so every `set_root` of a debug build tests it.
    #[cfg(debug_assertions)]
    fn debug_check_tree_holds_every_live_node(&mut self) {
        self.collect_tree();
        let walked = self.evict_roots.len();
        self.evict_roots.clear();
        debug_assert_eq!(walked, self.live_nodes(), "a live node outside the tree");
    }

    /// [`Self::set_root`] without the mode check.
    pub(crate) fn replace_root(&mut self, record: &Record<E>) -> Result<NodeHandle, SearchError> {
        let path = root_path(self.capacity, self.free.len());
        #[cfg(test)]
        let path = self.force_root_path.unwrap_or(path);
        self.replace_root_by(record, path)
    }

    /// [`Self::replace_root`] along `path`. Both paths free the same slots
    /// (every live node, all in the root's tree) in ascending slot order
    /// and report the same lowest held slot, so the pool ends identical.
    fn replace_root_by(
        &mut self,
        record: &Record<E>,
        path: RootPath,
    ) -> Result<NodeHandle, SearchError> {
        #[cfg(debug_assertions)]
        self.debug_check_tree_holds_every_live_node();
        // Plan before freeing anything: after the frees, the free list
        // gains every live slot whose generation is not exhausted (those
        // retire). With none, nothing is changed (R38-02).
        let (held, reusable) = match path {
            RootPath::Walk => {
                self.collect_tree();
                let held = self
                    .evict_roots
                    .iter()
                    .copied()
                    .filter(|&s| self.node(s).is_some_and(|n| n.holds > 0))
                    .min();
                let reusable = self
                    .evict_roots
                    .iter()
                    .filter(|&&s| self.node(s).is_some_and(|n| n.generation != u32::MAX))
                    .count();
                (held, reusable)
            }
            RootPath::Scan => {
                self.protected.fill(false);
                let reusable = self
                    .nodes
                    .iter()
                    .filter(|n| n.live && n.generation != u32::MAX)
                    .count();
                (self.held_outside(), reusable)
            }
        };
        let alloc = self.next_alloc;
        let next = match self.root_plan(held, reusable, alloc) {
            Ok(next) => next,
            Err(e) => {
                self.evict_roots.clear();
                return Err(e);
            }
        };
        match path {
            RootPath::Walk => {
                // Ascending slot order, as `free_unprotected` frees: the
                // free list and the block lists end as the scan leaves them.
                self.evict_roots.sort_unstable();
                for i in 0..self.evict_roots.len() {
                    if let Some(&slot) = self.evict_roots.get(i) {
                        self.free_slot(slot);
                    }
                }
                self.evict_roots.clear();
            }
            RootPath::Scan => self.free_unprotected(),
        }
        let Some(slot) = self.free_pop() else {
            return Err(SearchError::CapacityExceeded {
                capacity: self.capacity,
            });
        };
        self.next_alloc = next;
        let terminal = record.header().engine().pending_reset.get();
        if let Some(n) = self.node_mut(slot) {
            *n = Node {
                alloc,
                live: true,
                terminal,
                ..Node {
                    generation: n.generation,
                    ..Node::FREE
                }
            };
        }
        if let Some(r) = self.records.get_mut(idx(slot)) {
            *r = *record;
        }
        let from = idx(slot).saturating_mul(self.agents);
        if let Some(rw) = self.rewards.get_mut(from..from.saturating_add(self.agents)) {
            rw.fill(0.0);
        }
        // The block from `root_legal`, which the caller computed for this
        // record before any change (ADR-0106 decision 1).
        if !terminal {
            self.set_block(slot, None, true, None);
        }
        self.root = slot;
        Ok(self.handle_of(slot))
    }

    /// The checks of [`Self::replace_root`], in its error order: a held
    /// node, an exhausted allocation counter, no usable slot. The next
    /// allocation counter on success.
    fn root_plan(
        &self,
        held: Option<u32>,
        reusable: usize,
        alloc: u64,
    ) -> Result<u64, SearchError> {
        if let Some(held) = held {
            return Err(SearchError::Held { slot: held });
        }
        let next = alloc.checked_add(1).ok_or(SearchError::CounterExhausted)?;
        if self.free.is_empty() && reusable == 0 {
            return Err(SearchError::CapacityExceeded {
                capacity: self.capacity,
            });
        }
        Ok(next)
    }

    /// Sets the searcher of a pool whose scratch pool has heuristic slots
    /// and checks the policy groups (ADR-0093 decisions 1 to 3): `option`
    /// is `SearchOptions::searcher`, `determinized` the determinization
    /// agent, `privileged` whether `PrivilegedHeuristic` opponents are
    /// allowed. Without heuristic slots nothing changes.
    ///
    /// The groups are checked for the slots alive in `root` (a slot that is
    /// never alive, such as the unused seats of a 16-seat environment
    /// configured for 4, needs no group); a slot that becomes alive and
    /// acting later is checked at expansion ([`Self::actor`]).
    pub(crate) fn resolve_searcher(
        &mut self,
        root: &Record<E>,
        option: Option<usize>,
        determinized: Option<usize>,
        privileged: bool,
    ) -> Result<(), SearchError> {
        let groups = self.scratch.policy_groups().to_vec();
        let heuristic = groups
            .iter()
            .any(|g| matches!(g, PolicyGroup::Heuristic | PolicyGroup::PrivilegedHeuristic));
        if !heuristic {
            self.searcher = None;
            return Ok(());
        }
        let searcher = match (option, determinized) {
            (Some(s), Some(d)) if s != d => {
                return Err(SearchError::SearcherMismatch {
                    searcher: s,
                    determinized: d,
                });
            }
            (Some(s), _) | (None, Some(s)) => s,
            (None, None) => return Err(SearchError::SearcherRequired),
        };
        if searcher >= self.agents {
            return Err(options_error("searcher", "must be an agent slot"));
        }
        let group = groups.get(searcher).copied().unwrap_or_default();
        if group != PolicyGroup::Learner {
            return Err(SearchError::SearcherNotLearner {
                slot: searcher,
                group,
            });
        }
        let alive = root.header().agents();
        for (slot, &group) in groups.iter().enumerate() {
            let live = alive.get(slot).is_some_and(|r| r.alive.get());
            if slot == searcher || !live {
                continue;
            }
            Self::check_opponent(slot, group, privileged)?;
        }
        self.searcher = Some(searcher);
        self.groups = groups;
        self.privileged_opponents = privileged;
        Ok(())
    }

    /// Whether `group` may play slot `slot` against the searcher (ADR-0093
    /// decision 3).
    fn check_opponent(
        slot: usize,
        group: PolicyGroup,
        privileged: bool,
    ) -> Result<(), SearchError> {
        match group {
            PolicyGroup::Heuristic => Ok(()),
            PolicyGroup::PrivilegedHeuristic if privileged => Ok(()),
            _ => Err(SearchError::NotSearchable { slot, group }),
        }
    }

    /// The searcher slot (ADR-0093), or `None` for a pool without
    /// heuristic slots.
    #[must_use]
    pub const fn searcher(&self) -> Option<usize> {
        self.searcher
    }

    /// The agent whose action an expansion of `record` takes: its single
    /// acting agent for the default policy map (ADR-0043), else the
    /// searcher when it is acting and `None` when it is not (ADR-0093
    /// decision 4).
    pub(crate) fn actor(&self, record: &Record<E>) -> Result<Option<usize>, SearchError> {
        match self.searcher {
            None => Self::single_actor(record).map(Some),
            Some(s) => {
                let rows = record.header().agents();
                for (slot, r) in rows.iter().enumerate() {
                    if slot != s && r.acting.get() {
                        let group = self.groups.get(slot).copied().unwrap_or_default();
                        Self::check_opponent(slot, group, self.privileged_opponents)?;
                    }
                }
                Ok(rows.get(s).filter(|r| r.acting.get()).map(|_| s))
            }
        }
    }

    /// The player whose view values take at `record`: the searcher at
    /// every node of a pool with heuristic slots (ADR-0093 decision 5),
    /// else the single acting agent.
    pub(crate) fn mover_of(&self, record: &Record<E>) -> Result<usize, SearchError> {
        match self.searcher {
            Some(s) => Ok(s),
            None => Self::single_actor(record),
        }
    }

    /// Writes the legal joints at `record` (scratch row `row`) into `out`:
    /// from the actor's mask row, or joint 0 alone when the searcher is
    /// not acting (ADR-0093 decision 4).
    pub(crate) fn legal_at(
        joint: &JointHeads,
        actor: &Result<Option<usize>, SearchError>,
        masks: &[Bool8],
        base_of: impl Fn(usize) -> usize,
        out: &mut [bool],
    ) {
        match actor {
            Ok(Some(k)) => fill_legal(joint, masks, Some(base_of(*k)), out),
            Ok(None) => {
                out.fill(false);
                if let Some(first) = out.first_mut() {
                    *first = true;
                }
            }
            Err(_) => fill_legal(joint, masks, None, out),
        }
    }

    /// The acting agent of a parent record: exactly one is required.
    pub(crate) fn single_actor(record: &Record<E>) -> Result<usize, SearchError> {
        let rows = record.header().agents();
        let acting = rows.iter().filter(|r| r.acting.get()).count();
        if acting != 1 {
            return Err(SearchError::NotSingleActor { acting });
        }
        Ok(rows.iter().position(|r| r.acting.get()).unwrap_or(0))
    }

    /// Validates the requests into `self.planned`.
    fn plan_requests(&mut self, requests: &[(NodeHandle, u32)]) -> Result<(), SearchError> {
        self.planned.clear();
        for (index, &(h, action)) in requests.iter().enumerate() {
            let parent = self.resolve(h)?;
            self.check_action(action)?;
            if self.node(parent).is_some_and(|n| n.terminal) {
                return Err(SearchError::TerminalNode);
            }
            match self.edge(parent, action) {
                // ADR-0106 decision 3: an action outside the parent's block
                // is refused. The commit reads this entry (#876).
                None => return Err(SearchError::IllegalAction { action }),
                Some(e) if e.child != NONE => {
                    return Err(SearchError::AlreadyExpanded { action });
                }
                Some(_) => {}
            }
            if self
                .planned
                .iter()
                .any(|p| p.parent == parent && p.action == action)
            {
                return Err(SearchError::DuplicateRequest { index });
            }
            let record = self
                .records
                .get(idx(parent))
                .ok_or(SearchError::TerminalNode)?;
            let agent = self.actor(record)?;
            // Unreachable since #876: a non-acting searcher's block is joint
            // 0 alone, so the block check above refuses any other action
            // first. Kept so that the skipped mask row in `load_scratch`
            // never depends on how that block is built.
            if agent.is_none() && action != 0 {
                return Err(SearchError::IllegalAction { action });
            }
            self.planned.push(Planned {
                parent,
                action,
                agent,
                first: None,
                block_fresh: false,
            });
        }
        Ok(())
    }

    /// Restores the planned parents into the scratch pool and checks each
    /// action against the parent's mask. Unused rows get the first
    /// parent's record; their outputs are discarded.
    fn load_scratch(&mut self) -> Result<(), SearchError> {
        let Some(first) = self.planned.first().map(|p| p.parent) else {
            return Ok(());
        };
        for (row, slot) in self.load_records.iter_mut().enumerate() {
            let parent = self.planned.get(row).map_or(first, |p| p.parent);
            if let Some(&record) = self.records.get(idx(parent)) {
                *slot = record;
            }
            self.stacks.load_from(row, idx(parent));
        }
        // `restore_all` recovers a scratch pool poisoned by an earlier
        // failed step (a contained kernel panic): every row is rewritten,
        // so nothing of the failed step survives.
        self.restore_rows()?;
        let masks = self.scratch.outputs()?.masks();
        let width = self.joint.mask_len();
        for (row, p) in self.planned.iter().enumerate() {
            // A searcher that is not acting has the single edge 0, checked
            // in the plan; its row is not read (ADR-0093 decision 4).
            let Some(agent) = p.agent else {
                continue;
            };
            let base = (row * self.agents + agent) * width;
            let legal = if masks.is_empty() {
                self.joint.is_canonical(p.action)
            } else {
                self.joint
                    .is_legal(p.action, |at| masks.get(base + at).is_some_and(|m| m.get()))
            };
            if !legal {
                return Err(SearchError::IllegalAction { action: p.action });
            }
        }
        // Unused rows repeat the first request (a legal action at the
        // parent they were loaded with), so strict checks accept them.
        self.act_buf.fill(0);
        let Some(&lead) = self.planned.first() else {
            return Ok(());
        };
        for row in 0..idx(self.batch) {
            let p = self.planned.get(row).copied().unwrap_or(lead);
            let Some(agent) = p.agent else {
                continue;
            };
            let heads = self.joint.heads();
            let at = (row * self.agents + agent) * heads;
            if let Some(a) = self.act_buf.get_mut(at..at + heads) {
                self.joint.decode(p.action, a);
            }
        }
        Ok(())
    }

    /// Expands one child per request `(parent, action)`, stepping them in
    /// one batch, and writes their handles into `out`.
    ///
    /// # Errors
    ///
    /// Any invalid request (stale handle, action out of range or illegal,
    /// terminal parent, edge already expanded, repeated edge, not one
    /// acting agent), too many requests, no free slot (strict) or nothing
    /// evictable, an exhausted counter, or a scratch pool error. On error
    /// the tree and its counters are unchanged.
    ///
    /// An action is illegal when it is not in the parent's edge block (its
    /// legal joints when the parent was created, ADR-0106 decision 3), when
    /// the mask of the parent's restored record forbids it, or, on a pool
    /// without masks, when it is not a canonical joint.
    pub fn expand(
        &mut self,
        requests: &[(NodeHandle, u32)],
        out: &mut [NodeHandle],
    ) -> Result<(), SearchError> {
        if out.len() != requests.len() {
            return Err(SearchError::OutputLength {
                expected: requests.len(),
                got: out.len(),
            });
        }
        // With an edge capacity `stage` reserves blocks and may evict, so
        // outside a call it runs under its own journal: on error the tree
        // is unchanged (ADR-0107 plan D3).
        let own = self.lists.is_some() && !self.journal.on();
        if own {
            self.begin();
        }
        if let Err(e) = self.stage(requests) {
            if own {
                self.rollback();
            }
            return Err(e);
        }
        self.commit_staged(out);
        if own {
            self.finish();
        }
        Ok(())
    }

    /// Plans and steps the children of `requests` without changing the
    /// tree: their records, terminal flags, rewards and masks wait in the
    /// staging buffers for [`Self::commit_staged`].
    pub(crate) fn stage(&mut self, requests: &[(NodeHandle, u32)]) -> Result<(), SearchError> {
        if requests.len() > idx(self.batch) {
            return Err(SearchError::BatchTooLarge {
                requests: requests.len(),
                batch: self.batch,
            });
        }
        // Every stage starts from an empty plan, so a commit never
        // replays an earlier call's children or evictions (C1).
        self.planned.clear();
        self.evict_roots.clear();
        if requests.is_empty() {
            return Ok(());
        }
        self.plan_requests(requests)?;
        let n = u64::try_from(requests.len()).unwrap_or(u64::MAX);
        self.next_alloc
            .checked_add(n)
            .ok_or(SearchError::CounterExhausted)?;
        self.plan_evictions(requests.len())?;
        self.load_scratch()?;
        self.scratch.step(ActionInput {
            discrete: &self.act_buf,
            continuous: &[],
        })?;
        let width = idx(self.actions);
        let mask_len = self.joint.mask_len();
        for row in 0..self.planned.len() {
            let id = u32::try_from(row).unwrap_or(0);
            let record = self.scratch.snapshot(id)?;
            if let Some(r) = self.child_records.get_mut(row) {
                *r = record;
            }
            if self.stacks.per > 0 {
                self.scratch
                    .snapshot_transforms(id, self.stacks.child_mut(row))?;
            }
            let outputs = self.scratch.outputs()?;
            let terminal = outputs
                .episode_terminated()
                .get(row)
                .is_some_and(|f| f.get())
                || outputs
                    .episode_truncated()
                    .get(row)
                    .is_some_and(|f| f.get());
            if let Some(t) = self.child_terminal.get_mut(row) {
                *t = terminal;
            }
            let from = row * self.agents;
            if let (Some(src), Some(dst)) = (
                outputs.rewards().get(from..from + self.agents),
                self.child_rewards.get_mut(from..from + self.agents),
            ) {
                dst.copy_from_slice(src);
            }
            // The child's legal joints: from the mask of its acting agent
            // (every canonical joint without masks or without a single
            // actor), ADR-0086.
            let actor = self.actor(&record);
            let agents = self.agents;
            if let Some(out) = self.child_masks.get_mut(row * width..(row + 1) * width) {
                Self::legal_at(
                    &self.joint,
                    &actor,
                    outputs.masks(),
                    |k| (row * agents + k) * mask_len,
                    out,
                );
            }
        }
        if self.lists.is_some() {
            self.plan_blocks()?;
        }
        Ok(())
    }

    /// Commits the staged children: the planned evictions, then one node
    /// per child, written to `out` in request order. Infallible.
    pub(crate) fn commit_staged(&mut self, out: &mut [NodeHandle]) {
        self.commit_evictions();
        let base = self.next_alloc;
        let n = u64::try_from(self.planned.len()).unwrap_or(0);
        self.next_alloc = base.saturating_add(n);
        for row in 0..self.planned.len() {
            let Some(p) = self.planned.get(row).copied() else {
                continue;
            };
            // `plan_evictions` left a free slot per planned child; without
            // one a reserved block would leak (unreachable).
            debug_assert!(!self.free.is_empty(), "a free slot per planned child");
            let Some((slot, fresh)) = self.free_pop_fresh() else {
                continue;
            };
            self.touch_node(slot);
            let record = self.child_records.get(row).copied();
            if let (Some(r), Some(record)) = (self.records.get_mut(idx(slot)), record) {
                *r = record;
            }
            self.stacks.commit(row, idx(slot));
            let (from, to) = (row * self.agents, slot_rewards(slot, self.agents));
            if let (Some(src), Some(dst)) = (
                self.child_rewards.get(from..from + self.agents),
                self.rewards.get_mut(to..to + self.agents),
            ) {
                dst.copy_from_slice(src);
            }
            let terminal = self.child_terminal.get(row).copied().unwrap_or(false);
            // The parent edge's arena entry, found once: for `parent_k` and
            // for the child write below (#849). It exists whatever the
            // environment's mask does (#876), by three facts: (1)
            // `plan_requests` refuses a request whose action has no entry in
            // the parent's block; (2) `plan_evictions_inner` (node
            // evictions) and `protect_batch` (edge evictions) protect the
            // path of every planned parent, which is enough because an
            // edge's child has that node as its parent (evict.rs header),
            // and nothing changes the tree between `stage` and this commit;
            // (3) the commit and an eviction write only the `child` field of
            // an existing entry of another node's block, and never change a
            // planned parent's `first`, `len` or joints (the arena has no
            // compaction).
            let pos = self.edge_pos(p.parent, p.action);
            debug_assert!(
                pos.is_some(),
                "a staged child's action is in its parent's block"
            );
            let parent_k = pos
                .and_then(|i| i.checked_sub(self.block_base(p.parent)))
                .and_then(|k| u32::try_from(k).ok())
                .unwrap_or(0);
            if let Some(node) = self.nodes.get_mut(idx(slot)) {
                *node = Node {
                    parent: p.parent,
                    action: p.action,
                    generation: node.generation,
                    alloc: base + u64::try_from(row).unwrap_or(0),
                    holds: 0,
                    live: true,
                    terminal,
                    len: 0,
                    evaluated: false,
                    parent_k,
                    first: NONE,
                    fresh: if self.lists.is_some() {
                        p.block_fresh
                    } else {
                        fresh
                    },
                };
            }
            // The child's block from its staged legal row, the row its
            // evaluation reads (ADR-0106 decision 1).
            if !terminal {
                let journal = if self.lists.is_some() {
                    !p.block_fresh
                } else {
                    !fresh
                };
                self.set_block(slot, Some(row), journal, p.first);
            }
            if let Some(e) = pos.and_then(|i| self.edge_at_mut(i)) {
                e.child = slot;
            }
            if let Some(h) = out.get_mut(row) {
                *h = self.handle_of(slot);
            }
        }
    }

    /// Bytes of one agent's observation (every observation leaf, in order).
    pub(crate) const fn obs_row_bytes(&self) -> usize {
        self.obs_row_bytes
    }

    /// Where the scratch rows' observations are read from.
    pub(crate) fn obs_source(&self) -> Result<ObsSource<'_>, SearchError> {
        Ok(ObsSource {
            outputs: self.scratch.outputs()?,
            rows: idx(self.batch).saturating_mul(self.agents).max(1),
            agents: self.agents,
        })
    }
}

/// The observations of the scratch pool's rows, read on demand.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ObsSource<'a> {
    outputs: &'a Outputs,
    /// Agent rows of the scratch outputs.
    rows: usize,
    agents: usize,
}

impl ObsSource<'_> {
    /// Copies the observation of `agent` at scratch row `row` into `out`
    /// (every observation leaf, in order).
    pub(crate) fn copy(&self, row: usize, agent: usize, out: &mut [u8]) {
        let mut at = 0;
        for l in 0..tessera_rl_engine::MAX_LEAVES {
            let Some(bytes) = self.outputs.observation(l) else {
                break;
            };
            let per = bytes.len() / self.rows;
            let from = (row * self.agents + agent) * per;
            if let (Some(src), Some(dst)) = (bytes.get(from..from + per), out.get_mut(at..at + per))
            {
                dst.copy_from_slice(src);
            }
            at += per;
        }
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
    /// A digest of the whole tree (records, nodes, the edges of every
    /// node's block, rewards, the free list, the root and the counter, and
    /// the privileged label when set), for tests of atomicity and of
    /// determinism. Dead edge-arena entries are not part of it
    /// (ADR-0104 decision 9).
    #[must_use]
    pub fn tree_hash(&self) -> u64 {
        let mut out = Encoder::new(HashSink::new());
        for r in &self.records {
            out.write_bytes(&r.hash().get().to_le_bytes());
        }
        // The frame stacks of every node (ADR-0078 item 7); empty without.
        out.write_bytes(&self.stacks.tree);
        for n in &self.nodes {
            for v in [n.parent, n.action, n.generation, n.holds] {
                out.write_bytes(&v.to_le_bytes());
            }
            out.write_bytes(&n.alloc.to_le_bytes());
            out.write_bytes(&[u8::from(n.live), u8::from(n.terminal)]);
            out.write_bytes(&n.len.to_le_bytes());
            out.write_bytes(&[u8::from(n.evaluated)]);
        }
        // The logical edges (ADR-0104 decision 9): each node's block, its
        // joints and their statistics in block order. Dead arena entries
        // (outside every block) are never hashed.
        for slot in 0..self.capacity {
            let (actions, edges) = self.block(slot);
            for (&a, e) in actions.iter().zip(edges) {
                for v in [a, e.child, e.visits, e.virtual_loss] {
                    out.write_bytes(&v.to_le_bytes());
                }
                out.write_bytes(&e.value.to_bits().to_le_bytes());
                out.write_bytes(&e.prior.to_bits().to_le_bytes());
            }
        }
        // The free lists of an edge capacity (ADR-0104 decision 9 as
        // amended by ADR-0107): `top`, then each current list walked from
        // its head. Absent with slot regions, so their hashes are as before.
        if let Some(l) = self.lists.as_ref() {
            out.write_bytes(&l.scalars.top.to_le_bytes());
            self.walk_lists(|len, first| {
                out.write_bytes(&u32::try_from(len).unwrap_or(NONE).to_le_bytes());
                out.write_bytes(&first.to_le_bytes());
            });
        }
        for r in &self.rewards {
            out.write_bytes(&r.to_bits().to_le_bytes());
        }
        for f in &self.free {
            out.write_bytes(&f.to_le_bytes());
        }
        out.write_bytes(&self.root.to_le_bytes());
        out.write_bytes(&self.next_alloc.to_le_bytes());
        // A privileged tree never hashes equal to a non-privileged one.
        // The label is folded in only when set, so every other hash,
        // golden values included, is unchanged.
        if self.mode == crate::determinize::RootMode::Privileged {
            out.write_bytes(b"privileged");
        }
        out.sink().digest()
    }
}

fn slot_rewards(slot: u32, agents: usize) -> usize {
    idx(slot).saturating_mul(agents)
}

/// Search never builds or reads the privileged state buffer (ADR-0079 item
/// 7.3): a scratch pool that has it is refused.
fn refuse_privileged<E: Environment, M: MaskProvider<E>>(
    scratch: &EnvPool<E, M>,
) -> Result<(), SearchError> {
    if scratch.has_privileged_state() {
        return Err(SearchError::Engine(EngineError::PrivilegedState {
            reason: "a search scratch pool never has the privileged state buffer",
        }));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/support/fragile.rs"]
mod fragile;

#[cfg(test)]
mod poison_tests {
    use super::fragile::{CountConfig, Fragile};
    use super::*;
    use core::num::NonZeroU32;
    use tessera_rl_engine::{NoMasks, PoolOptions};
    use tessera_rl_num::identity::Seed;

    /// A failed expansion poisons the scratch pool: the observation source
    /// refuses rather than read rows, and the cached size stays right.
    #[test]
    fn test_obs_source_refuses_a_poisoned_scratch_pool() {
        let mut p = EnvPool::<Fragile>::new(
            CountConfig {},
            PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
        )
        .unwrap();
        p.reset_all(Reseed::Keep).unwrap();
        let mut s = SearchPool::<Fragile, NoMasks>::new(
            CountConfig {},
            SearchOptions::new(NonZeroU32::new(8).unwrap(), NonZeroU32::new(2).unwrap()),
            &p.snapshot(0).unwrap(),
            EnvPool::new,
        )
        .unwrap();
        let bytes = s.obs_row_bytes();
        assert!(bytes > 0);
        assert!(s.obs_source().is_ok());
        let root = s.root();
        let mut out = [root; 2];
        s.expand(&[(root, 1), (root, 2)], &mut out).unwrap_err();
        assert!(matches!(
            s.obs_source(),
            Err(SearchError::Engine(EngineError::Poisoned))
        ));
        assert_eq!(s.obs_row_bytes(), bytes);
    }
}
