// SPDX-License-Identifier: MIT OR Apache-2.0

//! `expand` judges a request by the parent's edge block, the tree's own
//! record of the legal joints, for slot regions and for an edge capacity
//! (ADR-0106 decision 3, #876). The fixture breaks the mask contract on
//! purpose: its mask reads a process-global mode, so the same state can
//! give two different masks.

#![expect(
    clippy::expect_used,
    reason = "test helpers: a failure is the assertion"
)]

use core::num::NonZeroU32;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use tessera_rl_core::io::{ActionWriter, Actions, MaskWriter, ObsWriter};
use tessera_rl_core::space::Space;
use tessera_rl_core::{
    ActionMask, AgentSlot, Environment, NoAdaptive, ObsLeaf, Observation, RecordHeader, SpaceError,
    StepOut, Tier, TurnStructure,
};
use tessera_rl_engine::{EnvPool, Masked, PoolOptions, Reseed};
use tessera_rl_macros::{EnvConfig, EnvState, Observation};
use tessera_rl_num::identity::Seed;
use tessera_rl_num::rng::{ObsRng, StepRng};
use tessera_rl_search::{NodeHandle, SearchError, SearchOptions, SearchPool};

/// The mask mode: [`NARROW`] by default.
static MODE: AtomicU8 = AtomicU8::new(NARROW);

/// Actions 0 and 1 are legal.
const NARROW: u8 = 0;
/// Actions 0, 1 and 2 are legal.
const WIDE: u8 = 1;
/// Action 0 alone is legal.
const ONLY_ZERO: u8 = 2;

/// Serializes the tests of this file: `MODE` is process-global.
static SERIAL: Mutex<()> = Mutex::new(());

/// Holds the lock and a mode; dropping it restores [`NARROW`] before the
/// lock is released (fields drop in declaration order).
struct ModeGuard {
    _restore: Restore,
    _serial: std::sync::MutexGuard<'static, ()>,
}

struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        MODE.store(NARROW, Ordering::Relaxed);
    }
}

impl ModeGuard {
    fn lock() -> Self {
        let serial = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        MODE.store(NARROW, Ordering::Relaxed);
        Self {
            _restore: Restore,
            _serial: serial,
        }
    }

    #[expect(
        clippy::unused_self,
        reason = "the receiver proves the lock is held and the mode is restored"
    )]
    fn set(&self, mode: u8) {
        MODE.store(mode, Ordering::Relaxed);
    }
}

#[derive(EnvState, Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
struct Count {
    total: u32,
    steps: u32,
}

#[derive(EnvConfig, Debug, Clone)]
struct DriftConfig {}

#[derive(Observation)]
struct CountObs {
    #[space(box(low = 0, high = 1000, shape = [1]))]
    total: ObsLeaf<i32>,
}

/// One agent adds 0, 1 or 2; the game never ends. Its mask depends on
/// `MODE`, not only on the state: it breaks the mask contract on purpose.
struct Drift;

impl Environment for Drift {
    type State = Count;
    type Config = DriftConfig;
    type Obs = CountObs;
    type Action = ();
    type Header = RecordHeader<1, NoAdaptive>;

    const MAX_AGENTS: usize = 1;
    const TIER: Tier = Tier::CrossPlatform;
    const TURNS: TurnStructure = TurnStructure::Sequential;

    fn observation_space(cfg: &DriftConfig) -> Result<Space, SpaceError> {
        CountObs::space(cfg)
    }

    fn action_space(_: &DriftConfig) -> Result<Space, SpaceError> {
        Ok(Space::Discrete { n: 3 })
    }

    fn acting(_: &DriftConfig, _: &Count, _: AgentSlot) -> bool {
        true
    }

    fn reset(_: &DriftConfig, _: &mut StepRng, state: &mut Count) {
        *state = Count::default();
    }

    fn step(
        _: &DriftConfig,
        state: &mut Count,
        actions: &Actions<'_, ()>,
        _: &mut StepRng,
        _: &mut StepOut<'_>,
    ) {
        let a = actions.discrete(AgentSlot::FIRST, 0).unwrap_or(0);
        state.total = state.total.saturating_add(u32::try_from(a).unwrap_or(0));
        state.steps = state.steps.saturating_add(1);
    }

    fn observe(
        _: &DriftConfig,
        state: &Count,
        _: AgentSlot,
        _: &mut ObsRng,
        out: &mut ObsWriter<'_, '_, CountObs>,
    ) {
        if let Some(mut leaf) = out.leaf_mut(CountObs::TOTAL) {
            leaf.set(0, i32::try_from(state.total % 1000).unwrap_or(0));
        }
    }
}

impl ActionMask for Drift {
    fn action_mask(_: &DriftConfig, _: &Count, _: AgentSlot, out: &mut MaskWriter<'_>) {
        let mode = MODE.load(Ordering::Relaxed);
        out.set(0, true);
        out.set(1, mode != ONLY_ZERO);
        out.set(2, mode == WIDE);
    }

    fn noop(_: &DriftConfig, _: &Count, _: AgentSlot, out: &mut ActionWriter<'_>) {
        out.set_discrete(0, 0);
    }
}

impl tessera_rl_core::Validate for Drift {
    fn validate(_: &DriftConfig, _: &Count) -> Result<(), tessera_rl_core::InvariantViolation> {
        Ok(())
    }
}

/// A pool of 16 slots, batch 2; with `lists`, an edge capacity of 3
/// entries per slot.
fn pool(lists: bool) -> SearchPool<Drift, Masked> {
    let mut p = EnvPool::<Drift>::new(
        DriftConfig {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .expect("pool");
    p.reset_all(Reseed::Keep).expect("reset");
    let mut o = SearchOptions::new(
        NonZeroU32::new(16).expect("capacity"),
        NonZeroU32::new(2).expect("batch"),
    );
    if lists {
        o.edge_capacity = NonZeroU32::new(16 * 3);
    }
    SearchPool::new(
        DriftConfig {},
        o,
        &p.snapshot(0).expect("snapshot"),
        EnvPool::with_masks,
    )
    .expect("search pool")
}

/// A child of the root made under [`NARROW`]: its block is `[0, 1]`.
fn narrow_child(s: &mut SearchPool<Drift, Masked>) -> NodeHandle {
    let root = s.root();
    let mut out = [root];
    s.expand(&[(root, 0)], &mut out).expect("expand the root");
    out.first().copied().expect("one handle")
}

#[test]
fn test_mask_contract_action_outside_block_is_illegal_and_tree_unchanged() {
    for lists in [false, true] {
        let guard = ModeGuard::lock();
        let mut s = pool(lists);
        let c = narrow_child(&mut s);
        // The restored child's mask now allows 2; its block does not.
        guard.set(WIDE);
        let before = s.tree_hash();
        let mut out = [c];
        assert_eq!(
            s.expand(&[(c, 2)], &mut out).expect_err("refused"),
            SearchError::IllegalAction { action: 2 },
            "lists {lists}"
        );
        assert_eq!(s.tree_hash(), before, "lists {lists}");
        assert_eq!(s.child(c, 2).expect("child"), None, "lists {lists}");
        // A valid request beside it is not applied either.
        let mut two = [c, c];
        assert_eq!(
            s.expand(&[(c, 1), (c, 2)], &mut two).expect_err("refused"),
            SearchError::IllegalAction { action: 2 },
            "lists {lists}"
        );
        assert_eq!(s.tree_hash(), before, "lists {lists}");
        // The root's block (from `compute_root_legal`) is the same: it was
        // built under NARROW.
        let root = s.root();
        let mut at_root = [root];
        assert_eq!(
            s.expand(&[(root, 2)], &mut at_root).expect_err("refused"),
            SearchError::IllegalAction { action: 2 },
            "lists {lists}"
        );
        assert_eq!(s.tree_hash(), before, "lists {lists}");
        // The block's actions still expand.
        s.expand(&[(c, 1)], &mut out).expect("in the block");
        assert_eq!(s.child(c, 1).expect("child"), out.first().copied());
    }
}

#[test]
fn test_mask_contract_block_action_illegal_by_restored_mask_is_illegal_and_tree_unchanged() {
    for lists in [false, true] {
        let guard = ModeGuard::lock();
        let mut s = pool(lists);
        let c = narrow_child(&mut s);
        // Action 1 is in the block; the restored child's mask forbids it.
        guard.set(ONLY_ZERO);
        let before = s.tree_hash();
        let mut out = [c];
        assert_eq!(
            s.expand(&[(c, 1)], &mut out).expect_err("refused"),
            SearchError::IllegalAction { action: 1 },
            "lists {lists}"
        );
        assert_eq!(s.tree_hash(), before, "lists {lists}");
        assert_eq!(s.child(c, 1).expect("child"), None, "lists {lists}");
    }
}
