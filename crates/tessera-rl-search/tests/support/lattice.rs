// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Lattice`, a Go-like synthetic search environment for ADR-0104's B2 and
//! B6 (#826): one agent, `Discrete(362)`, a configurable legal count that
//! drifts linearly from `legal_start` at ply 0 to `legal_end` at the last
//! decision ply, and a game of `plies` moves. The legal set is the
//! `legal(p)` actions with the smallest hash of the state, so it changes
//! from ply to ply and is a pure function of the state and the config (a
//! restored record gives the same mask). Integer arithmetic only.

#![allow(dead_code, reason = "each test or bench binary uses part of it")]

use tessera_rl_core::io::{ActionWriter, Actions, MaskWriter, ObsWriter};
use tessera_rl_core::space::Space;
use tessera_rl_core::{
    ActionMask, AgentSlot, Environment, EpisodeEnd, InvariantViolation, NoAdaptive, ObsLeaf,
    Observation, RecordHeader, Reserved, SpaceError, StepOut, Tier, TurnStructure, Validate,
};
use tessera_rl_macros::{EnvConfig, EnvState, Observation};
use tessera_rl_num::rng::{ObsRng, StepRng};

/// The action count, a 19 x 19 board plus pass.
pub const ACTIONS: usize = 362;

#[derive(EnvConfig, Debug, Clone)]
pub struct LatticeConfig {
    /// Legal actions at ply 0.
    #[config(default = 362, range = 1..=362)]
    pub legal_start: u16,
    /// Legal actions at the last decision ply (`plies - 1`).
    #[config(default = 362, range = 1..=362)]
    pub legal_end: u16,
    /// The game length: ply `plies` is terminal.
    #[config(default = 200, range = 1..=10_000)]
    pub plies: u16,
}

#[derive(EnvState, Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct LatticeState {
    pub key: u64,
    pub ply: u16,
    pub reserved: Reserved<6>,
}

#[derive(Observation)]
pub struct LatticeObs {
    #[space(box(low = 0, high = 65535, shape = [1]))]
    ply: ObsLeaf<i32>,
}

pub struct Lattice;

/// `SplitMix64`'s finalizer. Wrapping multiplication is the hash's
/// definition (a documented use in a kernel, ADR-0008), not an overflow.
#[must_use]
pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The legal count at ply `p`: `legal_start` at ply 0 and `legal_end` at
/// ply `plies - 1`, linear in between with integer division (the terminal
/// ply counts as the last decision ply).
#[must_use]
pub fn legal_count(cfg: &LatticeConfig, p: u16) -> usize {
    let last = i64::from(cfg.plies.saturating_sub(1).max(1));
    let p = i64::from(p).min(last);
    let start = i64::from(cfg.legal_start);
    let end = i64::from(cfg.legal_end);
    // |end - start| <= 361 and p <= last <= 9999: no overflow in i64.
    let n = start + (end - start) * p / last;
    usize::try_from(n).unwrap_or(1).clamp(1, ACTIONS)
}

/// The legal actions of a state: the `legal_count` actions with the
/// smallest `mix(key ^ (a << 16) ^ ply)`, ties to the lower action, as a
/// mask of `ACTIONS` entries. No allocation: the ranking is on the stack.
#[must_use]
pub fn legal_mask(cfg: &LatticeConfig, state: &LatticeState) -> [bool; ACTIONS] {
    let mut ranked = [(0u64, 0u16); ACTIONS];
    for (a, slot) in (0u16..).zip(ranked.iter_mut()) {
        *slot = (
            mix(state.key ^ (u64::from(a) << 16) ^ u64::from(state.ply)),
            a,
        );
    }
    ranked.sort_unstable();
    let mut mask = [false; ACTIONS];
    for &(_, a) in ranked.iter().take(legal_count(cfg, state.ply)) {
        if let Some(m) = mask.get_mut(usize::from(a)) {
            *m = true;
        }
    }
    mask
}

impl Environment for Lattice {
    type State = LatticeState;
    type Config = LatticeConfig;
    type Obs = LatticeObs;
    type Action = ();
    type Header = RecordHeader<1, NoAdaptive>;

    const MAX_AGENTS: usize = 1;
    const TIER: Tier = Tier::CrossPlatform;
    const TURNS: TurnStructure = TurnStructure::Sequential;
    const PERFECT_INFORMATION: bool = true;

    fn observation_space(cfg: &LatticeConfig) -> Result<Space, SpaceError> {
        LatticeObs::space(cfg)
    }

    fn action_space(_: &LatticeConfig) -> Result<Space, SpaceError> {
        Ok(Space::Discrete { n: 362 })
    }

    fn acting(_: &LatticeConfig, _: &LatticeState, _: AgentSlot) -> bool {
        true
    }

    fn reset(_: &LatticeConfig, rng: &mut StepRng, state: &mut LatticeState) {
        *state = LatticeState {
            key: rng.next_u64(),
            ..LatticeState::default()
        };
    }

    fn step(
        cfg: &LatticeConfig,
        state: &mut LatticeState,
        actions: &Actions<'_, ()>,
        _: &mut StepRng,
        out: &mut StepOut<'_>,
    ) {
        // The engine's illegal-action policy acts before the kernel; any
        // in-range action is applied.
        let a = u64::try_from(actions.discrete(AgentSlot::FIRST, 0).unwrap_or(0)).unwrap_or(0);
        state.key = mix(state.key ^ a);
        state.ply = state.ply.saturating_add(1);
        out.set_reward(AgentSlot::FIRST, 0.0);
        if state.ply >= cfg.plies {
            out.end_episode(EpisodeEnd::Terminated);
        }
    }

    fn observe(
        _: &LatticeConfig,
        state: &LatticeState,
        _: AgentSlot,
        _: &mut ObsRng,
        out: &mut ObsWriter<'_, '_, LatticeObs>,
    ) {
        if let Some(mut leaf) = out.leaf_mut(LatticeObs::PLY) {
            leaf.set(0, i32::from(state.ply));
        }
    }
}

impl ActionMask for Lattice {
    fn action_mask(
        cfg: &LatticeConfig,
        state: &LatticeState,
        _: AgentSlot,
        out: &mut MaskWriter<'_>,
    ) {
        for (a, &legal) in legal_mask(cfg, state).iter().enumerate() {
            out.set(a, legal);
        }
    }

    fn noop(cfg: &LatticeConfig, state: &LatticeState, _: AgentSlot, out: &mut ActionWriter<'_>) {
        let first = legal_mask(cfg, state).iter().position(|&l| l).unwrap_or(0);
        out.set_discrete(0, i32::try_from(first).unwrap_or(0));
    }
}

impl Validate for Lattice {
    fn validate(cfg: &LatticeConfig, state: &LatticeState) -> Result<(), InvariantViolation> {
        if state.ply > cfg.plies {
            return Err(InvariantViolation {
                code: "ply past the game length",
            });
        }
        Ok(())
    }
}
