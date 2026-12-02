// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Heads`, a `MultiDiscrete([16, 16, 16])` synthetic search environment
//! for ADR-0104's B3 (#826): one agent, every head active and no head
//! parents, so all 4096 joints are canonical and a joint is legal when each
//! of its three head values is legal (SPEC 11.3, ADR-0086). Head `h` has
//! `legal<h>` legal values, the ones with the smallest hash of the state, so
//! the legal joints number `legal0 * legal1 * legal2`. Integer arithmetic
//! only.

#![allow(dead_code, reason = "each test or bench binary uses part of it")]

use tessera_rl_core::io::{ActionWriter, Actions, MaskWriter, ObsWriter};
use tessera_rl_core::space::Space;
use tessera_rl_core::{
    ActionMask, AgentSlot, Environment, EpisodeEnd, InvariantViolation, NoAdaptive, ObsLeaf,
    Observation, RecordHeader, Reserved, SpaceError, StepOut, Tier, TurnStructure, Validate,
};
use tessera_rl_macros::{EnvConfig, EnvState, Observation};
use tessera_rl_num::rng::{ObsRng, StepRng};

/// Values per head.
pub const VALUES: usize = 16;
/// Heads.
pub const HEADS: usize = 3;
/// Joint actions, `VALUES ^ HEADS`.
pub const JOINTS: u32 = 4096;

#[derive(EnvConfig, Debug, Clone)]
pub struct HeadsConfig {
    /// Legal values of head 0.
    #[config(default = 16, range = 1..=16)]
    pub legal0: u8,
    /// Legal values of head 1.
    #[config(default = 16, range = 1..=16)]
    pub legal1: u8,
    /// Legal values of head 2.
    #[config(default = 16, range = 1..=16)]
    pub legal2: u8,
    /// The game length: ply `plies` is terminal.
    #[config(default = 200, range = 1..=10_000)]
    pub plies: u16,
}

impl HeadsConfig {
    /// The legal values of each head.
    #[must_use]
    pub fn legal(&self) -> [usize; HEADS] {
        [self.legal0, self.legal1, self.legal2].map(usize::from)
    }
}

#[derive(EnvState, Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct HeadsState {
    pub key: u64,
    pub ply: u16,
    pub reserved: Reserved<6>,
}

#[derive(Observation)]
pub struct HeadsObs {
    #[space(box(low = 0, high = 65535, shape = [1]))]
    ply: ObsLeaf<i32>,
}

pub struct Heads;

/// `SplitMix64`'s finalizer. Wrapping multiplication is the hash's
/// definition (a documented use in a kernel, ADR-0008), not an overflow.
#[must_use]
pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The legal values of each head: per head `h`, the `legal[h]` values with
/// the smallest `mix(key ^ (h << 8) ^ v)`, ties to the lower value. The
/// rows are in mask order: head 0's 16 entries, then head 1's, then head
/// 2's.
#[must_use]
pub fn head_rows(cfg: &HeadsConfig, state: &HeadsState) -> [[bool; VALUES]; HEADS] {
    let mut rows = [[false; VALUES]; HEADS];
    for ((h, row), legal) in (0u64..).zip(rows.iter_mut()).zip(cfg.legal()) {
        let mut ranked = [(0u64, 0u8); VALUES];
        for (v, slot) in (0u8..).zip(ranked.iter_mut()) {
            *slot = (mix(state.key ^ (h << 8) ^ u64::from(v)), v);
        }
        ranked.sort_unstable();
        for &(_, v) in ranked.iter().take(legal) {
            if let Some(m) = row.get_mut(usize::from(v)) {
                *m = true;
            }
        }
    }
    rows
}

/// The joint index of head values, head 0 most significant.
#[must_use]
pub fn joint(values: [u32; HEADS]) -> u32 {
    values.iter().fold(0u32, |j, &v| j * 16 + v.min(15))
}

/// Whether joint `j` is legal: each of its head values is.
#[must_use]
pub fn joint_legal(rows: &[[bool; VALUES]; HEADS], j: u32) -> bool {
    let values = [j / 256 % 16, j / 16 % 16, j % 16];
    rows.iter()
        .zip(values)
        .all(|(row, v)| usize::try_from(v).ok().and_then(|v| row.get(v)).copied() == Some(true))
}

impl Environment for Heads {
    type State = HeadsState;
    type Config = HeadsConfig;
    type Obs = HeadsObs;
    type Action = ();
    type Header = RecordHeader<1, NoAdaptive>;

    const MAX_AGENTS: usize = 1;
    const TIER: Tier = Tier::CrossPlatform;
    const TURNS: TurnStructure = TurnStructure::Sequential;
    const PERFECT_INFORMATION: bool = true;

    fn observation_space(cfg: &HeadsConfig) -> Result<Space, SpaceError> {
        HeadsObs::space(cfg)
    }

    fn action_space(_: &HeadsConfig) -> Result<Space, SpaceError> {
        Ok(Space::MultiDiscrete {
            nvec: vec![16, 16, 16],
        })
    }

    fn acting(_: &HeadsConfig, _: &HeadsState, _: AgentSlot) -> bool {
        true
    }

    fn reset(_: &HeadsConfig, rng: &mut StepRng, state: &mut HeadsState) {
        *state = HeadsState {
            key: rng.next_u64(),
            ..HeadsState::default()
        };
    }

    fn step(
        cfg: &HeadsConfig,
        state: &mut HeadsState,
        actions: &Actions<'_, ()>,
        _: &mut StepRng,
        out: &mut StepOut<'_>,
    ) {
        // The engine's illegal-action policy acts before the kernel; any
        // in-range joint is applied.
        let head = |h: usize| {
            u32::try_from(actions.discrete(AgentSlot::FIRST, h).unwrap_or(0)).unwrap_or(0)
        };
        let j = joint([head(0), head(1), head(2)]);
        state.key = mix(state.key ^ u64::from(j));
        state.ply = state.ply.saturating_add(1);
        out.set_reward(AgentSlot::FIRST, 0.0);
        if state.ply >= cfg.plies {
            out.end_episode(EpisodeEnd::Terminated);
        }
    }

    fn observe(
        _: &HeadsConfig,
        state: &HeadsState,
        _: AgentSlot,
        _: &mut ObsRng,
        out: &mut ObsWriter<'_, '_, HeadsObs>,
    ) {
        if let Some(mut leaf) = out.leaf_mut(HeadsObs::PLY) {
            leaf.set(0, i32::from(state.ply));
        }
    }
}

impl ActionMask for Heads {
    fn action_mask(cfg: &HeadsConfig, state: &HeadsState, _: AgentSlot, out: &mut MaskWriter<'_>) {
        for (k, &legal) in head_rows(cfg, state).iter().flatten().enumerate() {
            out.set(k, legal);
        }
    }

    fn noop(cfg: &HeadsConfig, state: &HeadsState, _: AgentSlot, out: &mut ActionWriter<'_>) {
        for (h, row) in head_rows(cfg, state).iter().enumerate() {
            let first = row.iter().position(|&l| l).unwrap_or(0);
            out.set_discrete(h, i32::try_from(first).unwrap_or(0));
        }
    }
}

impl Validate for Heads {
    fn validate(cfg: &HeadsConfig, state: &HeadsState) -> Result<(), InvariantViolation> {
        if state.ply > cfg.plies {
            return Err(InvariantViolation {
                code: "ply past the game length",
            });
        }
        Ok(())
    }
}
