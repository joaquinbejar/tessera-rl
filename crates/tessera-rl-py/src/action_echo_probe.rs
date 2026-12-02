// SPDX-License-Identifier: MIT OR Apache-2.0

//! A test environment for every action head kind (#820, `make
//! py-test-hooks`): two agent slots, and an action space chosen by the
//! config: a three-element `f32` box, a `Dict` or `Tuple` of a
//! `Discrete(3)`, a two-element `f32` box and a `MultiBinary(2)`, or a
//! one-element `f32` box. Each agent observes the last action it was given,
//! its continuous values in the `continuous` leaf and its discrete values
//! in the `discrete` leaf (zeros before the first step and past the
//! agent's heads), so a test reads every head back bit exactly. It exists
//! to test the Python action paths without a real environment of each
//! kind.

use tessera_rl_core::io::{Actions, ObsWriter};
use tessera_rl_core::space::{BoxBounds, DType, Space};
use tessera_rl_core::{
    AgentSlot, Environment, EpisodeEnd, HeaderView, InvariantViolation, LeafId, NoAdaptive,
    Observation, RecordHeader, SpaceError, StepOut, Tier, Validate,
};
use tessera_rl_macros::{EnvConfig, EnvState};
use tessera_rl_num::rng::{ObsRng, StepRng};

use crate::split::common::AGENTS;

/// Most continuous heads of an agent over the four spaces.
const CONTINUOUS_LEN: u32 = 3;
/// Room for the discrete heads of an agent over the four spaces (3 used).
const DISCRETE_LEN: u32 = 4;
const CONTINUOUS: usize = CONTINUOUS_LEN as usize;
const DISCRETE: usize = DISCRETE_LEN as usize;

/// The probe's configuration.
#[derive(EnvConfig, Debug, Clone)]
pub(crate) struct EchoConfig {
    /// The action space: 0 a `Box` of three `f32`, 1 a mixed `Dict`, 2 the
    /// same leaves as a `Tuple`, 3 a `Box` of one `f32` in `[-1, 1]`.
    #[config(default = 0, range = 0..=3)]
    pub space: u32,
    /// Agent slots alive at each reset.
    #[config(default = 2, range = 1..=2)]
    pub agents: u32,
    /// Steps per episode.
    #[config(default = 5, range = 1..=1000)]
    pub length: u32,
}

/// The last action of each agent slot. 24 + 32 + 4 bytes, alignment 4: no
/// padding.
#[derive(EnvState, Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub(crate) struct EchoState {
    /// Continuous values per slot, in head order.
    pub continuous: [[f32; CONTINUOUS]; 2],
    /// Discrete values per slot, in head order.
    pub discrete: [[i32; DISCRETE]; 2],
    /// Steps in this episode.
    pub steps: u32,
}

/// The echo of an agent's last action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct EchoObs;

impl EchoObs {
    /// The continuous values, `f32 [3]`.
    const CONTINUOUS: LeafId<f32> = LeafId::new(0);
    /// The discrete values, `i32 [4]`.
    const DISCRETE: LeafId<i32> = LeafId::new(1);
}

impl Observation<EchoConfig> for EchoObs {
    const LEAVES: usize = 2;

    fn space(_: &EchoConfig) -> Result<Space, SpaceError> {
        Ok(Space::Dict(vec![
            (
                "continuous".to_owned(),
                Space::Box {
                    shape: vec![CONTINUOUS_LEN],
                    dtype: DType::F32,
                    bounds: BoxBounds::Float {
                        low: vec![-4.0],
                        high: vec![4.0],
                    },
                },
            ),
            (
                "discrete".to_owned(),
                Space::Box {
                    shape: vec![DISCRETE_LEN],
                    dtype: DType::I32,
                    bounds: BoxBounds::Int {
                        low: vec![0],
                        high: vec![2],
                    },
                },
            ),
        ]))
    }
}

/// `Discrete(3)`, a two-element box in `[-1, 1]` and `MultiBinary(2)`.
fn mixed_leaves() -> Vec<Space> {
    vec![
        Space::Discrete { n: 3 },
        Space::Box {
            shape: vec![2],
            dtype: DType::F32,
            bounds: BoxBounds::Float {
                low: vec![-1.0],
                high: vec![1.0],
            },
        },
        Space::MultiBinary { shape: vec![2] },
    ]
}

pub(crate) struct ActionEchoProbe;

impl Environment for ActionEchoProbe {
    type State = EchoState;
    type Config = EchoConfig;
    type Obs = EchoObs;
    type Action = ();
    type Header = RecordHeader<2, NoAdaptive>;

    const MAX_AGENTS: usize = 2;
    const TIER: Tier = Tier::CrossPlatform;

    fn observation_space(cfg: &EchoConfig) -> Result<Space, SpaceError> {
        EchoObs::space(cfg)
    }

    fn action_space(cfg: &EchoConfig) -> Result<Space, SpaceError> {
        Ok(match cfg.space {
            0 => Space::Box {
                shape: vec![CONTINUOUS_LEN],
                dtype: DType::F32,
                bounds: BoxBounds::Float {
                    low: vec![-1.0, 0.0, -2.0],
                    high: vec![1.0, 4.0, 2.0],
                },
            },
            1 => Space::Dict(
                ["move", "aim", "flags"]
                    .into_iter()
                    .map(str::to_owned)
                    .zip(mixed_leaves())
                    .collect(),
            ),
            2 => Space::Tuple(mixed_leaves()),
            _ => Space::Box {
                shape: vec![1],
                dtype: DType::F32,
                bounds: BoxBounds::Float {
                    low: vec![-1.0],
                    high: vec![1.0],
                },
            },
        })
    }

    fn initial_agents(cfg: &EchoConfig) -> usize {
        usize::try_from(cfg.agents).unwrap_or(1)
    }

    fn reset(_: &EchoConfig, _: &mut StepRng, state: &mut EchoState) {
        *state = EchoState::default();
    }

    fn step(
        cfg: &EchoConfig,
        state: &mut EchoState,
        actions: &Actions<'_, ()>,
        _: &mut StepRng,
        out: &mut StepOut<'_>,
    ) {
        // Rows of slots that are not required are stored as zero (SPEC 5.4).
        for (slot, (continuous, discrete)) in AGENTS
            .iter()
            .zip(state.continuous.iter_mut().zip(state.discrete.iter_mut()))
        {
            for (head, value) in continuous.iter_mut().enumerate() {
                *value = actions.continuous(*slot, head).unwrap_or(0.0);
            }
            for (head, value) in discrete.iter_mut().enumerate() {
                *value = actions.discrete(*slot, head).unwrap_or(0);
            }
        }
        state.steps += 1;
        if state.steps >= cfg.length {
            out.end_episode(EpisodeEnd::Truncated);
        }
    }

    fn observe(
        _: &EchoConfig,
        state: &EchoState,
        agent: AgentSlot,
        _: &mut ObsRng,
        out: &mut ObsWriter<'_, '_, EchoObs>,
    ) {
        if let (Some(values), Some(mut leaf)) = (
            state.continuous.get(agent.index()),
            out.leaf_mut(EchoObs::CONTINUOUS),
        ) {
            for (i, &v) in values.iter().enumerate() {
                leaf.set(i, v);
            }
        }
        if let (Some(values), Some(mut leaf)) = (
            state.discrete.get(agent.index()),
            out.leaf_mut(EchoObs::DISCRETE),
        ) {
            for (i, &v) in values.iter().enumerate() {
                leaf.set(i, v);
            }
        }
    }
}

impl tessera_rl_core::Persist for ActionEchoProbe {
    const ENV_ID: &'static str = "tessera/ActionEchoProbe-v1";
    const ENV_VERSION: u32 = 1;
}

impl Validate for ActionEchoProbe {
    fn validate(_: &EchoConfig, _: &EchoState) -> Result<(), InvariantViolation> {
        Ok(())
    }

    fn validate_record(
        _: &EchoConfig,
        _: &HeaderView<'_>,
        _: &EchoState,
    ) -> Result<(), InvariantViolation> {
        Ok(())
    }
}
