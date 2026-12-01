// SPDX-License-Identifier: MIT OR Apache-2.0

//! A mixed `Dict` action space (#820): per agent, a `Discrete(3)`, a
//! two-element `f32` box and a `MultiBinary(2)`, in a pool without masks
//! and in a masked one (masks over the discrete heads only). The engine
//! takes both as they are: values arrive per head in space order (discrete
//! heads `[move, flag 0, flag 1]`, continuous heads `[aim 0, aim 1]`), every
//! head is validated at the boundary, and with masks an illegal discrete
//! value falls back to the no-op, continuous heads included. The Python
//! bindings rely on this (`tessera-rl-py`, `action_heads`).

use core::num::NonZeroU32;

use tessera_rl_core::io::{ActionWriter, Actions, MaskWriter, ObsWriter};
use tessera_rl_core::space::{BoxBounds, DType, Space};
use tessera_rl_core::{
    ActionMask, AgentSlot, Environment, InvariantViolation, NoAdaptive, ObsLeaf, Observation,
    RecordHeader, SpaceError, StepOut, Tier, Validate,
};
use tessera_rl_engine::{
    ActionInput, EngineError, EnvPool, MaskProvider, Masked, PoolOptions, Reseed,
};
use tessera_rl_macros::{EnvConfig, EnvState, Observation};
use tessera_rl_num::identity::Seed;
use tessera_rl_num::rng::{ObsRng, StepRng};

/// Discrete heads per agent: `move`, then the two flags.
const DH: usize = 3;
/// Continuous heads per agent: the two `aim` elements.
const CH: usize = 2;
/// Instances.
const N: usize = 2;
/// Agent slots.
const A: usize = 2;

const SLOTS: [AgentSlot; A] = [
    AgentSlot::FIRST,
    match AgentSlot::new(1, 2) {
        Some(slot) => slot,
        None => AgentSlot::FIRST,
    },
];

#[derive(EnvState, Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
struct Echo {
    aim: [[f32; CH]; A],
    heads: [[i32; DH]; A],
}

#[derive(EnvConfig, Debug, Clone)]
struct EchoConfig {}

#[derive(Observation)]
struct EchoObs {
    #[space(box(low = -1.0, high = 1.0, dtype = f32, shape = [2]))]
    aim: ObsLeaf<f32>,
    #[space(box(low = 0, high = 2, shape = [3]))]
    heads: ObsLeaf<i32>,
}

/// Each agent observes the last action it was given.
struct DictMixed;

impl Environment for DictMixed {
    type State = Echo;
    type Config = EchoConfig;
    type Obs = EchoObs;
    type Action = ();
    type Header = RecordHeader<2, NoAdaptive>;

    const MAX_AGENTS: usize = A;
    const TIER: Tier = Tier::CrossPlatform;

    fn observation_space(cfg: &EchoConfig) -> Result<Space, SpaceError> {
        EchoObs::space(cfg)
    }

    fn action_space(_: &EchoConfig) -> Result<Space, SpaceError> {
        Ok(Space::Dict(vec![
            ("move".to_owned(), Space::Discrete { n: 3 }),
            (
                "aim".to_owned(),
                Space::Box {
                    shape: vec![2],
                    dtype: DType::F32,
                    bounds: BoxBounds::Float {
                        low: vec![-1.0],
                        high: vec![1.0],
                    },
                },
            ),
            ("flags".to_owned(), Space::MultiBinary { shape: vec![2] }),
        ]))
    }

    fn reset(_: &EchoConfig, _: &mut StepRng, state: &mut Echo) {
        *state = Echo::default();
    }

    fn step(
        _: &EchoConfig,
        state: &mut Echo,
        actions: &Actions<'_, ()>,
        _: &mut StepRng,
        _: &mut StepOut<'_>,
    ) {
        for (slot, (aim, heads)) in SLOTS
            .iter()
            .zip(state.aim.iter_mut().zip(state.heads.iter_mut()))
        {
            for (head, value) in aim.iter_mut().enumerate() {
                *value = actions.continuous(*slot, head).unwrap_or(0.0);
            }
            for (head, value) in heads.iter_mut().enumerate() {
                *value = actions.discrete(*slot, head).unwrap_or(0);
            }
        }
    }

    fn observe(
        _: &EchoConfig,
        state: &Echo,
        agent: AgentSlot,
        _: &mut ObsRng,
        out: &mut ObsWriter<'_, '_, EchoObs>,
    ) {
        if let (Some(values), Some(mut leaf)) =
            (state.aim.get(agent.index()), out.leaf_mut(EchoObs::AIM))
        {
            for (i, &v) in values.iter().enumerate() {
                leaf.set(i, v);
            }
        }
        if let (Some(values), Some(mut leaf)) =
            (state.heads.get(agent.index()), out.leaf_mut(EchoObs::HEADS))
        {
            for (i, &v) in values.iter().enumerate() {
                leaf.set(i, v);
            }
        }
    }
}

impl ActionMask for DictMixed {
    /// `move` 2 is illegal; every other choice is legal. The mask row holds
    /// the discrete heads only: `move` (3), then each flag (2).
    fn action_mask(_: &EchoConfig, _: &Echo, _: AgentSlot, out: &mut MaskWriter<'_>) {
        for k in 0..DH + 2 * 2 {
            out.set(k, k != 2);
        }
    }

    /// The no-op aims at `[0.25, -0.25]` with every discrete head 0.
    fn noop(_: &EchoConfig, _: &Echo, _: AgentSlot, out: &mut ActionWriter<'_>) {
        out.set_continuous(0, 0.25);
        out.set_continuous(1, -0.25);
    }
}

impl Validate for DictMixed {
    fn validate(_: &EchoConfig, _: &Echo) -> Result<(), InvariantViolation> {
        Ok(())
    }
}

fn options() -> PoolOptions {
    PoolOptions::new(NonZeroU32::MIN.saturating_add(1), Seed::new(3))
}

/// Every agent's echoed `(aim, discrete heads)` after one step, row-major
/// `[N, A, heads]`.
type Echoed = (Vec<u32>, Vec<i32>);

fn step<M: MaskProvider<DictMixed>>(
    pool: &mut EnvPool<DictMixed, M>,
    discrete: &[i32],
    continuous: &[f32],
) -> Result<Echoed, EngineError> {
    let out = pool.step(ActionInput {
        discrete,
        continuous,
    })?;
    let words = |leaf: usize| -> Vec<[u8; 4]> {
        out.observation(leaf)
            .map(|bytes| bytes.as_chunks::<4>().0.to_vec())
            .unwrap_or_default()
    };
    let aim = words(0)
        .into_iter()
        .map(|w| f32::from_le_bytes(w).to_bits())
        .collect();
    let heads = words(1).into_iter().map(i32::from_le_bytes).collect();
    Ok((aim, heads))
}

/// Distinct legal values for every instance `i` and agent `a`: `move` is
/// `(i + a) % 2` (never the masked 2), flags `[a, 1 - a]`, aim
/// `[i / 4 - a / 2, a / 8 - i / 4]`.
fn legal() -> (Vec<i32>, Vec<f32>) {
    let mut discrete = Vec::new();
    let mut continuous = Vec::new();
    for i in 0..u8::try_from(N).unwrap_or(0) {
        for a in 0..u8::try_from(A).unwrap_or(0) {
            let (ii, ai) = (i32::from(i), i32::from(a));
            discrete.extend([(ii + ai) % 2, ai, 1 - ai]);
            let (fi, fa) = (f32::from(i), f32::from(a));
            continuous.extend([fi / 4.0 - fa / 2.0, fa / 8.0 - fi / 4.0]);
        }
    }
    (discrete, continuous)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn test_mixed_dict_pool_without_masks_echoes_every_head_in_space_order() {
    let mut pool = EnvPool::<DictMixed>::new(EchoConfig {}, options()).unwrap();
    pool.reset_all(Reseed::Keep).unwrap();
    let (discrete, continuous) = legal();
    let (aim, heads) = step(&mut pool, &discrete, &continuous).unwrap();
    assert_eq!(heads, discrete);
    assert_eq!(aim, bits(&continuous));
}

#[test]
fn test_mixed_dict_pool_refuses_each_head_kind_out_of_range() {
    let mut pool = EnvPool::<DictMixed>::new(EchoConfig {}, options()).unwrap();
    pool.reset_all(Reseed::Keep).unwrap();
    let (discrete, continuous) = legal();
    // `move` 3, then flag 0 at 2: both discrete heads, each refused.
    for (index, value) in [(0, 3), (1, 2)] {
        let mut bad = discrete.clone();
        bad[index] = value;
        let refused = step(&mut pool, &bad, &continuous);
        assert!(
            matches!(refused, Err(EngineError::DiscreteOutOfRange { .. })),
            "{refused:?}"
        );
    }
    for value in [1.5, f32::NAN, f32::INFINITY] {
        let mut bad = continuous.clone();
        bad[1] = value;
        let refused = step(&mut pool, &discrete, &bad);
        assert!(
            matches!(refused, Err(EngineError::ContinuousOutOfRange { .. })),
            "{refused:?}"
        );
    }
    let short = step(&mut pool, &discrete, &continuous[1..]);
    assert!(
        matches!(short, Err(EngineError::ActionLength { .. })),
        "{short:?}"
    );
    // Nothing was mutated by the refusals: the next legal step echoes.
    let (aim, heads) = step(&mut pool, &discrete, &continuous).unwrap();
    assert_eq!((aim, heads), (bits(&continuous), discrete));
}

#[test]
fn test_mixed_dict_pool_with_masks_lays_out_the_discrete_heads_only() {
    let mut pool = EnvPool::<DictMixed, Masked>::with_masks(EchoConfig {}, options()).unwrap();
    let shapes: Vec<(usize, usize)> = (0..DH)
        .map(|h| {
            let s = pool.mask_head_shape(h).unwrap();
            assert_eq!(s.parent_sizes, [None, None]);
            (s.offset, s.size)
        })
        .collect();
    assert_eq!(shapes, [(0, 3), (3, 2), (5, 2)]);
    assert!(pool.mask_head_shape(DH).is_none());
    let out = pool.reset_all(Reseed::Keep).unwrap();
    assert_eq!(out.masks().len(), N * A * (DH + 2 * 2));
}

#[test]
fn test_mixed_dict_pool_with_masks_echoes_legal_and_falls_back_whole_rows() {
    let mut pool = EnvPool::<DictMixed, Masked>::with_masks(EchoConfig {}, options()).unwrap();
    pool.reset_all(Reseed::Keep).unwrap();
    let (discrete, continuous) = legal();
    let (aim, heads) = step(&mut pool, &discrete, &continuous).unwrap();
    assert_eq!((aim, heads), (bits(&continuous), discrete.clone()));
    // Instance 1, agent 0 moves 2, which its mask forbids: its row falls
    // back to the no-op (discrete heads 0, aim [0.25, -0.25]); every other
    // row is echoed as given. Under `debug-checks` the call is refused.
    let mut illegal = discrete.clone();
    let row = A;
    illegal[row * DH] = 2;
    let stepped = step(&mut pool, &illegal, &continuous);
    if cfg!(feature = "debug-checks") {
        // Strict checks (SPEC 5.5): the call is refused instead.
        assert!(
            matches!(stepped, Err(EngineError::IllegalAction { .. })),
            "{stepped:?}"
        );
        return;
    }
    let (aim, heads) = stepped.unwrap();
    let mut want_heads = discrete;
    want_heads[row * DH..(row + 1) * DH].copy_from_slice(&[0, 0, 0]);
    let mut want_aim = continuous;
    want_aim[row * CH..(row + 1) * CH].copy_from_slice(&[0.25, -0.25]);
    assert_eq!(heads, want_heads);
    assert_eq!(aim, bits(&want_aim));
}
