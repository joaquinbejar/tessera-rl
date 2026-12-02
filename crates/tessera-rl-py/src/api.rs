// SPDX-License-Identifier: MIT OR Apache-2.0

//! The implementation of every Python-visible operation, over `ffi::capi`
//! (ADR-0041 callouts). Arguments are read only from exact built-in types;
//! the Python layer converts anything else before calling.

use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;

use std::sync::Arc;

use tessera_rl_engine::{ActionInput, EngineError};

use crate::action_heads::ActionNode;
use crate::batched::{AsyncOps, BatchOutputs};
use crate::env::{BindError, Bound, Owned, PoolArgs, PoolOps, ResetSeed, TagFields};
use crate::errors::{Kind, error, to_py};
use crate::ffi::capi::{self, CResult, Gil, Mine, Raised, Ref};
use crate::ffi::inner::Inner;
use crate::ffi::snapshot_type;
use crate::ffi::view_type::{Track, new_view, view_of};
use crate::policy::policy_spec;
use crate::split::{HalfOutput, Polled, SplitOps};
use crate::view::{ViewSet, ViewSpec};

/// Keyword arguments, as exact `(str, value)` pairs.
pub(crate) struct Kwargs<'py>(Vec<(String, Mine<'py>)>);

impl<'py> Kwargs<'py> {
    pub(crate) fn parse(g: Gil<'py>, kwargs: Option<Ref<'_>>) -> CResult<Self> {
        Ok(Self(match kwargs {
            Some(d) => capi::dict_items(g, d, "keyword arguments")?,
            None => Vec::new(),
        }))
    }

    /// The value of `key`, absent or `None` as `None`.
    pub(crate) fn get(&self, key: &str) -> Option<Ref<'_>> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_ref())
            .filter(|v| !v.is_none())
    }

    pub(crate) fn check(&self, g: Gil, allowed: &[&[&str]]) -> CResult<()> {
        for (key, _) in &self.0 {
            if !allowed.iter().any(|set| set.contains(&key.as_str())) {
                return Err(error(
                    g,
                    Kind::Argument,
                    format!("unexpected argument {key:?}"),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn u32(&self, g: Gil, key: &str) -> CResult<Option<u32>> {
        self.get(key).map(|v| capi::to_u32(g, v, key)).transpose()
    }

    pub(crate) fn i32(&self, g: Gil, key: &str) -> CResult<Option<i32>> {
        self.get(key)
            .map(|v| {
                let x = capi::to_i64(g, v, key)?;
                i32::try_from(x).map_err(|_| capi::out_of_range(g, key))
            })
            .transpose()
    }

    pub(crate) fn bool(&self, g: Gil, key: &str) -> CResult<Option<bool>> {
        self.get(key).map(|v| capi::to_bool(g, v, key)).transpose()
    }

    pub(crate) fn i64(&self, g: Gil, key: &str) -> CResult<Option<i64>> {
        self.get(key).map(|v| capi::to_i64(g, v, key)).transpose()
    }

    pub(crate) fn u64(&self, g: Gil, key: &str) -> CResult<Option<u64>> {
        self.get(key).map(|v| capi::to_u64(g, v, key)).transpose()
    }

    pub(crate) fn string(&self, g: Gil, key: &str) -> CResult<Option<String>> {
        self.get(key)
            .map(|v| capi::to_string(g, v, key))
            .transpose()
    }

    pub(crate) fn f64(&self, g: Gil, key: &str) -> CResult<Option<f64>> {
        self.get(key).map(|v| capi::to_f64(g, v, key)).transpose()
    }
}

/// Refuses positional arguments to a keyword-only native function (#376):
/// its text signature is keyword-only, so they are an error, not ignored.
pub(crate) fn no_positional(g: Gil, args: Ref<'_>, name: &str) -> CResult<()> {
    if capi::tuple_items(g, args, "the arguments")?.is_empty() {
        Ok(())
    } else {
        Err(error(
            g,
            Kind::Argument,
            format!("{name} takes keyword arguments only"),
        ))
    }
}

const POOL_KEYS: [&str; 25] = [
    "mode",
    "batch_size",
    "gather",
    "num_envs",
    "seed",
    "max_episode_steps",
    "auto_reset",
    "chunk_size",
    "schedule",
    "agent_lanes",
    "workers",
    "spin",
    "wait",
    "wait_cap_us",
    "transforms",
    "policy_map",
    "privileged_state",
    "league",
    "role",
    "targets",
    "onnx_models",
    "onnx_library",
    "onnx_accept_telemetry",
    "onnx_max_model_bytes",
    "output_allocator",
];

/// The `outputs` mode: `"borrowed"` (the native default, ADR-0003) or
/// `"owned"`.
fn borrowed(g: Gil, kw: &Kwargs<'_>) -> CResult<bool> {
    match kw.string(g, "outputs")?.as_deref() {
        None | Some("borrowed") => Ok(true),
        Some("owned") => Ok(false),
        Some(other) => Err(error(
            g,
            Kind::Argument,
            format!("outputs must be \"borrowed\" or \"owned\", not {other:?}"),
        )),
    }
}

/// The `mode` (`"sync"` by default, `"pipelined"` or `"async"`) and, for
/// Async, `batch_size` and `gather`: whether it is Pipelined, and the Async
/// options.
fn mode_args(g: Gil, kw: &Kwargs<'_>) -> CResult<(bool, Option<(usize, BatchOutputs)>)> {
    let mode = kw.string(g, "mode")?;
    let batch = kw.u32(g, "batch_size")?;
    let gather = kw.string(g, "gather")?;
    if mode.as_deref() != Some("async") && (batch.is_some() || gather.is_some()) {
        return Err(error(
            g,
            Kind::Argument,
            "batch_size and gather belong to mode=\"async\"".to_owned(),
        ));
    }
    match mode.as_deref() {
        None | Some("sync") => Ok((false, None)),
        Some("pipelined") => Ok((true, None)),
        Some("async") => {
            let Some(batch) = batch else {
                return Err(error(
                    g,
                    Kind::Argument,
                    "mode=\"async\" needs batch_size".to_owned(),
                ));
            };
            let outputs = match (borrowed(g, kw)?, gather.as_deref()) {
                (true, None | Some("gathered")) => BatchOutputs::Gathered,
                (true, Some("indexed")) => BatchOutputs::Indexed,
                (false, None | Some("gathered")) => BatchOutputs::Owned,
                (false, Some("indexed")) => {
                    return Err(error(
                        g,
                        Kind::Argument,
                        "gather=\"indexed\" needs outputs=\"borrowed\"".to_owned(),
                    ));
                }
                (_, Some(other)) => {
                    return Err(error(
                        g,
                        Kind::Argument,
                        format!("gather must be \"gathered\" or \"indexed\", not {other:?}"),
                    ));
                }
            };
            Ok((
                false,
                Some((usize::try_from(batch).unwrap_or(usize::MAX), outputs)),
            ))
        }
        Some(other) => Err(error(
            g,
            Kind::Argument,
            format!("mode must be \"sync\", \"pipelined\" or \"async\", not {other:?}"),
        )),
    }
}

/// A filesystem path as Python's `os.fsencode` gives it, exact `bytes`:
/// taken byte for byte on Unix (any bytes but NUL, newlines and non-UTF-8
/// included), as UTF-8 elsewhere.
pub(crate) fn path_of(g: Gil, v: Ref<'_>, what: &str) -> CResult<std::path::PathBuf> {
    let b = capi::bytes_of(g, v, what)?;
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        Ok(std::path::PathBuf::from(std::ffi::OsStr::from_bytes(b)))
    }
    #[cfg(not(unix))]
    {
        String::from_utf8(b.to_vec())
            .map(std::path::PathBuf::from)
            .map_err(|_| error(g, Kind::Argument, format!("{what} is not UTF-8")))
    }
}

/// `onnx_models` (a list of paths, each `bytes` from `os.fsencode`),
/// `onnx_library`, `onnx_accept_telemetry` and
/// `onnx_max_model_bytes`: the ONNX opponents
/// `tessera_rl.make(..., onnx_opponents=)` passes (#619); all or none.
fn onnx_args(g: Gil, kw: &Kwargs<'_>) -> CResult<Option<crate::policy::OnnxOpponentArgs>> {
    let models = match kw.get("onnx_models") {
        None => None,
        Some(list) => Some(
            capi::list_items(g, list, "onnx_models")?
                .iter()
                .map(|item| path_of(g, item.as_ref(), "an onnx_models item"))
                .collect::<CResult<Vec<_>>>()?,
        ),
    };
    let library = kw.string(g, "onnx_library")?;
    let accept = kw.bool(g, "onnx_accept_telemetry")?;
    let max = kw.u64(g, "onnx_max_model_bytes")?;
    match (models, library) {
        (None, None) if accept.is_none() && max.is_none() => Ok(None),
        (Some(models), Some(library)) => Ok(Some(crate::policy::OnnxOpponentArgs {
            models,
            library: std::path::PathBuf::from(library),
            accept_telemetry: accept.unwrap_or(false),
            max_model_bytes: max,
        })),
        _ => Err(error(
            g,
            Kind::Argument,
            "onnx_models and onnx_library go together".to_owned(),
        )),
    }
}

fn pool_args(g: Gil, kw: &Kwargs<'_>, default_limit: u32) -> CResult<PoolArgs> {
    let (pipelined, asynced) = mode_args(g, kw)?;
    Ok(PoolArgs {
        onnx_opponents: onnx_args(g, kw)?,
        pipelined,
        asynced,
        num_envs: kw.u32(g, "num_envs")?.unwrap_or(1),
        seed: kw.u64(g, "seed")?.unwrap_or(0),
        max_episode_steps: Some(kw.u32(g, "max_episode_steps")?.unwrap_or(default_limit)),
        auto_reset: kw
            .string(g, "auto_reset")?
            .unwrap_or_else(|| "next_step".to_owned()),
        chunk_size: kw.u32(g, "chunk_size")?,
        schedule: kw
            .string(g, "schedule")?
            .unwrap_or_else(|| "static".to_owned()),
        agent_lanes: kw.string(g, "agent_lanes")?,
        workers: kw
            .u32(g, "workers")?
            .map(|w| usize::try_from(w).unwrap_or(usize::MAX)),
        spin: kw.u32(g, "spin")?,
        wait: kw.string(g, "wait")?,
        wait_cap_us: kw.u32(g, "wait_cap_us")?,
        transforms: crate::env::parse_transforms(kw.string(g, "transforms")?.as_deref())
            .map_err(|e| to_py(g, e))?,
        policy_map: kw
            .string(g, "policy_map")?
            .map(|s| policy_spec(&s))
            .transpose()
            .map_err(|e| error(g, Kind::Argument, e))?,
        privileged_state: kw.bool(g, "privileged_state")?.unwrap_or(false),
        targets: kw.bool(g, "targets")?.unwrap_or(false),
        // A Python output allocator (ADR-0084): `tessera_rl._cuda`'s pinned
        // allocator, or a test's.
        output_allocator: kw
            .get("output_allocator")
            .map(|a| crate::env::Allocator(tessera_rl_pyffi::ffi::alloc::output_allocator(g, a))),
        league: match kw.u64(g, "league")? {
            None => None,
            Some(h) => Some((
                crate::league_api::league(h).map_err(|e| error(g, Kind::Argument, e))?,
                usize::try_from(kw.u32(g, "role")?.unwrap_or(0)).unwrap_or(usize::MAX),
            )),
        },
    })
}

/// The kernel's raw f64 reward of each `(f64, f64, f32)` little-endian row
/// (test hooks only, ADR-0050).
#[cfg(feature = "test-hooks")]
pub(crate) fn pendulum_rewards(rows: &[u8]) -> Vec<u8> {
    let (rows, _) = rows.as_chunks::<20>();
    let mut out = Vec::with_capacity(rows.len() * 8);
    tessera_rl_num::fp::with_canonical(|| {
        for row in rows {
            let (theta, rest) = row.split_at(8);
            let (theta_dot, u) = rest.split_at(8);
            let read = |b: &[u8]| f64::from_le_bytes(b.try_into().unwrap_or([0; 8]));
            let u = f32::from_le_bytes(u.try_into().unwrap_or([0; 4]));
            let reward =
                tessera_rl_classic::pendulum::physics::reward([read(theta), read(theta_dot)], u);
            out.extend_from_slice(&reward.to_le_bytes());
        }
    });
    out
}

/// `_make_panic_counter(**kwargs)` (test hooks only): a pool that panics.
#[cfg(feature = "test-hooks")]
pub(crate) fn make_panic_counter(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 100)?;
    let ops = g
        .detach(|| crate::env::panic_counter(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `_make_continuous_probe(**kwargs)` (test hooks only): one continuous head.
#[cfg(feature = "test-hooks")]
pub(crate) fn make_continuous_probe(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 100)?;
    let ops = g
        .detach(|| crate::env::continuous_probe(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `_make_multi_probe(**kwargs)` (test hooks only): two discrete heads.
#[cfg(feature = "test-hooks")]
pub(crate) fn make_multi_probe(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 100)?;
    let ops = g
        .detach(|| crate::env::multi_probe(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `_make_action_echo_probe(**kwargs)` (test hooks only, #820): every action
/// head kind; `space` 0 (an `f32` box of 3), 1 (a mixed `Dict`), 2 (a
/// mixed `Tuple`) or 3 (an `f32` box of 1), `agents` 1 or 2.
#[cfg(feature = "test-hooks")]
pub(crate) fn make_action_echo_probe(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs", "space", "agents"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 100)?;
    let space = kw.u32(g, "space")?.unwrap_or(0);
    let agents = kw.u32(g, "agents")?.unwrap_or(2);
    let ops = g
        .detach(|| crate::env::action_echo_probe(&args, space, agents))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_pendulum(**kwargs)`: the pool of a pendulum environment object.
/// `max_episode_steps` defaults to 200 (`Pendulum-v1`).
pub(crate) fn make_pendulum(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, tessera_rl_classic::pendulum::MAX_EPISODE_STEPS)?;
    let ops = g
        .detach(|| crate::env::pendulum(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_cartpole(**kwargs)`: the pool of a CartPole environment object.
/// `max_episode_steps` defaults to 500 (`CartPole-v1`).
pub(crate) fn make_cartpole(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, tessera_rl_classic::cartpole::MAX_EPISODE_STEPS)?;
    let ops = g
        .detach(|| crate::env::cartpole(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_acrobot(**kwargs)`: the pool of an acrobot environment object.
/// `max_episode_steps` defaults to 500 (`Acrobot-v1`).
pub(crate) fn make_acrobot(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, tessera_rl_classic::acrobot::MAX_EPISODE_STEPS)?;
    let ops = g
        .detach(|| crate::env::acrobot(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_mountaincar(**kwargs)`: the pool of a mountain car environment
/// object. `max_episode_steps` defaults to 200 (`MountainCar-v0`).
pub(crate) fn make_mountaincar(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, tessera_rl_classic::mountaincar::MAX_EPISODE_STEPS)?;
    let ops = g
        .detach(|| crate::env::mountaincar(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_grid(**kwargs)`: the pool of a reference grid world environment
/// object. The world truncates at `max_steps`, and the engine's own limit is
/// set above the largest value, so it never acts first.
pub(crate) fn make_grid(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(
        g,
        &[&POOL_KEYS, &["outputs", "size", "max_steps", "layout"]],
    )?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 10_001)?;
    let (size, max_steps) = (kw.u32(g, "size")?, kw.u32(g, "max_steps")?);
    let layout = kw
        .get("layout")
        .map(|v| asset_arg::<tessera_rl_classic::GridLayout>(g, v, "layout"))
        .transpose()?;
    let ops = g
        .detach(|| crate::env::grid(&args, size, max_steps, layout))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_grid_lanes(**kwargs)`: the reference grid world on a lane-wise
/// state (ADR-0090), with `make_grid`'s options. A `chunk_size` that is not
/// a multiple of 8 and `mode="async"` raise `ConfigError`.
pub(crate) fn make_grid_lanes(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(
        g,
        &[&POOL_KEYS, &["outputs", "size", "max_steps", "layout"]],
    )?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 10_001)?;
    let (size, max_steps) = (kw.u32(g, "size")?, kw.u32(g, "max_steps")?);
    let layout = kw
        .get("layout")
        .map(|v| asset_arg::<tessera_rl_classic::GridLayout>(g, v, "layout"))
        .transpose()?;
    let ops = g
        .detach(|| crate::env::grid_lanes(&args, size, max_steps, layout))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// An asset argument (ADR-0077): a bundled asset's name (`str`) or its
/// bytes (`bytes`, at most 16 MiB). A refused asset is `ConfigError`.
fn asset_arg<T: tessera_rl_core::AssetData>(
    g: Gil,
    v: Ref<'_>,
    what: &str,
) -> CResult<tessera_rl_core::Asset<T>> {
    let built = if capi::kind(v) == capi::Kind::Str {
        tessera_rl_core::Asset::bundled(&capi::to_string(g, v, what)?)
    } else {
        tessera_rl_core::Asset::from_bytes(capi::bytes_of(g, v, what)?)
    };
    built.map_err(|e| error(g, Kind::Config, format!("{what}: {e}")))
}

/// `make_gather(**kwargs)`: the pool of a Gather environment object
/// (ADR-0082). The world truncates at `max_steps`, and the engine's own
/// limit is set above the largest value, so it never acts first.
pub(crate) fn make_gather(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs", "size", "items", "max_steps"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 10_001)?;
    let (size, items, max_steps) = (
        kw.u32(g, "size")?,
        kw.u32(g, "items")?,
        kw.u32(g, "max_steps")?,
    );
    let ops = g
        .detach(|| crate::env::gather(&args, size, items, max_steps))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_keydoor(**kwargs)`: the pool of a key and door environment object;
/// `max_episode_steps` defaults to 512.
pub(crate) fn make_keydoor(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs", "size", "agents"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 512)?;
    let (size, agents) = (kw.u32(g, "size")?, kw.u32(g, "agents")?);
    let ops = g
        .detach(|| crate::env::keydoor(&args, size, agents))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_paddleduel(**kwargs)`: the pool of a paddle duel environment
/// object; `obs` is `"pixels"` (the default) or `"state"`; `max_episode_steps`
/// defaults to 5000 decisions.
pub(crate) fn make_paddleduel(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(
        g,
        &[
            &POOL_KEYS,
            &[
                "outputs",
                "agents",
                "frameskip",
                "max_score",
                "bounce",
                "obs",
            ],
        ],
    )?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 5000)?;
    let fields = crate::env::PaddleDuelFields {
        agents: kw.u32(g, "agents")?,
        frameskip: kw.u32(g, "frameskip")?,
        max_score: kw.u32(g, "max_score")?,
        bounce: kw.u32(g, "bounce")?,
    };
    let obs = kw.string(g, "obs")?;
    let ops = g
        .detach(|| crate::env::paddleduel(&args, &fields, obs.as_deref()))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_brickwall(**kwargs)`: the pool of a brick wall environment object;
/// `obs` is `"pixels"` (the default) or `"state"`; `max_episode_steps`
/// defaults to 4000 decisions.
pub(crate) fn make_brickwall(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs", "frameskip", "lives", "obs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 4000)?;
    let (frameskip, lives) = (kw.u32(g, "frameskip")?, kw.u32(g, "lives")?);
    let obs = kw.string(g, "obs")?;
    let ops = g
        .detach(|| crate::env::brickwall(&args, frameskip, lives, obs.as_deref()))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_snake(**kwargs)`: the pool of a snake environment object; `obs` is
/// `"pixels"` (the default) or `"state"`; `max_episode_steps` defaults to 1000.
pub(crate) fn make_snake(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs", "size", "agents", "obs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 1000)?;
    let (size, agents) = (kw.u32(g, "size")?, kw.u32(g, "agents")?);
    let obs = kw.string(g, "obs")?;
    let ops = g
        .detach(|| crate::env::snake(&args, size, agents, obs.as_deref()))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

const RTS_KEYS: [&str; 7] = [
    "size",
    "decision_ticks",
    "max_units",
    "step_limit",
    "seat_swap",
    "opponent",
    "outputs",
];

/// `make_rts(**kwargs)`: the pool of an RTS environment object
/// (`tessera/RTS-v1`). Every `RtsConfig` field by name; the episode ends at
/// the environment's own `step_limit` (in decisions), so
/// `max_episode_steps` defaults to 0 (no extra limit).
pub(crate) fn make_rts(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &RTS_KEYS])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 0)?;
    let fields = crate::env::RtsFields {
        size: kw.u32(g, "size")?,
        decision_ticks: kw.u32(g, "decision_ticks")?,
        max_units: kw.u32(g, "max_units")?,
        step_limit: kw.u32(g, "step_limit")?,
        seat_swap: kw.bool(g, "seat_swap")?,
        opponent: kw.u32(g, "opponent")?,
    };
    let ops = g
        .detach(|| crate::env::rts(&args, &fields))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// The `SurvivalConfig` fields `make_survival` takes, by name.
const SURVIVAL_KEYS: [&str; 10] = [
    "agents",
    "size",
    "steps",
    "view",
    "respawn",
    "forest_regrow",
    "water_permille",
    "forest_permille",
    "stone_permille",
    "outputs",
];

/// `make_survival(**kwargs)`: the pool of a survival world environment
/// object (`tessera/Survival-v1`, #382). Every `SurvivalConfig` field by
/// name; the episode ends at the environment's own `steps`, so
/// `max_episode_steps` defaults to 0 (no extra limit).
pub(crate) fn make_survival(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &SURVIVAL_KEYS])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 0)?;
    let mut fields = crate::env::SurvivalFields::default();
    for (key, slot) in SURVIVAL_KEYS.iter().zip(fields.u32s.iter_mut()) {
        if *key != "outputs" {
            *slot = kw.u32(g, key)?;
        }
    }
    let ops = g
        .detach(|| crate::env::survival(&args, &fields))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// The `LobConfig` fields `make_lob` takes, by name.
const LOB_U32_KEYS: [&str; 17] = [
    "agents",
    "steps",
    "depth",
    "min_tick",
    "max_tick",
    "initial_price",
    "up_permille",
    "down_permille",
    "latency",
    "size_0",
    "size_1",
    "size_2",
    "size_3",
    "max_position",
    "noise",
    "reward_shift",
    "outputs",
];

/// `make_lob(**kwargs)`: the pool of a limit order book environment object
/// (`tessera/LimitOrderBook-v1`, #381). Every `LobConfig` field by name;
/// the episode ends at the environment's own `steps`, so
/// `max_episode_steps` defaults to 0 (no extra limit).
pub(crate) fn make_lob(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(
        g,
        &[
            &POOL_KEYS,
            &LOB_U32_KEYS,
            &["initial_cash", "allow_short_cash", "bankrupt"],
        ],
    )?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 0)?;
    let mut fields = crate::env::LobFields {
        initial_cash: kw.i64(g, "initial_cash")?,
        allow_short_cash: kw.bool(g, "allow_short_cash")?,
        bankrupt: kw.u64(g, "bankrupt")?,
        ..crate::env::LobFields::default()
    };
    for (key, slot) in LOB_U32_KEYS.iter().zip(fields.u32s.iter_mut()) {
        if *key != "outputs" {
            *slot = kw.u32(g, key)?;
        }
    }
    let ops = g
        .detach(|| crate::env::lob(&args, &fields))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

const TAG_KEYS: [&str; 7] = [
    "width", "height", "pursuers", "evaders", "slip", "radius", "outputs",
];

/// `make_tag(**kwargs)`: the pool of a Tag environment object.
/// `max_episode_steps` defaults to 200.
pub(crate) fn make_tag(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &TAG_KEYS])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 200)?;
    let fields = TagFields {
        width: kw.u32(g, "width")?,
        height: kw.u32(g, "height")?,
        pursuers: kw.u32(g, "pursuers")?,
        evaders: kw.u32(g, "evaders")?,
        slip: kw.u32(g, "slip")?,
        radius: kw.u32(g, "radius")?,
    };
    let ops = g
        .detach(|| crate::env::tag(&args, &fields))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_connect4(**kwargs)`: the pool of a Connect Four environment
/// object. A game lasts at most 42 plies; `max_episode_steps` defaults to
/// 64, so it never truncates a game.
pub(crate) fn make_connect4(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 64)?;
    let ops = g
        .detach(|| crate::env::connect4(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_leduc(**kwargs)`: the pool of a Leduc hold'em environment
/// object. A hand lasts at most 8 actions; `max_episode_steps` defaults to
/// 16, so it never truncates a hand.
pub(crate) fn make_leduc(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 16)?;
    let ops = g
        .detach(|| crate::env::leduc(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

const LANTERNS_KEYS: [&str; 3] = ["players", "zero_on_fuse", "outputs"];

/// `make_lanterns(**kwargs)`: the pool of a Lanterns environment object
/// (`players`, `zero_on_fuse`). A game lasts at most about 80 turns;
/// `max_episode_steps` defaults to 128, so it never truncates a game.
pub(crate) fn make_lanterns(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &LANTERNS_KEYS])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 128)?;
    let fields = crate::env::LanternsFields {
        players: kw.u32(g, "players")?,
        zero_on_fuse: kw.bool(g, "zero_on_fuse")?,
    };
    let ops = g
        .detach(|| crate::env::lanterns(&args, &fields))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

const JOBSHOP_KEYS: [&str; 4] = ["jobs", "machines", "max_duration", "outputs"];

/// `make_jobshop(**kwargs)`: the pool of a job shop environment object
/// (`jobs`, `machines`, `max_duration`). An episode is exactly
/// `jobs * machines` steps, at most 2,048; `max_episode_steps` defaults to
/// 4,096, so it never truncates one.
pub(crate) fn make_jobshop(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &JOBSHOP_KEYS])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 4096)?;
    let fields = crate::env::JobShopFields {
        jobs: kw.u32(g, "jobs")?,
        machines: kw.u32(g, "machines")?,
        max_duration: kw.u32(g, "max_duration")?,
    };
    let ops = g
        .detach(|| crate::env::jobshop(&args, &fields))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

const VRP_KEYS: [&str; 6] = [
    "customers",
    "vehicles",
    "grid",
    "max_demand",
    "capacity",
    "outputs",
];

/// `make_vrp(**kwargs)`: the pool of a vehicle routing environment object
/// (`customers`, `vehicles`, `grid`, `max_demand`, `capacity`). An episode
/// takes at most `2 * customers` steps, at most 1,000; `max_episode_steps`
/// defaults to 2,048, so it never truncates one.
pub(crate) fn make_vrp(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &VRP_KEYS])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 2048)?;
    let fields = crate::env::VrpFields {
        customers: kw.u32(g, "customers")?,
        vehicles: kw.u32(g, "vehicles")?,
        grid: kw.u32(g, "grid")?,
        max_demand: kw.u32(g, "max_demand")?,
        capacity: kw.u32(g, "capacity")?,
    };
    let ops = g
        .detach(|| crate::env::vrp(&args, &fields))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_othello(**kwargs)`: the pool of an Othello environment object. A
/// game lasts at most 119 plies; `max_episode_steps` defaults to 128, so it
/// never truncates a game.
pub(crate) fn make_othello(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 128)?;
    let ops = g
        .detach(|| crate::env::othello(&args))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

/// `make_go9(**kwargs)`: the pool of a Go 9x9 environment object. A game
/// lasts at most 162 plies; `max_episode_steps` defaults to 200, so it never
/// truncates a game.
pub(crate) fn make_go9(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<Inner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&POOL_KEYS, &["outputs", "komi_half_points"]])?;
    let borrowed = borrowed(g, &kw)?;
    let args = pool_args(g, &kw, 200)?;
    let komi = kw.i32(g, "komi_half_points")?;
    let ops = g
        .detach(|| crate::env::go9(&args, komi))
        .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, borrowed))
}

pub(crate) fn int(g: Gil<'_>, v: usize) -> CResult<Mine<'_>> {
    capi::int_u64(g, u64::try_from(v).unwrap_or(u64::MAX))
}

/// A leaf bound as Python sees it: an exact `int` for an integer bound, a
/// `float` (bits unchanged) for a float bound.
fn bound(g: Gil<'_>, v: Bound) -> CResult<Mine<'_>> {
    match v {
        Bound::Int(v) => capi::int_i64(g, v),
        Bound::UInt(v) => capi::int_u64(g, v),
        Bound::Float(v) => capi::float(g, v),
    }
}

pub(crate) fn list_of<'py>(
    g: Gil<'py>,
    items: impl IntoIterator<Item = CResult<Mine<'py>>>,
) -> CResult<Mine<'py>> {
    let list = capi::list(g)?;
    for item in items {
        capi::list_append(g, &list, &item?)?;
    }
    Ok(list)
}

/// Leaves as `(name, dtype, shape, low, high)` tuples.
fn leaf_list<'py>(g: Gil<'py>, leaves: &[crate::env::Leaf]) -> CResult<Mine<'py>> {
    list_of(
        g,
        leaves.iter().map(|leaf| {
            capi::tuple(
                g,
                vec![
                    capi::string(g, &leaf.name)?,
                    capi::string(g, leaf.dtype)?,
                    list_of(g, leaf.shape.iter().map(|&s| capi::int_u64(g, s.into())))?,
                    list_of(g, leaf.low.iter().map(|&v| bound(g, v)))?,
                    list_of(g, leaf.high.iter().map(|&v| bound(g, v)))?,
                ],
            )
        }),
    )
}

/// One node of the action space as `layout()["action_tree"]` gives it
/// (#820): `("discrete", n)`, `("multi_discrete", nvec)`,
/// `("multi_binary", shape)`, `("box", shape, low, high)`,
/// `("dict", [(key, node), ...])` or `("tuple", [node, ...])`.
fn action_tree<'py>(g: Gil<'py>, node: &ActionNode) -> CResult<Mine<'py>> {
    let ints = |v: &[u32]| list_of(g, v.iter().map(|&n| capi::int_u64(g, n.into())));
    let floats = |v: &[f64]| list_of(g, v.iter().map(|&x| capi::float(g, x)));
    let items = match node {
        ActionNode::Discrete(n) => {
            vec![capi::string(g, "discrete")?, capi::int_u64(g, (*n).into())?]
        }
        ActionNode::MultiDiscrete(nvec) => vec![capi::string(g, "multi_discrete")?, ints(nvec)?],
        ActionNode::MultiBinary(shape) => vec![capi::string(g, "multi_binary")?, ints(shape)?],
        ActionNode::Box { shape, low, high } => vec![
            capi::string(g, "box")?,
            ints(shape)?,
            floats(low)?,
            floats(high)?,
        ],
        ActionNode::Dict(entries) => vec![
            capi::string(g, "dict")?,
            list_of(
                g,
                entries.iter().map(|(key, inner)| {
                    capi::tuple(g, vec![capi::string(g, key)?, action_tree(g, inner)?])
                }),
            )?,
        ],
        ActionNode::Tuple(inners) => vec![
            capi::string(g, "tuple")?,
            list_of(g, inners.iter().map(|inner| action_tree(g, inner)))?,
        ],
    };
    capi::tuple(g, items)
}

/// `layout()`: the shapes and dtypes the Python layer needs.
pub(crate) fn layout<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        let l = ops.layout();
        let d = capi::dict(g)?;
        capi::dict_set(g, &d, c"num_envs", &int(g, l.num_envs)?)?;
        capi::dict_set(g, &d, c"agents", &int(g, l.agents)?)?;
        capi::dict_set(g, &d, c"initial_agents", &int(g, l.initial_agents)?)?;
        capi::dict_set(
            g,
            &d,
            c"action_choices",
            &capi::int_u64(g, l.action_choices.into())?,
        )?;
        let nvec = list_of(g, l.action_nvec.iter().map(|&n| capi::int_u64(g, n.into())))?;
        capi::dict_set(g, &d, c"action_nvec", &nvec)?;
        let bounds = match l.action_bounds {
            Some((low, high)) => capi::tuple(g, vec![capi::float(g, low)?, capi::float(g, high)?])?,
            None => capi::none(g),
        };
        capi::dict_set(g, &d, c"action_bounds", &bounds)?;
        // #820: every continuous head's bounds, and the space for the
        // adapters.
        let continuous = list_of(
            g,
            l.action_continuous.iter().map(|&(low, high)| {
                capi::tuple(g, vec![capi::float(g, low)?, capi::float(g, high)?])
            }),
        )?;
        capi::dict_set(g, &d, c"action_continuous", &continuous)?;
        capi::dict_set(g, &d, c"action_tree", &action_tree(g, &l.action_tree)?)?;
        capi::dict_set(g, &d, c"mask_len", &int(g, l.mask_len)?)?;
        let heads = list_of(
            g,
            l.mask_heads.iter().map(|(offset, parents, size)| {
                capi::tuple(
                    g,
                    vec![
                        int(g, *offset)?,
                        list_of(g, parents.iter().map(|&p| int(g, p)))?,
                        int(g, *size)?,
                    ],
                )
            }),
        )?;
        capi::dict_set(g, &d, c"mask_heads", &heads)?;
        capi::dict_set(g, &d, c"entity_group_heads", &int(g, l.entity_group_heads)?)?;
        capi::dict_set(g, &d, c"turns", &capi::string(g, l.turns)?)?;
        let groups = list_of(g, l.policy_groups.iter().map(|&name| capi::string(g, name)))?;
        capi::dict_set(g, &d, c"policy_groups", &groups)?;
        // ADR-0079 item 8: one team and one role per slot, read at
        // construction.
        let teams = list_of(g, l.teams.iter().map(|&t| capi::int_u64(g, t.into())))?;
        capi::dict_set(g, &d, c"teams", &teams)?;
        let roles = list_of(g, l.roles.iter().map(|&r| capi::string(g, r)))?;
        capi::dict_set(g, &d, c"roles", &roles)?;
        let mode = if inner.borrowed() {
            "borrowed"
        } else {
            "owned"
        };
        capi::dict_set(g, &d, c"outputs", &capi::string(g, mode)?)?;
        capi::dict_set(g, &d, c"terminal", &capi::boolean(g, l.terminal))?;
        capi::dict_set(g, &d, c"leaves", &leaf_list(g, &l.leaves)?)?;
        // ADR-0079 item 7: the privileged state leaves, marked privileged;
        // empty without the opt-in.
        capi::dict_set(g, &d, c"state_leaves", &leaf_list(g, &l.state_leaves)?)?;
        let privileged = !l.state_leaves.is_empty();
        capi::dict_set(g, &d, c"privileged_state", &capi::boolean(g, privileged))?;
        // ADR-0081 (#613): the adaptive fields of a pool with targets, in
        // `targets()` order; empty without targets.
        let adaptive = list_of(g, ops.adaptive_fields().iter().map(|&f| capi::string(g, f)))?;
        capi::dict_set(g, &d, c"adaptive", &adaptive)?;
        // ADR-0082 point 6: `(path, max, [item leaf indices..., mask index])`.
        let sets = list_of(
            g,
            l.sets.iter().map(|(path, max, indices)| {
                capi::tuple(
                    g,
                    vec![
                        capi::string(g, path)?,
                        capi::int_u64(g, (*max).into())?,
                        list_of(g, indices.iter().map(|&i| int(g, i)))?,
                    ],
                )
            }),
        )?;
        capi::dict_set(g, &d, c"sets", &sets)?;
        if let Some(split) = ops.split() {
            let halves = list_of(
                g,
                split
                    .halves()
                    .iter()
                    .map(|r| capi::tuple(g, vec![int(g, r.start)?, int(g, r.end)?])),
            )?;
            capi::dict_set(g, &d, c"halves", &halves)?;
        }
        Ok(d)
    })
}

/// The positional arguments of a method, from an exact tuple.
fn positional<'a>(
    g: Gil,
    args: Ref<'a>,
    name: &str,
    at_most: usize,
) -> CResult<Vec<Option<Ref<'a>>>> {
    let items = capi::tuple_items(g, args, "the arguments")?;
    if items.len() > at_most {
        return Err(error(
            g,
            Kind::Argument,
            format!("{name} takes at most {at_most} arguments"),
        ));
    }
    let mut out: Vec<Option<Ref<'a>>> = items
        .into_iter()
        .map(|v| (!v.is_none()).then_some(v))
        .collect();
    out.resize(at_most, None);
    Ok(out)
}

pub(crate) fn exactly<'a, const N: usize>(
    g: Gil,
    args: Ref<'a>,
    name: &str,
) -> CResult<[Ref<'a>; N]> {
    let items = capi::tuple_items(g, args, "the arguments")?;
    items.try_into().map_err(|_| {
        error(
            g,
            Kind::Argument,
            format!("{name} takes exactly {N} argument(s)"),
        )
    })
}

pub(crate) fn u32_list(g: Gil, v: Ref<'_>, what: &str) -> CResult<Vec<u32>> {
    capi::list_items(g, v, what)?
        .into_iter()
        .map(|item| capi::to_u32(g, item.as_ref(), what))
        .collect()
}

/// `reset(seed=None, ids=None)`: resets every instance, or only `ids`, and
/// returns the outputs, captured in the same admitted section. `seed` is
/// `None` (keep the seeds), an int (the k-th reset instance gets
/// `seed + k`) or a list with one seed (or `None`) per reset instance.
pub(crate) fn reset<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a = positional(g, args, "reset", 3)?;
    let seed = match a.first().copied().flatten() {
        None => ResetSeed::Keep,
        Some(v) if capi::is_list(v) => ResetSeed::List(
            capi::list_items(g, v, "seed")?
                .into_iter()
                .map(|s| {
                    (!s.as_ref().is_none())
                        .then(|| capi::to_u64(g, s.as_ref(), "a seed"))
                        .transpose()
                })
                .collect::<CResult<_>>()?,
        ),
        Some(v) => ResetSeed::Base(capi::to_u64(g, v, "seed")?),
    };
    let ids = a
        .get(1)
        .copied()
        .flatten()
        .map(|v| u32_list(g, v, "ids"))
        .transpose()?;
    if let Some(ops) = batched_of(g, inner)? {
        return crate::async_api::reset(
            g,
            inner,
            &*ops,
            ids.as_deref(),
            &seed,
            a.get(2).copied().flatten(),
        );
    }
    if let Some(split) = split_of(g, inner)? {
        if ids.is_some() {
            return Err(to_py(
                g,
                BindError::Engine(EngineError::WrongMode {
                    call: "reset with ids",
                    mode: "pipelined",
                }),
            ));
        }
        let owned = !inner.borrowed();
        let halves = g
            .detach(|| split.reset(&seed, owned))
            .map_err(|e| to_py(g, e))?;
        return list_of(
            g,
            halves.iter().map(|out| half_output(g, inner, &*split, out)),
        );
    }
    inner.with(g, |ops| {
        g.detach(|| ops.reset(ids.as_deref(), &seed))
            .map_err(|e| to_py(g, e))?;
        outputs_of(g, inner, ops)
    })
}

/// Whether a call takes an actions `memoryview` (only `step`, #152 E2) or
/// exact `bytes` only (the split-phase `send`s).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Views {
    Allowed,
    BytesOnly,
}

/// Little-endian int32 actions, from exact `bytes`, or (`Views::Allowed`,
/// discrete heads only) from an exact `memoryview` of C-contiguous native
/// int32, copied by CPython and validated on the copy (#152 E2: the Python
/// layer passes an `<i4` array's view without a copy of its own).
/// Continuous heads only: little-endian float32 `bytes`. Discrete and
/// continuous heads (#820): an exact tuple of two exact `bytes`, the int32
/// discrete values `[N, A, discrete heads]` then the float32 continuous
/// values `[N, A, continuous heads]`.
fn actions_of(g: Gil, inner: &Inner, actions: Ref<'_>, views: Views) -> CResult<Wire> {
    let (discrete, continuous) = inner.with(g, |ops| {
        let l = ops.layout();
        Ok((!l.action_nvec.is_empty(), !l.action_continuous.is_empty()))
    })?;
    if discrete && continuous {
        return mixed_of(g, actions);
    }
    if views == Views::Allowed && !continuous && capi::is_memoryview(actions) {
        return capi::memoryview_int32(g, actions, "actions")?
            .map(Wire::Discrete)
            .map_err(|m| error(g, Kind::Action, m.to_owned()));
    }
    let raw = capi::bytes_of(g, actions, "actions")?;
    Ok(if continuous {
        Wire::Continuous(float32_of(g, raw)?)
    } else {
        Wire::Discrete(int32_of(g, raw)?)
    })
}

/// Whose actions the mixed refusals name; each message also names the
/// accepted form, so a later change may accept more item types inside the
/// same tuple.
const MIXED: &str = "the actions of a mixed action space";

/// The two buffers of a mixed action space (#820): an exact tuple of two
/// exact `bytes`. Another type is a `TypeError`, as for any action buffer;
/// another item count is an `ActionError`.
fn mixed_of(g: Gil, actions: Ref<'_>) -> CResult<Wire> {
    let items = capi::tuple_items(g, actions, MIXED)?;
    let [discrete, continuous] = items.as_slice() else {
        return Err(error(
            g,
            Kind::Action,
            format!(
                "{MIXED} are a tuple (int32 bytes, float32 bytes) of 2 items, not {}",
                items.len()
            ),
        ));
    };
    let discrete = int32_of(
        g,
        capi::bytes_of(g, *discrete, "the discrete actions (item 0)")?,
    )?;
    let continuous = float32_of(
        g,
        capi::bytes_of(g, *continuous, "the continuous actions (item 1)")?,
    )?;
    Ok(Wire::Mixed(discrete, continuous))
}

/// Little-endian int32 values; a length that is not a whole number of
/// values is an `ActionError`.
fn int32_of(g: Gil, raw: &[u8]) -> CResult<Vec<i32>> {
    Ok(words(g, raw, "int32")?
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect())
}

/// Little-endian float32 values, as [`int32_of`].
fn float32_of(g: Gil, raw: &[u8]) -> CResult<Vec<f32>> {
    Ok(words(g, raw, "float32")?
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn words<'a>(g: Gil, raw: &'a [u8], what: &str) -> CResult<&'a [[u8; 4]]> {
    let (words, rest) = raw.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(error(
            g,
            Kind::Action,
            format!("actions must be {what} values"),
        ));
    }
    Ok(words)
}

/// One call's decoded actions, typed by the pool's action heads.
enum Wire {
    Discrete(Vec<i32>),
    Continuous(Vec<f32>),
    /// Discrete and continuous heads (#820).
    Mixed(Vec<i32>, Vec<f32>),
}

impl Wire {
    fn input(&self) -> ActionInput<'_> {
        match self {
            Self::Discrete(discrete) => ActionInput {
                discrete,
                continuous: &[],
            },
            Self::Continuous(continuous) => ActionInput {
                discrete: &[],
                continuous,
            },
            Self::Mixed(discrete, continuous) => ActionInput {
                discrete,
                continuous,
            },
        }
    }
}

/// The split-phase operations of `inner`, cloned so the guard is not held
/// while they run.
fn batched_of(g: Gil, inner: &Inner) -> CResult<Option<Arc<dyn AsyncOps>>> {
    inner.with(g, |ops| Ok(ops.batched()))
}

/// The split-phase operations of `inner`, cloned as above.
fn split_of(g: Gil, inner: &Inner) -> CResult<Option<Arc<dyn SplitOps>>> {
    inner.with(g, |ops| Ok(ops.split()))
}

/// As [`split_of`]; a closed environment has none (`close` is idempotent).
fn split_of_open(g: Gil, inner: &Inner) -> CResult<Option<Arc<dyn SplitOps>>> {
    inner.peek(g, |ops| ops.and_then(PoolOps::split))
}

fn require_split(g: Gil, inner: &Inner, call: &'static str) -> CResult<Arc<dyn SplitOps>> {
    split_of(g, inner)?.ok_or_else(|| {
        to_py(
            g,
            BindError::Engine(EngineError::WrongMode { call, mode: "sync" }),
        )
    })
}

/// One half's outputs: `{half, start, end, outputs}`.
fn half_output<'py>(
    g: Gil<'py>,
    inner: &Inner,
    split: &dyn SplitOps,
    out: &HalfOutput,
) -> CResult<Mine<'py>> {
    let rows = split
        .halves()
        .get(out.half)
        .cloned()
        .ok_or_else(|| error(g, Kind::Argument, "no such half".to_owned()))?;
    let outputs = if let Some(owned) = &out.owned {
        owned_dict(g, owned)?
    } else {
        let (set, storage) = inner.with(g, |ops| Ok((ops.half_views(out.half), ops.storage())))?;
        let set = set.ok_or_else(no_format(g))?;
        let generations = split.half_generations();
        let unsettled = split.unsettled_flag();
        views_dict(g, &set, |spec| {
            new_view(
                g,
                &storage,
                spec,
                Track::Half(&generations, out.half, out.generation, &unsettled),
            )
        })?
    };
    let d = capi::dict(g)?;
    capi::dict_set(g, &d, c"half", &int(g, out.half)?)?;
    capi::dict_set(g, &d, c"seq", &capi::int_u64(g, out.seq)?)?;
    capi::dict_set(g, &d, c"start", &int(g, rows.start)?)?;
    capi::dict_set(g, &d, c"end", &int(g, rows.end)?)?;
    capi::dict_set(g, &d, c"outputs", &outputs)?;
    Ok(d)
}

/// `send(half, actions: bytes, delivered)`: starts the next step of `half`;
/// `actions` are as `step`'s (int32, float32, or both as a tuple), one row per agent row of the half.
/// `delivered` is the last `seq` the caller holds.
pub(crate) fn send<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 3] = exactly(g, args, "send")?;
    let [half, actions, delivered] = a;
    let delivered = capi::to_u64(g, delivered, "delivered")?;
    if let Some(ops) = batched_of(g, inner)? {
        let ids = u32_list(g, half, "ids")?;
        let actions = actions_of(g, inner, actions, Views::BytesOnly)?;
        g.detach(|| ops.send(&ids, actions.input(), delivered))
            .map_err(|e| to_py(g, e))?;
        return Ok(capi::none(g));
    }
    let half = capi::to_u32(g, half, "half")?;
    let actions = actions_of(g, inner, actions, Views::BytesOnly)?;
    let split = require_split(g, inner, "send")?;
    g.detach(|| split.send(half, actions.input(), delivered))
        .map_err(|e| to_py(g, e))?;
    Ok(capi::none(g))
}

/// Ends the one running `recv` on drop.
pub(crate) struct Receiving<'a>(pub(crate) &'a AtomicBool);

impl Drop for Receiving<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub(crate) const CONCURRENT_RECV: &str =
    "ConcurrentRecv: another recv on this environment is running";

/// `snapshot_all()`: an opaque whole-pool snapshot, for `restore_all` on
/// this same environment. No work may be in flight.
pub(crate) fn snapshot_all<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    if let Some(ops) = batched_of(g, inner)? {
        let taken = g.detach(|| ops.snapshot_all()).map_err(|e| to_py(g, e))?;
        return snapshot_type::new_object(g, taken);
    }
    if let Some(split) = split_of(g, inner)? {
        let taken = g.detach(|| split.snapshot_all()).map_err(|e| to_py(g, e))?;
        return snapshot_type::new_object(g, taken);
    }
    // Sync and Inline (#465): for `restore_pool` only.
    let taken = inner.with(g, |ops| {
        let ops = &mut *ops;
        g.detach(move || ops.snapshot_pool())
            .map_err(|e| to_py(g, e))
    })?;
    snapshot_type::new_object(g, taken)
}

/// `restore_pool(snapshot, archive)`: restores records, frame stacks and
/// the whole pool context (ADR-0075 item 7, ADR-0078 item 6, #465), with
/// the `Archive` the context names or `None`. Returns what `restore_all`
/// returns in Pipelined and Async mode, and the outputs in Sync and Inline.
pub(crate) fn restore_pool<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 2] = exactly(g, args, "restore_pool")?;
    let [snapshot, archive] = a;
    let snapshot = snapshot_type::snapshot_of(g, snapshot)?;
    let archive = crate::replay_api::optional_archive(g, archive)?;
    if let Some(ops) = batched_of(g, inner)? {
        g.detach(|| ops.restore_pool(&snapshot, archive.as_ref()))
            .map_err(|e| to_py(g, e))?;
        return Ok(capi::none(g));
    }
    if let Some(split) = split_of(g, inner)? {
        let owned = !inner.borrowed();
        let halves = g
            .detach(|| split.restore_pool(&snapshot, archive.as_ref(), owned))
            .map_err(|e| to_py(g, e))?;
        return list_of(
            g,
            halves.iter().map(|out| half_output(g, inner, &*split, out)),
        );
    }
    inner.with(g, |ops| {
        g.detach(|| ops.restore_pool(&snapshot, archive.as_ref()))
            .map_err(|e| to_py(g, e))?;
        outputs_of(g, inner, ops)
    })
}

/// `restore_all(snapshot)`: restores every instance and the cycle state and
/// returns both halves, as `reset`.
pub(crate) fn restore_all<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "restore_all")?;
    let [snapshot] = a;
    let snapshot = snapshot_type::snapshot_of(g, snapshot)?;
    if let Some(ops) = batched_of(g, inner)? {
        g.detach(|| ops.restore_all(&snapshot))
            .map_err(|e| to_py(g, e))?;
        return Ok(capi::none(g));
    }
    let split = require_split(g, inner, "restore_all")?;
    let owned = !inner.borrowed();
    let halves = g
        .detach(|| split.restore_all(&snapshot, owned))
        .map_err(|e| to_py(g, e))?;
    list_of(
        g,
        halves.iter().map(|out| half_output(g, inner, &*split, out)),
    )
}

/// How long one wait of `recv` lasts with the interpreter released.
pub(crate) const RECV_WAIT: Duration = Duration::from_millis(50);

/// `recv(delivered)`: waits for the oldest sent half and returns its outputs. It
/// waits in bounded steps, outside the mutex and with the interpreter
/// released, and runs signal handlers between them: an exception they raise
/// leaves the step in flight, and a later `recv` returns it. One `recv` at a
/// time: a second one raises `ConcurrencyError` at once. The result repeats
/// until `delivered` reaches its `seq`, so a signal raised after this returns
/// loses nothing.
pub(crate) fn recv<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "recv")?;
    let [delivered] = a;
    let delivered = capi::to_u64(g, delivered, "delivered")?;
    if let Some(ops) = batched_of(g, inner)? {
        return crate::async_api::recv(g, inner, &*ops, delivered);
    }
    let split = require_split(g, inner, "recv")?;
    if split
        .receiving()
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return Err(error(g, Kind::Concurrency, CONCURRENT_RECV.to_owned()));
    }
    let _receiving = Receiving(split.receiving());
    let owned = !inner.borrowed();
    loop {
        let polled = g
            .detach(|| split.try_recv(owned, delivered))
            .map_err(|e| to_py(g, e))?;
        match polled {
            Polled::Half(out) => return half_output(g, inner, &*split, &out),
            Polled::Busy => return Err(error(g, Kind::Concurrency, CONCURRENT_RECV.to_owned())),
            Polled::Running(half) => {
                let _ = g.detach(|| split.waiter().wait_half(half, RECV_WAIT));
            }
        }
        capi::check_signals(g)?;
    }
}

/// `step(actions)`: one step; `actions` as [`actions_of`] reads them, one
/// row per agent row. Returns the outputs of this step, captured in the same
/// admitted section, so no other call can interleave between the mutation
/// and the copy.
///
/// Registered as `METH_O` (#814): CPython passes `actions` itself, with no
/// argument tuple built per step.
pub(crate) fn step<'py>(g: Gil<'py>, inner: &Inner, actions: Ref<'_>) -> CResult<Mine<'py>> {
    let actions = actions_of(g, inner, actions, Views::Allowed)?;
    inner.with(g, |ops| {
        g.detach(|| ops.step(actions.input()))
            .map_err(|e| to_py(g, e))?;
        outputs_of(g, inner, ops)
    })
}

/// `outputs()`: the last call's outputs, as borrowed views or owned
/// copies (the environment's `outputs` mode).
pub(crate) fn outputs<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    if let Some(ops) = batched_of(g, inner)? {
        drop(ops);
        return Err(to_py(
            g,
            BindError::Engine(EngineError::WrongMode {
                call: "outputs",
                mode: "async",
            }),
        ));
    }
    if split_of(g, inner)?.is_some() {
        return Err(to_py(
            g,
            BindError::Engine(EngineError::WrongMode {
                call: "outputs",
                mode: "pipelined",
            }),
        ));
    }
    inner.with(g, |ops| outputs_of(g, inner, ops))
}

/// The outputs dict, built inside the admitted call that produced them.
fn outputs_of<'py>(g: Gil<'py>, inner: &Inner, ops: &dyn PoolOps) -> CResult<Mine<'py>> {
    if inner.borrowed() {
        return borrowed_views(g, ops);
    }
    owned_dict(g, &ops.outputs().map_err(|e| to_py(g, e))?)
}

/// Owned copies as a dict of `bytearray`s.
pub(crate) fn owned_dict<'py>(g: Gil<'py>, o: &Owned) -> CResult<Mine<'py>> {
    let d = capi::dict(g)?;
    let obs = list_of(
        g,
        o.observations.iter().map(|leaf| capi::bytearray(g, leaf)),
    )?;
    capi::dict_set(g, &d, c"observations", &obs)?;
    let term = list_of(
        g,
        o.terminal_observations
            .iter()
            .map(|leaf| capi::bytearray(g, leaf)),
    )?;
    capi::dict_set(g, &d, c"terminal_observations", &term)?;
    if !o.state.is_empty() {
        let state = list_of(g, o.state.iter().map(|leaf| capi::bytearray(g, leaf)))?;
        capi::dict_set(g, &d, c"state", &state)?;
    }
    for (key, buf) in [
        (c"rewards", &o.rewards),
        (c"agent_terminated", &o.agent_terminated),
        (c"agent_truncated", &o.agent_truncated),
        (c"alive", &o.alive),
        (c"acting", &o.acting),
        (c"slot_generations", &o.slot_generations),
        (c"episode_terminated", &o.episode_terminated),
        (c"episode_truncated", &o.episode_truncated),
        (c"masks", &o.masks),
    ] {
        capi::dict_set(g, &d, key, &capi::bytearray(g, buf)?)?;
    }
    Ok(d)
}

pub(crate) fn no_format(g: Gil) -> impl FnOnce() -> Raised {
    move || {
        error(
            g,
            Kind::Argument,
            "an observation dtype has no buffer format".to_owned(),
        )
    }
}

/// Borrowed views of every output (ADR-0003): read-only, valid until the
/// next call that writes outputs.
fn borrowed_views<'py>(g: Gil<'py>, ops: &dyn PoolOps) -> CResult<Mine<'py>> {
    let set = ops.views().ok_or_else(no_format(g))?;
    // Per call: a poisoned pool is refused before any view is made.
    let storage = ops.readable_storage().map_err(|e| to_py(g, e))?;
    // The exports are built once per environment and cloned here (#824); the
    // views themselves are new per call, stamped with this call's generation.
    if let Some(cache) = ops
        .export_cell()
        .and_then(|c| c.get_or_build(&storage, set))
    {
        let next = core::cell::Cell::new(0usize);
        return views_dict(g, set, |spec| {
            let index = next.get();
            // At most a few dozen views: the add cannot overflow; if it did,
            // the index would stay put and every later lookup would miss its
            // spec address and fall back to a fresh export.
            if let Some(after) = index.checked_add(1) {
                next.set(after);
            }
            match cache.get(index, spec) {
                Some(export) => view_of(g, &storage, export.clone(), Track::Storage),
                None => new_view(g, &storage, spec, Track::Storage),
            }
        });
    }
    views_dict(g, set, |spec| new_view(g, &storage, spec, Track::Storage))
}

/// The views of `set`, as `view` builds each.
pub(crate) fn views_dict<'py>(
    g: Gil<'py>,
    set: &ViewSet,
    view: impl Fn(&ViewSpec) -> CResult<Mine<'py>>,
) -> CResult<Mine<'py>> {
    let d = capi::dict(g)?;
    let obs = list_of(g, set.observations.iter().map(&view))?;
    capi::dict_set(g, &d, c"observations", &obs)?;
    let term = list_of(g, set.terminal_observations.iter().map(&view))?;
    capi::dict_set(g, &d, c"terminal_observations", &term)?;
    if !set.state.is_empty() {
        let state = list_of(g, set.state.iter().map(&view))?;
        capi::dict_set(g, &d, c"state", &state)?;
    }
    for (key, spec) in &set.others {
        capi::dict_set(g, &d, key, &view(spec)?)?;
    }
    Ok(d)
}

/// `snapshot(id) -> bytes`: the canonical encoding of instance `id`.
pub(crate) fn snapshot<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "snapshot")?;
    let [id] = a;
    let id = capi::to_u32(g, id, "id")?;
    if let Some(ops) = batched_of(g, inner)? {
        // Async: an opaque record for `restore`, as `snapshot_all`.
        let taken = g.detach(|| ops.snapshot(id)).map_err(|e| to_py(g, e))?;
        return snapshot_type::new_object(g, taken);
    }
    inner.with(g, |ops| {
        let bytes = ops.snapshot(id).map_err(|e| to_py(g, e))?;
        capi::bytes(g, &bytes)
    })
}

/// `illegal_actions(id) -> list[int]`: instance `id`'s illegal-but-valid
/// actions replaced in its current episode, per agent slot (sync mode).
pub(crate) fn illegal_actions<'py>(
    g: Gil<'py>,
    inner: &Inner,
    args: Ref<'_>,
) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "illegal_actions")?;
    let [id] = a;
    let id = capi::to_u32(g, id, "id")?;
    inner.with(g, |ops| {
        let counts = ops.illegal_actions(id).map_err(|e| to_py(g, e))?;
        list_of(g, counts.iter().map(|&c| capi::int_u64(g, c.into())))
    })
}

/// `heuristic_actions() -> bytes | None`: a copy of the last step's heuristic
/// actions (ADR-0079 item 3.5), little-endian `int32` `[N, A, discrete
/// heads]`, zero outside heuristic slots; `None` without a heuristic slot.
pub(crate) fn heuristic_actions<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        match ops.heuristic_actions().map_err(|e| to_py(g, e))? {
            Some(bytes) => capi::bytes(g, &bytes),
            None => Ok(capi::none(g)),
        }
    })
}

/// `assignment() -> bytes | None`: a copy of each instance's league
/// opponent (ADR-0088 item 2.3), little-endian `uint32` `[N]`; `None`
/// without a league.
pub(crate) fn assignment<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        match ops.assignment().map_err(|e| to_py(g, e))? {
            Some(bytes) => capi::bytes(g, &bytes),
            None => Ok(capi::none(g)),
        }
    })
}

/// `onnx_loaded() -> dict | None`: the provenance of each ONNX opponent
/// model this pool loaded, by content hash, read from the loaded models at
/// construction (#619); `None` without ONNX opponents.
pub(crate) fn onnx_loaded<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        let loaded = ops.onnx_loaded();
        if loaded.is_empty() {
            return Ok(capi::none(g));
        }
        let d = capi::dict(g)?;
        for (hash, info) in loaded {
            let key = std::ffi::CString::new(hash.as_str())
                .map_err(|_| error(g, Kind::Argument, "a content hash with NUL".to_owned()))?;
            capi::dict_set(g, &d, &key, &crate::onnx_api::info_dict(g, info)?)?;
        }
        Ok(d)
    })
}

/// `state_hash(id) -> int`: instance `id`'s state hash (sync mode).
pub(crate) fn state_hash<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "state_hash")?;
    let [id] = a;
    let id = capi::to_u32(g, id, "id")?;
    inner.with(g, |ops| {
        let hash = ops.state_hash(id).map_err(|e| to_py(g, e))?;
        capi::int_u64(g, hash)
    })
}

/// `import_record(id, record: bytes)`: imports an untrusted record.
pub(crate) fn import_record<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 2] = exactly(g, args, "import_record")?;
    let [id, record] = a;
    let id = capi::to_u32(g, id, "id")?;
    let record = capi::bytes_of(g, record, "record")?.to_vec();
    inner.with(g, |ops| {
        g.detach(|| ops.import(id, &record))
            .map_err(|e| to_py(g, e))?;
        Ok(capi::none(g))
    })
}

/// `encode(ids: list[int]) -> bytes`: the persisted file of `ids` (ADR-0011).
pub(crate) fn encode<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "encode")?;
    let [ids] = a;
    let ids = u32_list(g, ids, "ids")?;
    let file = if let Some(ops) = batched_of(g, inner)? {
        g.detach(|| ops.encode(&ids)).map_err(|e| to_py(g, e))?
    } else if let Some(split) = split_of(g, inner)? {
        g.detach(|| split.encode(&ids)).map_err(|e| to_py(g, e))?
    } else {
        inner.with(g, |ops| {
            g.detach(move || ops.encode(&ids)).map_err(|e| to_py(g, e))
        })?
    };
    capi::bytes(g, &file)
}

/// `load(data: bytes, ids, max_instances, max_decoded_bytes)`: loads a persisted
/// file. `data` must be exactly `bytes`: it is immutable, and the argument tuple
/// keeps it alive while the interpreter is released.
pub(crate) fn load<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 4] = exactly(g, args, "load")?;
    let [data, ids, max_instances, max_decoded_bytes] = a;
    let data = capi::bytes_of(g, data, "data")?;
    let mut limits = tessera_rl_engine::DecodeLimits::default();
    if !max_instances.is_none() {
        limits.max_instances = capi::to_u32(g, max_instances, "max_instances")?;
    }
    if !max_decoded_bytes.is_none() {
        limits.max_decoded_bytes = capi::to_u64(g, max_decoded_bytes, "max_decoded_bytes")?;
    }
    let ids = if ids.is_none() {
        None
    } else {
        Some(u32_list(g, ids, "ids")?)
    };
    let batched = batched_of(g, inner)?;
    let split = split_of(g, inner)?;
    if ids.is_some() && (batched.is_some() || split.is_some()) {
        return Err(to_py(
            g,
            BindError::Argument("load with ids is available only in sync mode".to_owned()),
        ));
    }
    if let Some(ops) = batched {
        g.detach(|| ops.load(data, limits))
            .map_err(|e| to_py(g, e))?;
        return Ok(capi::none(g));
    }
    if let Some(split) = split {
        let owned = !inner.borrowed();
        let halves = g
            .detach(|| split.load(data, limits, owned))
            .map_err(|e| to_py(g, e))?;
        return list_of(
            g,
            halves.iter().map(|out| half_output(g, inner, &*split, out)),
        );
    }
    inner.with(g, |ops| {
        g.detach(|| ops.load(data, ids.as_deref(), limits))
            .map_err(|e| to_py(g, e))?;
        Ok(capi::none(g))
    })
}

/// `fork(src, dst: list[int])`: copies instance `src` into `dst`.
pub(crate) fn fork<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 2] = exactly(g, args, "fork")?;
    let [src, dst] = a;
    let src = capi::to_u32(g, src, "src")?;
    let dst = u32_list(g, dst, "dst")?;
    inner.with(g, |ops| {
        g.detach(|| ops.fork(src, &dst)).map_err(|e| to_py(g, e))?;
        Ok(capi::none(g))
    })
}

/// `_make_archive(snapshots: list[bytes]) -> (Archive, digest, len)`:
/// an archive of this environment (ADR-0075) from instance records as
/// `snapshot(i)` returns them.
pub(crate) fn make_archive<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "_make_archive")?;
    let [records] = a;
    let items = capi::list_items(g, records, "snapshots")?;
    let mut bytes = Vec::with_capacity(items.len());
    for item in &items {
        bytes.push(capi::bytes_of(g, item.as_ref(), "a snapshot")?.to_vec());
    }
    let built = if let Some(ops) = batched_of(g, inner)? {
        g.detach(|| ops.make_archive(&bytes))
    } else if let Some(split) = split_of(g, inner)? {
        g.detach(|| split.make_archive(&bytes))
    } else {
        let records = &bytes;
        inner.with(g, |ops| {
            // `&dyn PoolOps` is not `Send`; the exclusive reborrow is.
            let ops = &mut *ops;
            Ok(g.detach(move || ops.make_archive(records)))
        })?
    };
    let (archive, digest, len) = built.map_err(|e| to_py(g, e))?;
    capi::tuple(
        g,
        vec![
            crate::ffi::archive_type::new_object(g, archive)?,
            capi::int_u64(g, digest)?,
            capi::int_u64(g, u64::try_from(len).unwrap_or(u64::MAX))?,
        ],
    )
}

/// `set_reset_source(archive, weights)`: an `Archive` and `None` or a list
/// of weights, or `None` and `None` for fresh resets (ADR-0075 item 2).
pub(crate) fn set_reset_source<'py>(
    g: Gil<'py>,
    inner: &Inner,
    args: Ref<'_>,
) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 2] = exactly(g, args, "set_reset_source")?;
    let [archive, weights] = a;
    let archive = crate::replay_api::optional_archive(g, archive)?;
    let weights = if weights.is_none() {
        None
    } else {
        Some(u32_list(g, weights, "weights")?)
    };
    let result = if let Some(ops) = batched_of(g, inner)? {
        g.detach(|| ops.set_reset_source(archive.as_ref(), weights))
    } else if let Some(split) = split_of(g, inner)? {
        g.detach(|| split.set_reset_source(archive.as_ref(), weights))
    } else {
        inner.with(g, |ops| {
            Ok(g.detach(|| ops.set_reset_source(archive.as_ref(), weights)))
        })?
    };
    result.map_err(|e| to_py(g, e))?;
    Ok(capi::none(g))
}

/// `reset_from(ids, entries, delivered)`: resets `ids` from the archive
/// entries `entries` (ADR-0075 item 5). Sync and Inline return the outputs,
/// as `reset`; Async delivers the ids at the next `recv` (`delivered` as in
/// `reset`); Pipelined mode has no partial reset (`CapabilityError`).
pub(crate) fn reset_from<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a = positional(g, args, "reset_from", 3)?;
    let (Some(ids), Some(entries)) = (a.first().copied().flatten(), a.get(1).copied().flatten())
    else {
        return Err(error(
            g,
            Kind::Argument,
            "reset_from takes ids and entries".to_owned(),
        ));
    };
    let ids = u32_list(g, ids, "ids")?;
    let entries = u32_list(g, entries, "entries")?;
    if let Some(ops) = batched_of(g, inner)? {
        let delivered = a
            .get(2)
            .copied()
            .flatten()
            .map_or(Ok(0), |d| capi::to_u64(g, d, "delivered"))?;
        g.detach(|| ops.reset_from(&ids, &entries, delivered))
            .map_err(|e| to_py(g, e))?;
        return Ok(capi::none(g));
    }
    if split_of(g, inner)?.is_some() {
        return Err(to_py(
            g,
            BindError::Capability(
                "reset_from is not available in pipelined mode: it has no partial reset".to_owned(),
            ),
        ));
    }
    inner.with(g, |ops| {
        g.detach(|| ops.reset_from(&ids, &entries))
            .map_err(|e| to_py(g, e))?;
        outputs_of(g, inner, ops)
    })
}

/// `is_poisoned() -> bool`.
pub(crate) fn is_poisoned<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    if let Some(ops) = batched_of(g, inner)? {
        let poisoned = g.detach(|| ops.is_poisoned());
        return Ok(capi::boolean(g, poisoned));
    }
    if let Some(split) = split_of(g, inner)? {
        // Detached and outside the guard: this takes the binding mutex.
        let poisoned = g.detach(|| split.is_poisoned());
        return Ok(capi::boolean(g, poisoned));
    }
    inner.with(g, |ops| Ok(capi::boolean(g, ops.is_poisoned())))
}

/// `close()`: frees the pool; idempotent. It takes the reentrancy guard
/// like every other call, so it cannot free a pool another thread is using.
pub(crate) fn close<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    if let Some(ops) = inner.peek(g, |ops| ops.and_then(PoolOps::batched))? {
        g.detach(|| ops.close());
    }
    if let Some(split) = split_of_open(g, inner)? {
        g.detach(|| split.close());
    }
    let ops = inner.take(g)?;
    g.detach(move || drop(ops));
    Ok(capi::none(g))
}

/// `canvas() -> (width, height) | None`: the canvas of a pool that renders
/// (ADR-0083).
pub(crate) fn canvas<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| match ops.canvas() {
        None => Ok(capi::none(g)),
        Some((w, h)) => capi::tuple(
            g,
            vec![
                capi::int_u64(g, u64::from(w))?,
                capi::int_u64(g, u64::from(h))?,
            ],
        ),
    })
}

/// `render(ids) -> (bytes, overflowed)`: the RGB8 frames of `ids`, drawn
/// from their snapshot records (ADR-0083), and whether each scene
/// overflowed.
pub(crate) fn render<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "render")?;
    let [ids] = a;
    let ids = u32_list(g, ids, "ids")?;
    inner.with(g, |ops| {
        let (frames, overflowed) = ops.render(&ids).map_err(|e| to_py(g, e))?;
        let flags = list_of(g, overflowed.iter().map(|&o| Ok(capi::boolean(g, o))))?;
        capi::tuple(g, vec![capi::bytes(g, &frames)?, flags])
    })
}

/// `epoch_barrier() -> dict`: the barrier of every adaptive subsystem
/// (ADR-0081 item 1.3), in subsystem order; sync mode only. Its keys are
/// fixed (`tessera_rl.EpochReport`): `episodes` (always), then
/// `normalization`, `curriculum` and `league`, each `None` when the pool
/// has no such subsystem (or, for `curriculum` and `league`, when it is
/// frozen).
pub(crate) fn epoch_barrier<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        let b = g.detach(|| ops.epoch_barrier()).map_err(|e| to_py(g, e))?;
        barrier_dict(g, &b)
    })
}

fn barrier_dict<'py>(g: Gil<'py>, barrier: &crate::env::Barrier) -> CResult<Mine<'py>> {
    let out = capi::dict(g)?;
    let stats = &barrier.report.episodes;
    let episodes = capi::dict(g)?;
    capi::dict_set(g, &episodes, c"count", &capi::int_u64(g, stats.count)?)?;
    capi::dict_set(
        g,
        &episodes,
        c"sum_return",
        &capi::float(g, stats.sum_return)?,
    )?;
    capi::dict_set(
        g,
        &episodes,
        c"sum_length",
        &capi::float(g, stats.sum_length)?,
    )?;
    capi::dict_set(
        g,
        &episodes,
        c"return_mean",
        &capi::float(g, stats.return_mean)?,
    )?;
    capi::dict_set(
        g,
        &episodes,
        c"return_m2",
        &capi::float(g, stats.return_m2)?,
    )?;
    capi::dict_set(g, &episodes, c"aborted", &capi::int_u64(g, stats.aborted)?)?;
    capi::dict_set(g, &out, c"episodes", &episodes)?;
    let normalization = match barrier.normalization {
        None => capi::none(g),
        Some(frozen) => {
            let sub = capi::dict(g)?;
            capi::dict_set(g, &sub, c"frozen", &capi::boolean(g, frozen))?;
            sub
        }
    };
    capi::dict_set(g, &out, c"normalization", &normalization)?;
    let curriculum = match &barrier.report.curriculum {
        None => capi::none(g),
        Some(changes) => {
            let sub = capi::dict(g)?;
            let ids = list_of(
                g,
                changes.ids.iter().map(|&i| capi::int_u64(g, u64::from(i))),
            )?;
            capi::dict_set(g, &sub, c"changed", &ids)?;
            sub
        }
    };
    capi::dict_set(g, &out, c"curriculum", &curriculum)?;
    let league = match &barrier.report.league {
        None => capi::none(g),
        Some(report) => {
            let sub = capi::dict(g)?;
            capi::dict_set(g, &sub, c"submitted", &capi::int_u64(g, report.applied)?)?;
            capi::dict_set(g, &sub, c"dropped", &capi::int_u64(g, report.dropped)?)?;
            capi::dict_set(
                g,
                &sub,
                c"uniform_fallback",
                &capi::boolean(g, report.uniform_fallback),
            )?;
            sub
        }
    };
    capi::dict_set(g, &out, c"league", &league)?;
    Ok(out)
}

/// `freeze_normalization(frozen)`: stops or restarts accumulation
/// (ADR-0078 item 5.6); sync mode only.
pub(crate) fn freeze_normalization<'py>(
    g: Gil<'py>,
    inner: &Inner,
    args: Ref<'_>,
) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "freeze_normalization")?;
    let [frozen] = a;
    let frozen = capi::to_bool(g, frozen, "frozen")?;
    inner.with(g, |ops| {
        ops.freeze_normalization(frozen).map_err(|e| to_py(g, e))?;
        Ok(capi::none(g))
    })
}

/// `targets() -> list[int]`: every slot's curriculum targets, field by
/// field in `layout()["adaptive"]` order (ADR-0081, #613).
pub(crate) fn targets<'py>(g: Gil<'py>, inner: &Inner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        let values = ops.targets().map_err(|e| to_py(g, e))?;
        list_of(g, values.iter().map(|&v| capi::int_i64(g, v)))
    })
}

/// `set_targets(ids, fields, values)`: sets field `fields[k]` of slot
/// `ids[k]`'s target to `values[k]`; every change is checked before any
/// write, and each applies at that slot's next reset (ADR-0081 item 5.3).
pub(crate) fn set_targets<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 3] = exactly(g, args, "set_targets")?;
    let [ids, fields, values] = a;
    let ids = u32_list(g, ids, "ids")?;
    let fields = u32_list(g, fields, "fields")?;
    let values = capi::list_items(g, values, "values")?
        .into_iter()
        .map(|item| capi::to_i64(g, item.as_ref(), "values"))
        .collect::<CResult<Vec<i64>>>()?;
    inner.with(g, |ops| {
        ops.set_targets(&ids, &fields, &values)
            .map_err(|e| to_py(g, e))?;
        Ok(capi::none(g))
    })
}

/// `scene(id) -> (bytes, overflowed)`: instance `id`'s scene as
/// [`render_api::PRIM_RECORD`](crate::render_api::PRIM_RECORD)-byte records.
pub(crate) fn scene<'py>(g: Gil<'py>, inner: &Inner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let a: [Ref<'_>; 1] = exactly(g, args, "scene")?;
    let [id] = a;
    let id = capi::to_u32(g, id, "id")?;
    inner.with(g, |ops| {
        let (prims, overflowed) = ops.scene(id).map_err(|e| to_py(g, e))?;
        let mut out = Vec::with_capacity(prims.len() * crate::render_api::PRIM_RECORD);
        for p in &prims {
            crate::render_api::encode_prim(p, &mut out);
        }
        capi::tuple(g, vec![capi::bytes(g, &out)?, capi::boolean(g, overflowed)])
    })
}
