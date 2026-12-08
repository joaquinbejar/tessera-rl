// SPDX-License-Identifier: MIT OR Apache-2.0

//! # Tessera
//!
//! Tessera (`tessera-rl`) is a Rust engine for writing and running
//! reinforcement learning environments. It is built around three
//! properties that fast environment libraries rarely offer together:
//!
//! - **Cheap snapshot, restore and fork** of an environment's state, so
//!   search (MCTS, AlphaZero-style self-play) and model-based planning can
//!   run on the real environment.
//! - **Bit-exact determinism**: a counter-based RNG keyed by instance
//!   identity, fixed-point types and frozen math, with golden trajectory
//!   hashes checked in CI.
//! - **A native multi-agent model**: agent slots, action masks, and
//!   simultaneous, sequential and mixed turns in one `Environment` trait.
//!
//! Environments are plain-data Rust structs with a few derives. The engine
//! runs many instances in one pool (inline, or on worker threads pinned
//! where the OS allows)
//! with zero allocations per step. Python bindings expose them through a
//! Gymnasium-compatible interface.
//!
//! Tessera is not a training library. It ships no production trainer; the
//! reference training scripts only validate the environments.
//!
//! ## Status
//!
//! Version 1.0.0. From 1.0, Tessera keeps its 1.x stability promises
//! (Semantic Versioning for the facade Rust API, the tracked Python
//! surface, the registered environments, versioned formats, and host
//! protocols 1 and 2; see the API stability documentation).
//!
//! | Area | State in 1.0.0 |
//! | --- | --- |
//! | Core, engine, macros, numerics (phase 1a) | Implemented: the `Environment` trait and spaces, the canonical encoding and state hashes, the `Sync` and `Inline` pools, auto-reset modes, poisoning, snapshot, restore, fork and branched fork, `debug-checks` for NaN and allocations, the `register!` environment registry |
//! | Python and Gymnasium (phase 1b) | Implemented: `PyO3` bindings (abi3, Python 3.11+), a Gymnasium 1.x `Env` and `VectorEnv`, owned and borrowed outputs, single-agent environments, `MultiDiscrete` and continuous (`Box`) actions |
//! | Masks, turns, modes, search (phase 2) | Implemented: action masks and conditional masks, `Sequential` and `Mixed` turns, the `Pipelined` and `Async` modes, persisted snapshots, `SearchPool` with batched PUCT and the Gumbel root, determinized and privileged search roots, an ONNX evaluator (CPU; Linux glibc, macOS arm64, and musl with a user-supplied musl ONNX Runtime; not available on Windows), Connect Four, Othello and Go 9x9 |
//! | Adapters (phase 2 and 3) | Implemented: PettingZoo AEC and Parallel, PufferLib (Sync and Pipelined), JAX handles (`ordered io_callback` and `tessera_rl.jax.ffi_handle`, CPU) |
//! | Classic games (phase 3) | Implemented: CartPole, MountainCar, Acrobot, Pendulum, Tag, Grid, GridLanes, GridKeyDoor, Gather, Snake, PaddleDuel and BrickWall |
//! | SIMD lanes (phase 3) | Implemented: `LaneStep` over AoS chunks (`tessera/CartPole-v1`), `LaneEnvironment` SoA storage (`tessera/GridLanes-v1`), and `AgentLaneHook` (`AGENT_LANE`), with scalar, SSE4.2, AVX2 and NEON dispatch (AVX-512 excluded until a native CI runner exists) |
//! | RTS (phase 4) | Implemented: `tessera-rl-rts`, with fog of war, multi-head actions and scripted opponents |
//! | Host environments for external crates | Rust API excluded from the 1.x stability promise, host protocols 1 and 2 stable (ADR-0094 item 3): `HostEnvironment` (heap state), `HostPool` (Inline and Sync), author-provided snapshots through `HostSnapshot` (ADR-0073), host protocols 1 and 2 through `tessera-rl-pyffi`'s `export_host_env!`, and `tessera_rl.make` for installed host wheels, with the Gymnasium and PettingZoo adapters; an out-of-tree example in `examples/host_orderbook` |
//! | Markets (phase 4) | Implemented: `tessera-rl-markets`, a limit order book with latency, conditional masks, `Set` observations, `Determinize` and scripted baselines |
//! | Ops and Survival world (phase 4) | Implemented: `tessera-rl-ops` (`tessera/JobShop-v1` and `tessera/Vrp-v1`) and `tessera-rl-world` (`tessera/Survival-v1`) |
//! | Card games, league tooling, rendering and viewer | Implemented: card games (`tessera/Leduc-v1`, `tessera/Lanterns-v1`), `tessera-rl-league` (ratings, matchmaking, curricula and ONNX opponents), `tessera-rl-render` (`render` feature and `tessera_rl.render`), and `tessera_rl.viewer` (local replay and live viewer, experimental); the optional GPU backend value gate (ADR-0097) closed without a GPU implementation, while Python `device="cuda:N"` pinned host-to-device copy outputs are available behind `torch` with CUDA |
//!
//! Known limits of 1.0.0:
//!
//! - The phase 2 exit gate (the AlphaZero-style Connect Four example against the
//!   scripted bot, P2-G1) is **not met** (#154): closed as not met and not
//!   required for 1.0.
//! - The phase 3 gate (ADR-0061 as amended, end-to-end against PufferLib on a
//!   GPU) is **met** in attempt 4 (2026-11-29) with a median per-round ratio
//!   of 1.0289 over nine rounds (attempts 1 to 3 were recorded losses at
//!   0.791, 0.912 and 0.929; #152). Three disclosures apply: Tessera's case
//!   is best of three against Ocean's best of two; the winning case uses
//!   PufferLib's `Multiprocessing` over `make_puffer` while Tessera's own
//!   vector paths are at 0.963 and 0.966; and 3 of 9 rounds are below 1.00.
//! - Host environments have no `Pipelined` or `Async` mode and no host
//!   persistence; the host Rust API and `tessera-rl-pyffi` are excluded from
//!   the 1.x stability promise and may change in a minor release (ADR-0094
//!   item 3; host protocols 1 and 2 are stable).
//! - Windows CI (`windows-python` and `windows-native-wait`) runs on pushes to
//!   `main` and workflow dispatch. Release wheels cover six targets:
//!   `manylinux_2_28` x86-64 and aarch64, `musllinux_1_2` x86-64 and aarch64,
//!   `macosx_13_0_arm64`, and `win_amd64`. There is no macOS x86-64 wheel and
//!   no sdist. The ONNX evaluator is enabled on Linux (musl requires a
//!   user-supplied musl ONNX Runtime) and macOS arm64 wheels, and is **not
//!   available on Windows**.
//! - The environment authoring study runs after 1.0.
//!
//! ## Environments
//!
//! | Id | Crate | Agents | Action |
//! | --- | --- | --- | --- |
//! | `tessera/CartPole-v1` | `tessera-rl-classic` | 1 | `Discrete(2)` |
//! | `tessera/MountainCar-v1` | `tessera-rl-classic` | 1 | `Discrete(3)`, Gymnasium `MountainCar-v0` dynamics |
//! | `tessera/Acrobot-v1` | `tessera-rl-classic` | 1 | `Discrete(3)`, Gymnasium `Acrobot-v1` dynamics |
//! | `tessera/Pendulum-v1` | `tessera-rl-classic` | 1 | `Box(f32, [1])`, Gymnasium `Pendulum-v1` dynamics |
//! | `tessera/Tag-v1` | `tessera-rl-classic` | 2 to 8 | `Discrete(5)`, masked, simultaneous |
//! | `tessera/Grid-v1` | `tessera-rl-classic` | 1 | `Discrete(4)` |
//! | `tessera/GridLanes-v1` | `tessera-rl-classic` | 1 | `Discrete(4)`, lane-wise state (`LaneEnvironment`), `[3, size, size]` pixel observation |
//! | `tessera/GridKeyDoor-v1` | `tessera-rl-classic` | 1 to 4 | `Discrete(5)`, masked, simultaneous, generated worlds |
//! | `tessera/Gather-v1` | `tessera-rl-classic` | 1 | `Discrete(4)`, `Set` observation of up to 8 items (ADR-0082) |
//! | `tessera/Snake-v1` | `tessera-rl-classic` | 1 to 2 | `Discrete(4)`, masked, simultaneous, pixel or state observation |
//! | `tessera/PaddleDuel-v1` | `tessera-rl-classic` | 1 to 2 | `Discrete(3)`, simultaneous, frameskip, pixel or state observation |
//! | `tessera/BrickWall-v1` | `tessera-rl-classic` | 1 | `Discrete(3)`, frameskip, pixel or state observation |
//! | `tessera/Connect4-v1` | `tessera-rl-games` | 2 | `Discrete(7)`, masked, sequential |
//! | `tessera/Leduc-v1` | `tessera-rl-games` | 2 | `Discrete(3)`, masked, sequential, imperfect information |
//! | `tessera/Lanterns-v1` | `tessera-rl-games` | 2 to 5 | `Discrete(50)`, masked, sequential, cooperative, imperfect information |
//! | `tessera/Othello-v1` | `tessera-rl-games` | 2 | `Discrete(65)`, masked, sequential, forced pass |
//! | `tessera/Go9-v1` | `tessera-rl-games` | 2 | `Discrete(82)`, masked, sequential, positional superko |
//! | `tessera/RTS-v1` | `tessera-rl-rts` | 2, or 1 against a scripted opponent | `MultiDiscrete`, multi-head, conditional masks, fog of war |
//! | `tessera/JobShop-v1` | `tessera-rl-ops` | 1 | `Discrete(jobs)`, masked, job shop scheduling |
//! | `tessera/Vrp-v1` | `tessera-rl-ops` | 1 to 8 | `Discrete(customers + 1)`, masked (up to 501 wide), sequential, capacitated vehicle routing |
//! | `tessera/Survival-v1` | `tessera-rl-world` | 16 to 128 | `MultiDiscrete([5, 7])` (move, act), masked, simultaneous, tile window, `Set` of visible agents, respawn, imperfect information |
//! | `tessera/LimitOrderBook-v1` | `tessera-rl-markets` | 2 to 16 | `MultiDiscrete([6, 9, 4, 8])`, conditional masks, simultaneous, latency, `Set` observations, imperfect information |
//!
//! Leduc hold'em rewards and returns are normalized to `[-1, 1]`:
//! multiplying them by 13 gives chips.
//!
//! ## Installation
//!
//! From crates.io:
//!
//! ```toml
//! [dependencies]
//! tessera-rl = "1.0.0"
//! ```
//!
//! From the git tag:
//!
//! ```toml
//! [dependencies]
//! tessera-rl = { git = "https://github.com/joaquinbejar/tessera-rl", tag = "v1.0.0" }
//! ```
//!
//! Depend on the facade `tessera-rl` only: the derive macros resolve their
//! paths through it. The minimum supported Rust version is 1.96 (edition
//! 2024).
//!
//! From PyPI:
//!
//! ```text
//! pip install tessera-rl==1.0.0
//! ```
//!
//! Optional extras install adapters and extensions: `gymnasium`,
//! `pettingzoo`, `jax` and `onnx`. To build the Python extension from a
//! checkout with [maturin](https://www.maturin.rs/) instead, activate a
//! virtual environment first (the `source` line is for Unix shells):
//!
//! ```text
//! python -m venv .venv && source .venv/bin/activate
//! pip install maturin
//! maturin develop --release
//! ```
//!
//! Release files (wheels and the SBOMs on the GitHub release)
//! carry keyless Sigstore attestations: verify a downloaded file with
//! `gh attestation verify <file> -R joaquinbejar/tessera-rl`. Each wheel also
//! holds a `CycloneDX` SBOM of its Rust dependencies under
//! `<dist>.dist-info/sboms/`.
//!
//! ## Quick start
//!
//! An environment is one trait implementation on a plain-data state. This
//! example compiles and runs as a test of this crate.
//!
//! ```
//! use core::num::NonZeroU32;
//! use tessera_rl::prelude::*;
//!
//! #[derive(EnvConfig, Debug, Clone)]
//! pub struct WalkConfig {
//!     #[config(default = 8, range = 1..=100)]
//!     length: u32,
//! }
//!
//! // Plain data: `#[repr(C)]`, no padding, no pointers.
//! #[derive(EnvState, Debug, Clone, Copy, PartialEq, Default)]
//! #[repr(C)]
//! pub struct WalkState {
//!     pos: i32,
//!     steps: u32,
//! }
//!
//! #[derive(Observation)]
//! pub struct WalkObs {
//!     #[space(box(low = -100, high = 100, shape = [2]))]
//!     state: ObsLeaf<i32>,
//! }
//!
//! pub struct Walk;
//!
//! impl Environment for Walk {
//!     type State = WalkState;
//!     type Config = WalkConfig;
//!     type Obs = WalkObs;
//!     type Action = ();
//!     type Header = RecordHeader<1, NoAdaptive>;
//!
//!     const MAX_AGENTS: usize = 1;
//!     const TIER: Tier = Tier::CrossPlatform;
//!
//!     fn observation_space(cfg: &WalkConfig) -> Result<Space, SpaceError> {
//!         WalkObs::space(cfg)
//!     }
//!
//!     fn action_space(_: &WalkConfig) -> Result<Space, SpaceError> {
//!         Ok(Space::Discrete { n: 2 })
//!     }
//!
//!     fn reset(_: &WalkConfig, _: &mut StepRng, state: &mut WalkState) {
//!         *state = WalkState::default();
//!     }
//!
//!     fn step(
//!         cfg: &WalkConfig,
//!         state: &mut WalkState,
//!         actions: &Actions<'_, ()>,
//!         _: &mut StepRng,
//!         out: &mut StepOut<'_>,
//!     ) {
//!         let right = actions.discrete(AgentSlot::FIRST, 0) == Some(1);
//!         state.pos += if right { 1 } else { -1 };
//!         state.steps += 1;
//!         out.set_reward(AgentSlot::FIRST, if right { 1.0 } else { 0.0 });
//!         if state.steps >= cfg.length {
//!             out.end_episode(EpisodeEnd::Terminated);
//!         }
//!     }
//!
//!     fn observe(
//!         _: &WalkConfig,
//!         state: &WalkState,
//!         _: AgentSlot,
//!         _: &mut ObsRng,
//!         out: &mut ObsWriter<'_, '_, WalkObs>,
//!     ) {
//!         if let Some(mut leaf) = out.leaf_mut(WalkObs::STATE) {
//!             leaf.set(0, state.pos);
//!             leaf.set(1, i32::try_from(state.steps).unwrap_or(i32::MAX));
//!         }
//!     }
//! }
//!
//! # fn main() -> Result<(), EngineError> {
//! // Four instances, one seed; every instance has its own random stream.
//! let options = PoolOptions {
//!     auto_reset: AutoReset::SameStep,
//!     ..PoolOptions::new(NonZeroU32::new(4).unwrap(), Seed::new(7))
//! };
//! let mut pool = EnvPool::<Walk, NoMasks>::new(WalkConfig::default(), options)?;
//! pool.reset_all(Reseed::Keep)?;
//!
//! // Snapshot instance 0, step every instance, then restore it.
//! let saved = pool.snapshot(0)?;
//! let actions = [1, 0, 1, 1];
//! let out = pool.step(ActionInput { discrete: &actions, continuous: &[] })?;
//! assert_eq!(out.rewards(), &[1.0, 0.0, 1.0, 1.0]);
//! pool.restore(0, &saved)?;
//! assert_eq!(pool.state_hash(0)?, saved.hash());
//!
//! // Fork: instances 1 to 3 become exact copies of instance 0.
//! pool.fork(0, &[1, 2, 3])?;
//! assert_eq!(pool.state_hash(3)?, pool.state_hash(0)?);
//! # Ok(())
//! # }
//! ```
//!
//! With the `Sync` mode, `with_workers(SyncOptions::new(n))` runs the same
//! pool on `n` worker threads (pinned where the OS allows), with
//! bit-identical results.
//!
//! From Python:
//!
//! ```python
//! import tessera_rl
//!
//! env = tessera_rl.make("tessera/CartPole-v1", num_envs=8, seed=0)
//! ```
//!
//! and, with the `gymnasium` extra, `tessera_rl.gym` provides `TesseraEnv` and
//! `TesseraVectorEnv` for Gymnasium 1.x; Snake and paddle duel are exposed there
//! with one agent (`agents=1`), and with two through PettingZoo.
//!
//! With the `pettingzoo` extra, `tessera_rl.pz.parallel_env` and
//! `tessera_rl.pz.aec_env` expose the multi-agent environments, each only
//! through the PettingZoo interfaces it declares.
//!
//! ## Crates
//!
//! | Crate | Responsibility |
//! | --- | --- |
//! | `tessera-rl` | This facade: re-exports the workspace crates and the `prelude` |
//! | `tessera-rl-core` | The `Environment` trait family, spaces, `StepOut`, errors, canonical encoding |
//! | `tessera-rl-num` | Philox RNG, `Fx32` and `Fx64` fixed point, frozen math, the floating-point scope guard |
//! | `tessera-rl-simd` | Audited fixed-width lane types and runtime ISA dispatch |
//! | `tessera-rl-macros` | The `EnvState`, `EnvConfig`, `Observation` and `StateEnum` derives |
//! | `tessera-rl-engine` | Instance records, output storage, the scheduler, `EnvPool`, snapshot, restore and fork |
//! | `tessera-rl-search` | `SearchPool` and the batched PUCT and Gumbel MCTS helper |
//! | `tessera-rl-onnx` | The ONNX search evaluator (`onnx` feature, ADR-0057) |
//! | `tessera-rl-render` | Bit-exact vector scene rasterizer (`render` feature, ADR-0083) |
//! | `tessera-rl-league` | Populations, Elo and TrueSkill ratings, PFSP and Elo matchmaking (not re-exported by the facade) |
//! | `tessera-rl-classic` | Classic control (CartPole, MountainCar, Acrobot, Pendulum), grid worlds (Grid, GridLanes, GridKeyDoor), Gather, Snake, PaddleDuel, BrickWall and Tag |
//! | `tessera-rl-games` | Connect Four, Leduc hold'em, Lanterns, Othello and Go 9x9 |
//! | `tessera-rl-rts` | Real-time strategy environment (`tessera/RTS-v1`) |
//! | `tessera-rl-markets` | The limit order book, `tessera/LimitOrderBook-v1` |
//! | `tessera-rl-ops` | Job shop scheduling and vehicle routing, `tessera/JobShop-v1` and `tessera/Vrp-v1` |
//! | `tessera-rl-world` | The survival world, `tessera/Survival-v1` |
//! | `tessera-rl-pyffi` | Shared CPython boundary and host protocol macro (`export_host_env!`, outside the 1.x stability promise) |
//! | `cargo-tessera-rl` | CLI tool (`cargo tessera`) to scaffold, check and bench Tessera environment crates |
//!
//! The Python bindings (`tessera-rl-py`) are built with maturin and are not
//! a crates.io crate.
//!
//! ## Feature flags
//!
//! | Feature | Default | Effect |
//! | --- | --- | --- |
//! | `search` | yes | `tessera_rl::search`: `SearchPool`, PUCT and Gumbel search |
//! | `simd` | yes | `tessera_rl::simd`: re-exports the lane types and runtime ISA dispatch; a re-export only: `tessera-rl-classic` depends on `tessera-rl-simd` directly, so its lane kernels stay with `--no-default-features` |
//! | `onnx` | no | `tessera_rl::onnx`: the ONNX search evaluator, which loads ONNX Runtime at run time (ADR-0057); implies `search` |
//! | `render` | no | `tessera_rl::render`: rasterizes the vector scenes that `Render::draw` writes from snapshots into RGB8 frames, bit-exact for scenes without floats (ADR-0083) |
//! | `debug-checks` | no | Strict legality checks at the validation boundary (illegal masked actions fail the call), and an invalid agent event, a NaN in state or rewards (outside `#[state(allow_nan)]` fields) or, with `engine::debug::TrackingAllocator` installed, an allocation inside a chunk step poisons the pool (ADR-0055); `engine::DEBUG_CHECKS` reports whether it is on |
//!
//! The Python extension is its own crate and wheel (`pip install
//! tessera-rl`), not a feature.
//!
//! ## Rules for environment authors
//!
//! - State is plain data: `#[repr(C)]`, no padding (use `Reserved<N>`),
//!   no pointers or heap fields; use `Bool8` and `#[derive(StateEnum)]`
//!   instead of `bool` and plain enums. Variable-size data uses a fixed
//!   capacity `Pool<T, CAP>`.
//! - Randomness only through `StepRng` and `ObsRng`.
//! - `reset`, `step` and `observe` are infallible and must not allocate,
//!   lock or make system calls; validation happens at the boundary.
//! - For cross-platform determinism, use the fixed-point types and
//!   `tessera_rl::num::math` instead of the `std` transcendental functions.
//!   This repository enforces that with clippy `disallowed_methods`; a
//!   repository-local `clippy.toml` does not reach a dependent crate, so
//!   set the same lints in your own crate for its simulation kernels.
//!
//! ## Development
//!
//! The workspace's local gate is `make pre-push`: formatting, clippy with
//! `-D warnings`, the Rust and Python tests, documentation and this README
//! check. Other targets include `make bench`, `make gym-equivalence` and
//! `make py-test`. This README is generated from the facade's crate
//! documentation with `cargo-readme` (`make readme`).

pub use tessera_rl_classic as classic;
pub use tessera_rl_core as core;
pub use tessera_rl_engine as engine;
pub use tessera_rl_games as games;
pub use tessera_rl_macros as macros;
pub use tessera_rl_markets as markets;
pub use tessera_rl_num as num;
#[cfg(feature = "onnx")]
pub use tessera_rl_onnx as onnx;
pub use tessera_rl_ops as ops;
#[cfg(feature = "render")]
pub use tessera_rl_render as render;
#[cfg(feature = "search")]
pub use tessera_rl_search as search;
#[cfg(feature = "simd")]
pub use tessera_rl_simd as simd;
pub use tessera_rl_world as world;

/// Environment registration (SPEC 10, ADR-0032, ADR-0054).
pub use tessera_rl_core::envs;
pub use tessera_rl_core::register;
pub use tessera_rl_core::register_host;

pub mod prelude;
