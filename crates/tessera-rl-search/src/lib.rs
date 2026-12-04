// SPDX-License-Identifier: MIT OR Apache-2.0

//! Search over real environment instances (SPEC 9, ADR-0043): the bounded
//! [`SearchPool`] of node records, expanded in batch through a scratch
//! [`EnvPool`](tessera_rl_engine::EnvPool).
//!
//! The pool allocates everything at construction; expansion, eviction and
//! re-rooting allocate nothing. Every operation that can fail checks
//! everything before it changes the tree, so an error leaves the tree and
//! its counters exactly as they were.
//!
//! # Environment checks
//!
//! Checks for environment crates' tests (a dev-dependency):
//!
//! - [`check_head_activity`] (ADR-0086 decision 6): an environment that
//!   declares `ActionMask::head_active` ignores its inactive heads in the
//!   step, so search's canonical joints stand for every game action once.

mod arena;
mod block_cursor;
mod determinize;
mod error;
mod evaluator;
mod evict;
mod group;
mod gumbel;
mod handle;
mod head_activity;
mod journal;
mod mcts;
mod noise;
mod obs_layout;
mod options;
mod pool;
mod stacks;
mod value;

pub use arena::ArenaStats;
pub use determinize::{
    Determinization, ROLLOUT, SAMPLER, rollout_identity, rollout_salt, sampler_identity,
    sampler_salt,
};
pub use error::SearchError;
pub use evaluator::{Evaluator, EvaluatorError, LeafBatch, PRIOR_SUM_TOLERANCE};
pub use group::{
    CAPACITY_EXTRA, DEFAULT_GROUP_BUDGET, FIXED_PER_TREE, GroupError, GroupFailure, MAX_TREES,
    SearchGroup,
};
pub use gumbel::{GUMBEL_BYTES_PER_ACTION, GumbelConfig, RootSelection};
pub use handle::{EdgeStats, NodeHandle};
pub use head_activity::{HeadActivityError, HeadActivityReport, check_head_activity};
pub use mcts::{Mcts, PUCT_FORMULA, PuctConfig, RootNoise};
pub use obs_layout::{LeafLayout, SetLayout, observation_layout};
pub use options::{Eviction, SearchOptions};
pub use pool::{MAX_JOINT_ACTIONS, SearchPool};
pub use value::{ReturnSource, ValueMode};

#[cfg(test)]
mod arena_tests;
#[cfg(test)]
mod block_lookup_tests;
#[cfg(test)]
mod edge_block_tests;
#[cfg(test)]
mod evict_diag_tests;
#[cfg(test)]
mod evict_tests;
#[cfg(test)]
mod journal_tests;
#[cfg(test)]
mod reroot_walk_tests;
#[cfg(test)]
mod root_walk_tests;
#[cfg(test)]
mod tests;
