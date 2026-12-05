// SPDX-License-Identifier: MIT OR Apache-2.0

//! Burn tensors from Tessera pool outputs, and actions back (SPEC 14.2,
//! #367).
//!
//! Every function copies once, from the engine's borrowed output views into
//! a new tensor on `device`: the engine's zero-copy contract (SPEC 5.3) ends
//! at its views, and the copy is this adapter's. Rows are the pool's
//! `[instance, agent]` slots in order, so `rows = num_envs * MAX_AGENTS`.
//!
//! # Example
//!
//! A CartPole pool of 4 instances, one step: its observation leaf as a
//! `[4, 4]` tensor, a stand-in policy (a sign rule on the pole angle, column
//! 2: push right when it leans right), the actions back into
//! [`ActionInput::discrete`](tessera_rl_engine::ActionInput), and the
//! step's rewards and termination flags as `[4]` tensors. A pool with
//! action masks, such as Tag's, gives them through [`masks`].
//!
//! ```
//! use core::num::NonZeroU32;
//!
//! use burn::prelude::{Device, Int, Tensor};
//! use tessera_rl_burn::{actions, f32_leaf, flags, rewards};
//! use tessera_rl_classic::{CartPole, CartPoleConfig};
//! use tessera_rl_engine::{ActionInput, EnvPool, PoolOptions, Reseed};
//! use tessera_rl_num::identity::Seed;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let device = Device::flex();
//! let n = NonZeroU32::new(4).ok_or("zero instances")?;
//! let options = PoolOptions::new(n, Seed::new(7));
//! let mut pool = EnvPool::<CartPole>::new(CartPoleConfig::default(), options)?;
//! let out = pool.reset_all(Reseed::Keep)?;
//!
//! // Observations: leaf 0, four f32 per row.
//! let obs: Tensor<2> = f32_leaf(out, 0, 4, &device)?;
//! assert_eq!(obs.dims(), [4, 4]);
//!
//! // The stand-in policy: action 1 where the pole angle is above 0, else 0.
//! let angle: Tensor<1> = obs.slice([0..4, 2..3]).squeeze_dim::<1>(1);
//! let chosen: Tensor<1, Int> = angle.greater_elem(0.0).int();
//! let a: Vec<i32> = actions(chosen);
//! assert_eq!(a.len(), 4);
//!
//! let out = pool.step(ActionInput { discrete: &a, continuous: &[] })?;
//! assert_eq!(rewards(out, &device)?.dims(), [4]);
//! assert_eq!(flags(out.episode_terminated(), &device)?.dims(), [4]);
//! # Ok(())
//! # }
//! ```

mod tensors;

pub use tensors::{AdapterError, actions, f32_leaf, flags, masks, rewards};
