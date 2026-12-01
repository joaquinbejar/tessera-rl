// SPDX-License-Identifier: MIT OR Apache-2.0

//! The agent rows (`alive`, `acting`, `generations`) are rewritten by a
//! step only when an agent event changed them (#817). These tests pin the
//! snapshot contract around that skip: after every step, and after
//! restore, fork and reset over rows that a previous step left in place,
//! an instance's outputs equal those of a fresh pool restored from the
//! same record, and stay equal on the following steps.

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test helpers unwrap and index: a failure is the assertion"
)]

mod common;

use core::num::NonZeroU32;

use common::{CountConfig, Counter};
use tessera_rl_engine::{ActionInput, AutoReset, EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_num::identity::Seed;

type Pool = EnvPool<Counter, Masked>;

/// Agent 1 dies at its first increment above 0 and respawns on the next
/// step: deaths, spawns and generation bumps on most steps.
fn churn(length: u32) -> CountConfig {
    CountConfig {
        kill_at: 0,
        respawn: true,
        length,
        ..CountConfig::default()
    }
}

fn pool_with(n: u32, seed: u64, cfg: CountConfig, mode: AutoReset) -> Pool {
    let options = PoolOptions {
        auto_reset: mode,
        ..PoolOptions::new(NonZeroU32::new(n).unwrap(), Seed::new(seed))
    };
    let mut p = EnvPool::with_masks(cfg, options).unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    p
}

/// Instance `i`'s agent rows, observation, action masks and state hash.
#[derive(Debug, PartialEq)]
struct Rows {
    alive: Vec<bool>,
    acting: Vec<bool>,
    generations: Vec<u32>,
    obs: Vec<u8>,
    masks: Vec<bool>,
    hash: u64,
}

fn rows(p: &Pool, i: usize) -> Rows {
    let out = p.outputs().unwrap();
    let r = |len: usize| i * len..(i + 1) * len;
    let mask_len = out.masks().len() / out.rewards().len();
    let bits = |b: &[tessera_rl_core::Bool8]| b.iter().map(|f| f.get()).collect::<Vec<_>>();
    Rows {
        alive: bits(&out.alive()[r(2)]),
        acting: bits(&out.acting()[r(2)]),
        generations: out.generations()[r(2)].to_vec(),
        obs: out.observation(0).unwrap()[r(16)].to_vec(),
        masks: bits(&out.masks()[r(2 * mask_len)]),
        hash: p.state_hash(u32::try_from(i).unwrap()).unwrap().get(),
    }
}

/// The rows a fresh pool (other size, other seed) shows for `record`.
fn fresh(record: &Record<Counter>, cfg: &CountConfig, mode: AutoReset) -> Rows {
    let mut b = pool_with(3, 77, cfg.clone(), mode);
    b.restore(2, record).unwrap();
    rows(&b, 2)
}

fn step(p: &mut Pool, act: i32) {
    let n = usize::try_from(p.options().num_envs.get()).unwrap();
    p.step(ActionInput {
        discrete: &vec![act; n * 2],
        continuous: &[],
    })
    .unwrap();
}

/// Steps `p` and checks after each step that every instance's rows equal
/// a fresh pool's for its snapshot.
fn steps_match_fresh(p: &mut Pool, cfg: &CountConfig, mode: AutoReset, steps: usize) {
    let n = p.options().num_envs.get();
    for s in 0..steps {
        step(p, i32::try_from(s % 2).unwrap());
        for id in 0..n {
            let i = usize::try_from(id).unwrap();
            let snap = p.snapshot(id).unwrap();
            assert_eq!(
                rows(p, i),
                fresh(&snap, cfg, mode),
                "step {s}, instance {id}"
            );
        }
    }
}

#[test]
fn test_agent_rows_after_each_step_match_a_fresh_pool() {
    for mode in [AutoReset::NextStep, AutoReset::SameStep] {
        for cfg in [churn(4), churn(50), CountConfig::default()] {
            let mut p = pool_with(2, 3, cfg.clone(), mode);
            steps_match_fresh(&mut p, &cfg, mode, 12);
        }
    }
}

#[test]
fn test_agent_rows_after_restore_over_stale_rows_match_a_fresh_pool() {
    let cfg = churn(50);
    let mode = AutoReset::NextStep;
    let mut p = pool_with(2, 3, cfg.clone(), mode);
    // Every snapshot point: agent 1 alive, dead, respawned.
    let snaps: Vec<_> = (0..4)
        .map(|_| {
            step(&mut p, 1);
            p.snapshot(0).unwrap()
        })
        .collect();
    for (k, snap) in snaps.iter().enumerate() {
        for (j, other) in snaps.iter().enumerate() {
            // Instance 0 holds `other`'s rows, then `snap` is restored.
            p.restore(0, other).unwrap();
            p.restore(0, snap).unwrap();
            assert_eq!(rows(&p, 0), fresh(snap, &cfg, mode), "snap {k} over {j}");
        }
    }
    steps_match_fresh(&mut p, &cfg, mode, 6);
}

#[test]
fn test_agent_rows_after_fork_over_stale_rows_match_a_fresh_pool() {
    let cfg = churn(50);
    let mode = AutoReset::NextStep;
    for before in 1..4 {
        let mut p = pool_with(3, 5, cfg.clone(), mode);
        // Instances 1 and 2 diverge from 0 by their seeds, then take 0's
        // record.
        for s in 0..before {
            step(&mut p, s % 2);
        }
        p.fork(0, &[1, 2]).unwrap();
        let snap = p.snapshot(0).unwrap();
        for i in 0..3 {
            assert_eq!(
                rows(&p, i),
                fresh(&snap, &cfg, mode),
                "before {before}, instance {i}"
            );
        }
        steps_match_fresh(&mut p, &cfg, mode, 6);
    }
}

#[test]
fn test_agent_rows_after_reset_over_stale_rows_match_a_fresh_pool() {
    let cfg = churn(50);
    let mode = AutoReset::NextStep;
    for before in 1..4 {
        let mut p = pool_with(2, 9, cfg.clone(), mode);
        for _ in 0..before {
            step(&mut p, 1);
        }
        p.reset_all(Reseed::List(&[Seed::new(11), Seed::new(12)]))
            .unwrap();
        // Generations count occupants across episodes (a reset keeps
        // them), so the reference is a fresh pool restored from the reset
        // record, not a never-stepped pool.
        for id in 0..2 {
            let i = usize::try_from(id).unwrap();
            let snap = p.snapshot(id).unwrap();
            assert_eq!(
                rows(&p, i),
                fresh(&snap, &cfg, mode),
                "before {before}, instance {id}"
            );
        }
        steps_match_fresh(&mut p, &cfg, mode, 6);
    }
}
