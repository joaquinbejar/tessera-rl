// SPDX-License-Identifier: MIT OR Apache-2.0

//! The synthetic search environments of ADR-0104's benches (#826):
//! `Lattice` (Go-like, `Discrete(362)`, drifting legal count) and `Heads`
//! (`MultiDiscrete([16, 16, 16])`, a product of per-head legal sets).

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test helpers: a failure is the assertion"
)]

#[path = "support/heads.rs"]
mod heads;
#[path = "support/lattice.rs"]
mod lattice;

use core::num::NonZeroU32;

use heads::{Heads, HeadsConfig, JOINTS, head_rows, joint_legal};
use lattice::{ACTIONS, Lattice, LatticeConfig, legal_count, legal_mask};
use tessera_rl_core::Environment;
use tessera_rl_engine::{ActionInput, AutoReset, EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_num::identity::Seed;
use tessera_rl_search::{Evaluator, EvaluatorError, Mcts, PuctConfig, SearchOptions, SearchPool};

/// Uniform priors and zero values, for any environment.
struct Uniform;

impl<E: Environment> Evaluator<E> for Uniform {
    fn evaluate(
        &mut self,
        _: &[Record<E>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        // Priors must sum to 1 over all actions of each leaf.
        let per_leaf = priors.len() / values.len().max(1);
        priors.fill(1.0 / f64::from(u32::try_from(per_leaf).unwrap()));
        values.fill(0.0);
        Ok(())
    }
}

fn lattice_cfg(start: u16, end: u16, plies: u16) -> LatticeConfig {
    LatticeConfig {
        legal_start: start,
        legal_end: end,
        plies,
    }
}

fn heads_cfg(legal: [u8; 3]) -> HeadsConfig {
    HeadsConfig {
        legal0: legal[0],
        legal1: legal[1],
        legal2: legal[2],
        plies: 8,
    }
}

/// A started one-instance game pool of `E`, auto-reset off.
macro_rules! game {
    ($env:ty, $cfg:expr, $seed:expr) => {{
        let options = PoolOptions {
            auto_reset: AutoReset::Disabled,
            ..PoolOptions::new(NonZeroU32::MIN, Seed::new($seed))
        };
        let mut p = EnvPool::<$env, Masked>::with_masks($cfg, options).unwrap();
        p.reset_all(Reseed::Keep).unwrap();
        p
    }};
}

/// A PUCT search of `$sims` simulations, batch 8, in a pool of 128 slots,
/// run once from `$root` with uniform priors.
macro_rules! search {
    ($env:ty, $cfg:expr, $root:expr, $sims:expr) => {{
        let o = SearchOptions::new(NonZeroU32::new(128).unwrap(), NonZeroU32::new(8).unwrap());
        let pool = SearchPool::<$env, Masked>::new($cfg, o, $root, EnvPool::with_masks).unwrap();
        let mut pc = PuctConfig::default();
        pc.simulations = $sims;
        let mut m = Mcts::new(pool, pc).unwrap();
        m.run(&mut Uniform).unwrap();
        m
    }};
}

/// The first legal action of the pool's instance 0, from its exported mask.
fn first_legal(p: &EnvPool<Lattice, Masked>) -> i32 {
    let masks = p.outputs().unwrap().masks();
    let k = masks[..ACTIONS].iter().position(|m| m.get()).unwrap();
    i32::try_from(k).unwrap()
}

fn step(p: &mut EnvPool<Lattice, Masked>, a: i32) {
    p.step(ActionInput {
        discrete: &[a],
        continuous: &[],
    })
    .unwrap();
}

#[test]
fn test_lattice_mask_has_the_drifting_legal_count_at_every_ply() {
    for (start, end) in [(362, 362), (200, 200), (362, 50), (50, 362)] {
        let cfg = lattice_cfg(start, end, 200);
        let mut p = game!(Lattice, cfg.clone(), 3);
        for ply in 0..200u16 {
            let state = *p.snapshot(0).unwrap().state();
            assert_eq!(state.ply, ply);
            let want = legal_count(&cfg, ply);
            let mask = legal_mask(&cfg, &state);
            assert_eq!(
                mask.iter().filter(|&&m| m).count(),
                want,
                "{start}->{end} ply {ply}"
            );
            // The engine's exported mask is the environment's.
            let exported: Vec<bool> = p.outputs().unwrap().masks()[..ACTIONS]
                .iter()
                .map(|m| m.get())
                .collect();
            assert_eq!(exported, mask.to_vec(), "{start}->{end} ply {ply}");
            if ply + 1 < 200 {
                let a = first_legal(&p);
                step(&mut p, a);
            }
        }
        // The ends of the drift are exact.
        assert_eq!(legal_count(&cfg, 0), usize::from(start));
        assert_eq!(legal_count(&cfg, 199), usize::from(end));
    }
}

#[test]
fn test_lattice_same_seed_and_actions_give_identical_records_and_masks() {
    let cfg = lattice_cfg(362, 50, 40);
    let mut a = game!(Lattice, cfg.clone(), 11);
    let mut b = game!(Lattice, cfg.clone(), 11);
    for _ in 0..20 {
        let act = first_legal(&a);
        step(&mut a, act);
        step(&mut b, act);
        assert_eq!(a.snapshot(0).unwrap().hash(), b.snapshot(0).unwrap().hash());
    }
    // A record restored into another pool (another seed) gives the same
    // mask: the mask is a pure function of the state and the config.
    let record = a.snapshot(0).unwrap();
    let mut c = game!(Lattice, cfg, 99);
    c.restore(0, &record).unwrap();
    assert_eq!(
        a.outputs().unwrap().masks()[..ACTIONS],
        c.outputs().unwrap().masks()[..ACTIONS]
    );
    assert_eq!(c.snapshot(0).unwrap().hash(), record.hash());
}

#[test]
fn test_heads_legal_joints_are_the_product_of_the_head_counts() {
    for (legal, want) in [([2, 4, 5], 40), ([5, 8, 10], 400)] {
        let cfg = heads_cfg(legal);
        let root = game!(Heads, cfg.clone(), 5).snapshot(0).unwrap();
        let rows = head_rows(&cfg, root.state());
        let from_rows = (0..JOINTS).filter(|&j| joint_legal(&rows, j)).count();
        assert_eq!(from_rows, want);
        // The search pool's view: after one call the root's evaluated block
        // holds exactly the legal joints, each with a positive prior.
        let m = search!(Heads, cfg, &root, 64);
        let s = m.pool();
        let r = s.root();
        let with_prior: Vec<u32> = (0..JOINTS)
            .filter(|&j| s.edge_stats(r, j).unwrap().prior > 0.0)
            .collect();
        assert_eq!(with_prior.len(), want, "{legal:?}");
        assert!(with_prior.iter().all(|&j| joint_legal(&rows, j)));
    }
}

#[test]
fn test_lattice_and_heads_search_runs_and_selects_a_legal_action() {
    for (start, end) in [(362, 362), (200, 200), (50, 50), (362, 50)] {
        let cfg = lattice_cfg(start, end, 200);
        let root = game!(Lattice, cfg.clone(), 7).snapshot(0).unwrap();
        let mask = legal_mask(&cfg, root.state());
        let mut m = search!(Lattice, cfg, &root, 64);
        let a = m.select_action(0.0).unwrap();
        assert!(mask[usize::try_from(a).unwrap()], "{start}->{end}: {a}");
    }
    for legal in [[2, 4, 5], [5, 8, 10]] {
        let cfg = heads_cfg(legal);
        let root = game!(Heads, cfg.clone(), 7).snapshot(0).unwrap();
        let rows = head_rows(&cfg, root.state());
        let mut m = search!(Heads, cfg, &root, 64);
        let j = m.select_action(0.0).unwrap();
        assert!(joint_legal(&rows, j), "{legal:?}: {j}");
    }
}
