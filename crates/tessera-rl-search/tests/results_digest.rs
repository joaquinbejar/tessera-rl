// SPDX-License-Identifier: MIT OR Apache-2.0

//! #825 A1 (ADR-0104): one digest of every observable search result over
//! a fixed matrix, so the gate can run this file on the dense base and on
//! the edge-arena head and require equal digests. Public API only, so the
//! same file compiles on both. `#[ignore]`: run with
//! `cargo test -p tessera-rl-search --test results_digest -- --ignored --nocapture`.
//!
//! Hashed per scenario and call: the root visit count of every action,
//! every root edge's statistics (visits, value bits, prior bits,
//! expanded), `select_action` (temperature 0, and 1 where a stream
//! exists), the improved policy bits and `considered` of a Gumbel root,
//! the call counter, and each call's `Ok` or error. Scenarios: PUCT with
//! no eviction and under `Eviction::Oldest`, Dirichlet noise, a Gumbel
//! root, a rollback after an injected evaluator failure, a `SearchGroup`
//! of three trees, `MultiDiscrete` (Picker), and determinized Leduc.

#![expect(
    clippy::unwrap_used,
    reason = "test helpers: a failure is the assertion"
)]

#[path = "support/picker.rs"]
mod picker;

use core::num::NonZeroU32;

use picker::{Picker, PickerConfig};
use tessera_rl_core::{AdaptiveValues, AgentSlot, Environment, RecordLayout};
use tessera_rl_engine::{
    ActionInput, AutoReset, EnvPool, MaskProvider, Masked, PoolOptions, Record, Reseed,
};
use tessera_rl_games::{Connect4, Connect4Config, Leduc, LeducConfig};
use tessera_rl_num::identity::Seed;
use tessera_rl_search::{
    DEFAULT_GROUP_BUDGET, Determinization, Evaluator, EvaluatorError, Eviction, GumbelConfig, Mcts,
    PuctConfig, RootNoise, RootSelection, SearchGroup, SearchOptions, SearchPool,
};

/// FNV-1a 64 over the bytes fed to it.
struct Digest(u64);

impl Digest {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u64::from(x);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

/// Priors and values from each leaf's record hash; fails at batch `fail_at`
/// (counted from 1) when set.
struct Canned {
    batches: u32,
    fail_at: Option<u32>,
}

impl Canned {
    const fn new() -> Self {
        Self {
            batches: 0,
            fail_at: None,
        }
    }
}

impl<E: Environment> Evaluator<E> for Canned {
    fn evaluate(
        &mut self,
        leaves: &[Record<E>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        self.batches += 1;
        if self.fail_at == Some(self.batches) {
            return Err(EvaluatorError::Failed {
                reason: "injected".to_owned(),
            });
        }
        let width = priors.len() / leaves.len().max(1);
        for (i, r) in leaves.iter().enumerate() {
            let h = r.hash().get();
            let row = priors.get_mut(i * width..(i + 1) * width).unwrap();
            for (a, p) in row.iter_mut().enumerate() {
                let byte = (h >> ((a % 8) * 8)) & 0xFF;
                *p = 1.0 + f64::from(u32::try_from(byte).unwrap());
            }
            let total: f64 = row.iter().sum();
            for p in row.iter_mut() {
                *p /= total;
            }
            let v = f64::from(u32::try_from((h >> 48) & 0xFFFF).unwrap()) / 32_767.5 - 1.0;
            *values.get_mut(i).unwrap() = v;
        }
        Ok(())
    }
}

fn record_connect4(moves: &str) -> Record<Connect4> {
    let options = PoolOptions {
        auto_reset: AutoReset::Disabled,
        ..PoolOptions::new(NonZeroU32::MIN, Seed::new(9))
    };
    let mut p = EnvPool::<Connect4, Masked>::with_masks(Connect4Config {}, options).unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    for ch in moves.chars() {
        let me = p.state(0).unwrap().to_move();
        let mut act = [0, 0];
        *act.get_mut(me).unwrap() = i32::try_from(ch.to_digit(10).unwrap()).unwrap();
        p.step(ActionInput {
            discrete: &act,
            continuous: &[],
        })
        .unwrap();
    }
    p.snapshot(0).unwrap()
}

fn options(capacity: u32, batch: u32, eviction: Eviction) -> SearchOptions {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = eviction;
    o
}

fn connect4(
    moves: &str,
    capacity: u32,
    eviction: Eviction,
    cfg: PuctConfig,
) -> Mcts<Connect4, Masked> {
    let pool = SearchPool::new(
        Connect4Config {},
        options(capacity, cfg.batch_size, eviction),
        &record_connect4(moves),
        EnvPool::with_masks,
    )
    .unwrap();
    Mcts::new(pool, cfg).unwrap()
}

fn puct(simulations: u32, batch_size: u32) -> PuctConfig {
    let mut c = PuctConfig::default();
    c.simulations = simulations;
    c.batch_size = batch_size;
    c
}

/// Every observable output of `m` after a call.
fn observe<E, M>(d: &mut Digest, m: &mut Mcts<E, M>, temperature_one: bool)
where
    E: Environment<
            Config: Sync,
            State: Send,
            Header: Send + RecordLayout<Adaptive: AdaptiveValues<E::Config>>,
        >,
    M: MaskProvider<E>,
{
    let actions = m.pool().actions();
    let mut visits = vec![0u32; usize::try_from(actions).unwrap()];
    m.root_visits(&mut visits);
    for v in &visits {
        d.u64(u64::from(*v));
    }
    let root = m.pool().root();
    for a in 0..actions {
        let s = m.pool().edge_stats(root, a).unwrap();
        d.u64(u64::from(s.visits));
        d.u64(s.value.to_bits());
        d.u64(s.prior.to_bits());
        d.u64(u64::from(s.expanded));
        d.u64(u64::from(s.virtual_loss));
    }
    if let Some(pi) = m.improved_policy() {
        for p in pi {
            d.u64(p.to_bits());
        }
    }
    if let Some(c) = m.considered() {
        for x in c {
            d.u64(u64::from(*x));
        }
    }
    d.u64(m.calls());
    d.u64(m.select_action(0.0).map_or(u64::MAX, u64::from));
    if temperature_one {
        d.u64(m.select_action(1.0).map_or(u64::MAX, u64::from));
    }
}

fn outcome<T, X>(d: &mut Digest, r: &Result<T, X>) {
    d.u64(u64::from(r.is_ok()));
}

#[test]
#[ignore = "the #825 A1 digest, compared between two builds by the gate"]
#[expect(
    clippy::print_stderr,
    reason = "the digest is the output, read in the gate log"
)]
fn test_results_digest_matrix() {
    let mut all = Digest(0xcbf2_9ce4_8422_2325);
    let line = |name: &str, d: &Digest, all: &mut Digest| {
        eprintln!("DIGEST825 {name} {:016x}", d.0);
        all.u64(d.0);
    };

    // PUCT, no eviction, three calls.
    let mut d = Digest(1);
    let mut m = connect4("33", 4_096, Eviction::Strict, puct(256, 8));
    for _ in 0..3 {
        let r = m.run(&mut Canned::new());
        outcome(&mut d, &r);
        observe(&mut d, &mut m, false);
    }
    line("puct", &d, &mut all);

    // PUCT under Eviction::Oldest in a small pool, four calls.
    let mut d = Digest(2);
    let mut m = connect4("", 64, Eviction::Oldest, puct(128, 8));
    for _ in 0..4 {
        let r = m.run(&mut Canned::new());
        outcome(&mut d, &r);
        observe(&mut d, &mut m, false);
    }
    line("oldest", &d, &mut all);

    // Dirichlet root noise, temperature 1 selection (the call's stream).
    let mut d = Digest(3);
    let mut cfg = puct(128, 4);
    cfg.noise = Some(RootNoise {
        alpha: 0.3,
        epsilon: 0.25,
    });
    let mut m = connect4("", 4_096, Eviction::Strict, cfg);
    for _ in 0..2 {
        let r = m.run(&mut Canned::new());
        outcome(&mut d, &r);
        observe(&mut d, &mut m, true);
    }
    line("noise", &d, &mut all);

    // Gumbel root, m = 4.
    let mut d = Digest(4);
    let mut g = GumbelConfig::default();
    g.m = 4;
    let mut cfg = puct(64, 4);
    cfg.root = RootSelection::Gumbel(g);
    let mut m = connect4("33", 4_096, Eviction::Strict, cfg);
    let r = m.run(&mut Canned::new());
    outcome(&mut d, &r);
    observe(&mut d, &mut m, false);
    line("gumbel", &d, &mut all);

    // Rollback: a call failing at its 2nd batch, under Oldest, then a
    // successful call.
    let mut d = Digest(5);
    let mut m = connect4("", 64, Eviction::Oldest, puct(128, 8));
    for fail_at in [None, Some(2), None, Some(1), None] {
        let mut e = Canned::new();
        e.fail_at = fail_at;
        let r = m.run(&mut e);
        outcome(&mut d, &r);
        // Not `tree_hash`: ADR-0104 decision 9 changes it by design.
        observe(&mut d, &mut m, false);
    }
    line("rollback", &d, &mut all);

    // SearchGroup of three trees with noise under Oldest, two calls.
    let mut d = Digest(6);
    let mut cfg = puct(90, 4);
    cfg.noise = Some(RootNoise {
        alpha: 0.3,
        epsilon: 0.25,
    });
    let slots = (0..3)
        .map(|i| connect4(&"1234"[..i], 64, Eviction::Oldest, cfg))
        .collect();
    let mut group = SearchGroup::new(&Connect4Config {}, slots, DEFAULT_GROUP_BUDGET).unwrap();
    for _ in 0..2 {
        let r = group.run(&mut Canned::new());
        outcome(&mut d, &r);
        for i in 0..3 {
            let m = group.slot_mut(i).unwrap();
            observe(&mut d, m, false);
        }
    }
    line("group", &d, &mut all);

    // MultiDiscrete (ADR-0086): Picker, PUCT then Gumbel.
    let mut d = Digest(7);
    let picker_root = {
        let options = PoolOptions {
            auto_reset: AutoReset::Disabled,
            ..PoolOptions::new(NonZeroU32::MIN, Seed::new(5))
        };
        let mut p =
            EnvPool::<Picker, Masked>::with_masks(PickerConfig::default(), options).unwrap();
        p.reset_all(Reseed::Keep).unwrap();
        p.snapshot(0).unwrap()
    };
    for root_sel in [
        RootSelection::Puct,
        RootSelection::Gumbel(GumbelConfig::default()),
    ] {
        let mut cfg = puct(64, 8);
        cfg.root = root_sel;
        let pool = SearchPool::new(
            PickerConfig::default(),
            options(4_096, 8, Eviction::Strict),
            &picker_root,
            EnvPool::with_masks,
        )
        .unwrap();
        let mut m = Mcts::new(pool, cfg).unwrap();
        assert_eq!(m.pool().actions(), picker::NVEC.iter().product::<u32>());
        let r = m.run(&mut Canned::new());
        outcome(&mut d, &r);
        observe(&mut d, &mut m, false);
    }
    line("multidiscrete", &d, &mut all);

    // Determinized Leduc (ADR-0046), two samples.
    let mut d = Digest(8);
    let leduc_root = {
        let options = PoolOptions {
            auto_reset: AutoReset::Disabled,
            ..PoolOptions::new(NonZeroU32::MIN, Seed::new(11))
        };
        let mut p = EnvPool::<Leduc, Masked>::with_masks(LeducConfig {}, options).unwrap();
        p.reset_all(Reseed::Keep).unwrap();
        p.snapshot(0).unwrap()
    };
    for sample_index in 0..2 {
        let how = Determinization {
            agent: AgentSlot::new(0, 2).unwrap(),
            sampler_seed: Seed::new(1),
            sample_index,
        };
        let pool = SearchPool::new_determinized(
            LeducConfig {},
            options(256, 8, Eviction::Strict),
            &leduc_root,
            how,
            EnvPool::with_masks,
        )
        .unwrap();
        let mut m = Mcts::new(pool, puct(64, 8)).unwrap();
        let r = m.run(&mut Canned::new());
        outcome(&mut d, &r);
        observe(&mut d, &mut m, false);
    }
    line("leduc", &d, &mut all);

    eprintln!("DIGEST825 all {:016x}", all.0);
}
