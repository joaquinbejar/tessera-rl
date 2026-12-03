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
//! the call counter, and each call's `Ok` or error. #826 (ADR-0107): the
//! same matrix with an edge capacity of 64 entries per node slot (ample,
//! at least `J` in every scenario, so edges never evict) prints its own
//! `DIGEST826L` lines, which must equal the `DIGEST825` lines of the same
//! build. Scenarios: PUCT with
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
    fn bytes(&mut self, data: &[u8]) {
        for &byte in data {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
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
        for (leaf, record) in leaves.iter().enumerate() {
            let hash = record.hash().get();
            let row = priors.get_mut(leaf * width..(leaf + 1) * width).unwrap();
            for (action, prior) in row.iter_mut().enumerate() {
                let byte = (hash >> ((action % 8) * 8)) & 0xFF;
                *prior = 1.0 + f64::from(u32::try_from(byte).unwrap());
            }
            let total: f64 = row.iter().sum();
            for prior in row.iter_mut() {
                *prior /= total;
            }
            let value = f64::from(u32::try_from((hash >> 48) & 0xFFFF).unwrap()) / 32_767.5 - 1.0;
            *values.get_mut(leaf).unwrap() = value;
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

std::thread_local! {
    /// Whether this test thread builds its pools with an edge capacity.
    static LISTS: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Trees observed with an edge allocator in the current scenario.
    static ARENA_TREES: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

/// Ample edge entries per node slot: at least `J` in every scenario.
const ENTRIES_PER_SLOT: u32 = 64;

fn options(capacity: u32, batch: u32, eviction: Eviction) -> SearchOptions {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(batch).unwrap(),
    );
    o.eviction = eviction;
    if LISTS.with(core::cell::Cell::get) {
        o.edge_capacity = NonZeroU32::new(capacity.checked_mul(ENTRIES_PER_SLOT).unwrap());
    }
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
fn observe<E, M>(dig: &mut Digest, tree: &mut Mcts<E, M>, temperature_one: bool)
where
    E: Environment<
            Config: Sync,
            State: Send,
            Header: Send + RecordLayout<Adaptive: AdaptiveValues<E::Config>>,
        >,
    M: MaskProvider<E>,
{
    // With the switch on, every observed tree must run the allocator, or
    // the comparison with DIGEST825 would be vacuous.
    if LISTS.with(core::cell::Cell::get) {
        assert!(tree.pool().arena_stats().is_some(), "a tree without Lists");
        ARENA_TREES.with(|n| n.set(n.get() + 1));
    }
    let actions = tree.pool().actions();
    let mut visits = vec![0u32; usize::try_from(actions).unwrap()];
    tree.root_visits(&mut visits);
    for count in &visits {
        dig.u64(u64::from(*count));
    }
    let root = tree.pool().root();
    for action in 0..actions {
        let stats = tree.pool().edge_stats(root, action).unwrap();
        dig.u64(u64::from(stats.visits));
        dig.u64(stats.value.to_bits());
        dig.u64(stats.prior.to_bits());
        dig.u64(u64::from(stats.expanded));
        dig.u64(u64::from(stats.virtual_loss));
    }
    if let Some(pi) = tree.improved_policy() {
        for prob in pi {
            dig.u64(prob.to_bits());
        }
    }
    if let Some(considered) = tree.considered() {
        for action in considered {
            dig.u64(u64::from(*action));
        }
    }
    dig.u64(tree.calls());
    dig.u64(tree.select_action(0.0).map_or(u64::MAX, u64::from));
    if temperature_one {
        dig.u64(tree.select_action(1.0).map_or(u64::MAX, u64::from));
    }
}

fn outcome<T, X>(d: &mut Digest, r: &Result<T, X>) {
    d.u64(u64::from(r.is_ok()));
}

/// PUCT without eviction, three calls.
fn digest_puct() -> u64 {
    let mut dig = Digest(1);
    let mut tree = connect4("33", 4_096, Eviction::Strict, puct(256, 8));
    for _ in 0..3 {
        let res = tree.run(&mut Canned::new());
        outcome(&mut dig, &res);
        observe(&mut dig, &mut tree, false);
    }
    dig.0
}

/// PUCT under `Eviction::Oldest` in a small pool, four calls.
fn digest_oldest() -> u64 {
    let mut dig = Digest(2);
    let mut tree = connect4("", 64, Eviction::Oldest, puct(128, 8));
    for _ in 0..4 {
        let res = tree.run(&mut Canned::new());
        outcome(&mut dig, &res);
        observe(&mut dig, &mut tree, false);
    }
    dig.0
}

fn noisy(simulations: u32, batch_size: u32) -> PuctConfig {
    let mut cfg = puct(simulations, batch_size);
    cfg.noise = Some(RootNoise {
        alpha: 0.3,
        epsilon: 0.25,
    });
    cfg
}

/// Dirichlet root noise, with a temperature 1 selection (the call's
/// stream).
fn digest_noise() -> u64 {
    let mut dig = Digest(3);
    let mut tree = connect4("", 4_096, Eviction::Strict, noisy(128, 4));
    for _ in 0..2 {
        let res = tree.run(&mut Canned::new());
        outcome(&mut dig, &res);
        observe(&mut dig, &mut tree, true);
    }
    dig.0
}

/// A Gumbel root considering 4 actions.
fn digest_gumbel() -> u64 {
    let mut dig = Digest(4);
    let mut gumbel = GumbelConfig::default();
    gumbel.m = 4;
    let mut cfg = puct(64, 4);
    cfg.root = RootSelection::Gumbel(gumbel);
    let mut tree = connect4("33", 4_096, Eviction::Strict, cfg);
    let res = tree.run(&mut Canned::new());
    outcome(&mut dig, &res);
    observe(&mut dig, &mut tree, false);
    dig.0
}

/// Rollbacks after evaluator failures at a call's 2nd and 1st batches,
/// under `Eviction::Oldest`, between successful calls.
fn digest_rollback() -> u64 {
    let mut dig = Digest(5);
    let mut tree = connect4("", 64, Eviction::Oldest, puct(128, 8));
    for fail_at in [None, Some(2), None, Some(1), None] {
        let mut eval = Canned::new();
        eval.fail_at = fail_at;
        let res = tree.run(&mut eval);
        outcome(&mut dig, &res);
        // Not `tree_hash`: ADR-0104 decision 9 changes it by design.
        observe(&mut dig, &mut tree, false);
    }
    dig.0
}

/// A `SearchGroup` of three trees with noise under `Eviction::Oldest`.
fn digest_group() -> u64 {
    let mut dig = Digest(6);
    let slots = ["", "1", "12"]
        .iter()
        .map(|moves| connect4(moves, 64, Eviction::Oldest, noisy(90, 4)))
        .collect();
    let mut group = SearchGroup::new(&Connect4Config {}, slots, DEFAULT_GROUP_BUDGET).unwrap();
    for _ in 0..2 {
        let res = group.run(&mut Canned::new());
        outcome(&mut dig, &res);
        for slot in 0..3 {
            observe(&mut dig, group.slot_mut(slot).unwrap(), false);
        }
    }
    dig.0
}

/// `MultiDiscrete` (ADR-0086): Picker under PUCT and under a Gumbel root.
fn digest_multidiscrete() -> u64 {
    let mut dig = Digest(7);
    let options_one = PoolOptions {
        auto_reset: AutoReset::Disabled,
        ..PoolOptions::new(NonZeroU32::MIN, Seed::new(5))
    };
    let mut env =
        EnvPool::<Picker, Masked>::with_masks(PickerConfig::default(), options_one).unwrap();
    env.reset_all(Reseed::Keep).unwrap();
    let root = env.snapshot(0).unwrap();
    for root_sel in [
        RootSelection::Puct,
        RootSelection::Gumbel(GumbelConfig::default()),
    ] {
        let mut cfg = puct(64, 8);
        cfg.root = root_sel;
        let pool = SearchPool::new(
            PickerConfig::default(),
            options(4_096, 8, Eviction::Strict),
            &root,
            EnvPool::with_masks,
        )
        .unwrap();
        let mut tree = Mcts::new(pool, cfg).unwrap();
        assert_eq!(tree.pool().actions(), picker::NVEC.iter().product::<u32>());
        let res = tree.run(&mut Canned::new());
        outcome(&mut dig, &res);
        observe(&mut dig, &mut tree, false);
    }
    dig.0
}

/// Determinized Leduc (ADR-0046), two samples.
fn digest_leduc() -> u64 {
    let mut dig = Digest(8);
    let options_one = PoolOptions {
        auto_reset: AutoReset::Disabled,
        ..PoolOptions::new(NonZeroU32::MIN, Seed::new(11))
    };
    let mut env = EnvPool::<Leduc, Masked>::with_masks(LeducConfig {}, options_one).unwrap();
    env.reset_all(Reseed::Keep).unwrap();
    let root = env.snapshot(0).unwrap();
    for sample_index in 0..2 {
        let how = Determinization {
            agent: AgentSlot::new(0, 2).unwrap(),
            sampler_seed: Seed::new(1),
            sample_index,
        };
        let pool = SearchPool::new_determinized(
            LeducConfig {},
            options(256, 8, Eviction::Strict),
            &root,
            how,
            EnvPool::with_masks,
        )
        .unwrap();
        let mut tree = Mcts::new(pool, puct(64, 8)).unwrap();
        let res = tree.run(&mut Canned::new());
        outcome(&mut dig, &res);
        observe(&mut dig, &mut tree, false);
    }
    dig.0
}

/// A named scenario of the digest.
type Scenario = (&'static str, fn() -> u64);

/// Every scenario's digest, then their combination, as `<tag> <name> <hex>`
/// lines.
#[expect(
    clippy::print_stderr,
    reason = "the digest is the output, read in the gate log"
)]
fn print_matrix(tag: &str) {
    let scenarios: [Scenario; 8] = [
        ("puct", digest_puct),
        ("oldest", digest_oldest),
        ("noise", digest_noise),
        ("gumbel", digest_gumbel),
        ("rollback", digest_rollback),
        ("group", digest_group),
        ("multidiscrete", digest_multidiscrete),
        ("leduc", digest_leduc),
    ];
    let mut all = Digest(0xcbf2_9ce4_8422_2325);
    for (name, run) in scenarios {
        ARENA_TREES.with(|n| n.set(0));
        let value = run();
        eprintln!("{tag} {name} {value:016x}");
        if LISTS.with(core::cell::Cell::get) {
            let trees = ARENA_TREES.with(core::cell::Cell::get);
            assert!(trees > 0, "{name}: no tree observed");
            eprintln!("ARENA826 {name} trees={trees}");
        }
        all.u64(value);
    }
    eprintln!("{tag} all {:016x}", all.0);
}

#[test]
#[ignore = "the #825 A1 digest, compared between two builds by the gate"]
fn test_results_digest_matrix() {
    print_matrix("DIGEST825");
}

#[test]
#[ignore = "the #826 digest with an edge capacity, compared with DIGEST825 by the gate"]
fn test_results_digest_matrix_with_edge_capacity() {
    LISTS.with(|l| l.set(true));
    print_matrix("DIGEST826L");
}
