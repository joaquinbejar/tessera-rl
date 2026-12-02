// SPDX-License-Identifier: MIT OR Apache-2.0

//! #823 diagnostic, run by the gate with `--ignored --nocapture`: the
//! `search_step` `puct_256_full_oldest_{1024,16384}` workload (a persistent
//! tree under `Eviction::Oldest`, 256 simulations a call, batch 8), and
//! the histogram of victims per eviction plan after the warm-up.

use core::num::NonZeroU32;

use tessera_rl_engine::{EnvPool, Masked, PoolOptions, Record, Reseed};
use tessera_rl_games::{Connect4, Connect4Config};
use tessera_rl_num::identity::Seed;

use crate::{Evaluator, EvaluatorError, Eviction, Mcts, PuctConfig, SearchOptions, SearchPool};

struct Uniform;

impl Evaluator<Connect4> for Uniform {
    fn evaluate(
        &mut self,
        _: &[Record<Connect4>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        priors.fill(1.0 / 7.0);
        values.fill(0.0);
        Ok(())
    }
}

fn root() -> Record<Connect4> {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    p.snapshot(0).unwrap()
}

#[test]
#[ignore = "diagnostic for the #823 gate log; run with --ignored --nocapture"]
#[expect(
    clippy::print_stderr,
    reason = "the histogram is the output, read in the gate log"
)]
fn test_evict_diag_victims_per_plan_full_oldest() {
    for capacity in [1_024u32, 16_384] {
        let mut o = SearchOptions::new(
            NonZeroU32::new(capacity).unwrap(),
            NonZeroU32::new(8).unwrap(),
        );
        o.eviction = Eviction::Oldest;
        let pool = SearchPool::new(Connect4Config {}, o, &root(), EnvPool::with_masks).unwrap();
        let cfg = PuctConfig {
            simulations: 256,
            ..PuctConfig::default()
        };
        let mut m = Mcts::new(pool, cfg).unwrap();
        m.pool_mut().set_root(&root()).unwrap();
        for _ in 0..=(2 * capacity / 256) {
            m.run(&mut Uniform).unwrap();
        }
        m.pool_mut().victim_hist = [0; 4];
        let calls = 50;
        for _ in 0..calls {
            m.run(&mut Uniform).unwrap();
        }
        let h = m.pool().victim_hist;
        eprintln!(
            "DIAG823 capacity {capacity} calls {calls} plans by victims: 0={} 1={} 2={} 3+={}",
            h[0], h[1], h[2], h[3]
        );
    }
}
