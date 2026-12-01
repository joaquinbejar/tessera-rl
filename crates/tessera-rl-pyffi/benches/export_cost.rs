// SPDX-License-Identifier: MIT OR Apache-2.0

//! #824 sizing: building an output `Export` from scratch (region lookup,
//! bounds and alignment checks, shape, strides and `Arc` allocations) versus
//! cloning a prebuilt one, for one CartPole field. A borrowed `outputs()`
//! call builds one export per view (13 for CartPole); since #824 a Sync
//! environment builds them once and clones them per call.
//!
//! Run it with the `pyo3/extension-module` feature, as CI tests this crate, so
//! the binary does not link libpython:
//! `cargo bench -p tessera-rl-pyffi --features pyo3/extension-module --bench export_cost`.

#![expect(clippy::unwrap_used, reason = "bench setup unwraps")]

use core::num::NonZeroU32;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tessera_rl_classic::{CartPole, CartPoleConfig};
use tessera_rl_engine::{EnvPool, OutputField, PoolOptions, Reseed};
use tessera_rl_num::identity::Seed;
use tessera_rl_pyffi::ffi::buffer::{Element, Export, Rows};

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("export_cost");
    for n in [1u32, 16, 256] {
        let mut pool: EnvPool<CartPole> = EnvPool::new(
            CartPoleConfig::default(),
            PoolOptions::new(NonZeroU32::new(n).unwrap(), Seed::new(1)),
        )
        .unwrap();
        pool.reset_all(Reseed::Keep).unwrap();
        let storage = pool.outputs().unwrap().storage();
        let rows = usize::try_from(n).unwrap();
        let shape = [rows, 1];
        let spec = Rows {
            total_rows: rows,
            first_row: 0,
            shape: &shape,
        };
        let built =
            Export::output(&storage, OutputField::Rewards, spec, Element::F32, true).unwrap();
        group.bench_function(format!("build_n{n}"), |b| {
            b.iter(|| {
                black_box(
                    Export::output(
                        black_box(&storage),
                        OutputField::Rewards,
                        spec,
                        Element::F32,
                        true,
                    )
                    .unwrap(),
                )
            });
        });
        group.bench_function(format!("clone_n{n}"), |b| {
            b.iter(|| black_box(black_box(&built).clone()));
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
