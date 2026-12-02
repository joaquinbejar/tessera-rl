// SPDX-License-Identifier: MIT OR Apache-2.0

//! The exports of a Sync environment's borrowed views, built once (#824).
//!
//! A borrowed `outputs()` call makes one `OutputView` per field. Each view
//! needs an [`Export`] of its rows: the field's region, the bounds and
//! alignment checks, the shape and strides. None of that changes for a pool:
//! its storage, the regions in it, the [`ViewSet`] and the exported rows are
//! fixed when the pool is built. So the exports are built once and each call
//! clones them (an `Arc` increment). What stays per call is what the borrow
//! contract needs (SPEC 5.3 rule 5, ADR-0003): a new view object per field,
//! stamped with that call's storage generation, with its own staleness
//! tracking.
//!
//! Lifetime: an [`Export`] keeps its storage alive through an `Arc`. The
//! cache lives in the environment, which already holds the same storage for
//! its whole life, so the cache adds no new lifetime to the output memory.

use std::sync::{Arc, OnceLock};

use tessera_rl_engine::OutputStorage;
use tessera_rl_pyffi::ffi::buffer::Export;

use crate::ffi::view_type::export_of;
use crate::view::{ViewSet, ViewSpec};

/// The exports of every view of one [`ViewSet`] over one storage, in the
/// order `views_dict` asks for them.
pub(crate) struct ExportCache {
    /// The storage the exports were taken from.
    storage: Arc<OutputStorage>,
    /// The view set they were built for.
    set: Arc<ViewSet>,
    /// One export per spec; `spec` is the address of the `ViewSpec` inside
    /// `set` (kept as an address so the cache stays `Send` and `Sync`).
    exports: Box<[(usize, Export)]>,
}

impl ExportCache {
    /// The exports of every spec of `set` over `storage`, or `None` if one is
    /// refused (the caller then builds views as before, which raises the
    /// right error). Calls no Python code.
    fn build(storage: &Arc<OutputStorage>, set: &Arc<ViewSet>) -> Option<Self> {
        let exports = specs(set)
            .map(|spec| {
                export_of(storage, spec)
                    .ok()
                    .map(|e| (core::ptr::from_ref(spec).addr(), e))
            })
            .collect::<Option<Box<[_]>>>()?;
        Some(Self {
            storage: Arc::clone(storage),
            set: Arc::clone(set),
            exports,
        })
    }

    /// The cached export of `spec`, if `spec` is the `index`-th spec of the
    /// set this cache was built for.
    #[must_use]
    pub(crate) fn get(&self, index: usize, spec: &ViewSpec) -> Option<&Export> {
        let (addr, export) = self.exports.get(index)?;
        (*addr == core::ptr::from_ref(spec).addr()).then_some(export)
    }

    /// Whether this cache was built for `storage` and `set`.
    #[must_use]
    fn matches(&self, storage: &Arc<OutputStorage>, set: &Arc<ViewSet>) -> bool {
        Arc::ptr_eq(&self.storage, storage) && Arc::ptr_eq(&self.set, set)
    }
}

/// The specs of `set` in the order `views_dict` visits them.
fn specs(set: &ViewSet) -> impl Iterator<Item = &ViewSpec> {
    set.observations
        .iter()
        .chain(&set.terminal_observations)
        .chain(&set.state)
        .chain(set.others.iter().map(|(_, spec)| spec))
}

/// The environment's cache cell: built on first use, then read.
#[derive(Default)]
pub(crate) struct ExportCell(OnceLock<ExportCache>);

impl ExportCell {
    /// The cache for `storage` and `set`, built now if the cell is empty.
    /// `None` if an export is refused or the cell holds a cache for another
    /// storage or view set. The exports are built first and then stored
    /// (`OnceLock::get_or_try_init` is not stable); building calls no
    /// Python code, so it cannot reenter.
    pub(crate) fn get_or_build(
        &self,
        storage: &Arc<OutputStorage>,
        set: &Arc<ViewSet>,
    ) -> Option<&ExportCache> {
        if self.0.get().is_none() {
            let built = ExportCache::build(storage, set)?;
            // Another caller cannot race this one (the environment is used
            // under its own lock), and losing a race would only drop `built`.
            let _ = self.0.set(built);
        }
        self.0.get().filter(|c| c.matches(storage, set))
    }
}
