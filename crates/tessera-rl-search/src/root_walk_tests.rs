// SPDX-License-Identifier: MIT OR Apache-2.0

//! #872: `replace_root` walks the root's tree or scans every slot. The
//! scan is main's former code, kept as the reference: every scenario runs
//! twice from identical pools, once along each path, and requires equal
//! state (tree hash, free list, generations, liveness) and an equal
//! returned handle or error.

use core::num::NonZeroU32;

use tessera_rl_core::{AgentSlot, Environment};
use tessera_rl_engine::{EnvPool, MaskProvider, Masked, PoolOptions, Record, Reseed, Transforms};
use tessera_rl_games::{Connect4, Connect4Config, Leduc, LeducConfig};
use tessera_rl_num::identity::Seed;

use crate::pool::{RootPath, WALK_RATIO, root_path};
use crate::{
    Determinization, Evaluator, EvaluatorError, Eviction, Mcts, NodeHandle, PuctConfig,
    SearchError, SearchOptions, SearchPool,
};

pub(crate) type C4 = SearchPool<Connect4, Masked>;

/// Uniform priors; from call `fail_at` on, a non-finite value, so the
/// call rolls back.
pub(crate) struct Scripted {
    pub(crate) calls: u32,
    pub(crate) fail_at: u32,
}

impl Scripted {
    /// An evaluator that never fails.
    pub(crate) fn good() -> Self {
        Self {
            calls: 0,
            fail_at: u32::MAX,
        }
    }
}

impl<E: Environment> Evaluator<E> for Scripted {
    fn evaluate(
        &mut self,
        leaves: &[Record<E>],
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        self.calls += 1;
        let n = u32::try_from(priors.len() / leaves.len().max(1)).unwrap();
        priors.fill(1.0 / f64::from(n.max(1)));
        values.fill(if self.calls >= self.fail_at {
            f64::NAN
        } else {
            0.0
        });
        Ok(())
    }
}

pub(crate) fn c4_root() -> Record<Connect4> {
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    p.snapshot(0).unwrap()
}

pub(crate) fn options(capacity: u32, lists: bool) -> SearchOptions {
    let mut o = SearchOptions::new(
        NonZeroU32::new(capacity).unwrap(),
        NonZeroU32::new(8).unwrap(),
    );
    o.eviction = Eviction::Oldest;
    if lists {
        o.edge_capacity = NonZeroU32::new(capacity.saturating_mul(16));
    }
    o
}

pub(crate) fn cfg(simulations: u32) -> PuctConfig {
    PuctConfig {
        simulations,
        ..PuctConfig::default()
    }
}

/// A Connect4 search grown by `runs` calls of 64 simulations.
pub(crate) fn grown(capacity: u32, lists: bool, runs: u32) -> Mcts<Connect4, Masked> {
    let pool = SearchPool::new(
        Connect4Config {},
        options(capacity, lists),
        &c4_root(),
        EnvPool::with_masks,
    )
    .unwrap();
    let mut m = Mcts::new(pool, cfg(64)).unwrap();
    for _ in 0..runs {
        m.run(&mut Scripted::good()).unwrap();
    }
    m
}

/// The state both paths must leave equal.
#[derive(Debug, PartialEq, Eq)]
struct State {
    hash: u64,
    free: Vec<u32>,
    nodes: Vec<(bool, u32, u32)>,
    root: u32,
}

fn state<E: Environment, M: MaskProvider<E>>(s: &SearchPool<E, M>, hash: u64) -> State {
    State {
        hash,
        free: s.free.clone(),
        nodes: s
            .nodes
            .iter()
            .map(|n| (n.live, n.generation, n.holds))
            .collect(),
        root: s.root,
    }
}

fn id(p: &mut C4) -> &mut C4 {
    p
}

fn pool_of(m: &mut Mcts<Connect4, Masked>) -> &mut C4 {
    m.pool_mut()
}

fn pool_of_held(p: &mut (Mcts<Connect4, Masked>, u32)) -> &mut C4 {
    p.0.pool_mut()
}

/// Whether the root's tree, in DFS order, is not already ascending (the
/// sort then matters). Leaves the scratch empty.
fn dfs_not_ascending(s: &mut C4) -> bool {
    s.collect_tree_for_test();
    let unsorted = !s.evict_roots.is_sorted();
    s.evict_roots.clear();
    unsorted
}

/// Runs `f` on two pools made by `make`, one along each path; returns
/// both outcomes and states.
fn both<P, R>(
    make: impl Fn() -> P,
    pool: impl Fn(&mut P) -> &mut C4,
    f: impl Fn(&mut P) -> R,
) -> [(R, State); 2] {
    [RootPath::Walk, RootPath::Scan].map(|path| {
        let mut p = make();
        pool(&mut p).force_root_path = Some(path);
        let r = f(&mut p);
        let s = pool(&mut p);
        // The walk collects into the eviction scratch and must leave it
        // empty. The scan never touches it: what the last expand's plan
        // left there stays in a release build (in a debug build the tree
        // check before either path clears it).
        if path == RootPath::Walk {
            assert_eq!(s.evict_roots, [] as [u32; 0], "the walk left its scratch");
        }
        let hash = s.tree_hash();
        (r, state(s, hash))
    })
}

fn assert_same<R: PartialEq + core::fmt::Debug>(out: [(R, State); 2]) {
    let [walk, scan] = out;
    assert_eq!(walk.0, scan.0, "outcomes differ");
    assert_eq!(walk.1, scan.1, "states differ");
}

#[test]
fn test_replace_root_walk_and_scan_after_a_run_leave_equal_pools() {
    for lists in [false, true] {
        let mut probe = grown(1_024, lists, 4);
        assert!(probe.pool().live_nodes() > 64);
        assert!(
            dfs_not_ascending(probe.pool_mut()),
            "the DFS order is already ascending (lists {lists})"
        );
        let start = c4_root();
        assert_same(both(
            || grown(1_024, lists, 4),
            pool_of,
            |m| m.pool_mut().set_root(&start),
        ));
    }
}

#[test]
fn test_replace_root_walk_with_two_holds_reports_the_lowest_held_slot() {
    let start = c4_root();
    let make = || {
        let mut m = grown(1_024, false, 4);
        let s = m.pool_mut();
        s.collect_tree_for_test();
        // The first slot the DFS meets that is above a slot it meets
        // later: the walk meets the higher held slot first.
        let order = s.evict_roots.clone();
        s.evict_roots.clear();
        let (hi, lo) = order
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x != s.root)
            .find_map(|(i, &hi)| {
                order[i + 1..]
                    .iter()
                    .copied()
                    .find(|&lo| lo < hi)
                    .map(|lo| (hi, lo))
            })
            .unwrap();
        let (h_hi, h_lo): (NodeHandle, NodeHandle) = (s.handle_of(hi), s.handle_of(lo));
        s.hold(h_hi).unwrap();
        s.hold(h_lo).unwrap();
        (m, lo)
    };
    let out = both(make, pool_of_held, |p| {
        let before = p.0.pool().tree_hash();
        let r = p.0.pool_mut().set_root(&start);
        assert_eq!(p.0.pool().tree_hash(), before, "an error changed the tree");
        (r, p.1)
    });
    let lo = out[0].0.1;
    assert_eq!(out[0].0.0, Err(SearchError::Held { slot: lo }));
    assert_same(out);
}

#[test]
fn test_replace_root_walk_with_a_retired_slot_does_not_free_it() {
    let start = c4_root();
    let make = || {
        let mut m = grown(1_024, false, 2);
        let s = m.pool_mut();
        let root = s.root as usize;
        let child = s
            .nodes
            .iter()
            .enumerate()
            .position(|(i, n)| n.live && i != root)
            .unwrap();
        s.nodes[child].generation = u32::MAX;
        (m, u32::try_from(child).unwrap())
    };
    let out = both(make, pool_of_held, |p| {
        let r = p.0.pool_mut().set_root(&start);
        assert!(!p.0.pool().free.contains(&p.1), "a retired slot was freed");
        r
    });
    assert_same(out);
}

#[test]
fn test_replace_root_walk_after_reroot_and_after_clear_leaves_equal_pools() {
    let start = c4_root();
    for clear in [false, true] {
        let make = || {
            let mut m = grown(1_024, false, 3);
            if clear {
                m.pool_mut().clear().unwrap();
            } else {
                let s = m.pool_mut();
                let root = s.root();
                let child = s
                    .nodes
                    .iter()
                    .enumerate()
                    .find(|&(_, n)| n.live && n.parent == root.slot())
                    .map(|(i, _)| u32::try_from(i).unwrap())
                    .unwrap();
                let h = s.handle_of(child);
                s.reroot(h).unwrap();
            }
            m.run(&mut Scripted::good()).unwrap();
            m
        };
        assert_same(both(make, pool_of, |m| m.pool_mut().set_root(&start)));
    }
}

#[test]
fn test_replace_root_walk_after_a_rolled_back_call_leaves_equal_pools() {
    let start = c4_root();
    for lists in [false, true] {
        let make = || {
            let mut m = grown(1_024, lists, 2);
            let mut failing = Scripted {
                calls: 0,
                fail_at: 3,
            };
            assert!(m.run(&mut failing).is_err(), "the call rolls back");
            m
        };
        assert_same(both(make, pool_of, |m| m.pool_mut().set_root(&start)));
    }
}

#[test]
fn test_replace_root_walk_on_a_stacked_root_leaves_equal_pools() {
    let transforms = || {
        Transforms::new()
            .normalize("board", 3.0)
            .frame_stack("board", 4)
    };
    let mut p = EnvPool::<Connect4, Masked>::with_masks(
        Connect4Config {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(1)),
    )
    .unwrap()
    .with_transforms(transforms())
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root = p.snapshot(0).unwrap();
    let mut bytes = vec![0; p.transform_state_bytes()];
    p.snapshot_transforms(0, &mut bytes).unwrap();
    let context = p.pool_context().unwrap().adaptive.normalization;
    let make = || {
        let mut pool = SearchPool::new_with_transforms(
            Connect4Config {},
            options(1_024, false),
            &root,
            &bytes,
            |c, o| EnvPool::with_masks(c, o)?.with_transforms(transforms()),
        )
        .unwrap();
        pool.set_transform_context(context.clone()).unwrap();
        let mut m = Mcts::new(pool, cfg(64)).unwrap();
        m.run(&mut Scripted::good()).unwrap();
        m.run(&mut Scripted::good()).unwrap();
        m
    };
    assert_same(both(make, pool_of, |m| {
        m.pool_mut().set_root_with_transforms(&root, &bytes)
    }));
}

#[test]
fn test_replace_root_walk_on_a_determinized_pool_leaves_equal_pools() {
    let mut p = EnvPool::<Leduc, Masked>::with_masks(
        LeducConfig {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(7)),
    )
    .unwrap();
    p.reset_all(Reseed::Keep).unwrap();
    let root = p.snapshot(0).unwrap();
    let how = |i| Determinization {
        agent: AgentSlot::new(0, 2).unwrap(),
        sampler_seed: Seed::new(11),
        sample_index: i,
    };
    let out = [RootPath::Walk, RootPath::Scan].map(|path| {
        let pool = SearchPool::new_determinized(
            LeducConfig {},
            options(1_024, false),
            &root,
            how(0),
            EnvPool::with_masks,
        )
        .unwrap();
        let mut m = Mcts::new(pool, cfg(64)).unwrap();
        m.run(&mut Scripted::good()).unwrap();
        m.pool_mut().force_root_path = Some(path);
        let r = m.pool_mut().set_root_determinized(&root, how(1));
        // Only the walk uses the scratch (see `both`).
        if path == RootPath::Walk {
            assert_eq!(m.pool().evict_roots, [] as [u32; 0]);
        }
        (r, state(m.pool(), m.pool().tree_hash()))
    });
    assert!(out[0].0.is_ok());
    assert_same(out);
}

/// A search that evicted before `set_root`: node evictions (64 slots,
/// 256 simulations a call) or edge evictions (1024 slots, an edge
/// capacity of 512 entries). The walk follows the links eviction left.
pub(crate) fn evicted(edges: bool) -> Mcts<Connect4, Masked> {
    let mut o = if edges {
        let mut o = options(1_024, false);
        o.edge_capacity = NonZeroU32::new(512);
        o
    } else {
        options(64, false)
    };
    o.eviction = Eviction::Oldest;
    let pool = SearchPool::new(Connect4Config {}, o, &c4_root(), EnvPool::with_masks).unwrap();
    let mut m = Mcts::new(pool, cfg(256)).unwrap();
    for _ in 0..3 {
        m.run(&mut Scripted::good()).unwrap();
    }
    let s = m.pool();
    if edges {
        let evictions = s.lists.as_ref().map_or(0, |l| l.edge_evictions);
        assert!(evictions > 0, "no edge eviction happened");
    } else {
        let h = s.victim_hist;
        assert!(
            h.iter().skip(1).any(|&n| n > 0),
            "no node eviction happened: {h:?}"
        );
    }
    m
}

#[test]
fn test_replace_root_walk_after_node_and_edge_evictions_leaves_equal_pools() {
    let start = c4_root();
    for edges in [false, true] {
        assert_same(both(
            || evicted(edges),
            pool_of,
            |m| m.pool_mut().set_root(&start),
        ));
    }
}

#[test]
fn test_replace_root_walk_with_no_usable_slot_changes_nothing() {
    let make = || {
        let o = SearchOptions::new(NonZeroU32::MIN, NonZeroU32::MIN);
        let mut s = SearchPool::new(Connect4Config {}, o, &c4_root(), EnvPool::with_masks).unwrap();
        let root = s.root;
        s.nodes[root as usize].generation = u32::MAX;
        s
    };
    let out = both(make, id, |s| {
        let before = s.tree_hash();
        let record = *s.record(s.root()).unwrap();
        let r = s.set_root(&record);
        assert_eq!(s.tree_hash(), before);
        r
    });
    assert_eq!(out[0].0, Err(SearchError::CapacityExceeded { capacity: 1 }));
    assert_same(out);
}

#[test]
fn test_replace_root_walk_counter_exhausted_changes_nothing() {
    let start = c4_root();
    let make = || {
        let mut m = grown(1_024, false, 1);
        m.pool_mut().next_alloc = u64::MAX;
        m
    };
    let out = both(make, pool_of, |m| {
        let before = m.pool().tree_hash();
        let r = m.pool_mut().set_root(&start);
        assert_eq!(m.pool().tree_hash(), before);
        r
    });
    assert_eq!(out[0].0, Err(SearchError::CounterExhausted));
    assert_same(out);
}

#[test]
fn test_root_path_at_the_ratio_boundary_switches_to_the_scan() {
    let cap: u32 = 1_024;
    let below = u32::try_from(u64::from(cap).div_ceil(WALK_RATIO) - 1).unwrap();
    let at = below + 1;
    let free = |used: u32| usize::try_from(cap - used).unwrap();
    assert_eq!(root_path(cap, free(below)), RootPath::Walk);
    assert_eq!(root_path(cap, free(at)), RootPath::Scan);
    assert_eq!(root_path(cap, free(cap)), RootPath::Scan);
    assert_eq!(root_path(cap, free(1)), RootPath::Walk);
}

#[test]
fn test_root_path_near_u32_max_does_not_overflow() {
    let cap = u32::MAX;
    assert_eq!(root_path(cap, 0), RootPath::Scan);
    assert_eq!(
        root_path(cap, usize::try_from(cap).unwrap()),
        RootPath::Walk
    );
    assert_eq!(
        root_path(cap, usize::try_from(cap - 1).unwrap()),
        RootPath::Walk
    );
    assert_eq!(root_path(cap, usize::MAX), RootPath::Scan);
}
