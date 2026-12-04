// SPDX-License-Identifier: MIT OR Apache-2.0

//! #884: `reroot` and `clear` walk the freed part of the tree or scan
//! every slot. The scan is main's former code, kept as the reference:
//! every scenario runs twice from identical pools, once along each path,
//! and requires an equal result and equal state (every node field, the
//! edge and action arenas, the free list as a sequence, the block lists,
//! the root and the tree hash).

use core::num::NonZeroU32;

use tessera_rl_core::{AgentSlot, Environment};
use tessera_rl_engine::{EnvPool, MaskProvider, Masked, PoolOptions, Reseed, Transforms};
use tessera_rl_games::{Connect4, Connect4Config, Leduc, LeducConfig};
use tessera_rl_num::identity::Seed;

use crate::arena::ListScalars;
use crate::pool::{Edge, NONE, Node, RootPath};
use crate::root_walk_tests::{C4, Scripted, cfg, evicted, grown, options};
use crate::{Determinization, Mcts, NodeHandle, SearchError, SearchPool};

/// The state both paths must leave equal.
#[derive(Debug, PartialEq)]
struct Full {
    hash: u64,
    root: u32,
    free: Vec<u32>,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    actions: Vec<u32>,
    lists: Option<Lists>,
}

/// The block lists of a pool: heads, head epochs, the nonempty bitmap and
/// the scalars.
type Lists = (Vec<u32>, Vec<u32>, Vec<u64>, ListScalars);

fn full<E: Environment, M: MaskProvider<E>>(s: &SearchPool<E, M>, hash: u64) -> Full {
    Full {
        hash,
        root: s.root,
        free: s.free.clone(),
        nodes: s.nodes.clone(),
        edges: s.edges.clone(),
        actions: s.edge_actions.clone(),
        lists: s.lists.as_ref().map(|l| {
            (
                l.heads.clone(),
                l.head_epoch.clone(),
                l.nonempty.clone(),
                l.scalars,
            )
        }),
    }
}

/// Runs `f` on two pools made by `make`, one along each path, and
/// requires equal results and states; every exit leaves the walk's
/// scratch empty. Returns the walk's result.
fn same<P, R: PartialEq + core::fmt::Debug>(
    make: impl Fn() -> P,
    pool: impl Fn(&mut P) -> &mut C4,
    f: impl Fn(&mut P) -> R,
) -> R {
    let [walk, scan] = [RootPath::Walk, RootPath::Scan].map(|path| {
        let mut p = make();
        pool(&mut p).force_root_path = Some(path);
        let r = f(&mut p);
        let s = pool(&mut p);
        if path == RootPath::Walk {
            assert_eq!(s.evict_roots, [] as [u32; 0], "the walk left its scratch");
        }
        let hash = s.tree_hash();
        (r, full(s, hash))
    });
    assert_eq!(walk.0, scan.0, "results differ");
    assert_eq!(walk.1, scan.1, "states differ");
    walk.0
}

/// [`same`] where the caller needs no result: both paths' results, `Ok` or
/// `Err`, are still compared inside it.
fn check<P, R: PartialEq + core::fmt::Debug>(
    make: impl Fn() -> P,
    pool: impl Fn(&mut P) -> &mut C4,
    f: impl Fn(&mut P) -> R,
) {
    let _compared = same(make, pool, f);
}

fn pool_of(m: &mut Mcts<Connect4, Masked>) -> &mut C4 {
    m.pool_mut()
}

/// [`full`] of a Connect4 pool, with its tree hash.
fn snap(s: &C4) -> Full {
    full(s, s.tree_hash())
}

fn pair_pool(p: &mut (Mcts<Connect4, Masked>, u32)) -> &mut C4 {
    p.0.pool_mut()
}

fn triple_pool(p: &mut (Mcts<Connect4, Masked>, u32, u32)) -> &mut C4 {
    p.0.pool_mut()
}

/// A counter-based draw: splitmix64 of `seed` and `i`.
fn draw(seed: u64, i: u64) -> u64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(i.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Live slots in slot order.
fn live(s: &C4) -> Vec<u32> {
    (0u32..)
        .zip(&s.nodes)
        .filter(|(_, n)| n.live)
        .map(|(i, _)| i)
        .collect()
}

/// Whether `slot` has a live child.
fn has_child(s: &C4, slot: u32) -> bool {
    s.nodes.iter().any(|n| n.live && n.parent == slot)
}

/// The rerooting target of kind `kind`: 0 the root, 1 a child of the
/// root, 2 a grandchild, 3 a leaf; the root when none exists. `pick`
/// chooses among the candidates.
fn target(s: &C4, kind: u64, pick: u64) -> u32 {
    let root = s.root;
    let cands: Vec<u32> = live(s)
        .into_iter()
        .filter(|&x| {
            let parent = s.nodes[x as usize].parent;
            match kind {
                1 => parent == root,
                2 => parent != NONE && s.nodes[parent as usize].parent == root,
                3 => x != root && !has_child(s, x),
                _ => x == root,
            }
        })
        .collect();
    if cands.is_empty() {
        return root;
    }
    cands[usize::try_from(pick % cands.len() as u64).unwrap()]
}

#[test]
fn test_reroot_and_clear_walk_and_scan_on_seeded_trees_leave_equal_pools() {
    const SEED: u64 = 884;
    // Second-stage calls (64 cases, 2 first calls, 2 second calls: 128
    // reroots and 128 clears), after every hold is released, as these
    // seeds give (read from a probe run): [reroot Ok, reroot
    // Held, clear Ok, clear Held, reroots that freed, clears that freed,
    // chains whose first call freed, chains in which both calls freed].
    // "Freed" is a lower live count after the call; an Ok reroot to the
    // root frees nothing and shows nothing of the walk.
    // Read from probe p4 at 7d46cd8b (p4-results/probe.log): every call Ok;
    // the 36 reroots that free nothing are reroots to the root.
    // The last two read from probe p6 at 9727d484 (p6-results/probe.log).
    const SEEDED: [u32; 8] = [128, 0, 128, 0, 92, 128, 56, 50];
    let mut tally = [0u32; 8];
    for case in 0..64u64 {
        let rnd = |k| draw(SEED, case * 16 + k);
        let capacity = if rnd(0) % 2 == 0 { 256 } else { 4_096 };
        let lists = rnd(1) % 2 == 0;
        let runs = u32::try_from(rnd(2) % 4 + 1).unwrap();
        let holds = rnd(3) % 4;
        let kind = rnd(4) % 4;
        let make = || {
            let mut search = grown(capacity, lists, runs);
            let pool = search.pool_mut();
            let slots = live(pool);
            for nth in 0..holds {
                let at = usize::try_from(rnd(5 + nth) % slots.len() as u64).unwrap();
                let handle = pool.handle_of(slots[at]);
                pool.hold(handle).unwrap();
            }
            let to = target(pool, kind, rnd(10));
            (search, to)
        };
        // Each call asserts the outcome `expected` computes before it, so a
        // case where both paths fail alike cannot pass unseen.
        let reroot = |pair: &mut (Mcts<Connect4, Masked>, u32)| {
            let owed = expected(pair.0.pool(), Some(pair.1));
            let handle = pair.0.pool().handle_of(pair.1);
            let out = pair.0.pool_mut().reroot(handle);
            assert_eq!(out, owed, "reroot, case {case}");
            out
        };
        let clear = |pair: &mut (Mcts<Connect4, Masked>, u32)| {
            let owed = expected(pair.0.pool(), None);
            let out = pair.0.pool_mut().clear();
            assert_eq!(out, owed, "clear, case {case}");
            out
        };
        // Held is legitimate here (the case may hold a node the call would
        // free); `reroot` and `clear` assert the exact outcome.
        check(make, pair_pool, reroot);
        check(make, pair_pool, clear);
        // Tree reuse: a first reroot or clear, a further call, then reroot
        // and clear again, each step along the same forced path.
        for first_clear in [false, true] {
            let chained = |second_clear: bool| {
                move |pair: &mut (Mcts<Connect4, Masked>, u32)| {
                    let at_first = pair.0.pool().live_nodes();
                    let first = if first_clear {
                        clear(pair)
                    } else {
                        reroot(pair)
                    };
                    let first_freed = pair.0.pool().live_nodes() < at_first;
                    pair.0.run(&mut Scripted::good()).unwrap();
                    // The holds are released before the second stage, so
                    // it shows the walk freeing rather than Held again.
                    let pool = pair.0.pool_mut();
                    for slot in live(pool) {
                        while pool.nodes[slot as usize].holds > 0 {
                            let handle = pool.handle_of(slot);
                            pool.release(handle).unwrap();
                        }
                    }
                    pair.1 = target(pair.0.pool(), kind, rnd(11));
                    let before = pair.0.pool().live_nodes();
                    let second = if second_clear {
                        clear(pair)
                    } else {
                        reroot(pair)
                    };
                    let freed = pair.0.pool().live_nodes() < before;
                    (first, second, first_freed, freed)
                }
            };
            for second_clear in [false, true] {
                let (_, second, first_freed, freed) = same(make, pair_pool, chained(second_clear));
                let at = if second_clear { 2 } else { 0 };
                let held = usize::from(second.is_err());
                tally[at + held] += 1;
                tally[4 + at / 2] += u32::from(freed);
                tally[6] += u32::from(first_freed);
                tally[7] += u32::from(first_freed && freed);
            }
        }
    }
    assert_eq!(
        tally, SEEDED,
        "[reroot Ok, reroot Held, clear Ok, clear Held, reroot freed, clear freed, chains first freed, chains both freed]"
    );
}

#[test]
fn test_reroot_and_clear_walk_and_scan_after_evictions_and_a_rollback_leave_equal_pools() {
    for edges in [false, true] {
        let child = |m: &mut Mcts<Connect4, Masked>| {
            let s = m.pool();
            let t = target(s, 1, 0);
            let h = s.handle_of(t);
            m.pool_mut().reroot(h)
        };
        assert_eq!(same(|| evicted(edges), pool_of, child), Ok(()));
        assert_eq!(
            same(|| evicted(edges), pool_of, |m| m.pool_mut().clear()),
            Ok(())
        );
    }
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
        let rerooted = same(make, pool_of, |m| {
            let s = m.pool();
            let h = s.handle_of(target(s, 2, 1));
            m.pool_mut().reroot(h)
        });
        assert_eq!(rerooted, Ok(()));
        assert_eq!(same(make, pool_of, |m| m.pool_mut().clear()), Ok(()));
    }
}

#[test]
fn test_reroot_and_clear_walk_and_scan_on_a_stacked_root_leave_equal_pools() {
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
    let rerooted = same(make, pool_of, |m| {
        let s = m.pool();
        let h = s.handle_of(target(s, 1, 2));
        m.pool_mut().reroot(h)
    });
    assert_eq!(rerooted, Ok(()));
    assert_eq!(same(make, pool_of, |m| m.pool_mut().clear()), Ok(()));
}

#[test]
fn test_clear_walk_and_scan_on_a_determinized_pool_leave_equal_pools() {
    let mut envs = EnvPool::<Leduc, Masked>::with_masks(
        LeducConfig {},
        PoolOptions::new(NonZeroU32::MIN, Seed::new(7)),
    )
    .unwrap();
    envs.reset_all(Reseed::Keep).unwrap();
    let root = envs.snapshot(0).unwrap();
    let how = Determinization {
        agent: AgentSlot::new(0, 2).unwrap(),
        sampler_seed: Seed::new(11),
        sample_index: 0,
    };
    let out = [RootPath::Walk, RootPath::Scan].map(|path| {
        let pool = SearchPool::new_determinized(
            LeducConfig {},
            options(1_024, false),
            &root,
            how,
            EnvPool::with_masks,
        )
        .unwrap();
        let mut m = Mcts::new(pool, cfg(64)).unwrap();
        m.run(&mut Scripted::good()).unwrap();
        let s = m.pool_mut();
        s.force_root_path = Some(path);
        let child = (0u32..)
            .zip(&s.nodes)
            .find(|(i, n)| n.live && *i != s.root)
            .map(|(i, _)| i)
            .unwrap();
        let handle = s.handle_of(child);
        assert_eq!(s.reroot(handle), Err(SearchError::DeterminizedReroot));
        let cleared = s.clear();
        assert_eq!(s.evict_roots, [] as [u32; 0]);
        let hash = s.tree_hash();
        (cleared, full(s, hash))
    });
    assert!(out[0].0.is_ok());
    let [walk, scan] = out;
    assert_eq!(walk, scan);
}

#[test]
fn test_reroot_walk_to_the_root_frees_nothing_and_to_a_leaf_frees_the_rest() {
    let make = || grown(1_024, false, 3);
    let before = {
        let m = make();
        live(m.pool()).len()
    };
    let out = same(make, pool_of, |m| {
        let r = m.pool().root();
        let out = m.pool_mut().reroot(r);
        assert_eq!(live(m.pool()).len(), before, "reroot to the root freed");
        out
    });
    assert_eq!(out, Ok(()));
    let out = same(make, pool_of, |m| {
        let s = m.pool();
        let h = s.handle_of(target(s, 3, 0));
        let out = m.pool_mut().reroot(h);
        assert_eq!(live(m.pool()).len(), 1, "reroot to a leaf kept more");
        out
    });
    assert_eq!(out, Ok(()));
}

#[test]
fn test_clear_walk_on_a_root_only_pool_and_with_a_held_root_succeeds() {
    let fresh = || grown(1_024, false, 0);
    assert_eq!(same(fresh, pool_of, |m| m.pool_mut().clear()), Ok(()));
    let held_root = || {
        let mut m = grown(1_024, false, 2);
        let r = m.pool().root();
        m.pool_mut().hold(r).unwrap();
        m
    };
    assert_eq!(same(held_root, pool_of, |m| m.pool_mut().clear()), Ok(()));
}

#[test]
fn test_reroot_walk_with_a_hold_inside_the_kept_subtree_succeeds() {
    let make = || {
        let mut m = grown(1_024, false, 3);
        let s = m.pool_mut();
        let t = target(s, 1, 0);
        let inner = live(s)
            .into_iter()
            .find(|&x| s.nodes[x as usize].parent == t)
            .unwrap_or(t);
        let h = s.handle_of(inner);
        s.hold(h).unwrap();
        (m, t)
    };
    let out = same(make, pair_pool, |p| {
        let h = p.0.pool().handle_of(p.1);
        p.0.pool_mut().reroot(h)
    });
    assert_eq!(out, Ok(()));
}

/// The outcome `reroot(top)` (`Some(top)`) or `clear` (`None`) owes on
/// `pool`, computed apart from both paths: `Held` with the smallest held
/// live slot that the call would free, else `Ok`.
fn expected(pool: &C4, top: Option<u32>) -> Result<(), SearchError> {
    let kept = top.map_or_else(|| vec![pool.root], |t| subtree(pool, t));
    live(pool)
        .into_iter()
        .filter(|slot| !kept.contains(slot) && pool.nodes[*slot as usize].holds > 0)
        .min()
        .map_or(Ok(()), |slot| Err(SearchError::Held { slot }))
}

/// The slots of `top`'s subtree, `top` first.
fn subtree(pool: &C4, top: u32) -> Vec<u32> {
    let mut inside = vec![top];
    let mut next = 0;
    while let Some(&slot) = inside.get(next) {
        inside.extend(
            live(pool)
                .into_iter()
                .filter(|&other| pool.nodes[other as usize].parent == slot),
        );
        next += 1;
    }
    inside
}

/// A search with two held slots outside the subtree of a child of the
/// root, neither the root; with that child and the lower held slot.
fn two_holds() -> (Mcts<Connect4, Masked>, u32, u32) {
    let mut search = grown(1_024, false, 4);
    let pool = search.pool_mut();
    let kept = target(pool, 1, 0);
    let inside = subtree(pool, kept);
    let outside: Vec<u32> = live(pool)
        .into_iter()
        .filter(|slot| *slot != pool.root && !inside.contains(slot))
        .collect();
    let (high, low) = (outside[outside.len() - 1], outside[0]);
    assert!(low < high, "two distinct held slots");
    for slot in [high, low] {
        let handle = pool.handle_of(slot);
        pool.hold(handle).unwrap();
    }
    (search, kept, low)
}

#[test]
fn test_reroot_and_clear_walk_with_two_holds_report_the_lowest_and_change_nothing() {
    let out = same(two_holds, triple_pool, |triple| {
        let before = snap(triple.0.pool());
        let handle = triple.0.pool().handle_of(triple.1);
        let result = triple.0.pool_mut().reroot(handle);
        assert_eq!(snap(triple.0.pool()), before, "an error changed the pool");
        (result, triple.2)
    });
    assert_eq!(out.0, Err(SearchError::Held { slot: out.1 }));
    let out = same(two_holds, triple_pool, |triple| {
        let before = snap(triple.0.pool());
        let result = triple.0.pool_mut().clear();
        assert_eq!(snap(triple.0.pool()), before, "an error changed the pool");
        (result, triple.2)
    });
    assert_eq!(out.0, Err(SearchError::Held { slot: out.1 }));
}

/// A search with a retired leaf outside the subtree of a child of the
/// root; with that child and the leaf.
fn retired_leaf() -> (Mcts<Connect4, Masked>, u32, u32) {
    let mut search = grown(1_024, false, 3);
    let pool = search.pool_mut();
    let kept = target(pool, 1, 0);
    let inside = subtree(pool, kept);
    let leaf = live(pool)
        .into_iter()
        .find(|&slot| slot != pool.root && !inside.contains(&slot) && !has_child(pool, slot))
        .unwrap();
    pool.nodes[leaf as usize].generation = u32::MAX;
    (search, kept, leaf)
}

#[test]
fn test_reroot_and_clear_walk_with_a_retired_slot_do_not_free_it() {
    let out = same(retired_leaf, triple_pool, |triple| {
        let handle = triple.0.pool().handle_of(triple.1);
        let result = triple.0.pool_mut().reroot(handle);
        assert!(
            !triple.0.pool().free.contains(&triple.2),
            "a retired slot was freed"
        );
        result
    });
    assert_eq!(out, Ok(()));
    let out = same(retired_leaf, triple_pool, |triple| {
        let result = triple.0.pool_mut().clear();
        assert!(
            !triple.0.pool().free.contains(&triple.2),
            "a retired slot was freed"
        );
        result
    });
    assert_eq!(out, Ok(()));
}

#[test]
fn test_reroot_and_clear_walk_and_scan_then_a_run_give_equal_searches() {
    let visits = |m: &mut Mcts<Connect4, Masked>| {
        m.run(&mut Scripted::good()).unwrap();
        let mut v = [0u32; 7];
        m.root_visits(&mut v);
        v
    };
    // The result is the root's visit counts after a run (both calls
    // unwrap their Ok), compared inside `check`.
    check(
        || grown(1_024, true, 2),
        pool_of,
        |m| {
            let s = m.pool();
            let h: NodeHandle = s.handle_of(target(s, 1, 0));
            m.pool_mut().reroot(h).unwrap();
            visits(m)
        },
    );
    // The result is the root's visit counts after a run (both calls
    // unwrap their Ok), compared inside `check`.
    check(
        || grown(1_024, true, 2),
        pool_of,
        |m| {
            m.pool_mut().clear().unwrap();
            visits(m)
        },
    );
}
