// SPDX-License-Identifier: MIT OR Apache-2.0

//! Async mode (ADR-0006, ADR-0047): every instance's trajectory is
//! bit-identical to Sync with the same actions, for any worker count and
//! any send order; tokens, errors, writers, poisoning and ownership.

#![cfg(not(loom))]
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test helpers unwrap and slice: a failure is the assertion"
)]

mod common;

use core::num::{NonZeroU32, NonZeroUsize};
use core::time::Duration;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{CountConfig, Counter};
use tessera_rl_engine::{
    ActionInput, AsyncOptions, AsyncPool, AutoReset, BatchToken, EngineError, EnvPool, Masked,
    PoolOptions, Record, Reseed,
};
use tessera_rl_num::identity::Seed;

const N: u32 = 100;
const CHUNK: u32 = 8;
const BATCH: usize = 10;
/// Steps per instance in the identity test (fewer under Miri).
const STEPS: usize = if cfg!(miri) { 3 } else { 12 };

/// How long a test may take before it fails by name instead of hanging the
/// binary (issue #182; Miri runs far slower), as the newer Async tests do.
const WATCHDOG: Duration = Duration::from_secs(if cfg!(miri) { 1_200 } else { 30 });
/// The watchdog of `test_async_nothing_runs_once_every_id_is_received`
/// (issue #280). Its 20,000 polling rounds are the coverage, and each round
/// yields to the scheduler, so its time follows the host's load: about 1.5 to
/// 3 s on an idle Apple M-series host, but 268 to 309 s (three runs) with the
/// test and 36 busy loops all in the background band (`taskpolicy -b`, twice
/// the host's 18 cores), the contention a shared runner shows. 600 s is about
/// twice the worst measured time; it still fails a hang by name.
const POLL_WATCHDOG: Duration = Duration::from_secs(if cfg!(miri) { 1_200 } else { 600 });
/// The watchdog of `test_async_matches_sync_per_instance_for_1_2_7_and_64_workers`
/// (issue #904). Not measured for this test; borrowed from #280's measurement
/// of the poll test ([`POLL_WATCHDOG`]). On the Apple M4 runner the test ends
/// 1.1 to 2.6 s after its binary starts when unloaded, and once took over
/// 30 s, the old limit; if it slows under contention as the poll test did
/// (about 100-fold), it needs a few minutes. The cost: a true hang now holds
/// the job up to 10 minutes before it fails by name, with its last recorded
/// [`Progress`].
const MATCH_WATCHDOG: Duration = Duration::from_secs(if cfg!(miri) { 1_200 } else { 600 });

/// Where a watchdog-guarded test body got to (issue #904), printed when the
/// watchdog fires. Plain atomics with relaxed stores: a diagnostic snapshot,
/// whose fields may lag one another by one update. No lock, no allocation.
#[derive(Default)]
struct Progress {
    /// 0 not started, 1 `NextStep`, 2 `SameStep`.
    mode: AtomicUsize,
    /// Worker count of the current run; 0 while the Sync reference is built.
    workers: AtomicUsize,
    /// An index into [`PHASES`].
    phase: AtomicUsize,
    /// Instances that finished every step in the current run.
    done: AtomicUsize,
    /// Batches received in the current run.
    received: AtomicUsize,
}

const PHASES: [&str; 6] = [
    "reference",
    "reset",
    "stepping",
    "draining",
    "comparing",
    "finished",
];

impl Progress {
    /// Starts phase `phase` of the run of `workers` workers in `mode`.
    fn set(&self, mode: AutoReset, workers: usize, phase: usize) {
        let m = if matches!(mode, AutoReset::NextStep) {
            1
        } else {
            2
        };
        self.mode.store(m, Ordering::Relaxed);
        self.workers.store(workers, Ordering::Relaxed);
        self.phase.store(phase, Ordering::Relaxed);
    }

    /// A new run: no instance done, no batch received.
    fn clear_counts(&self) {
        self.done.store(0, Ordering::Relaxed);
        self.received.store(0, Ordering::Relaxed);
    }
}

impl core::fmt::Display for Progress {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mode = match self.mode.load(Ordering::Relaxed) {
            1 => "NextStep",
            2 => "SameStep",
            _ => "not started",
        };
        let phase = PHASES
            .get(self.phase.load(Ordering::Relaxed))
            .copied()
            .unwrap_or("unknown");
        write!(
            f,
            "mode {mode}, {} workers, {phase}, {} of {N} instances done, {} batches received",
            self.workers.load(Ordering::Relaxed),
            self.done.load(Ordering::Relaxed),
            self.received.load(Ordering::Relaxed),
        )
    }
}

/// Runs `f` on its own thread and fails, naming `what`, if it has not
/// finished within [`WATCHDOG`]: a broken ring or claim then fails the test
/// by name instead of hanging it. A panic in `f` is passed on.
fn within(what: &str, f: impl FnOnce() + Send + 'static) {
    within_for(what, WATCHDOG, f);
}

/// [`within`] with its own limit, for a test whose work is long by design.
fn within_for(what: &str, limit: Duration, f: impl FnOnce() + Send + 'static) {
    watch(what, limit, None, f);
}

/// [`within_for`] whose body records its [`Progress`]; a timeout prints it.
fn within_progress(what: &str, limit: Duration, f: impl FnOnce(&Progress) + Send + 'static) {
    within_progress_with(Arc::default(), what, limit, f);
}

/// [`within_progress`] with a record the caller made (and may have filled).
fn within_progress_with(
    progress: Arc<Progress>,
    what: &str,
    limit: Duration,
    f: impl FnOnce(&Progress) + Send + 'static,
) {
    let mine = Arc::clone(&progress);
    watch(what, limit, Some(progress), move || f(&mine));
}

#[expect(clippy::panic, reason = "the watchdog fails the test by name")]
fn watch(
    what: &str,
    limit: Duration,
    progress: Option<Arc<Progress>>,
    f: impl FnOnce() + Send + 'static,
) {
    let (done, finished) = std::sync::mpsc::channel();
    let body = std::thread::spawn(move || {
        f();
        let _ = done.send(());
    });
    match finished.recv_timeout(limit) {
        Ok(()) => body.join().unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => match progress {
            Some(p) => panic!(
                "{what}: did not finish within {limit:?}; \
                 last recorded progress (may lag by one update): {p}"
            ),
            None => panic!("{what}: did not finish within {limit:?}"),
        },
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            if let Err(payload) = body.join() {
                std::panic::resume_unwind(payload);
            }
        }
    }
}

/// Releases the review gate's held step on every exit path of a test, the
/// watchdog's included, so no worker stays held after a named failure.
struct ReleaseReviewGate;

impl Drop for ReleaseReviewGate {
    fn drop(&mut self) {
        review_gate::RELEASE.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

type Pool = EnvPool<Counter, Masked>;
type Asy = AsyncPool<Counter, Masked>;
type Token = BatchToken<Counter, Masked>;

fn options(mode: AutoReset) -> PoolOptions {
    PoolOptions {
        auto_reset: mode,
        chunk_size: NonZeroU32::new(CHUNK).unwrap(),
        ..PoolOptions::new(NonZeroU32::new(N).unwrap(), Seed::new(77))
    }
}

fn cfg() -> CountConfig {
    CountConfig {
        length: 7,
        kill_at: 4,
        ..CountConfig::default()
    }
}

fn sync_pool(mode: AutoReset) -> Pool {
    EnvPool::with_masks(cfg(), options(mode)).unwrap()
}

fn asy_with(mode: AutoReset, workers: usize, batch: usize, cfg: CountConfig) -> Asy {
    EnvPool::with_masks(cfg, options(mode))
        .unwrap()
        .async_mode(AsyncOptions::new(
            NonZeroUsize::new(workers).unwrap(),
            NonZeroUsize::new(batch).unwrap(),
        ))
        .unwrap()
}

fn asy(mode: AutoReset, workers: usize) -> Asy {
    asy_with(mode, workers, BATCH, cfg())
}

/// Actions of step `t` for instance `i`, `[2]`.
fn row(t: usize, i: usize) -> [i32; 2] {
    let pick = |k: usize| {
        let a = i32::try_from((k * 7 + t * 3) % 3).unwrap();
        if tessera_rl_engine::DEBUG_CHECKS && k.is_multiple_of(2) && a == 2 {
            1
        } else {
            a
        }
    };
    [pick(i * 2), pick(i * 2 + 1)]
}

fn all_actions(t: usize) -> Vec<i32> {
    (0..usize::try_from(N).unwrap())
        .flat_map(|i| row(t, i))
        .collect()
}

/// Everything a token returns for `id`, as bits, plus the step counter.
fn token_frame(t: &Token, id: u32) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    v.extend(t.observation(0, id).unwrap().iter().map(|&b| u64::from(b)));
    v.extend(
        t.rewards(id)
            .unwrap()
            .iter()
            .map(|r| u64::from(r.to_bits())),
    );
    for flags in [
        t.agent_terminated(id).unwrap(),
        t.agent_truncated(id).unwrap(),
        t.alive(id).unwrap(),
        t.acting(id).unwrap(),
        t.masks(id).unwrap(),
    ] {
        v.extend(flags.iter().map(|f| u64::from(f.get())));
    }
    v.push(u64::from(t.episode_terminated(id).unwrap().get()));
    v.push(u64::from(t.episode_truncated(id).unwrap().get()));
    v.extend(t.generations(id).unwrap().iter().map(|&g| u64::from(g)));
    for stat in [
        t.episode_return(id),
        t.episode_length(id),
        t.episode_illegal_actions(id),
        t.episode_invalid_agent_events(id),
    ] {
        v.push(u64::from(stat.unwrap().to_bits()));
    }
    if let Some(term) = t.terminal_observation(0, id) {
        v.extend(term.iter().map(|&b| u64::from(b)));
    }
    let (e, s) = t.step_counter(id).unwrap();
    v.extend([u64::from(e), u64::from(s)]);
    v
}

/// The same row of a Sync pool's outputs, in the order of `token_frame`.
fn pool_frame(pool: &Pool, id: u32) -> Vec<u64> {
    let out = pool.outputs().unwrap();
    let n = out.episode_return().len();
    let i = usize::try_from(id).unwrap();
    let rows = |len: usize| {
        let per = len / n;
        i * per..(i + 1) * per
    };
    let mut v: Vec<u64> = Vec::new();
    let obs = out.observation(0).unwrap();
    v.extend(obs[rows(obs.len())].iter().map(|&b| u64::from(b)));
    let rewards = out.rewards();
    v.extend(
        rewards[rows(rewards.len())]
            .iter()
            .map(|r| u64::from(r.to_bits())),
    );
    for flags in [
        out.agent_terminated(),
        out.agent_truncated(),
        out.alive(),
        out.acting(),
        out.masks(),
    ] {
        v.extend(flags[rows(flags.len())].iter().map(|f| u64::from(f.get())));
    }
    v.push(u64::from(out.episode_terminated()[i].get()));
    v.push(u64::from(out.episode_truncated()[i].get()));
    let gens = out.generations();
    v.extend(gens[rows(gens.len())].iter().map(|&g| u64::from(g)));
    for stats in [
        out.episode_return(),
        out.episode_length(),
        out.episode_illegal_actions(),
        out.episode_invalid_agent_events(),
    ] {
        v.push(u64::from(stats[i].to_bits()));
    }
    if let Some(term) = out.terminal_observation(0) {
        v.extend(term[rows(term.len())].iter().map(|&b| u64::from(b)));
    }
    let identity = tessera_rl_core::RecordLayout::engine(pool.header(id).unwrap()).identity;
    v.extend([
        u64::from(identity.episode_index()),
        u64::from(identity.step_index()),
    ]);
    v
}

fn send(p: &mut Asy, ids: &[u32], a: &[i32]) {
    p.send(
        ids,
        ActionInput {
            discrete: a,
            continuous: &[],
        },
    )
    .unwrap();
}

fn rows_for(ids: &[u32], step: &[usize]) -> Vec<i32> {
    ids.iter()
        .flat_map(|&id| {
            let i = usize::try_from(id).unwrap();
            row(step[i], i)
        })
        .collect()
}

/// A small deterministic generator for the send order.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

#[test]
fn test_async_matches_sync_per_instance_for_1_2_7_and_64_workers() {
    within_progress(
        "matches sync per instance for 1 2 7 and 64 workers",
        MATCH_WATCHDOG,
        |progress| {
            for mode in [AutoReset::NextStep, AutoReset::SameStep] {
                progress.set(mode, 0, 0);
                // The Sync reference: frames[t][i] after t steps.
                let mut reference = sync_pool(mode);
                reference.reset_all(Reseed::Keep).unwrap();
                let mut frames: Vec<Vec<Vec<u64>>> =
                    vec![(0..N).map(|i| pool_frame(&reference, i)).collect()];
                for t in 0..STEPS {
                    let a = all_actions(t);
                    reference
                        .step(ActionInput {
                            discrete: &a,
                            continuous: &[],
                        })
                        .unwrap();
                    frames.push((0..N).map(|i| pool_frame(&reference, i)).collect());
                }
                let hashes: Vec<u64> = (0..N)
                    .map(|i| reference.state_hash(i).unwrap().get())
                    .collect();
                // Under Miri, one small-worker run keeps the job short.
                let counts: &[usize] = if cfg!(miri) { &[2] } else { &[1, 2, 7, 64] };
                for &workers in counts {
                    // Batches of one, so every id comes back as soon as it is done
                    // and the run never waits on a batch it cannot fill.
                    progress.clear_counts();
                    progress.set(mode, workers, 1);
                    let mut p = asy_with(mode, workers, 1, cfg());
                    let first = p.reset_all(Reseed::Keep).unwrap();
                    for id in 0..N {
                        assert_eq!(
                            token_frame(&first, id),
                            frames[0][usize::try_from(id).unwrap()]
                        );
                    }
                    drop(first);
                    let n = usize::try_from(N).unwrap();
                    let mut step = vec![0_usize; n];
                    let mut idle: Vec<u32> = (0..N).collect();
                    let mut rng = Lcg(u64::try_from(workers).unwrap() * 31 + 7);
                    let mut done = 0;
                    progress.set(mode, workers, 2);
                    while done < n {
                        // Send a random subset of the idle ids, in a random order.
                        let mut subset = Vec::new();
                        let take = 1 + usize::try_from(rng.next()).unwrap() % idle.len().max(1);
                        for _ in 0..take.min(idle.len()) {
                            let k = usize::try_from(rng.next()).unwrap() % idle.len();
                            subset.push(idle.swap_remove(k));
                        }
                        if !subset.is_empty() {
                            let a = rows_for(&subset, &step);
                            send(&mut p, &subset, &a);
                        }
                        let Some(t) = p.try_recv().unwrap() else {
                            if idle.is_empty() || subset.is_empty() {
                                // Everything is out: block for a batch.
                                let t = p.recv().unwrap();
                                check(
                                    &t, &mut step, &frames, &mut idle, &mut done, workers, mode,
                                    progress,
                                );
                            }
                            continue;
                        };
                        check(
                            &t, &mut step, &frames, &mut idle, &mut done, workers, mode, progress,
                        );
                    }
                    // Drain what is still out, then compare the final states.
                    progress.set(mode, workers, 3);
                    while p.recv().is_ok() {}
                    progress.set(mode, workers, 4);
                    let pool = p.into_pool().map_err(|_| ()).unwrap();
                    let got: Vec<u64> = (0..N).map(|i| pool.state_hash(i).unwrap().get()).collect();
                    let want: Vec<u64> = (0..N)
                        .map(|i| {
                            if step[usize::try_from(i).unwrap()] == STEPS {
                                hashes[usize::try_from(i).unwrap()]
                            } else {
                                got[usize::try_from(i).unwrap()]
                            }
                        })
                        .collect();
                    assert_eq!(got, want, "{workers}, {mode:?}");
                    assert_eq!(pool.workers(), workers);
                    progress.set(mode, workers, 5);
                }
            }
        },
    );
}

/// Checks a received batch against the Sync frames and returns its ids
/// to the idle set (or retires them after the last step).
#[expect(
    clippy::too_many_arguments,
    reason = "the identity test's loop state, passed as it is"
)]
fn check(
    t: &Token,
    step: &mut [usize],
    frames: &[Vec<Vec<u64>>],
    idle: &mut Vec<u32>,
    done: &mut usize,
    workers: usize,
    mode: AutoReset,
    progress: &Progress,
) {
    progress.received.fetch_add(1, Ordering::Relaxed);
    assert_eq!(t.len(), 1);
    for id in t.ids() {
        let i = usize::try_from(id).unwrap();
        step[i] += 1;
        assert_eq!(
            token_frame(t, id),
            frames[step[i]][i],
            "{workers}, {mode:?}, id {id}, step {}",
            step[i]
        );
        if step[i] == STEPS {
            *done += 1;
        } else {
            idle.push(id);
        }
    }
    progress.done.store(*done, Ordering::Relaxed);
}

/// The watchdog's message carries the record the body left (issue #904). The
/// record is filled before the clock starts, so the text does not depend on
/// scheduling; the body then waits on a channel this test holds, which closes
/// when the test unwinds, so the body thread ends.
#[test]
#[cfg_attr(
    miri,
    ignore = "times out by design on a 50 ms limit; the interpreter's timing makes it meaningless"
)]
#[should_panic(
    expected = "watchdog helper: did not finish within 50ms; last recorded progress (may lag by one update): \
                mode SameStep, 7 workers, stepping, 3 of 100 instances done, 5 batches received"
)]
fn test_within_progress_timeout_prints_the_last_recorded_progress() {
    let progress = Arc::new(Progress::default());
    progress.set(AutoReset::SameStep, 7, 2);
    progress.done.store(3, Ordering::Relaxed);
    progress.received.store(5, Ordering::Relaxed);
    let (hold, release) = std::sync::mpsc::channel::<()>();
    within_progress_with(
        progress,
        "watchdog helper",
        Duration::from_millis(50),
        move |_| {
            let _ = release.recv();
        },
    );
    drop(hold);
}

#[test]
fn test_async_recv_errors_never_wait() {
    within("recv errors never wait", || {
        let mut p = asy(AutoReset::NextStep, 2);
        drop(p.reset_all(Reseed::Keep).unwrap());
        assert_eq!(p.recv().map(|_| ()), Err(EngineError::NothingInFlight));
        assert_eq!(p.try_recv().map(|_| ()), Err(EngineError::NothingInFlight));
        send(&mut p, &[0, 1, 2], &rows_for(&[0, 1, 2], &[0; 100]));
        assert_eq!(
            p.recv().map(|_| ()),
            Err(EngineError::BatchUnreachable {
                in_flight: 3,
                ready: 0,
                batch_size: 10
            })
        );
    });
}

fn input(a: &[i32]) -> ActionInput<'_> {
    ActionInput {
        discrete: a,
        continuous: &[],
    }
}

#[test]
fn test_async_send_errors_change_nothing() {
    within("send errors change nothing", || {
        let mut p = asy(AutoReset::NextStep, 2);
        let all = p.reset_all(Reseed::Keep).unwrap();
        let a = rows_for(&[0, 1], &[0; 100]);
        // Covered by the reset_all token.
        assert_eq!(
            p.send(&[0, 1], input(&a)),
            Err(EngineError::Borrowed { id: 0 })
        );
        drop(all);
        assert_eq!(p.send(&[], input(&[])), Err(EngineError::EmptySend));
        assert!(p.send(&[1, 1], input(&a)).is_err());
        assert!(p.send(&[0, 500], input(&a)).is_err());
        assert!(matches!(
            p.send(&[0, 1], input(&a[..2])),
            Err(EngineError::ActionLength { .. })
        ));
        let g = p.generation(0).unwrap();
        send(&mut p, &[0, 1], &a);
        assert!(
            p.generation(0).unwrap() > g,
            "the generation moved at the send"
        );
        assert_eq!(
            p.send(&[1, 2], input(&a)),
            Err(EngineError::InFlight { id: 1 })
        );
    });
}

#[test]
fn test_async_tokens_across_recv_in_both_drop_orders() {
    within("tokens across recv in both drop orders", || {
        for first_dropped in [true, false] {
            let mut p = asy_with(AutoReset::NextStep, 3, 2, cfg());
            drop(p.reset_all(Reseed::Keep).unwrap());
            let ids: Vec<u32> = (0..4).collect();
            send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
            let a = p.recv().unwrap();
            let a_ids: Vec<u32> = a.ids().collect();
            let a_frame: Vec<Vec<u64>> = a_ids.iter().map(|&id| token_frame(&a, id)).collect();
            let b = p.recv().unwrap();
            let b_ids: Vec<u32> = b.ids().collect();
            // A's ids and rows are untouched by B's recv.
            assert_eq!(a.ids().collect::<Vec<_>>(), a_ids);
            for (k, &id) in a_ids.iter().enumerate() {
                assert_eq!(token_frame(&a, id), a_frame[k]);
            }
            // B can be sent again while A stays protected.
            let (kept, sent) = if first_dropped { (b, a) } else { (a, b) };
            let sent_ids: Vec<u32> = sent.ids().collect();
            let kept_ids: Vec<u32> = kept.ids().collect();
            drop(sent);
            send(&mut p, &sent_ids, &rows_for(&sent_ids, &[1; 100]));
            assert_eq!(
                p.send(
                    &kept_ids,
                    ActionInput {
                        discrete: &rows_for(&kept_ids, &[1; 100]),
                        continuous: &[]
                    }
                ),
                Err(EngineError::Borrowed { id: kept_ids[0] })
            );
            let c = p.recv().unwrap();
            assert_eq!(c.ids().collect::<Vec<_>>().len(), 2);
            drop((kept, c));
            let _ = b_ids;
        }
    });
}

#[test]
fn test_async_forgotten_token_keeps_its_ids_borrowed() {
    within("forgotten token keeps its ids borrowed", || {
        let mut p = asy_with(AutoReset::NextStep, 2, 2, cfg());
        drop(p.reset_all(Reseed::Keep).unwrap());
        let ids: Vec<u32> = (0..4).collect();
        send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
        let a = p.recv().unwrap();
        let lost: Vec<u32> = a.ids().collect();
        core::mem::forget(a);
        let b = p.recv().unwrap();
        let other: Vec<u32> = b.ids().collect();
        drop(b);
        assert_eq!(
            p.send(
                &lost,
                ActionInput {
                    discrete: &rows_for(&lost, &[1; 100]),
                    continuous: &[]
                }
            ),
            Err(EngineError::Borrowed { id: lost[0] })
        );
        // The other ids keep cycling, with buffers to spare.
        for round in 0..20 {
            send(&mut p, &other, &rows_for(&other, &[round + 1; 100]));
            drop(p.recv().unwrap());
        }
    });
}

#[test]
fn test_async_writers_refuse_while_a_token_lives_and_into_pool_hands_back() {
    within(
        "writers refuse while a token lives and into pool hands back",
        || {
            let mut p = asy(AutoReset::NextStep, 2);
            let all = p.reset_all(Reseed::Keep).unwrap();
            assert!(matches!(
                p.reset_all(Reseed::Keep),
                Err(EngineError::Borrowed { .. })
            ));
            assert!(matches!(
                p.reset(&[5], Reseed::Keep),
                Err(EngineError::Borrowed { .. })
            ));
            let p = match p.into_pool() {
                Err(e) => *e.pool,
                Ok(_) => panic!("a live token blocks into_pool"),
            };
            drop(all);
            let mut p = p;
            let ids: Vec<u32> = (0..10).collect();
            send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
            drop(p.recv().unwrap());
            p.into_pool().map_err(|_| ()).unwrap();
        },
    );
}

#[test]
fn test_async_reset_and_restore_ids_are_delivered_by_recv() {
    within("reset and restore ids are delivered by recv", || {
        let mut p = asy_with(AutoReset::NextStep, 2, 2, cfg());
        drop(p.reset_all(Reseed::Keep).unwrap());
        let record: Record<Counter> = p.snapshot(3).unwrap();
        p.reset(&[3, 4], Reseed::Keep).unwrap();
        let t = p.recv().unwrap();
        let mut got: Vec<u32> = t.ids().collect();
        got.sort_unstable();
        assert_eq!(got, vec![3, 4]);
        drop(t);
        p.restore(&[3], &[record]).unwrap();
        send(&mut p, &[9], &rows_for(&[9], &[0; 100]));
        let t = p.recv().unwrap();
        let mut got: Vec<u32> = t.ids().collect();
        got.sort_unstable();
        assert_eq!(got, vec![3, 9]);
        // A reset id is in flight until received.
        drop(t);
        p.reset(&[7], Reseed::Keep).unwrap();
        assert_eq!(
            p.reset(&[7], Reseed::Keep),
            Err(EngineError::InFlight { id: 7 })
        );
    });
}

#[test]
fn test_async_token_outlives_the_wrapper() {
    within("token outlives the wrapper", || {
        let mut p = asy(AutoReset::NextStep, 2);
        let all = p.reset_all(Reseed::Keep).unwrap();
        let before = token_frame(&all, 42);
        drop(p);
        assert_eq!(token_frame(&all, 42), before);
    });
}

#[test]
fn test_async_worker_panic_poisons_and_reset_all_recovers() {
    within("worker panic poisons and reset all recovers", || {
        let mut p = asy_with(
            AutoReset::NextStep,
            4,
            BATCH,
            CountConfig {
                panic_at: 1,
                length: 9,
                ..CountConfig::default()
            },
        );
        drop(p.reset_all(Reseed::Keep).unwrap());
        let ids: Vec<u32> = (0..N).collect();
        send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
        let mut seen = None;
        for _ in 0..20 {
            match p.recv() {
                Ok(t) => drop(t),
                Err(e) => {
                    seen = Some(e);
                    break;
                }
            }
        }
        assert_eq!(seen, Some(EngineError::Panicked));
        assert!(p.is_poisoned());
        assert_eq!(p.recv().map(|_| ()), Err(EngineError::Poisoned));
        drop(p.reset_all(Reseed::Keep).unwrap());
        assert!(!p.is_poisoned());
    });
}

#[test]
fn test_async_send_batch_resends_a_token() {
    within("send batch resends a token", || {
        let mut p = asy(AutoReset::NextStep, 2);
        let all = p.reset_all(Reseed::Keep).unwrap();
        let a = all_actions(0);
        p.send_batch(
            all,
            ActionInput {
                discrete: &a,
                continuous: &[],
            },
        )
        .map_err(|e| e.error)
        .unwrap();
        let mut seen = 0;
        while seen < usize::try_from(N).unwrap() {
            seen += p.recv().unwrap().len();
        }
        let mut q = asy(AutoReset::NextStep, 1);
        let foreign = q.reset_all(Reseed::Keep).unwrap();
        let err = p
            .send_batch(
                foreign,
                ActionInput {
                    discrete: &a,
                    continuous: &[],
                },
            )
            .unwrap_err();
        assert_eq!(err.error, EngineError::WrongPool);
        assert!(err.token.is_some(), "the foreign token is handed back");
    });
}

#[test]
fn test_async_refused_send_batch_hands_the_token_back_unchanged() {
    within("refused send batch hands the token back unchanged", || {
        let mut p = asy(AutoReset::NextStep, 2);
        drop(p.reset_all(Reseed::Keep).unwrap());
        let ids: Vec<u32> = (0..10).collect();
        send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
        let t = p.recv().unwrap();
        let got: Vec<u32> = t.ids().collect();
        let before: Vec<Vec<u64>> = got.iter().map(|&id| token_frame(&t, id)).collect();
        let g = p.generation(got[0]).unwrap();
        // Too few actions: refused, and the token comes back.
        let err = p
            .send_batch(
                t,
                ActionInput {
                    discrete: &[0, 0],
                    continuous: &[],
                },
            )
            .unwrap_err();
        assert!(matches!(err.error, EngineError::ActionLength { .. }));
        let t = err.token.unwrap();
        assert_eq!(t.ids().collect::<Vec<_>>(), got);
        for (k, &id) in got.iter().enumerate() {
            assert_eq!(token_frame(&t, id), before[k], "unchanged");
        }
        assert_eq!(p.generation(got[0]).unwrap(), g, "nothing moved");
        // Its ids are still covered, and the token can be resent.
        assert_eq!(
            p.send(&got, input(&rows_for(&got, &[1; 100]))),
            Err(EngineError::Borrowed { id: got[0] })
        );
        p.send_batch(t, input(&rows_for(&got, &[1; 100])))
            .map_err(|e| e.error)
            .unwrap();
        drop(p.recv().unwrap());
    });
}

#[test]
fn test_async_waiter_and_recv_timeout() {
    within("waiter and recv timeout", || {
        let mut p = asy(AutoReset::NextStep, 2);
        drop(p.reset_all(Reseed::Keep).unwrap());
        let w = p.waiter();
        let ids: Vec<u32> = (0..10).collect();
        send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
        let t = loop {
            if let Some(t) = p.recv_timeout(Duration::from_millis(50)).unwrap() {
                break t;
            }
        };
        assert_eq!(t.len(), BATCH);
        assert!(!w.wait_ready(Duration::from_millis(1)));
    });
}

#[test]
fn test_async_batch_larger_than_the_pool_is_refused_and_handed_back() {
    within(
        "batch larger than the pool is refused and handed back",
        || {
            let r = Pool::with_masks(cfg(), options(AutoReset::NextStep))
                .unwrap()
                .async_mode(AsyncOptions::new(
                    NonZeroUsize::new(1).unwrap(),
                    NonZeroUsize::new(101).unwrap(),
                ));
            let Err(err) = r else {
                panic!("a batch larger than the pool");
            };
            assert!(matches!(err.error, EngineError::Options { .. }));
            let mut pool = *err.pool.unwrap();
            pool.reset_all(Reseed::Keep).unwrap();
        },
    );
}

#[cfg(feature = "debug-checks")]
#[test]
fn test_async_debug_checks_refuse_what_sync_refuses_and_mutate_nothing() {
    within(
        "debug checks refuse what sync refuses and mutate nothing",
        || {
            let mut p = asy(AutoReset::NextStep, 2);
            drop(p.reset_all(Reseed::Keep).unwrap());
            let mut reference = sync_pool(AutoReset::NextStep);
            reference.reset_all(Reseed::Keep).unwrap();
            // Find an action the Sync step refuses.
            let mut bad = all_actions(0);
            let mut refused = None;
            for k in 0..bad.len() {
                let mut probe = bad.clone();
                probe[k] = 2;
                if let Err(e) = reference.step(ActionInput {
                    discrete: &probe,
                    continuous: &[],
                }) && matches!(e, EngineError::IllegalAction { .. })
                {
                    bad = probe;
                    refused = Some((k / 2, e));
                    break;
                }
            }
            let (id, sync_err) = refused.unwrap();
            let id = u32::try_from(id).unwrap();
            let g = p.generation(id).unwrap();
            let i = usize::try_from(id).unwrap();
            let err = p
                .send(
                    &[id],
                    ActionInput {
                        discrete: &bad[i * 2..i * 2 + 2],
                        continuous: &[],
                    },
                )
                .unwrap_err();
            assert_eq!(err, sync_err);
            assert_eq!(p.generation(id).unwrap(), g, "nothing changed");
        },
    );
}

#[test]
fn test_async_poisoned_conversion_stays_poisoned_and_reset_all_recovers() {
    within(
        "poisoned conversion stays poisoned and reset all recovers",
        || {
            let mut pool = Pool::with_masks(
                CountConfig {
                    panic_at: 1,
                    ..cfg()
                },
                options(AutoReset::NextStep),
            )
            .unwrap();
            pool.reset_all(Reseed::Keep).unwrap();
            assert_eq!(
                pool.step(input(&all_actions(0))).map(|_| ()),
                Err(EngineError::Panicked)
            );
            let mut p = pool
                .async_mode(AsyncOptions::new(
                    NonZeroUsize::new(2).unwrap(),
                    NonZeroUsize::new(BATCH).unwrap(),
                ))
                .unwrap();
            assert!(p.is_poisoned(), "incoming EnvPool poison was lost");
            assert_eq!(p.send(&[0], input(&[0, 0])), Err(EngineError::Poisoned));
            assert_eq!(p.recv().map(|_| ()), Err(EngineError::Poisoned));
            drop(p.reset_all(Reseed::Keep).unwrap());
            assert!(!p.is_poisoned());
        },
    );
}

/// Under `debug-checks`, a value out of the head's range reports the same
/// error in Async as in Sync (the range check runs before legality).
#[cfg(feature = "debug-checks")]
#[test]
fn test_async_debug_checks_out_of_range_value_reports_what_sync_reports() {
    within(
        "debug checks out of range value reports what sync reports",
        || {
            let mut bad = all_actions(0);
            bad[2] = 99;
            let mut sync = sync_pool(AutoReset::NextStep);
            sync.reset_all(Reseed::Keep).unwrap();
            let sync_err = sync.step(input(&bad)).map(|_| ()).unwrap_err();
            assert!(
                !matches!(sync_err, EngineError::IllegalAction { .. }),
                "{sync_err:?}"
            );
            let mut p = asy(AutoReset::NextStep, 2);
            drop(p.reset_all(Reseed::Keep).unwrap());
            // Instance 1 holds the bad value; send it with instance 0, in that order.
            let err = p.send(&[0, 1], input(&bad[..4])).unwrap_err();
            assert_eq!(err, sync_err);
        },
    );
}

/// A snapshot of an idle id while other ids run reads that row alone
/// (issue #85): it is accepted and byte-identical to the snapshot of the
/// same row at quiescence (Miri checks it has no race); a sent id is
/// `InFlight` until received.
#[test]
fn test_async_snapshot_idle_id_while_other_ids_run_matches_quiescent() {
    within(
        "snapshot idle id while other ids run matches quiescent",
        || {
            let mut p = asy(AutoReset::NextStep, 2);
            drop(p.reset_all(Reseed::Keep).unwrap());
            let quiescent = p.snapshot(0).unwrap().to_bytes();
            let ids: Vec<u32> = (1..41).collect();
            send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
            assert_eq!(p.snapshot(0).unwrap().to_bytes(), quiescent);
            assert_eq!(
                p.snapshot(40).map(|_| ()),
                Err(EngineError::InFlight { id: 40 })
            );
            let mut got = 0;
            while got < ids.len() {
                got += p.recv().unwrap().len();
            }
            assert_eq!(p.snapshot(0).unwrap().to_bytes(), quiescent);
            p.snapshot(40).unwrap();
        },
    );
}

/// The bounds guard in front of the raw row read: an unknown id is
/// `InstanceOutOfRange`, never read as another row, both with nothing in
/// flight and with sent ids not yet received.
#[test]
fn test_async_snapshot_out_of_range_id_is_refused_with_and_without_traffic() {
    within(
        "snapshot out of range id is refused with and without traffic",
        || {
            let mut p = asy(AutoReset::NextStep, 2);
            drop(p.reset_all(Reseed::Keep).unwrap());
            let n = p.num_envs();
            let check = |p: &mut Asy| {
                for id in [n, u32::MAX] {
                    assert_eq!(
                        p.snapshot(id).map(|_| ()),
                        Err(EngineError::InstanceOutOfRange { id, num_envs: n })
                    );
                }
            };
            check(&mut p);
            let ids: Vec<u32> = (1..41).collect();
            send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
            check(&mut p);
            let mut got = 0;
            while got < ids.len() {
                got += p.recv().unwrap().len();
            }
        },
    );
}

/// An id discarded by `reset_all` (completed, not yet received) can be sent
/// again and is never delivered twice.
#[test]
fn test_async_ids_discarded_by_reset_all_are_sendable_and_never_delivered() {
    within(
        "ids discarded by reset all are sendable and never delivered",
        || {
            let mut p = asy(AutoReset::NextStep, 2);
            drop(p.reset_all(Reseed::Keep).unwrap());
            // Three ids cannot fill a batch of ten: they complete and wait.
            send(&mut p, &[0, 1, 2], &rows_for(&[0, 1, 2], &[0; 100]));
            let all = loop {
                match p.reset_all(Reseed::Keep) {
                    Ok(t) => break t,
                    Err(EngineError::NotQuiescent) => std::thread::yield_now(),
                    Err(e) => panic!("unexpected {e:?}"),
                }
            };
            drop(all);
            let ids: Vec<u32> = (0..10).collect();
            send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
            let t = p.recv().unwrap();
            let mut got: Vec<u32> = t.ids().collect();
            got.sort_unstable();
            assert_eq!(got, ids, "each id once, none of the discarded ones again");
            drop(t);
            assert_eq!(p.recv().map(|_| ()), Err(EngineError::NothingInFlight));
        },
    );
}

/// Under `debug-checks`, a resent token runs the same legality pass as a
/// send: an action Sync refuses is refused, and the token comes back.
#[cfg(feature = "debug-checks")]
#[test]
fn test_async_debug_checks_send_batch_refuses_what_sync_refuses() {
    within("debug checks send batch refuses what sync refuses", || {
        let mut reference = sync_pool(AutoReset::NextStep);
        reference.reset_all(Reseed::Keep).unwrap();
        let mut bad = all_actions(0);
        let mut refused = None;
        for k in 0..bad.len() {
            let mut probe = bad.clone();
            probe[k] = 2;
            if let Err(e) = reference.step(input(&probe))
                && matches!(e, EngineError::IllegalAction { .. })
            {
                bad = probe;
                refused = Some(e);
                break;
            }
        }
        let sync_err = refused.unwrap();
        let mut p = asy(AutoReset::NextStep, 2);
        let all = p.reset_all(Reseed::Keep).unwrap();
        let err = p.send_batch(all, input(&bad)).unwrap_err();
        assert_eq!(err.error, sync_err);
        assert!(err.token.is_some(), "the token comes back");
    });
}

// Codex's #84 probes (attachment 999), as regression tests.

#[cfg(feature = "debug-checks")]
#[test]
fn test_review_send_batch_checks_mask_legality() {
    within("test review send batch checks mask legality", || {
        let mut p = asy(AutoReset::NextStep, 2);
        let token = p.reset_all(Reseed::Keep).unwrap();
        let mut bad = all_actions(0);
        bad[0] = 2;
        let result = p.send_batch(token, input(&bad));
        assert!(
            matches!(result, Err(ref e) if matches!(e.error, EngineError::IllegalAction { .. })),
            "send_batch accepted a masked-illegal action"
        );
    });
}

mod review_gate {
    use super::{CountConfig, Counter};
    use std::sync::atomic::{AtomicBool, Ordering};
    use tessera_rl_core::Environment;

    pub static STARTED: AtomicBool = AtomicBool::new(false);
    pub static RELEASE: AtomicBool = AtomicBool::new(false);

    /// `Counter`, with a step that waits for the test to release it.
    pub struct Gated;

    impl Environment for Gated {
        type State = <Counter as Environment>::State;
        type Header = <Counter as Environment>::Header;
        type Config = CountConfig;
        type Obs = <Counter as Environment>::Obs;
        type Action = ();
        const MAX_AGENTS: usize = 2;
        const TIER: tessera_rl_core::Tier = tessera_rl_core::Tier::CrossPlatform;
        fn observation_space(
            cfg: &CountConfig,
        ) -> Result<tessera_rl_core::space::Space, tessera_rl_core::SpaceError> {
            Counter::observation_space(cfg)
        }
        fn action_space(
            cfg: &CountConfig,
        ) -> Result<tessera_rl_core::space::Space, tessera_rl_core::SpaceError> {
            Counter::action_space(cfg)
        }
        fn reset(
            cfg: &CountConfig,
            rng: &mut tessera_rl_num::rng::StepRng,
            state: &mut Self::State,
        ) {
            Counter::reset(cfg, rng, state);
        }
        fn observe(
            cfg: &CountConfig,
            state: &Self::State,
            agent: tessera_rl_core::AgentSlot,
            rng: &mut tessera_rl_num::rng::ObsRng,
            out: &mut tessera_rl_core::io::ObsWriter<'_, '_, Self::Obs>,
        ) {
            Counter::observe(cfg, state, agent, rng, out);
        }
        fn step(
            cfg: &CountConfig,
            state: &mut Self::State,
            actions: &tessera_rl_core::io::Actions<'_, ()>,
            rng: &mut tessera_rl_num::rng::StepRng,
            out: &mut tessera_rl_core::StepOut<'_>,
        ) {
            STARTED.store(true, Ordering::SeqCst);
            while !RELEASE.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            Counter::step(cfg, state, actions, rng, out);
        }
    }
}

/// A snapshot of an idle id while a worker is inside another id's step is
/// accepted and equals the quiescent one (issue #85); the running id is
/// `InFlight`. Miri runs this case.
#[test]
fn test_review_snapshot_idle_id_while_other_id_runs() {
    let _released = ReleaseReviewGate;
    within("test review snapshot idle id while other id runs", || {
        use review_gate::{Gated, RELEASE, STARTED};
        use std::sync::atomic::Ordering;
        STARTED.store(false, Ordering::SeqCst);
        RELEASE.store(false, Ordering::SeqCst);
        let opt = PoolOptions {
            chunk_size: NonZeroU32::new(1).unwrap(),
            ..PoolOptions::new(NonZeroU32::new(2).unwrap(), Seed::new(1))
        };
        let mut p = EnvPool::<Gated>::new(cfg(), opt)
            .unwrap()
            .async_mode(AsyncOptions::new(
                NonZeroUsize::new(1).unwrap(),
                NonZeroUsize::new(1).unwrap(),
            ))
            .unwrap();
        drop(p.reset_all(Reseed::Keep).unwrap());
        let quiescent = p.snapshot(1).unwrap().to_bytes();
        p.send(&[0], input(&[0, 0])).unwrap();
        while !STARTED.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let result = p.snapshot(1).map(|r| r.to_bytes());
        let running = p.snapshot(0).map(|_| ());
        RELEASE.store(true, Ordering::SeqCst);
        assert_eq!(result, Ok(quiescent.clone()));
        assert_eq!(running, Err(EngineError::InFlight { id: 0 }));
        drop(p.recv().unwrap());
        assert_eq!(p.snapshot(1).unwrap().to_bytes(), quiescent);
    });
}

// Codex's #84 r2 probe (attachment 1013), as a regression test: a
// received batch refused for an illegal action changes nothing.

#[cfg(feature = "debug-checks")]
#[test]
fn test_review_received_batch_illegal_action_is_atomic() {
    within(
        "test review received batch illegal action is atomic",
        || {
            let mut p = asy_with(AutoReset::NextStep, 2, 1, cfg());
            drop(p.reset_all(Reseed::Keep).unwrap());
            p.send(&[0], input(&[0, 0])).unwrap();
            let t = p.recv().unwrap();
            let frame = token_frame(&t, 0);
            let generation = p.generation(0).unwrap();
            let err = p.send_batch(t, input(&[2, 0])).unwrap_err();
            assert!(matches!(
                err.error,
                EngineError::IllegalAction { instance: 0, .. }
            ));
            let t = err.token.unwrap();
            assert_eq!(token_frame(&t, 0), frame);
            assert_eq!(p.generation(0).unwrap(), generation);
            assert_eq!(p.recv().map(|_| ()), Err(EngineError::NothingInFlight));
            p.send_batch(t, input(&[0, 0]))
                .map_err(|e| e.error)
                .unwrap();
            drop(p.recv().unwrap());
        },
    );
}

// TR nit on #84: too few ids for a batch must not hide a step's panic behind
// `BatchUnreachable`.

#[test]
fn test_async_panic_outranks_batch_unreachable() {
    within("panic outranks batch unreachable", || {
        let mut p = asy_with(
            AutoReset::NextStep,
            2,
            BATCH,
            CountConfig {
                panic_at: 1,
                length: 9,
                ..CountConfig::default()
            },
        );
        drop(p.reset_all(Reseed::Keep).unwrap());
        let ids = [0, 1, 2];
        assert!(ids.len() < BATCH);
        send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
        let tries = if cfg!(miri) { 2_000 } else { 1_000_000 };
        let seen = (0..tries).find_map(|_| match p.recv().map(|_| ()) {
            Err(EngineError::BatchUnreachable { .. }) => {
                std::thread::yield_now();
                None
            }
            other => Some(other),
        });
        assert_eq!(seen, Some(Err(EngineError::Panicked)));
    });
}

// A received id is stepped: a writer or a snapshot right after the last `recv`
// finds nothing running (ADR-0047 section 3), however late the worker's own
// bookkeeping runs. CI flake on `alloc_async`, a race the loop can hit.

#[test]
fn test_async_nothing_runs_once_every_id_is_received() {
    within_for(
        "nothing runs once every id is received",
        POLL_WATCHDOG,
        || {
            let rounds = if cfg!(miri) { 20 } else { 20_000 };
            let mut p = asy(AutoReset::NextStep, 4);
            drop(p.reset_all(Reseed::Keep).unwrap());
            let ids: Vec<u32> = (0..N).take(BATCH).collect();
            let rows = rows_for(&ids, &[0; 100]);
            for round in 0..rounds {
                send(&mut p, &ids, &rows);
                // Polling, as a blocking `recv` waits for the job and hides the race.
                loop {
                    if let Some(t) = p.try_recv().unwrap() {
                        drop(t);
                        break;
                    }
                    std::thread::yield_now();
                }
                if round % 2 == 0 {
                    p.reset(&ids, Reseed::Keep).unwrap();
                    drop(p.recv().unwrap());
                } else {
                    p.snapshot(0).unwrap();
                }
            }
        },
    );
}

// TR nit on the O(ids) gather: `rows` reads what the per-id accessors read.

#[test]
fn test_async_token_rows_match_the_per_id_accessors() {
    within("token rows match the per id accessors", || {
        let mut p = asy(AutoReset::NextStep, 2);
        drop(p.reset_all(Reseed::Keep).unwrap());
        let ids: Vec<u32> = (0..N).take(BATCH).collect();
        send(&mut p, &ids, &rows_for(&ids, &[0; 100]));
        let t = p.recv().unwrap();
        let mut seen = 0;
        for row in t.rows() {
            let id = row.id();
            assert_eq!(Some(row.generation()), t.generation(id));
            assert_eq!(row.observation(0), t.observation(0, id));
            assert_eq!(row.rewards(), t.rewards(id));
            assert_eq!(row.agent_terminated(), t.agent_terminated(id));
            assert_eq!(row.agent_truncated(), t.agent_truncated(id));
            assert_eq!(row.alive(), t.alive(id));
            assert_eq!(row.acting(), t.acting(id));
            assert_eq!(row.generations(), t.generations(id));
            assert_eq!(row.masks(), t.masks(id));
            assert_eq!(row.episode_terminated(), t.episode_terminated(id));
            assert_eq!(row.episode_truncated(), t.episode_truncated(id));
            seen += 1;
        }
        assert_eq!(seen, BATCH);
        assert!(t.rows().map(|r| r.id()).eq(t.ids()));
    });
}
