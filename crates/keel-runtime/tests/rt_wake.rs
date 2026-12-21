use std::future::poll_fn;
use std::hint::spin_loop;
use std::sync::atomic::{
    AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, mpsc};
use std::task::Poll;
use std::thread;
use std::time::{Duration, Instant};

use keel_runtime::spin::SpinPolicy;
use keel_runtime::{LoopConfig, LoopId, Runtime};

const PRODUCERS: usize = 4;
const ITERATIONS: usize = 60;
const WAIT: Duration = Duration::from_secs(10);

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn delay(state: &mut u64) {
    let value = xorshift(state);
    match value % 7 {
        0 => thread::sleep(Duration::from_micros(value % 80)),
        1 => thread::yield_now(),
        2..=4 => {
            let until = Instant::now() + Duration::from_nanos(value % 750);
            while Instant::now() < until {
                spin_loop();
            }
        }
        _ => {}
    }
}

fn one_seed(seed: u64, spin: SpinPolicy) -> (u64, u64) {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("wake-race").spin(spin))
        .build()
        .unwrap();
    let lp = rt.loop_handle(LoopId(0));
    let (done, complete) = mpsc::channel();
    let shared = Arc::new(AtomicUsize::new(0));
    let mut ready = Vec::new();
    for target in 0..=PRODUCERS {
        let (start, started) = mpsc::channel();
        let counter = if target == 0 {
            shared.clone()
        } else {
            Arc::new(AtomicUsize::new(0))
        };
        let count = counter.clone();
        let done = done.clone();
        lp.spawn(async move {
            let limit = if target == 0 {
                PRODUCERS * ITERATIONS
            } else {
                ITERATIONS
            };
            let mut start = Some(start);
            poll_fn(|cx| {
                if let Some(start) = start.take() {
                    start.send(cx.waker().clone()).unwrap();
                }
                if count.load(Acquire) == limit {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
            done.send(target).unwrap();
        });
        ready.push((counter, started));
    }
    let (_, shared_waker) = ready.remove(0);
    let shared_waker = shared_waker.recv_timeout(WAIT).unwrap();
    let runs = Arc::new(
        (0..PRODUCERS * ITERATIONS)
            .map(|_| AtomicUsize::new(0))
            .collect::<Vec<_>>(),
    );
    let mut workers = Vec::new();
    let started = Instant::now();
    for (producer, (count, ready)) in ready.into_iter().enumerate() {
        let local = ready
            .recv_timeout(WAIT.saturating_sub(started.elapsed()))
            .unwrap();
        let lp = lp.clone();
        let shared = shared.clone();
        let shared_waker = shared_waker.clone();
        let runs = runs.clone();
        let done = done.clone();
        workers.push(thread::spawn(move || {
            let mut random = seed.wrapping_mul(0xa0761d6478bd642f) ^ (producer as u64 + 1);
            for index in 0..ITERATIONS {
                delay(&mut random);
                count.fetch_add(1, Release);
                local.wake_by_ref();
                shared.fetch_add(1, Release);
                shared_waker.wake_by_ref();
                delay(&mut random);
                let slot = producer * ITERATIONS + index;
                let runs = runs.clone();
                let done = done.clone();
                lp.post(move |_| {
                    let count = runs[slot].fetch_add(1, Relaxed);
                    if index == ITERATIONS - 1 && count == 0 {
                        done.send(PRODUCERS + 1 + producer).unwrap();
                    }
                });
            }
        }));
    }

    let mut complete_ids = (0..PRODUCERS * 2 + 1)
        .map(|_| {
            complete
                .recv_timeout(WAIT.saturating_sub(started.elapsed()))
                .unwrap_or_else(|err| panic!("seed {seed}, spin {spin:?}: {err}"))
        })
        .collect::<Vec<_>>();
    complete_ids.sort_unstable();
    assert_eq!(complete_ids, (0..PRODUCERS * 2 + 1).collect::<Vec<_>>());
    for handle in workers {
        handle.join().unwrap();
    }
    assert!(runs.iter().all(|slot| slot.load(Relaxed) == 1));
    let stats = &rt.stats().loops[0];
    assert!(stats.rounds > 1);
    assert!(stats.entries >= (PRODUCERS * ITERATIONS) as u64);
    (stats.eventfd_writes, stats.eventfd_suppressed)
}

#[test]
fn no_lost_wake_from_multiple_producers_under_all_spin_policies() {
    let seeds = std::env::var("KEEL_RT_SEEDS")
        .ok()
        .map(|n| n.parse::<u64>().unwrap())
        .unwrap_or(40);
    assert!(seeds > 0);
    for spin in [
        SpinPolicy::Off,
        SpinPolicy::Fixed(Duration::from_micros(20)),
        SpinPolicy::default(),
    ] {
        let (mut writes, mut suppressed) = (0, 0);
        for seed in 1..=seeds {
            let (w, s) = one_seed(seed, spin);
            writes += w;
            suppressed += s;
        }
        assert!(writes > 0, "spin {spin:?}: no eventfd writes");
        assert!(
            suppressed > 0,
            "spin {spin:?}: no suppressed eventfd writes"
        );
        println!("spin {spin:?}: {seeds} seeds, {writes} writes, {suppressed} suppressed");
    }
}

#[test]
fn remote_batches_preserve_fifo_and_never_sleep_with_pending_work() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("fifo").remote_budget(2))
        .build()
        .unwrap();
    let lp = rt.loop_handle(LoopId(0));
    let count = Arc::new(AtomicUsize::new(0));
    let mut joins = Vec::new();
    for i in 0..31 {
        let count = count.clone();
        joins.push(lp.spawn(async move {
            assert_eq!(count.fetch_add(1, Relaxed), i);
        }));
    }
    rt.block_on(LoopId(0), async {}).unwrap();
    assert_eq!(count.load(Relaxed), 0);
    let tail = lp.spawn(async move {
        assert_eq!(count.load(Relaxed), 31);
    });
    rt.block_on(LoopId(0), async {
        for h in joins {
            h.await.unwrap();
        }
        tail.await.unwrap();
    })
    .unwrap();
    let stats = &rt.stats().loops[0];
    assert!(stats.remote_yields >= 15);
    assert_eq!(stats.sleeping, Duration::ZERO);
}

#[test]
fn shutdown_cancels_partially_reversed_and_partially_adopted_batches() {
    for turns in [1, 5] {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("cancel").remote_budget(1))
            .build()
            .unwrap();
        let lp = rt.loop_handle(LoopId(0));
        let tasks: Vec<_> = (0..5)
            .map(|_| lp.spawn(std::future::pending::<()>()))
            .collect();
        for _ in 0..turns {
            rt.block_on(LoopId(0), async {}).unwrap();
        }
        rt.shutdown();
        assert!(tasks.iter().all(|task| task.is_finished()));
    }
}
