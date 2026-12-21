//! Batches: ordered results, waiting without a worker, failure and abandonment.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use keel_multithread::{Group, JoinError, LaneConfig, Pool, PoolConfig};

const TIMEOUT: Duration = Duration::from_secs(10);

fn pool(threads: usize) -> Pool {
    Pool::new(PoolConfig {
        threads,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap()
}

fn group(pool: &Pool) -> Group {
    pool.group(&pool.lane("request").unwrap())
}

#[test]
fn results_come_in_item_order_whether_joined_or_awaited() {
    let pool = pool(4);
    let group = group(&pool);
    let squares = group.spawn_batch(0..200u64, |i| i * i).join().unwrap();
    assert_eq!(squares, (0..200u64).map(|i| i * i).collect::<Vec<_>>());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let words = runtime
        .block_on(group.spawn_batch(["a", "b", "c"], |word| word.repeat(2)))
        .unwrap();
    assert_eq!(words, ["aa", "bb", "cc"]);
    let empty = group.spawn_batch(Vec::<u8>::new(), |byte| byte);
    assert!(empty.is_finished());
    assert_eq!(empty.join(), Ok(Vec::new()));
}

#[test]
fn joining_on_the_only_worker_runs_the_units_there() {
    let pool = pool(1);
    let group = group(&pool);
    let (outer, units) = group
        .spawn(|| {
            let units = Group::current()
                .unwrap()
                .spawn_batch(0..16, |_| std::thread::current().id())
                .join()
                .unwrap();
            (std::thread::current().id(), units)
        })
        .join()
        .unwrap();
    assert!(units.iter().all(|&unit| unit == outer));
}

#[test]
fn a_failing_unit_fails_the_batch_and_skips_units_not_started() {
    let pool = pool(1);
    let group = group(&pool);
    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();
    // One worker runs a group's units in submission order: unit 0 fails first.
    let result = group
        .spawn_batch(0..8, move |i| {
            assert!(i != 0, "unit {i} failed");
            counter.fetch_add(1, Ordering::Relaxed);
        })
        .join();
    assert_eq!(result, Err(JoinError::Panicked("unit 0 failed".into())));
    assert_eq!(ran.load(Ordering::Relaxed), 0);
}

#[test]
fn a_dropped_batch_skips_units_not_started_and_a_cancelled_group_cancels_them() {
    let pool = pool(1);
    let group = group(&pool);
    let (release, blocked) = channel::<()>();
    let (started, running) = channel();
    let gate = group.spawn(move || {
        started.send(()).unwrap();
        blocked.recv_timeout(TIMEOUT).unwrap();
    });
    running.recv_timeout(TIMEOUT).unwrap();
    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();
    drop(group.spawn_batch(0..5, move |_| counter.fetch_add(1, Ordering::Relaxed)));
    // Tasks of a group run in submission order: this one runs after the skipped units.
    let after = group.spawn(|| ());
    release.send(()).unwrap();
    gate.join().unwrap();
    after.join().unwrap();
    assert_eq!(ran.load(Ordering::Relaxed), 0);

    let (release, blocked) = channel::<()>();
    let gate = group.spawn(move || blocked.recv_timeout(TIMEOUT).unwrap());
    let batch = group.spawn_batch(0..5, |i| i);
    group.cancel();
    // The gate may itself have been cancelled before it started.
    let _ = release.send(());
    assert_eq!(batch.join(), Err(JoinError::Cancelled));
    let _ = gate.join();
}

#[test]
fn a_scoped_batch_borrows_from_the_caller() {
    let pool = pool(3);
    let group = group(&pool);
    let data: Vec<u32> = (1..=30).collect();
    let seen = Mutex::new(0);
    let sums = group.scope(|scope| {
        scope
            .spawn_batch(data.chunks(10), |chunk| {
                *seen.lock().unwrap() += chunk.len();
                chunk.iter().sum::<u32>()
            })
            .join()
            .unwrap()
    });
    assert_eq!(sums, [55, 155, 255]);
    assert_eq!(*seen.lock().unwrap(), 30);
}

#[test]
fn failed_batch_accounts_for_skipped_items_even_if_drop_panics() {
    struct Item(bool);
    impl Drop for Item {
        fn drop(&mut self) {
            assert!(!self.0, "skipped item");
        }
    }
    let pool = pool(1);
    let group = group(&pool);
    let batch = group.spawn_batch([Item(false), Item(true)], |_| panic!("first error"));
    group.spawn(|| ()).join().unwrap();
    assert!(batch.is_finished());
    assert_eq!(batch.join(), Err(JoinError::Panicked("first error".into())));
}

#[test]
fn overlapping_maximum_estimates_leave_worker_available() {
    let pool = pool(1);
    let group = group(&pool);
    let (release, blocked) = channel();
    let gate = group.spawn(move || blocked.recv_timeout(TIMEOUT).unwrap());
    let first = group.spawn_batch_estimated([1], Duration::MAX, |i| i);
    let second = group.spawn_batch_estimated([2], Duration::MAX, |i| i);
    release.send(()).unwrap();
    gate.join().unwrap();
    assert_eq!(first.join(), Ok(vec![1]));
    assert_eq!(second.join(), Ok(vec![2]));
    assert_eq!(group.spawn(|| 3).join(), Ok(3));
}

#[test]
fn invalid_reservation_totals_are_rejected() {
    for (a, b) in [(usize::MAX, 1), (2, 2)] {
        let mut first = LaneConfig::new("first");
        let mut second = LaneConfig::new("second");
        first.reserved = a;
        second.reserved = b;
        assert!(
            Pool::new(PoolConfig {
                threads: 3,
                lanes: vec![first, second],
                ..PoolConfig::default()
            })
            .is_err()
        );
    }
}
