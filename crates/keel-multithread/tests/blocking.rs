use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use keel_multithread::{Group, JoinError, LaneConfig, Pool, PoolConfig, Shutdown, blocking};

const LIMIT: Duration = Duration::from_secs(5);

fn config(threads: usize) -> PoolConfig {
    PoolConfig {
        threads,
        lanes: vec![LaneConfig::new("cpu")],
        ..PoolConfig::default()
    }
}

fn until(mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + LIMIT;
    while !ready() {
        assert!(Instant::now() < deadline, "worker did not progress");
        std::thread::yield_now();
    }
}

#[test]
fn validates_capacity_and_reservations() {
    assert!(Pool::with_parallelism(config(3), 0).is_err());
    assert!(Pool::with_parallelism(config(3), 4).is_err());
    let mut cfg = config(3);
    cfg.lanes[0].reserved = 2;
    assert!(Pool::with_parallelism(cfg, 1).is_err());
    assert_eq!(blocking(|| 17), 17);
}

#[test]
fn blocked_time_is_excluded_and_a_returning_worker_reclaims_its_slot_before_new_work() {
    let pool = Pool::with_parallelism(config(3), 1).unwrap();
    let group = pool.group(&pool.lanes()[0]);
    let (resume, wait) = channel();
    let (finish, held) = channel();
    let (started, first) = channel();
    let (running, second) = channel();
    let order = Arc::new(AtomicUsize::new(0));
    let a = order.clone();
    let job = group.spawn(move || {
        blocking(|| {
            blocking(|| {
                started.send(()).unwrap();
                wait.recv_timeout(LIMIT).unwrap();
            })
        });
        a.fetch_add(1, Ordering::SeqCst)
    });
    first.recv_timeout(LIMIT).unwrap();
    let before = pool.stats();
    assert_eq!((before.blocked_workers, before.computing_workers), (1, 0));
    std::thread::sleep(Duration::from_millis(2));
    let after = pool.stats();
    assert_eq!(before.compute_duration, after.compute_duration);
    assert!(after.blocked_duration > before.blocked_duration);
    let other = group.spawn(move || {
        running.send(()).unwrap();
        held.recv_timeout(LIMIT).unwrap();
    });
    second.recv_timeout(LIMIT).unwrap();
    resume.send(()).unwrap();
    until(|| pool.stats().resuming_workers == 1);
    let queued = group.spawn(move || order.fetch_add(1, Ordering::SeqCst));
    assert_eq!(pool.stats().queued_tasks, 1);
    finish.send(()).unwrap();
    assert_eq!(job.join(), Ok(0));
    assert_eq!(queued.join(), Ok(1));
    other.join().unwrap();
    assert!(pool.stats().resume_duration > Duration::ZERO);
}

#[test]
fn reservations_and_group_caps_hold_while_a_worker_yields() {
    let mut cfg = config(4);
    cfg.lanes[0].group_parallel = Some(1);
    let mut stream = LaneConfig::new("stream");
    stream.reserved = 1;
    cfg.lanes.push(stream);
    let pool = Pool::with_parallelism(cfg, 2).unwrap();
    let cpu = pool.group(&pool.lanes()[0]);
    let another = pool.group(&pool.lanes()[0]);
    let stream = pool.group(&pool.lanes()[1]);
    let (resume, wait) = channel();
    let (release, hold) = channel();
    let (started, ready) = channel();
    let (taking, slot) = channel();

    let a = cpu.spawn(move || {
        blocking(|| {
            started.send(()).unwrap();
            wait.recv_timeout(LIMIT).unwrap();
        })
    });
    ready.recv_timeout(LIMIT).unwrap();
    let limited = cpu.spawn(|| 2);
    let b = another.spawn(move || {
        taking.send(()).unwrap();
        hold.recv_timeout(LIMIT).unwrap();
    });
    slot.recv_timeout(LIMIT).unwrap();
    assert!(!limited.is_finished());
    resume.send(()).unwrap();
    until(|| pool.stats().resuming_workers == 1);
    let (sent, got) = channel();
    let ad = stream.spawn(move || sent.send(3).unwrap());
    assert_eq!(got.recv_timeout(LIMIT).unwrap(), 3);
    assert_eq!(pool.stats().resuming_workers, 1);
    release.send(()).unwrap();
    ad.join().unwrap();
    a.join().unwrap();
    b.join().unwrap();
    assert_eq!(limited.join(), Ok(2));
}

#[test]
fn a_waiting_join_yields_to_its_child_on_a_single_permit() {
    let pool = Pool::with_parallelism(config(2), 1).unwrap();
    let group = pool.group(&pool.lanes()[0]);
    let (release, wait) = channel();
    let (started, ready) = channel();
    let (finished, done) = channel();
    let child = group.spawn(move || {
        blocking(|| {
            started.send(()).unwrap();
            wait.recv_timeout(LIMIT).unwrap();
        });
        17
    });
    ready.recv_timeout(LIMIT).unwrap();
    let parent = group.spawn(move || {
        release.send(()).unwrap();
        finished.send(child.join().unwrap()).unwrap();
    });
    assert_eq!(done.recv_timeout(LIMIT).unwrap(), 17);
    parent.join().unwrap();
}

#[test]
fn nested_help_charges_the_innermost_lane_and_unwind_returns_the_permit() {
    let mut cfg = config(2);
    cfg.lanes.push(LaneConfig::new("inner"));
    let pool = Pool::with_parallelism(cfg, 1).unwrap();
    let cpu = pool.group(&pool.lanes()[0]);
    let inner = cpu.with_lane(&pool.lanes()[1]);
    let check = pool.clone();
    let parent = cpu.spawn(move || {
        let inner_task = inner.spawn(move || {
            blocking(|| {
                let stats = check.stats();
                assert_eq!((stats.helping_workers, stats.blocked_workers), (1, 1));
                panic!("inside blocking");
            })
        });
        assert_eq!(
            inner_task.join(),
            Err(JoinError::Panicked("inside blocking".into()))
        );
        blocking(|| {
            Group::current().unwrap().scope(|scope| {
                assert_eq!(scope.spawn_task(|| 11).join(), Ok(11));
            });
        });
    });
    parent.join().unwrap();
    assert_eq!(cpu.spawn(|| 18).join(), Ok(18));
}

#[test]
fn shutdown_cancels_the_queue_without_stranding_returning_workers() {
    let pool = Pool::with_parallelism(config(2), 1).unwrap();
    let group = pool.group(&pool.lanes()[0]);
    let (resume, wait) = channel();
    let (started, ready) = channel();
    let (release, hold) = channel();
    let (stopped, done) = channel();
    let a = group.spawn(move || {
        blocking(|| {
            started.send(()).unwrap();
            wait.recv_timeout(LIMIT).unwrap();
        })
    });
    ready.recv_timeout(LIMIT).unwrap();
    let closing = pool.clone();
    let b = group.spawn(move || {
        hold.recv_timeout(LIMIT).unwrap();
        closing.shutdown(Shutdown::Cancel);
        stopped.send(()).unwrap();
    });
    until(|| pool.stats().busy == 2);
    resume.send(()).unwrap();
    until(|| pool.stats().resuming_workers == 1);
    let pending = group.spawn(|| 2);
    release.send(()).unwrap();
    done.recv_timeout(LIMIT).unwrap();
    assert_eq!(pending.join(), Err(JoinError::Shutdown));
    b.join().unwrap();
    a.join().unwrap();
    pool.shutdown(Shutdown::Cancel);
    let stats = pool.stats();
    assert_eq!(
        (stats.busy, stats.blocked_workers, stats.resuming_workers),
        (0, 0, 0)
    );
}

#[test]
fn returning_batch_workers_and_nested_helpers_share_the_same_parallelism_cap() {
    let pool = Pool::with_parallelism(config(8), 3).unwrap();
    let group = pool.group(&pool.lanes()[0]);
    let active = Arc::new(AtomicUsize::new(0));
    let compute = {
        let active = active.clone();
        move || {
            let running = active.fetch_add(1, Ordering::SeqCst) + 1;
            std::thread::yield_now();
            active.fetch_sub(1, Ordering::SeqCst);
            assert!(running <= 3);
        }
    };
    let results = group.spawn_batch(0..1024, move |index| {
        compute();
        blocking(std::thread::yield_now);
        if index % 8 == 0 {
            Group::current().unwrap().scope(|scope| {
                scope.spawn(|| {
                    compute();
                    blocking(std::thread::yield_now);
                    compute();
                });
                scope.spawn(&compute);
            });
        }
        compute();
    });
    results.join().unwrap();
    assert_eq!(active.load(Ordering::Relaxed), 0);
    until(|| pool.stats().busy == 0);
    assert_eq!(pool.stats().computing_workers, 0);
}
