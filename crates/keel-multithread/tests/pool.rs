use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use keel_multithread::{Group, JoinError, LaneConfig, Pool, PoolConfig, PoolError, Shutdown, Task};

const TIMEOUT: Duration = Duration::from_secs(10);

/// `request` and `bulk` share tier 0; `output` is tier 1. `bulk` runs one task at a time.
fn pool(threads: usize) -> Pool {
    Pool::new(PoolConfig {
        threads,
        lanes: vec![
            LaneConfig::new("request"),
            LaneConfig {
                max_threads: Some(1),
                ..LaneConfig::new("bulk")
            },
            LaneConfig {
                tier: 1,
                long_task: Duration::from_millis(5),
                ..LaneConfig::new("output")
            },
        ],
        ..PoolConfig::default()
    })
    .unwrap()
}

fn group(pool: &Pool, lane: &str) -> Group {
    pool.group(&pool.lane(lane).unwrap())
}

/// Results are published before the worker reports completion; wait for the counters.
fn settle(pool: &Pool) -> keel_multithread::PoolStats {
    let deadline = std::time::Instant::now() + TIMEOUT;
    loop {
        let stats = pool.stats();
        if stats.busy == 0 && stats.lanes.iter().all(|lane| lane.running == 0) {
            return stats;
        }
        assert!(std::time::Instant::now() < deadline, "pool did not settle");
        std::thread::yield_now();
    }
}

fn occupy_worker(group: &Group) -> (Task<()>, Sender<()>) {
    let (started, ready) = channel();
    let (release, blocked) = channel();
    let task = group.spawn(move || {
        started.send(()).unwrap();
        blocked.recv_timeout(TIMEOUT).unwrap();
    });
    ready.recv_timeout(TIMEOUT).unwrap();
    (task, release)
}

#[test]
fn group_cancel_covers_every_lane_and_running_tasks_can_cooperate() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let bulk = group.with_lane(&pool.lane("bulk").unwrap());
    let (started, ready) = channel();
    let (release, blocked) = channel();
    let checking = bulk.clone();
    let running = group.spawn(move || {
        started.send(()).unwrap();
        blocked.recv_timeout(TIMEOUT).unwrap();
        checking.is_cancelled()
    });
    ready.recv_timeout(TIMEOUT).unwrap();
    let request = group.spawn(|| panic!("request task should be cancelled"));
    let queued_bulk = bulk.spawn(|| panic!("bulk task should be cancelled"));
    assert_eq!(pool.stats().active_groups, 1);
    bulk.cancel();
    assert!(group.is_cancelled());
    assert_eq!(request.join(), Err(JoinError::Cancelled));
    assert_eq!(queued_bulk.join(), Err(JoinError::Cancelled));
    assert_eq!(group.spawn(|| 0).join(), Err(JoinError::Cancelled));
    let stats = pool.stats();
    assert!(stats.lanes.iter().all(|lane| lane.queued == 0));
    release.send(()).unwrap();
    assert!(running.join().unwrap());
    assert_eq!(settle(&pool).active_groups, 0);
}

#[test]
fn dropping_cancels_only_the_queued_handle_and_detach_runs_it() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let (gate, release) = occupy_worker(&group);
    let calls = Arc::new(AtomicUsize::new(0));
    let job = || {
        let calls = calls.clone();
        move || calls.fetch_add(1, Ordering::Relaxed)
    };
    drop(group.spawn(job()));
    group.spawn(job()).detach();
    assert_eq!(pool.stats().lane("request").unwrap().queued, 1);
    release.send(()).unwrap();
    gate.join().unwrap();
    group.spawn(|| ()).join().unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(!group.is_cancelled());
}

#[test]
fn dropping_every_handle_of_a_group_cancels_its_queued_tasks() {
    let pool = pool(1);
    let blocker = group(&pool, "request");
    let (gate, release) = occupy_worker(&blocker);
    let ran = Arc::new(AtomicBool::new(false));
    let task = {
        let group = group(&pool, "request");
        let ran = ran.clone();
        group
            .spawn(move || ran.store(true, Ordering::Relaxed))
            .detach();
        group.spawn(|| 7)
    };
    // The task handle keeps the group alive.
    assert_eq!(pool.stats().lane("request").unwrap().queued, 2);
    drop(task);
    assert_eq!(pool.stats().lane("request").unwrap().queued, 0);
    release.send(()).unwrap();
    gate.join().unwrap();
    blocker.spawn(|| ()).join().unwrap();
    assert!(!ran.load(Ordering::Relaxed));
}

#[test]
fn dropping_a_running_task_handle_lets_it_finish() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let (started, ready) = channel();
    let (release, blocked) = channel();
    let (finished, done) = channel();
    let task = group.spawn(move || {
        started.send(()).unwrap();
        blocked.recv_timeout(TIMEOUT).unwrap();
        finished.send(12).unwrap();
    });
    ready.recv_timeout(TIMEOUT).unwrap();
    assert!(!task.is_finished());
    drop(task);
    release.send(()).unwrap();
    assert_eq!(done.recv_timeout(TIMEOUT).unwrap(), 12);
}

#[test]
fn a_task_panic_does_not_lose_the_worker() {
    let pool = pool(1);
    let group = group(&pool, "request");
    assert_eq!(
        group.spawn(|| panic!("task panic")).join(),
        Err(JoinError::Panicked("task panic".to_owned())),
    );
    assert_eq!(group.spawn(|| 42).join(), Ok(42));
}

#[test]
fn one_worker_can_join_nested_tasks_and_scopes() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let same = group.clone();
    let bulk = group.with_lane(&pool.lane("bulk").unwrap());
    let other = self::group(&pool, "output");
    let (done, result) = channel();
    group
        .spawn(move || {
            let mut values = [0; 3];
            let same = &same;
            same.scope(|scope| {
                let [a, b, c] = &mut values;
                scope.spawn(move || {
                    same.scope(|nested| nested.spawn(|| *a = 11));
                });
                scope.spawn_task(|| *b = 22).join().unwrap();
                scope.spawn(|| *c = 33);
            });
            // The bulk task runs while the bulk lane's only slot is held by nothing, and the
            // output task is joined from inside it: helping ignores limits and lanes.
            let on_bulk = bulk.spawn(move || other.spawn(|| 44).join().unwrap());
            done.send((values, on_bulk.join().unwrap())).unwrap();
        })
        .detach();
    assert_eq!(result.recv_timeout(TIMEOUT).unwrap(), ([11, 22, 33], 44));
}

fn fib(group: &Group, n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let (mut a, mut b) = (0, 0);
    group.scope(|scope| {
        let task = scope.spawn_task(|| fib(group, n - 1));
        b = fib(group, n - 2);
        a = task.join().unwrap();
    });
    a + b
}

#[test]
fn deep_nesting_on_one_worker_does_not_deadlock() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let inner = group.clone();
    assert_eq!(group.spawn(move || fib(&inner, 16)).join(), Ok(987));
    // Same recursion through the bulk lane, whose single slot is held by the outer task.
    let bulk = group.with_lane(&pool.lane("bulk").unwrap());
    let inner = bulk.clone();
    assert_eq!(bulk.spawn(move || fib(&inner, 12)).join(), Ok(144));
    assert_eq!(settle(&pool).active_groups, 0);
}

#[test]
fn scope_waits_for_borrowing_tasks_even_when_the_body_panics() {
    let pool = pool(2);
    let group = group(&pool, "request");
    let mut value = 0;
    let panic = catch_unwind(AssertUnwindSafe(|| {
        group.scope(|scope| {
            scope.spawn(|| value = 23);
            panic!("scope body panic");
        });
    }));
    assert_eq!(
        panic.unwrap_err().downcast_ref::<&str>(),
        Some(&"scope body panic")
    );
    assert_eq!(value, 23);
}

#[test]
fn scope_propagates_unhandled_panic_after_other_children_finish() {
    let pool = pool(2);
    let group = group(&pool, "request");
    let finished = AtomicBool::new(false);
    let panic = catch_unwind(AssertUnwindSafe(|| {
        group.scope(|scope| {
            scope.spawn(|| panic!("scoped child panic"));
            scope.spawn(|| finished.store(true, Ordering::Relaxed));
        });
    }));
    assert_eq!(
        panic.unwrap_err().downcast_ref::<String>().unwrap(),
        "scoped child panic",
    );
    assert!(finished.load(Ordering::Relaxed));
}

#[test]
fn cancellation_releases_scoped_captures_before_scope_exits() {
    use std::sync::mpsc::{Receiver, RecvTimeoutError};

    struct OnDrop<'a> {
        dropped: &'a AtomicBool,
        started: Sender<()>,
        proceed: Receiver<()>,
    }
    impl Drop for OnDrop<'_> {
        fn drop(&mut self) {
            self.started.send(()).unwrap();
            self.proceed.recv_timeout(TIMEOUT).unwrap();
            self.dropped.store(true, Ordering::Relaxed);
        }
    }

    let pool = pool(1);
    let group = group(&pool, "request");
    let (gate, release) = occupy_worker(&group);
    let dropped = AtomicBool::new(false);
    let (submitted, queued) = channel();
    let (finished, done) = channel();
    let (started, dropping) = channel();
    let (proceed, blocked) = channel();
    let capture = OnDrop {
        dropped: &dropped,
        started,
        proceed: blocked,
    };
    std::thread::scope(|threads| {
        let group = &group;
        threads.spawn(move || {
            group.scope(|scope| {
                scope.spawn(move || drop(capture));
                submitted.send(()).unwrap();
            });
            finished.send(()).unwrap();
        });
        queued.recv_timeout(TIMEOUT).unwrap();
        threads.spawn(|| group.cancel());
        dropping.recv_timeout(TIMEOUT).unwrap();
        let early_exit = done.recv_timeout(Duration::from_millis(50));
        proceed.send(()).unwrap();
        assert_eq!(early_exit, Err(RecvTimeoutError::Timeout));
        done.recv_timeout(TIMEOUT).unwrap();
    });
    assert!(dropped.load(Ordering::Relaxed));
    release.send(()).unwrap();
    gate.join().unwrap();
}

#[tokio::test]
async fn task_can_yield_and_wake_on_tokio() {
    use std::future::{Future, poll_fn};
    use std::pin::pin;
    use std::task::Poll;

    let pool = pool(1);
    let group = group(&pool, "request");
    let (gate, release) = occupy_worker(&group);
    let mut task = pin!(group.spawn(|| 16));
    poll_fn(|cx| {
        assert_eq!(task.as_mut().poll(cx), Poll::Pending);
        Poll::Ready(())
    })
    .await;
    release.send(()).unwrap();
    assert_eq!(task.await, Ok(16));
    assert_eq!(gate.await, Ok(()));
}

#[test]
fn current_returns_the_running_group_through_its_lane() {
    let pool = pool(2);
    let group = group(&pool, "request");
    assert!(Group::current().is_none());
    let bulk = pool.lane("bulk").unwrap();
    let (lane, nested) = group
        .with_lane(&bulk)
        .spawn(|| {
            let current = Group::current().unwrap();
            let nested = current.spawn(|| Group::current().unwrap().lane().name().to_owned());
            (current.lane().name().to_owned(), nested.join().unwrap())
        })
        .join()
        .unwrap();
    assert_eq!((lane.as_str(), nested.as_str()), ("bulk", "bulk"));
}

#[test]
fn drain_serves_existing_groups_until_released_and_refuses_new_ones() {
    let pool = pool(1);
    let lane = pool.lane("request").unwrap();
    let group = pool.group(&lane);
    let (gate, release) = occupy_worker(&group);
    let queued = group.spawn(|| 5);
    std::thread::scope(|threads| {
        let pool = &pool;
        let stopping = threads.spawn(move || pool.shutdown(Shutdown::Drain));
        // Once draining has begun, a newly created group is refused.
        loop {
            let late = pool.group(&lane);
            let task = late.spawn(|| ());
            if task.is_finished() {
                assert_eq!(task.join(), Err(JoinError::Shutdown));
                break;
            }
            std::thread::yield_now();
        }
        // A group created before keeps accepting work from any thread, also after its queue
        // ran empty.
        let more = group.spawn(|| 7);
        release.send(()).unwrap();
        assert_eq!(gate.join(), Ok(()));
        assert_eq!(queued.join(), Ok(5));
        assert_eq!(more.join(), Ok(7));
        let nested = group.spawn(|| {
            let current = Group::current().unwrap();
            current.spawn(|| 4).join().unwrap() + 4
        });
        assert_eq!(nested.join(), Ok(8));
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !stopping.is_finished(),
            "workers left while a group was alive"
        );
        assert!(!group.is_cancelled());
        drop(group);
        stopping.join().unwrap();
    });
}

#[test]
fn cancel_drops_queued_work_and_waits_for_running_tasks() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let (started, ready) = channel();
    let (release, blocked) = channel();
    let observer = group.clone();
    let running = group.spawn(move || {
        started.send(()).unwrap();
        blocked.recv_timeout(TIMEOUT).unwrap();
        observer.is_cancelled()
    });
    ready.recv_timeout(TIMEOUT).unwrap();
    let queued = group.spawn(|| 1);
    std::thread::scope(|threads| {
        let pool = &pool;
        let stopping = threads.spawn(move || pool.shutdown(Shutdown::Cancel));
        while !queued.is_finished() {
            std::thread::yield_now();
        }
        assert!(group.is_cancelled());
        assert!(!stopping.is_finished());
        release.send(()).unwrap();
        stopping.join().unwrap();
    });
    assert_eq!(queued.join(), Err(JoinError::Shutdown));
    assert_eq!(running.join(), Ok(true));
    assert_eq!(group.spawn(|| 0).join(), Err(JoinError::Shutdown));
}

#[test]
fn dropping_the_last_pool_handle_cancels_queued_work() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let (gate, release) = occupy_worker(&group);
    let queued = group.spawn(|| 1);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        release.send(()).unwrap();
    });
    drop(pool);
    assert_eq!(gate.join(), Ok(()));
    assert_eq!(queued.join(), Err(JoinError::Shutdown));
}

#[test]
fn stats_report_queues_runs_waits_and_long_tasks() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let output = group.with_lane(&pool.lane("output").unwrap());
    let (gate, release) = occupy_worker(&group);
    let tasks: Vec<_> = (0..3)
        .map(|_| output.spawn(|| std::thread::sleep(Duration::from_millis(8))))
        .collect();
    let stats = pool.stats();
    assert_eq!((stats.threads, stats.busy, stats.busy_ratio), (1, 1, 1.0));
    assert_eq!(stats.active_groups, 1);
    assert_eq!(stats.lane("request").unwrap().running, 1);
    assert_eq!(stats.lane("output").unwrap().queued, 3);
    std::thread::sleep(Duration::from_millis(5));
    release.send(()).unwrap();
    gate.join().unwrap();
    for task in tasks {
        task.join().unwrap();
    }
    let stats = settle(&pool);
    let output = stats.lane("output").unwrap();
    assert_eq!((output.queued, output.running, output.completed), (0, 0, 3));
    assert_eq!(output.long_tasks, 3);
    assert!(output.run_time >= Duration::from_millis(24));
    assert!(output.wait_p99 >= Duration::from_millis(5));
    let request = stats.lane("request").unwrap();
    assert_eq!(request.long_tasks, 0);
    let shares: f64 = stats.lanes.iter().map(|lane| lane.share).sum();
    assert!((shares - 1.0).abs() < 1e-9);
    assert_eq!(stats.active_groups, 0);
}

#[test]
fn invalid_configurations_are_rejected() {
    let build = |threads, lanes| {
        Pool::new(PoolConfig {
            threads,
            lanes,
            ..PoolConfig::default()
        })
    };
    let reserved = |name: &str, reserved| LaneConfig {
        reserved,
        ..LaneConfig::new(name)
    };
    let cases = [
        build(0, vec![LaneConfig::new("a")]),
        build(1, vec![]),
        build(1, vec![LaneConfig::new("a"), LaneConfig::new("a")]),
        build(
            1,
            vec![LaneConfig {
                weight: 0,
                ..LaneConfig::new("a")
            }],
        ),
        build(
            2,
            vec![LaneConfig {
                max_threads: Some(1),
                ..reserved("a", 2)
            }],
        ),
        // The unreserved lane could never start.
        build(2, vec![reserved("a", 2), LaneConfig::new("b")]),
    ];
    for result in cases {
        assert!(matches!(result, Err(PoolError::InvalidConfig(_))));
    }
    assert!(build(3, vec![reserved("a", 2), LaneConfig::new("b")]).is_ok());
}

#[cfg(target_os = "linux")]
#[test]
fn all_workers_start_with_the_configured_cpu_mask() {
    use std::sync::Barrier;

    fn mask() -> Vec<usize> {
        // SAFETY: the buffer has the size and alignment of a Linux cpu_set_t.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(
                libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set),
                0
            );
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
                .collect()
        }
    }

    let creator = mask();
    let cpu = creator[0];
    let pool = Pool::new(PoolConfig {
        threads: 2,
        cpus: Some(vec![cpu]),
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap();
    let group = group(&pool, "request");
    let barrier = Arc::new(Barrier::new(2));
    let tasks: Vec<_> = (0..2)
        .map(|_| {
            let barrier = barrier.clone();
            group.spawn(move || {
                barrier.wait();
                (std::thread::current().id(), mask())
            })
        })
        .collect();
    let results: Vec<_> = tasks.into_iter().map(|task| task.join().unwrap()).collect();
    assert_ne!(results[0].0, results[1].0);
    assert!(results.iter().all(|(_, mask)| mask == &[cpu]));
    assert_eq!(mask(), creator);

    let worker_cpus = vec![vec![cpu], vec![*creator.last().unwrap()]];
    let config = || PoolConfig {
        threads: 2,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    };
    assert!(matches!(
        Pool::with_worker_cpus(config(), vec![vec![cpu]]),
        Err(PoolError::InvalidConfig(_))
    ));
    let pool = Pool::with_worker_cpus(config(), worker_cpus.clone()).unwrap();
    let group = pool.group(&pool.lane("request").unwrap());
    let barrier = Arc::new(Barrier::new(2));
    let tasks: Vec<_> = (0..2)
        .map(|_| {
            let barrier = barrier.clone();
            group.spawn(move || {
                barrier.wait();
                let thread = std::thread::current();
                let (_, index) = thread.name().unwrap().rsplit_once('-').unwrap();
                (index.parse::<usize>().unwrap(), mask())
            })
        })
        .collect();
    let mut results: Vec<_> = tasks.into_iter().map(|task| task.join().unwrap()).collect();
    results.sort_unstable_by_key(|(index, _)| *index);
    assert_eq!(
        results,
        worker_cpus.into_iter().enumerate().collect::<Vec<_>>()
    );
    assert_eq!(mask(), creator);

    assert!(
        Pool::new(PoolConfig {
            cpus: Some(vec![libc::CPU_SETSIZE as usize]),
            lanes: vec![LaneConfig::new("request")],
            ..PoolConfig::default()
        })
        .is_err()
    );
}

#[test]
fn blocking_entry_points_use_the_loop_guard() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let runtime = keel_runtime::Runtime::current_thread().unwrap();
    runtime
        .block_on(keel_runtime::LoopId(0), async {
            let joins = [
                catch_unwind(AssertUnwindSafe(|| group.spawn(|| 1).join())).map(|_| ()),
                catch_unwind(AssertUnwindSafe(|| group.spawn_batch([1], |n| n).join())).map(|_| ()),
                catch_unwind(AssertUnwindSafe(|| group.scope(|_| ()))),
                catch_unwind(AssertUnwindSafe(|| keel_multithread::blocking(|| ()))),
                catch_unwind(AssertUnwindSafe(|| pool.shutdown(Shutdown::Cancel))),
            ];
            assert!(
                joins
                    .iter()
                    .all(|join| join.is_err() == cfg!(debug_assertions))
            );
        })
        .unwrap();
    #[cfg(not(debug_assertions))]
    assert_eq!(runtime.stats().blocking_on_loop, 5);
}

#[test]
fn dropping_last_pool_on_runtime_loop_cancels_off_loop() {
    struct ReportDrop(Sender<bool>);
    impl Drop for ReportDrop {
        fn drop(&mut self) {
            self.0.send(keel_runtime::on_loop()).unwrap();
        }
    }

    let pool = pool(1);
    let group = group(&pool, "request");
    let (running, release) = occupy_worker(&group);
    let (dropped, observe_drop) = channel();
    let capture = ReportDrop(dropped);
    let queued = group.spawn(move || {
        drop(capture);
        panic!("shutdown should cancel queued work");
    });
    let runtime = keel_runtime::Runtime::current_thread().unwrap();
    let result = runtime
        .block_on(keel_runtime::LoopId(0), async move {
            drop(pool);
            release.send(()).unwrap();
            keel_runtime::timeout(TIMEOUT, queued).await
        })
        .unwrap()
        .unwrap();
    assert_eq!(result, Err(JoinError::Shutdown));
    assert!(!observe_drop.recv_timeout(TIMEOUT).unwrap());
    running.join().unwrap();
}

#[test]
fn async_shutdown_upgrades_drain_to_cancel() {
    let pool = pool(1);
    let group = group(&pool, "request");
    let lane = pool.lane("request").unwrap();
    let (running, release) = occupy_worker(&group);
    let queued = group.spawn(|| 42);
    let runtime = keel_runtime::Runtime::current_thread().unwrap();
    runtime
        .block_on(
            keel_runtime::LoopId(0),
            keel_runtime::timeout(TIMEOUT, async {
                let drain = pool.shutdown_async(&runtime, Shutdown::Drain);
                assert_eq!(
                    pool.group(&lane).spawn(|| 1).await,
                    Err(JoinError::Shutdown)
                );
                let cancel = pool.shutdown_async(&runtime, Shutdown::Cancel);
                release.send(()).unwrap();
                assert_eq!(queued.await, Err(JoinError::Shutdown));
                running.await.unwrap();
                drain.await.unwrap();
                cancel.await.unwrap();
            }),
        )
        .unwrap()
        .unwrap();
}

#[test]
fn cross_pool_shutdown_from_the_last_worker_handles() {
    let a = pool(1);
    let b = pool(1);
    let ga = group(&a, "request");
    let gb = group(&b, "request");
    let (tx, rx) = channel();
    let ready = Arc::new(std::sync::Barrier::new(2));
    let retire = |owner: &Group, other: Pool| {
        let ready = ready.clone();
        let tx = tx.clone();
        owner.spawn(move || {
            ready.wait();
            drop(other);
            tx.send(()).unwrap();
        })
    };
    let first = retire(&ga, b);
    let second = retire(&gb, a);
    for _ in 0..2 {
        rx.recv_timeout(Duration::from_secs(3))
            .expect("cyclic pool shutdown");
    }
    first.join().unwrap();
    second.join().unwrap();
}
