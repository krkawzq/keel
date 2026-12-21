//! Scheduling semantics in deterministic scenarios: gates hold workers, barriers prove
//! concurrency, and chained submissions keep a group's queue fresh.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use keel_multithread::{
    Group, GroupOrder, LaneConfig, LaneScheduler, Pool, PoolConfig, PoolStats, Task,
};

const TIMEOUT: Duration = Duration::from_secs(20);

fn pool(threads: usize, lanes: Vec<LaneConfig>) -> Pool {
    Pool::new(PoolConfig {
        threads,
        lanes,
        ..PoolConfig::default()
    })
    .unwrap()
}

fn group(pool: &Pool, lane: &str) -> Group {
    pool.group(&pool.lane(lane).unwrap())
}

fn spin(duration: Duration) {
    let start = Instant::now();
    while start.elapsed() < duration {
        std::hint::spin_loop();
    }
}

/// Waits until `count` reaches `target`, panicking after the timeout.
fn reach(count: &AtomicUsize, target: usize) {
    let deadline = Instant::now() + TIMEOUT;
    while count.load(Ordering::Acquire) < target {
        assert!(
            Instant::now() < deadline,
            "only {count:?} of {target} arrived"
        );
        std::thread::yield_now();
    }
}

/// Occupies `n` workers through `group` until the returned senders are dropped or signalled.
fn hold(group: &Group, n: usize) -> (Vec<Task<()>>, Vec<Sender<()>>) {
    let started = Arc::new(AtomicUsize::new(0));
    let (tasks, releases) = (0..n)
        .map(|_| {
            let (release, blocked) = channel::<()>();
            let started = started.clone();
            let task = group.spawn(move || {
                started.fetch_add(1, Ordering::Release);
                let _ = blocked.recv_timeout(TIMEOUT);
            });
            (task, release)
        })
        .unzip();
    reach(&started, n);
    (tasks, releases)
}

fn release(gates: (Vec<Task<()>>, Vec<Sender<()>>)) {
    let (tasks, releases) = gates;
    drop(releases);
    for task in tasks {
        task.join().unwrap();
    }
}

/// Tracks how many tasks of a kind run at once and the maximum seen.
#[derive(Default)]
struct Concurrency {
    now: AtomicUsize,
    max: AtomicUsize,
}

impl Concurrency {
    fn enter(&self) {
        let now = self.now.fetch_add(1, Ordering::AcqRel) + 1;
        self.max.fetch_max(now, Ordering::AcqRel);
    }

    fn exit(&self) {
        self.now.fetch_sub(1, Ordering::AcqRel);
    }

    fn max(&self) -> usize {
        self.max.load(Ordering::Acquire)
    }
}

#[test]
fn a_reserved_lane_starts_immediately_while_other_work_fills_the_rest() {
    let pool = pool(
        4,
        vec![
            LaneConfig {
                tier: 1,
                reserved: 1,
                ..LaneConfig::new("output")
            },
            LaneConfig::new("request"),
        ],
    );
    let request = group(&pool, "request");
    let gates = hold(&request, 3);
    // More request work than workers: the fourth worker stays available for output.
    let extra_started = Arc::new(AtomicBool::new(false));
    let extra: Vec<_> = (0..4)
        .map(|_| {
            let extra_started = extra_started.clone();
            request.spawn(move || extra_started.store(true, Ordering::Release))
        })
        .collect();
    let output = group(&pool, "output");
    let mut delays: Vec<Duration> = (0..30)
        .map(|_| {
            let spawned = Instant::now();
            output.spawn(move || spawned.elapsed()).join().unwrap()
        })
        .collect();
    delays.sort_unstable();
    let stats = pool.stats();
    assert!(!extra_started.load(Ordering::Acquire));
    let lane = stats.lane("request").unwrap();
    assert_eq!((lane.running, lane.queued), (3, 4));
    let median = delays[delays.len() / 2];
    eprintln!(
        "output start delay: median {median:?}, max {:?}",
        delays.last().unwrap()
    );
    assert!(median < Duration::from_millis(1), "median {median:?}");
    release(gates);
    for task in extra {
        task.join().unwrap();
    }
    assert!(extra_started.load(Ordering::Acquire));
}

#[test]
fn max_threads_caps_a_lane_and_leaves_the_rest_to_others() {
    let pool = pool(
        4,
        vec![
            LaneConfig {
                max_threads: Some(2),
                ..LaneConfig::new("bulk")
            },
            LaneConfig::new("request"),
        ],
    );
    let bulk = group(&pool, "bulk");
    let running = Arc::new(Concurrency::default());
    let stop = Arc::new(AtomicBool::new(false));
    let bulk_tasks: Vec<_> = (0..200)
        .map(|_| {
            let (running, stop) = (running.clone(), stop.clone());
            bulk.spawn(move || {
                running.enter();
                if !stop.load(Ordering::Acquire) {
                    spin(Duration::from_millis(1));
                }
                running.exit();
            })
        })
        .collect();
    // Two request tasks must run at the same time as bulk keeps its two workers busy.
    let request = group(&pool, "request");
    let arrived = Arc::new(AtomicUsize::new(0));
    let pairs: Vec<_> = (0..20)
        .map(|round| {
            let arrived = arrived.clone();
            request.spawn(move || {
                arrived.fetch_add(1, Ordering::AcqRel);
                reach(&arrived, 2 * (round / 2 + 1));
            })
        })
        .collect();
    for task in pairs {
        task.join().unwrap();
    }
    let stats = pool.stats();
    assert!(
        stats.lane("bulk").unwrap().queued > 0,
        "bulk drained too early"
    );
    stop.store(true, Ordering::Release);
    for task in bulk_tasks {
        task.join().unwrap();
    }
    assert_eq!(running.max(), 2);
}

/// Saturates lanes `a` (weight 3) and `b` (weight 1) and measures their worker-time ratio.
fn weighted_share(threads: usize, task: Duration, window: Duration) -> f64 {
    let pool = pool(
        threads,
        vec![
            LaneConfig {
                tier: 1,
                ..LaneConfig::new("gate")
            },
            LaneConfig {
                weight: 3,
                ..LaneConfig::new("a")
            },
            LaneConfig::new("b"),
        ],
    );
    // Hold workers idle in a higher tier while populating both queues so busy-spinning
    // workers cannot starve the spawning thread or drain lane `a` before lane `b` starts.
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let entered = Arc::new(AtomicUsize::new(0));
    let gate_group = group(&pool, "gate");
    let blockers: Vec<_> = (0..threads)
        .map(|_| {
            let gate = gate.clone();
            let entered = entered.clone();
            gate_group.spawn(move || {
                entered.fetch_add(1, Ordering::AcqRel);
                let (lock, cv) = &*gate;
                let mut open = lock.lock().unwrap();
                while !*open {
                    open = cv.wait(open).unwrap();
                }
            })
        })
        .collect();
    reach(&entered, threads);

    let budget = (threads as f64 * (window + Duration::from_millis(500)).as_secs_f64()
        / task.as_secs_f64()) as usize;
    let groups = [group(&pool, "a"), group(&pool, "b")];
    for group in &groups {
        for _ in 0..budget {
            group.spawn(move || spin(task)).detach();
        }
    }
    {
        let (lock, cv) = &*gate;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    for task in blockers {
        task.join().unwrap();
    }
    let run = |stats: &PoolStats, lane: &str| stats.lane(lane).unwrap().run_time;
    std::thread::sleep(Duration::from_millis(50));
    let before = pool.stats();
    std::thread::sleep(window);
    let after = pool.stats();
    for lane in ["a", "b"] {
        assert!(after.lane(lane).unwrap().queued > 0, "lane {lane} ran dry");
    }
    for group in &groups {
        group.cancel();
    }
    let a = run(&after, "a") - run(&before, "a");
    let b = run(&after, "b") - run(&before, "b");
    a.as_secs_f64() / b.as_secs_f64()
}

#[test]
fn weights_split_worker_time_for_short_and_long_tasks() {
    for (threads, task, window) in [
        (2, Duration::from_micros(100), Duration::from_millis(400)),
        (4, Duration::from_micros(100), Duration::from_millis(400)),
        (2, Duration::from_millis(4), Duration::from_millis(1_000)),
        (4, Duration::from_millis(4), Duration::from_millis(1_000)),
    ] {
        let ratio = weighted_share(threads, task, window);
        eprintln!("{threads} workers, {task:?} tasks: a/b = {ratio:.3}");
        assert!((2.7..=3.3).contains(&ratio), "a/b = {ratio}");
    }
}

#[test]
fn a_higher_tier_always_starts_first() {
    let pool = pool(
        1,
        vec![
            LaneConfig::new("low"),
            LaneConfig {
                tier: 1,
                weight: 100,
                ..LaneConfig::new("mid")
            },
            LaneConfig {
                tier: 2,
                ..LaneConfig::new("high")
            },
            LaneConfig {
                tier: 3,
                ..LaneConfig::new("gate")
            },
        ],
    );
    let gate = group(&pool, "gate");
    let gates = hold(&gate, 1);
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut tasks = Vec::new();
    for step in 0..3 {
        for lane in ["low", "mid", "high"] {
            let order = order.clone();
            tasks.push(group(&pool, lane).spawn(move || order.lock().unwrap().push((lane, step))));
        }
    }
    release(gates);
    for task in tasks {
        task.join().unwrap();
    }
    let lanes: Vec<_> = order
        .lock()
        .unwrap()
        .iter()
        .map(|&(lane, _)| lane)
        .collect();
    assert_eq!(
        lanes,
        [
            "high", "high", "high", "mid", "mid", "mid", "low", "low", "low"
        ]
    );
}

#[test]
fn groups_run_in_creation_order_and_tasks_in_submission_order() {
    let pool = pool(
        1,
        vec![
            LaneConfig::new("request"),
            LaneConfig {
                tier: 1,
                ..LaneConfig::new("gate")
            },
        ],
    );
    let gates = hold(&group(&pool, "gate"), 1);
    let groups: Vec<_> = (0..4).map(|_| group(&pool, "request")).collect();
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut tasks = Vec::new();
    // Interleave submissions, newest group first.
    for chunk in 0..5 {
        for (index, group) in groups.iter().enumerate().rev() {
            let order = order.clone();
            tasks.push(group.spawn(move || order.lock().unwrap().push((index, chunk))));
        }
    }
    release(gates);
    for task in tasks {
        task.join().unwrap();
    }
    let expected: Vec<_> = (0..4)
        .flat_map(|index| (0..5).map(move |chunk| (index, chunk)))
        .collect();
    assert_eq!(*order.lock().unwrap(), expected);
}

#[test]
fn group_parallel_caps_a_group_and_lets_the_next_group_in() {
    let pool = pool(
        4,
        vec![
            LaneConfig {
                group_parallel: Some(2),
                ..LaneConfig::new("request")
            },
            LaneConfig {
                tier: 1,
                ..LaneConfig::new("gate")
            },
        ],
    );
    let gates = hold(&group(&pool, "gate"), 4);
    let groups: Vec<_> = (0..3).map(|_| group(&pool, "request")).collect();
    let running: Vec<_> = (0..3).map(|_| Arc::new(Concurrency::default())).collect();
    let first_wave = Arc::new(Mutex::new(Vec::new()));
    let arrived = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        for _ in 0..6 {
            let (running, first_wave, arrived) =
                (running[index].clone(), first_wave.clone(), arrived.clone());
            tasks.push(group.spawn(move || {
                running.enter();
                // Nothing finishes before four tasks run together, so the first four picks
                // are exactly what the scheduler chose for four idle workers.
                if arrived.fetch_add(1, Ordering::AcqRel) < 4 {
                    first_wave.lock().unwrap().push(index);
                    reach(&arrived, 4);
                }
                spin(Duration::from_micros(500));
                running.exit();
            }));
        }
    }
    release(gates);
    for task in tasks {
        task.join().unwrap();
    }
    let mut wave = first_wave.lock().unwrap().clone();
    wave.sort_unstable();
    assert_eq!(wave, [0, 0, 1, 1]);
    // The first wave proves the first two groups reached the cap; none may exceed it.
    let peaks: Vec<_> = running.iter().map(|running| running.max()).collect();
    assert!(peaks[..2] == [2, 2] && peaks[2] <= 2, "peaks {peaks:?}");
}

#[test]
fn an_aged_group_goes_ahead_of_an_earlier_group() {
    let aging = Duration::from_millis(20);
    let step = Duration::from_millis(2);
    let pool = pool(
        1,
        vec![
            LaneConfig {
                aging,
                ..LaneConfig::new("request")
            },
            LaneConfig {
                tier: 1,
                ..LaneConfig::new("gate")
            },
        ],
    );
    let gates = hold(&group(&pool, "gate"), 1);
    let first = group(&pool, "request");
    let second = group(&pool, "request");
    let done = Arc::new(AtomicBool::new(false));
    let first_runs = Arc::new(AtomicUsize::new(0));

    // The first group keeps exactly one fresh task queued: each task submits its successor.
    fn chain(done: Arc<AtomicBool>, runs: Arc<AtomicUsize>) {
        spin(Duration::from_millis(2));
        runs.fetch_add(1, Ordering::AcqRel);
        if !done.load(Ordering::Acquire) {
            Group::current()
                .unwrap()
                .spawn(move || chain(done, runs))
                .detach();
        }
    }
    let (done_in_chain, runs) = (done.clone(), first_runs.clone());
    first.spawn(move || chain(done_in_chain, runs)).detach();
    let (finished, waited) = (done.clone(), first_runs.clone());
    let later = second.spawn(move || {
        finished.store(true, Ordering::Release);
        waited.load(Ordering::Acquire)
    });
    release(gates);
    let position = later.join().unwrap();
    // Not before the first group (created earlier, not aged), and not later than the first
    // pick after `aging`: each chained task takes at least `step`.
    let bound = (aging.as_nanos() / step.as_nanos()) as usize + 1;
    eprintln!("aged group started after {position} chained tasks (bound {bound})");
    assert!((1..=bound).contains(&position), "position {position}");
}

#[test]
fn aged_groups_keep_creation_order_among_themselves() {
    let aging = Duration::from_millis(50);
    let pool = pool(
        1,
        vec![
            LaneConfig {
                aging,
                ..LaneConfig::new("request")
            },
            LaneConfig {
                tier: 1,
                ..LaneConfig::new("gate")
            },
        ],
    );
    let gates = hold(&group(&pool, "gate"), 1);
    let groups: Vec<_> = ["a", "b", "c"]
        .into_iter()
        .map(|name| (name, group(&pool, "request")))
        .collect();
    let order = Arc::new(Mutex::new(Vec::new()));
    let submit = |index: usize| {
        let (name, group) = &groups[index];
        let (name, order) = (*name, order.clone());
        group.spawn(move || order.lock().unwrap().push(name))
    };
    // c and b age while the gate holds the worker; a, the oldest group, is submitted fresh.
    let mut tasks = vec![submit(2), submit(1)];
    std::thread::sleep(aging * 2);
    tasks.push(submit(0));
    release(gates);
    for task in tasks {
        task.join().unwrap();
    }
    assert_eq!(*order.lock().unwrap(), ["b", "c", "a"]);
}

#[test]
fn a_waiting_worker_is_lent_to_other_groups_when_enabled() {
    let schedule = LaneScheduler::new(vec![LaneConfig::new("request")])
        .unwrap()
        .lend_waiting_workers(true);
    let pool = Pool::with_schedule(
        PoolConfig {
            threads: 2,
            ..PoolConfig::default()
        },
        Box::new(schedule),
    )
    .unwrap();
    let lane = pool.lanes()[0].clone();
    let waiting = pool.group(&lane);
    let other = pool.group(&lane);
    let (chunk_started, chunk_running) = channel();
    let (release_chunk, chunk_blocked) = channel::<()>();
    let (others_queued, queued) = channel::<()>();
    let outer = waiting.spawn(move || {
        let group = Group::current().unwrap();
        group.scope(|scope| {
            scope.spawn(move || {
                chunk_started.send(()).unwrap();
                chunk_blocked.recv_timeout(TIMEOUT).unwrap();
            });
            // The chunk is taken by the other worker; the scope then has nothing to help.
            queued.recv_timeout(TIMEOUT).unwrap();
        });
        std::thread::current().id()
    });
    chunk_running.recv_timeout(TIMEOUT).unwrap();
    let lent: Vec<_> = (0..3)
        .map(|_| other.spawn(|| std::thread::current().id()))
        .collect();
    others_queued.send(()).unwrap();
    // Both workers are occupied, yet the other group runs: on the waiting worker.
    let threads: Vec<_> = lent.into_iter().map(|task| task.join().unwrap()).collect();
    release_chunk.send(()).unwrap();
    let waiter = outer.join().unwrap();
    assert!(threads.iter().all(|&thread| thread == waiter));
}

fn service(stretch: f32) -> Vec<LaneConfig> {
    vec![
        LaneConfig {
            order: GroupOrder::Service { stretch },
            ..LaneConfig::new("request")
        },
        LaneConfig {
            tier: 1,
            ..LaneConfig::new("gate")
        },
    ]
}

/// A CPU task's own elapsed time lower-bounds its scheduling charge.
fn use_time(group: &Group, duration: Duration) -> Duration {
    group
        .spawn(move || {
            let start = Instant::now();
            spin(duration);
            start.elapsed()
        })
        .join()
        .unwrap()
}

#[test]
fn service_order_moves_a_group_back_by_the_time_it_used() {
    let stretch = 4;
    let pool = pool(1, service(stretch as f32));
    let big = group(&pool, "request");
    let created = Instant::now();
    let inside = use_time(&big, Duration::from_millis(20));
    // Joining observes the result before the worker finishes accounting. Taking
    // the sole worker for the gate makes the charged time final.
    let gates = hold(&group(&pool, "gate"), 1);
    let charged = pool.stats().lane("request").unwrap().run_time;
    let (low, high) = (created + inside * stretch, created + charged * stretch);
    let early = group(&pool, "request");
    assert!(
        Instant::now() < low,
        "the early group came too late to test"
    );
    std::thread::sleep((high + Duration::from_millis(5)).saturating_duration_since(Instant::now()));
    let late = group(&pool, "request");
    let order = Arc::new(Mutex::new(Vec::new()));
    let record = |group: &Group, name: &'static str| {
        let order = order.clone();
        group.spawn(move || order.lock().unwrap().push(name))
    };
    // Submission order is irrelevant: each task is keyed by its group.
    let tasks = [
        record(&late, "late"),
        record(&big, "big"),
        record(&early, "early"),
    ];
    release(gates);
    for task in tasks {
        task.join().unwrap();
    }
    assert_eq!(*order.lock().unwrap(), ["early", "big", "late"]);
}

#[test]
fn a_batch_keeps_its_key_while_its_group_uses_time() {
    // Two workers run the units while their group accumulates service; units submitted one
    // by one at that point would be keyed far behind the group created after the batch.
    let pool = pool(2, service(16.0));
    let big = group(&pool, "request");
    let starts = Arc::new(Mutex::new(Vec::new()));
    let record = starts.clone();
    let batch = big.spawn_batch(0..12, move |_| {
        record.lock().unwrap().push("big");
        spin(Duration::from_millis(3));
    });
    let later = group(&pool, "request");
    let tasks: Vec<_> = (0..12)
        .map(|_| {
            let record = starts.clone();
            later.spawn(move || {
                record.lock().unwrap().push("later");
                spin(Duration::from_millis(1));
            })
        })
        .collect();
    batch.join().unwrap();
    for task in tasks {
        task.join().unwrap();
    }
    let starts = starts.lock().unwrap();
    let first_later = starts.iter().position(|&name| name == "later").unwrap();
    assert_eq!(first_later, 12, "start order {starts:?}");
}

#[test]
fn a_deferred_group_waits_only_for_groups_created_before_its_key() {
    let stretch = 4;
    let pool = pool(1, service(stretch as f32));
    let big = group(&pool, "request");
    let created = Instant::now();
    use_time(&big, Duration::from_millis(10));

    // A stream of new groups, one after another, each with a 1 ms task that records when its
    // group was created. A task holds its own group: a detached task is cancelled once every
    // handle of its group is gone.
    let done = Arc::new(AtomicBool::new(false));
    let ran = Arc::new(Mutex::new(Vec::new()));
    fn submit(pool: Pool, done: Arc<AtomicBool>, ran: Arc<Mutex<Vec<Instant>>>) {
        let before = Instant::now();
        let group = pool.group(&pool.lane("request").unwrap());
        let own = group.clone();
        group
            .spawn(move || feed(own, before, pool, done, ran))
            .detach();
    }
    fn feed(
        _own: Group,
        created: Instant,
        pool: Pool,
        done: Arc<AtomicBool>,
        ran: Arc<Mutex<Vec<Instant>>>,
    ) {
        if done.load(Ordering::Acquire) {
            return;
        }
        ran.lock().unwrap().push(created);
        spin(Duration::from_millis(1));
        submit(pool, done, ran);
    }
    submit(pool.clone(), done.clone(), ran.clone());
    let stop = done.clone();
    let task = big.spawn(move || stop.store(true, Ordering::Release));
    // The key read at this submission counts at most the time until now.
    let high = created + created.elapsed() * stretch;
    task.join().unwrap();
    let ran = ran.lock().unwrap();
    eprintln!("deferred group ran after {} newer groups", ran.len());
    // It was deferred: the stream's first group was created before its key and ran first.
    assert!(!ran.is_empty());
    // And not starved: no group created after its key went ahead of it.
    assert!(
        ran.iter().all(|&group| group < high),
        "a group created after the key ran first"
    );
}

#[test]
fn an_estimated_batch_defers_by_its_estimate_and_still_runs_back_to_back() {
    // Two threads at stretch 2: a key moves back by exactly the worker time charged.
    let pool = pool(2, service(2.0));
    let gates = hold(&group(&pool, "gate"), 2);
    let estimate = Duration::from_millis(300);
    let before = Instant::now();
    let big = group(&pool, "request");
    let after = Instant::now();
    let starts = Arc::new(Mutex::new(Vec::new()));
    let record = |group: &Group, name: &'static str| {
        let starts = starts.clone();
        group.spawn(move || {
            starts.lock().unwrap().push(name);
            spin(Duration::from_millis(2));
        })
    };
    let units = starts.clone();
    let batch = big.spawn_batch_estimated(0..8, estimate, move |_| {
        units.lock().unwrap().push("big");
        spin(Duration::from_millis(2));
    });
    // The batch's key is big's creation plus the estimate: a group created before that goes
    // first, one created after it waits for the whole batch.
    let early = group(&pool, "request");
    assert!(
        Instant::now() < before + estimate,
        "the early group came too late to test"
    );
    std::thread::sleep(
        (after + estimate + Duration::from_millis(20)).saturating_duration_since(Instant::now()),
    );
    let late = group(&pool, "request");
    let tasks = [
        record(&late, "late"),
        record(&late, "late"),
        record(&early, "early"),
        record(&early, "early"),
    ];
    release(gates);
    batch.join().unwrap();
    for task in tasks {
        task.join().unwrap();
    }
    let mut expected = vec!["early"; 2];
    expected.extend(["big"; 8]);
    expected.extend(["late"; 2]);
    assert_eq!(*starts.lock().unwrap(), expected);
}

/// Runs an estimated batch of `group` to completion. Returns bounds on the time the scheduler
/// charges once it has ended, as [`use_time`] does.
fn use_time_estimated(
    group: &Group,
    estimate: Duration,
    units: usize,
    each: Duration,
) -> (Duration, Duration) {
    let submitted = Instant::now();
    let inside = group
        .spawn_batch_estimated(0..units, estimate, move |_| {
            let start = Instant::now();
            spin(each);
            start.elapsed()
        })
        .join()
        .unwrap()
        .into_iter()
        .sum();
    (inside, submitted.elapsed())
}

#[test]
fn a_finished_batch_keeps_only_the_time_it_used() {
    // Overestimated and underestimated: either way the group's key ends at its measured time.
    // Keeping the leftover estimate, or counting the overrun on top of the estimate, would
    // move it to at least `wrong`.
    let each = Duration::from_millis(15);
    for (estimate, units) in [
        (Duration::from_millis(300), 4),
        (Duration::from_millis(150), 16),
    ] {
        let pool = pool(1, service(1.0));
        let before = Instant::now();
        let big = group(&pool, "request");
        let after = Instant::now();
        let (inside, outside) = use_time_estimated(&big, estimate, units, each);
        let wrong = before
            + if estimate > inside {
                estimate
            } else {
                inside + estimate
            };
        let gates = hold(&group(&pool, "gate"), 1);
        std::thread::sleep(
            (after + outside + Duration::from_millis(5)).saturating_duration_since(Instant::now()),
        );
        let next = group(&pool, "request");
        assert!(
            Instant::now() < wrong,
            "the next group came too late to test"
        );
        let order = Arc::new(Mutex::new(Vec::new()));
        let record = |group: &Group, name: &'static str| {
            let order = order.clone();
            group.spawn(move || order.lock().unwrap().push(name))
        };
        let tasks = [record(&next, "next"), record(&big, "big")];
        release(gates);
        for task in tasks {
            task.join().unwrap();
        }
        assert_eq!(
            *order.lock().unwrap(),
            ["big", "next"],
            "estimate {estimate:?}"
        );
    }
}

#[test]
fn a_running_batch_counts_the_time_it_used_once() {
    // Midway through a batch that has overrun its estimate, the group has used exactly its
    // measured time. The last unit submits a task of the group, keyed at that moment, and
    // holds the worker until a group created after that key has queued a task.
    let pool = pool(1, service(1.0));
    let (estimate, units, each) = (Duration::from_millis(150), 12, Duration::from_millis(15));
    let before = Instant::now();
    let big = group(&pool, "request");
    let after = Instant::now();
    let order = Arc::new(Mutex::new(Vec::new()));
    let measured = Arc::new(Mutex::new(Duration::ZERO));
    let (spawned, keyed) = channel::<Instant>();
    let (go, wait) = channel::<()>();
    let wait = Mutex::new(wait);
    let (record, sum) = (order.clone(), measured.clone());
    let submitted = Instant::now();
    let batch = big.spawn_batch_estimated(0..units, estimate, move |unit| {
        if unit + 1 < units {
            let start = Instant::now();
            spin(each);
            *sum.lock().unwrap() += start.elapsed();
            return None;
        }
        let record = record.clone();
        let task = Group::current()
            .unwrap()
            .spawn(move || record.lock().unwrap().push("big"));
        spawned.send(Instant::now()).unwrap();
        wait.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
        Some(task)
    });
    let spawned = keyed.recv_timeout(TIMEOUT).unwrap();
    // The task's key is big's creation plus the time used so far, at most the time since the
    // batch was submitted. Counting the covered estimate again would add the estimate to the
    // time the finished units measured.
    let high = after + (spawned - submitted);
    let wrong = before + *measured.lock().unwrap() + estimate;
    std::thread::sleep((high + Duration::from_millis(5)).saturating_duration_since(Instant::now()));
    let next = group(&pool, "request");
    assert!(
        Instant::now() < wrong,
        "the next group came too late to test"
    );
    let record = order.clone();
    let task = next.spawn(move || record.lock().unwrap().push("next"));
    go.send(()).unwrap();
    let big_task = batch.join().unwrap().pop().unwrap().unwrap();
    big_task.join().unwrap();
    task.join().unwrap();
    assert_eq!(*order.lock().unwrap(), ["big", "next"]);
}
