//! External supervisors share permits with Rust tasks, but no OS workers.
use keel_multithread::{ExternalPermit, LaneConfig, Pool, PoolConfig, Shutdown, blocking};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::channel,
    },
    thread,
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_secs(5);

fn until(mut check: impl FnMut() -> bool) {
    let end = Instant::now() + LIMIT;
    while !check() {
        assert!(Instant::now() < end, "pool failed to make progress");
        thread::yield_now();
    }
}

fn pool(cap: usize) -> Pool {
    let mut stream = LaneConfig::new("stream");
    stream.reserved = usize::from(cap > 1);
    Pool::with_parallelism(
        PoolConfig {
            threads: cap + 2,
            lanes: vec![LaneConfig::new("cpu"), stream],
            ..PoolConfig::default()
        },
        cap,
    )
    .unwrap()
}

fn acquire(pool: &Pool) -> ExternalPermit {
    pool.acquire_external(Instant::now() + LIMIT, || false)
        .expect("capacity")
}

#[test]
fn external_occupancy_preserves_output_and_restores_worker_capacity() {
    let p = pool(3);
    let a = acquire(&p);
    let b = acquire(&p);
    assert!(
        p.acquire_external(Instant::now() + Duration::from_millis(20), || false)
            .is_none()
    );
    assert_eq!(p.stats().external_waiting, 0);
    let group = p.group(&p.lanes()[0]);
    let (tx, rx) = channel();
    let (done, hold) = channel();
    let task = group.spawn(move || {
        tx.send(()).unwrap();
        hold.recv_timeout(LIMIT).unwrap();
    });
    let stream = p.group(&p.lanes()[1]);
    let (tx, rx_out) = channel();
    let out = stream.spawn(move || tx.send(()).unwrap());
    rx_out.recv_timeout(LIMIT).unwrap();
    out.join().unwrap();
    until(|| {
        p.try_pressure().is_some_and(|s| {
            s.computing_workers == 0
                && s.external_running == 2
                && s.external_duration > Duration::ZERO
                && s.compute_duration >= s.external_duration
                && s.queued_tasks == 1
        })
    });
    assert!(rx.try_recv().is_err());
    drop(a);
    rx.recv_timeout(LIMIT).unwrap();
    let s = p.stats();
    assert_eq!((s.external_running, s.computing_workers), (1, 1));
    done.send(()).unwrap();
    task.join().unwrap();
    drop(b);
    until(|| p.stats().external_running == 0);
}

#[test]
fn supervisor_can_complete_a_blocking_single_permit_job() {
    let p = pool(1);
    let check = p.clone();
    let group = p.group(&p.lanes()[0]);
    let (go, start) = channel();
    let (entered, wait) = channel();
    let (finish, held) = channel();
    let task = group.spawn(move || {
        assert!(
            check
                .acquire_external(Instant::now() + LIMIT, || false)
                .is_none()
        );
        blocking(|| {
            assert!(
                check
                    .acquire_external(Instant::now() + LIMIT, || false)
                    .is_none()
            );
            go.send(()).unwrap();
            wait.recv_timeout(LIMIT).unwrap();
        });
        finish.send(()).unwrap();
    });
    start.recv_timeout(LIMIT).unwrap();
    let permit = acquire(&p);
    entered.send(()).unwrap();
    until(|| p.stats().resuming_workers == 1);
    assert!(held.try_recv().is_err());
    let (tx, rx) = channel();
    let queued = group.spawn(move || tx.send(()).unwrap());
    drop(permit);
    held.recv_timeout(LIMIT).unwrap();
    rx.recv_timeout(LIMIT).unwrap();
    queued.join().unwrap();
    task.join().unwrap();
}

#[test]
fn pending_poll_cancellation_panic_and_shutdown_return_credits() {
    let p = pool(1);
    let guard = acquire(&p);
    let check = p.clone();
    let flag = Arc::new(AtomicBool::new(false));
    let canceled = flag.clone();
    let waiter = thread::spawn(move || {
        check.acquire_external(Instant::now() + LIMIT, || {
            // Callbacks may inspect live status and must run without the pool lock.
            check.stats();
            canceled.load(Ordering::Acquire)
        })
    });
    until(|| p.stats().external_waiting == 1);
    flag.store(true, Ordering::Release);
    assert!(waiter.join().unwrap().is_none());
    assert_eq!(p.stats().external_waiting, 0);
    let check = p.clone();
    let panic = thread::spawn(move || {
        check.acquire_external(Instant::now() + LIMIT, || {
            assert_eq!(check.stats().external_waiting, 0);
            false
        })
    });
    assert!(panic.join().is_err());
    assert_eq!(p.stats().external_waiting, 0);
    let check = p.clone();
    let waiter = thread::spawn(move || check.acquire_external(Instant::now() + LIMIT, || false));
    until(|| p.stats().external_waiting == 1);
    p.shutdown(Shutdown::Cancel);
    assert!(waiter.join().unwrap().is_none());
    assert_eq!(p.stats().external_running, 1);
    drop(guard);
    assert_eq!(p.stats().external_running, 0);
    assert!(
        p.acquire_external(Instant::now() + LIMIT, || false)
            .is_none()
    );
}

#[test]
fn rust_work_and_queued_supervisors_alternate_on_one_slot() {
    let p = pool(1);
    let guard = acquire(&p);
    let first = p.clone();
    let second = p.clone();
    let (tx, rx) = channel();
    let (stop, release) = channel();
    let tx1 = tx.clone();
    let w1 = thread::spawn(move || {
        let _permit = acquire(&first);
        tx1.send("first").unwrap();
        release.recv_timeout(LIMIT).unwrap()
    });
    until(|| p.stats().external_waiting == 1);
    let tx2 = tx.clone();
    let w2 = thread::spawn(move || {
        let _permit = acquire(&second);
        tx2.send("second").unwrap();
    });
    until(|| p.stats().external_waiting == 2);
    let g = p.group(&p.lanes()[0]);
    let tx3 = tx.clone();
    let one = g.spawn(move || tx3.send("rust-1").unwrap());
    let two = g.spawn(move || tx.send("rust-2").unwrap());
    drop(guard);
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "rust-1");
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "first");
    stop.send(()).unwrap();
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "rust-2");
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), "second");
    one.join().unwrap();
    two.join().unwrap();
    w1.join().unwrap();
    w2.join().unwrap();
}

#[test]
fn concurrent_external_and_rust_stress_preserves_total_capacity() {
    let pool = pool(4);
    let n = Arc::new(AtomicUsize::new(0));
    let check = move || {
        let before = n.fetch_add(1, Ordering::SeqCst);
        thread::yield_now();
        n.fetch_sub(1, Ordering::SeqCst);
        assert!(before < 4);
    };
    thread::scope(|scope| {
        for _ in 0..6 {
            scope.spawn(|| {
                for _ in 0..256 {
                    let _permit = acquire(&pool);
                    check();
                }
            });
        }
        let group = pool.group(&pool.lanes()[0]);
        let f = check.clone();
        group.spawn_batch(0..2048, move |_| f()).join().unwrap();
        let f = check.clone();
        pool.group(&pool.lanes()[1])
            .spawn_batch(0..512, move |_| f())
            .join()
            .unwrap();
    });
    let stats = pool.stats();
    assert_eq!((stats.external_waiting, stats.external_running), (0, 0));
}

#[test]
fn expired_and_cancelled_grants_never_escape_to_the_caller() {
    let p = pool(1);
    assert!(p.acquire_external(Instant::now(), || false).is_none());
    let count = AtomicUsize::new(0);
    assert!(
        p.acquire_external(Instant::now() + LIMIT, || count
            .fetch_add(1, Ordering::SeqCst)
            > 0)
            .is_none()
    );
    assert_eq!(p.stats().external_running, 0);
    assert!(thread::scope(|scope| {
        scope
            .spawn(|| {
                p.acquire_external(Instant::now() + LIMIT, || {
                    assert_eq!(p.stats().external_running, 0);
                    false
                })
            })
            .join()
            .is_err()
    }));
    assert_eq!(p.stats().external_running, 0);
    drop(acquire(&p));
}
