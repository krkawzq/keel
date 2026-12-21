use std::future::{Future, pending, poll_fn};
use std::pin::Pin;
use std::sync::mpsc;
use std::task::Poll;
use std::thread;
use std::time::{Duration, Instant};

use keel_runtime::{
    Clock, Deadline, Elapsed, LoopConfig, LoopId, Runtime, interval, interval_at, now, sleep,
    sleep_until, timeout, timeout_at,
};

const MAIN: LoopId = LoopId(0);
const WAIT: Duration = Duration::from_secs(5);

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

#[test]
fn auto_advance_reproduces_backoff_timeout_and_interval_alignment() {
    let (clock, manual) = Clock::manual();
    let base = manual.now();
    manual.set_auto_advance(true);
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("virtual"))
        .build()
        .unwrap();
    rt.block_on(MAIN, async {
        assert_eq!(now(), base);
        let mut ticker = interval(ms(2));
        assert_eq!(ticker.tick().await, base);
        let mut elapsed = 0;
        for backoff in [1, 2, 4, 8] {
            sleep(ms(backoff)).await;
            elapsed += backoff;
            assert_eq!(now(), base + ms(elapsed));
        }
        assert_eq!(ticker.tick().await, base + ms(2));
        assert_eq!(ticker.tick().await, base + ms(16));

        let deadline = Deadline::after(ms(5));
        assert_eq!(deadline.remaining(), ms(5));
        assert_eq!(deadline.timeout(pending::<()>()).await, Err(Elapsed));
        assert!(deadline.is_expired());
        assert_eq!(deadline.remaining(), Duration::ZERO);
        deadline.sleep().await;
        assert_eq!(timeout_at(now(), async { 4 }).await, Ok(4));

        let mut reset = sleep_until(now() + ms(30));
        poll_fn(|cx| {
            assert_eq!(Pin::new(&mut reset).poll(cx), Poll::Pending);
            Poll::Ready(())
        })
        .await;
        let at = now() + ms(3);
        reset.reset(at);
        reset.await;
        assert_eq!(now(), at);
    })
    .unwrap();
}

#[test]
fn explicit_clock_advance_wakes_each_loop_and_preserves_timeout_boundaries() {
    let (clock, manual) = Clock::manual();
    let base = manual.now();
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::thread("manual-a"))
        .add_loop(LoopConfig::thread("manual-b"))
        .build()
        .unwrap();
    let mut ready = Vec::new();
    let mut results = Vec::new();
    for lp in rt.loops() {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (result_tx, result_rx) = mpsc::channel();
        let delay = 2 + lp.id().0 as u64;
        lp.spawn(async move {
            let mut ticks = interval_at(base + ms(delay), ms(5));
            let mut signal = Some(ready_tx);
            let at = poll_fn(|cx| {
                let result = ticks.poll_tick(cx);
                if let Some(ready_tx) = signal.take() {
                    ready_tx.send(()).unwrap();
                }
                result
            })
            .await;
            let result = timeout(ms(4), async {
                sleep(ms(2)).await;
                now()
            })
            .await;
            result_tx.send((at, result)).unwrap();
        });
        ready.push(ready_rx);
        results.push(result_rx);
    }
    for registered in ready {
        registered.recv_timeout(WAIT).unwrap();
    }
    manual.advance(ms(1));
    assert!(results.iter().all(|result| result.try_recv().is_err()));
    manual.advance(ms(14));
    // Wait until both tick callbacks have set their relative 2 ms timers.
    let until = Instant::now() + WAIT;
    while !rt
        .stats()
        .loops
        .iter()
        .all(|lp| lp.timers_expired >= 1 && lp.timer_count == 2)
    {
        assert!(Instant::now() < until);
        thread::yield_now();
    }
    manual.advance(ms(2));
    for (index, result) in results.into_iter().enumerate() {
        assert_eq!(
            result.recv_timeout(WAIT).unwrap(),
            (base + ms(2 + index as u64), Ok(base + ms(17)))
        );
    }
}

#[test]
fn multi_loop_auto_advance_is_rejected_at_build() {
    let (clock, manual) = Clock::manual();
    manual.set_auto_advance(true);
    let result = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("first"))
        .add_loop(LoopConfig::current("second"))
        .build();
    assert!(result.is_err());
}

#[test]
fn auto_advance_waits_for_blocking_pool_to_become_idle() {
    let (clock, manual) = Clock::manual();
    let base = manual.now();
    manual.set_auto_advance(true);
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::thread("after-blocking"))
        .build()
        .unwrap();
    let (begin, began) = mpsc::channel();
    let (finish, can_finish) = mpsc::channel();
    let blocking = rt.spawn_blocking(move || {
        begin.send(()).unwrap();
        can_finish.recv_timeout(WAIT).unwrap();
    });
    began.recv_timeout(WAIT).unwrap();
    drop(blocking);

    let (scheduled, registered) = mpsc::channel();
    let (done, observed) = mpsc::channel();
    rt.loop_handle(MAIN).spawn(async move {
        let mut timer = sleep(ms(21));
        poll_fn(|cx| {
            assert!(Pin::new(&mut timer).poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        scheduled.send(()).unwrap();
        timer.await;
        done.send(now()).unwrap();
    });
    registered.recv_timeout(WAIT).unwrap();
    assert_eq!(
        observed.recv_timeout(ms(10)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    assert_eq!(manual.now(), base);
    finish.send(()).unwrap();
    assert_eq!(observed.recv_timeout(WAIT).unwrap(), base + ms(21));
}

#[test]
fn sleep_can_move_between_loops_and_be_dropped_remotely() {
    let (clock, manual) = Clock::manual();
    let base = manual.now();
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("a"))
        .add_loop(LoopConfig::current("b"))
        .build()
        .unwrap();
    let (remote_drop, moved) = rt
        .block_on(MAIN, async {
            let mut remote_drop = sleep_until(base + ms(1));
            let mut moved = sleep_until(base + ms(2));
            poll_fn(|cx| {
                assert!(Pin::new(&mut remote_drop).poll(cx).is_pending());
                assert!(Pin::new(&mut moved).poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            (remote_drop, moved)
        })
        .unwrap();
    thread::spawn(move || drop(remote_drop)).join().unwrap();
    let (reg, reg_rx) = mpsc::channel();
    let advance = thread::spawn(move || {
        reg_rx.recv_timeout(WAIT).unwrap();
        manual.advance(ms(3));
    });
    rt.block_on(LoopId(1), async move {
        let mut moved = moved;
        poll_fn(|cx| {
            assert!(Pin::new(&mut moved).poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        reg.send(()).unwrap();
        moved.await;
    })
    .unwrap();
    advance.join().unwrap();
    rt.block_on(MAIN, async {}).unwrap();
    let stats = rt.stats();
    assert_eq!(stats.loops[0].timers_expired, 2);
    assert_eq!(stats.loops[1].timers_expired, 1);
}

#[test]
fn system_time_sleep_never_fires_early() {
    let rt = Runtime::current_thread().unwrap();
    rt.block_on(MAIN, async {
        for _ in 0..5 {
            let at = Instant::now() + ms(1);
            sleep_until(at).await;
            assert!(Instant::now() >= at);
        }
    })
    .unwrap();
}

#[test]
fn relative_sleep_starts_after_work_in_the_same_round() {
    let rt = Runtime::current_thread().unwrap();
    rt.block_on(MAIN, async {
        let round = now();
        let work_end = Instant::now() + ms(5);
        while Instant::now() < work_end {
            std::hint::spin_loop();
        }
        assert_eq!(now(), round);
        let duration = ms(5);
        let call = Instant::now();
        let timer = sleep(duration);
        assert!(timer.deadline() >= call + duration);
        timer.await;
        assert!(Instant::now() >= call + duration);
    })
    .unwrap();
}

#[test]
fn relative_timers_observe_manual_advance_within_a_round() {
    let (clock, manual) = Clock::manual();
    manual.set_auto_advance(true);
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("relative"))
        .build()
        .unwrap();
    rt.block_on(MAIN, async {
        let round = now();
        manual.advance(ms(10));
        let call = manual.now();
        assert_eq!(now(), round);

        let duration = ms(5);
        let at = call + duration;
        let timed = timeout(duration, pending::<()>());
        let mut ticker = interval(duration);
        assert_eq!(sleep(duration).deadline(), at);
        assert_eq!(Deadline::after(duration).sleep().deadline(), at);
        assert_eq!(ticker.tick().await, call);
        assert_eq!(timed.await, Err(Elapsed));
        assert_eq!(now(), at);
    })
    .unwrap();
}

#[test]
fn a_partial_cascade_keeps_the_loop_running_without_external_wakes() {
    const COUNT: usize = 128;
    let (clock, manual) = Clock::manual();
    let base = manual.now();
    let delay = Duration::from_micros((1 << 24) + 1);
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::thread("burst").budget(keel_runtime::Budget {
            timers: 1,
            ..Default::default()
        }))
        .build()
        .unwrap();
    let (ready, armed) = mpsc::channel();
    let (done, completed) = mpsc::channel();
    for id in 0..COUNT {
        let (ready, done) = (ready.clone(), done.clone());
        rt.loop_handle(MAIN).spawn(async move {
            let mut timer = sleep_until(base + delay);
            poll_fn(|cx| {
                assert!(Pin::new(&mut timer).poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            ready.send(()).unwrap();
            timer.await;
            done.send(id).unwrap();
        });
    }
    for _ in 0..COUNT {
        armed.recv_timeout(WAIT).unwrap();
    }
    // No timer is at the slot boundary. The loop must resume a cascade
    // that has exhausted its work allowance without waking a single task.
    manual.advance(delay);
    let mut seen = [false; COUNT];
    for _ in 0..COUNT {
        let id = completed.recv_timeout(WAIT).unwrap();
        assert!(!std::mem::replace(&mut seen[id], true));
    }
    assert_eq!(rt.stats().loops[0].timers_expired, COUNT as u64);
}
