use keel_runtime::sync::{
    AcquireError, Mailbox, Notify, Postbox, Semaphore, TryAcquireError, mailbox, mpsc, oneshot,
};
use std::cell::Cell;
use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::{Duration, Instant};

struct ThreadWaker(thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Poll::Ready(output) = poll(future.as_mut(), &waker) {
            return output;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "future was never woken");
        thread::park_timeout(remaining);
        assert!(Instant::now() < deadline, "future was never woken");
    }
}

fn poll<F: Future>(future: Pin<&mut F>, waker: &Waker) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(waker))
}

#[derive(Default)]
struct WakeCount(AtomicUsize);

impl WakeCount {
    fn count(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

impl Wake for WakeCount {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

fn counter() -> (Arc<WakeCount>, Waker) {
    let count = Arc::new(WakeCount::default());
    (count.clone(), Waker::from(count))
}

#[test]
fn oneshot_send_drop_and_close() {
    let (tx, mut rx) = oneshot::channel();
    assert!(!tx.is_closed());
    assert_eq!(rx.try_recv(), Err(oneshot::TryRecvError::Empty));
    let sender = thread::spawn(move || tx.send(7));
    assert_eq!(block_on(rx), Ok(7));
    assert_eq!(sender.join().unwrap(), Ok(()));

    let (tx, mut rx) = oneshot::channel::<u8>();
    let (wakes, waker) = counter();
    assert!(poll(Pin::new(&mut rx), &waker).is_pending());
    drop(tx);
    assert_eq!(wakes.count(), 1);
    assert_eq!(rx.try_recv(), Err(oneshot::TryRecvError::Closed));
    assert_eq!(block_on(rx), Err(oneshot::RecvError));

    let (tx, mut rx) = oneshot::channel();
    rx.close();
    assert!(tx.is_closed());
    assert_eq!(tx.send(3), Err(3));
    assert_eq!(block_on(rx), Err(oneshot::RecvError));

    let (tx, mut rx) = oneshot::channel();
    tx.send(4).unwrap();
    rx.close();
    assert_eq!(rx.try_recv(), Ok(4));
    let (tx, rx) = oneshot::channel();
    drop(rx);
    assert_eq!(tx.send(5), Err(5));
}

#[test]
fn bounded_mpsc_cancellation_hands_off_capacity() {
    let (tx, mut rx) = mpsc::bounded(1);
    assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Empty));
    tx.try_send(0).unwrap();
    assert_eq!(tx.try_send(8), Err(mpsc::TrySendError::Full(8)));
    let (first_wakes, first_waker) = counter();
    let (cancelled_wakes, cancelled_waker) = counter();
    let (last_wakes, last_waker) = counter();
    let mut first = Box::pin(tx.send(1));
    let mut cancelled = Box::pin(tx.send(2));
    let mut last = Box::pin(tx.send(3));

    assert!(poll(first.as_mut(), &first_waker).is_pending());
    assert!(poll(first.as_mut(), &first_waker).is_pending());
    assert!(poll(cancelled.as_mut(), &cancelled_waker).is_pending());
    assert!(poll(last.as_mut(), &last_waker).is_pending());
    drop(cancelled);
    assert_eq!(rx.try_recv(), Ok(0));
    assert_eq!(first_wakes.count(), 1);
    assert_eq!(last_wakes.count(), 0);
    assert_eq!(tx.try_send(8), Err(mpsc::TrySendError::Full(8)));
    drop(first);
    assert_eq!(cancelled_wakes.count(), 0);
    assert_eq!(last_wakes.count(), 1);
    assert_eq!(poll(last.as_mut(), &last_waker), Poll::Ready(Ok(())));
    assert_eq!(block_on(rx.recv()), Some(3));
}

#[test]
fn mpsc_close_drains_messages_and_rejects_senders() {
    let (tx, mut rx) = mpsc::bounded(1);
    tx.try_send(7).unwrap();
    let mut delayed = Box::pin(tx.send(8));
    let mut another = Box::pin(tx.send(9));
    let (wakes, waker) = counter();
    assert!(poll(delayed.as_mut(), &waker).is_pending());
    assert!(poll(another.as_mut(), &waker).is_pending());
    rx.close();
    assert_eq!(wakes.count(), 2);
    assert_eq!(
        poll(delayed.as_mut(), &waker),
        Poll::Ready(Err(mpsc::SendError(8)))
    );
    assert_eq!(
        poll(another.as_mut(), &waker),
        Poll::Ready(Err(mpsc::SendError(9)))
    );
    assert_eq!(tx.try_send(10), Err(mpsc::TrySendError::Closed(10)));
    assert_eq!(
        rx.poll_recv(&mut Context::from_waker(&waker)),
        Poll::Ready(Some(7))
    );
    assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    assert_eq!(block_on(rx.recv()), None);

    let (tx, mut rx) = mpsc::unbounded();
    tx.send(11).unwrap();
    rx.close();
    assert_eq!(tx.send(12), Err(mpsc::SendError(12)));
    assert_eq!(block_on(rx.recv()), Some(11));
    assert_eq!(block_on(rx.recv()), None);

    let (tx, mut rx) = mpsc::unbounded::<u8>();
    let mut recv = Box::pin(rx.recv());
    assert!(poll(recv.as_mut(), &waker).is_pending());
    drop(tx);
    assert_eq!(wakes.count(), 3);
    assert_eq!(poll(recv.as_mut(), &waker), Poll::Ready(None));
}

#[test]
fn cancelling_receive_discards_only_its_waker() {
    let (tx, mut rx) = mpsc::unbounded();
    let (wakes, waker) = counter();
    let mut recv = Box::pin(rx.recv());
    assert!(poll(recv.as_mut(), &waker).is_pending());
    drop(recv);
    tx.send(1).unwrap();
    assert_eq!(wakes.count(), 0);
    assert_eq!(rx.try_recv(), Ok(1));

    let (mut rx, tx) = mailbox();
    let (owner, owner_waker) = counter();
    rx.set_waker(&owner_waker);
    let mut recv = Box::pin(rx.recv());
    assert!(poll(recv.as_mut(), &waker).is_pending());
    drop(recv);
    tx.post(2).unwrap();
    assert_eq!(wakes.count(), 0);
    assert_eq!(owner.count(), 1);
    assert_eq!(rx.try_recv(), Some(2));
}

#[test]
fn multi_producer_channel_delivery() {
    const PRODUCERS: usize = 6;
    const MESSAGES: usize = 1500;

    let (tx, mut rx) = mpsc::bounded(7);
    thread::scope(|scope| {
        for producer in 0..PRODUCERS {
            let tx = tx.clone();
            scope.spawn(move || {
                for sequence in 0..MESSAGES {
                    block_on(tx.send((producer, sequence))).unwrap();
                }
            });
        }
        drop(tx);
        let mut counts = [0; PRODUCERS];
        while let Some((producer, sequence)) = block_on(rx.recv()) {
            assert_eq!(sequence, counts[producer]);
            counts[producer] += 1;
        }
        assert_eq!(counts, [MESSAGES; PRODUCERS]);
    });

    let (tx, mut rx) = mpsc::unbounded();
    thread::scope(|scope| {
        for producer in 0..PRODUCERS {
            let tx = tx.clone();
            scope.spawn(move || {
                for sequence in 0..MESSAGES {
                    tx.send((producer, sequence)).unwrap();
                }
            });
        }
        drop(tx);
        let mut counts = [0; PRODUCERS];
        while let Some((producer, sequence)) = block_on(rx.recv()) {
            assert_eq!(sequence, counts[producer]);
            counts[producer] += 1;
        }
        assert_eq!(counts, [MESSAGES; PRODUCERS]);
    });
}

#[test]
fn notify_waiters_includes_futures_created_before_the_broadcast() {
    let notify = Notify::new();
    let (wakes, waker) = counter();
    let mut polled = Box::pin(notify.notified());
    let mut unpolled = Box::pin(notify.notified());
    assert!(poll(polled.as_mut(), &waker).is_pending());
    notify.notify_waiters();
    assert_eq!(wakes.count(), 1);

    let mut later = Box::pin(notify.notified());
    assert!(poll(later.as_mut(), &waker).is_pending());
    assert_eq!(poll(polled.as_mut(), &waker), Poll::Ready(()));
    assert_eq!(poll(unpolled.as_mut(), &waker), Poll::Ready(()));
    notify.notify_one();
    assert_eq!(wakes.count(), 2);
    assert_eq!(poll(later.as_mut(), &waker), Poll::Ready(()));

    notify.notify_one();
    notify.notify_one();
    let mut first = Box::pin(notify.notified());
    let mut second = Box::pin(notify.notified());
    assert_eq!(poll(first.as_mut(), &waker), Poll::Ready(()));
    assert!(poll(second.as_mut(), &waker).is_pending());
    drop(second);
    thread::scope(|scope| {
        scope.spawn(|| notify.notify_one());
        block_on(notify.notified());
    });
}

#[test]
fn notify_one_hands_off_a_cancelled_notification() {
    let notify = Notify::new();
    let (first_wakes, first_waker) = counter();
    let (next_wakes, next_waker) = counter();
    let mut first = Box::pin(notify.notified());
    let mut next = Box::pin(notify.notified());
    assert!(poll(first.as_mut(), &first_waker).is_pending());
    assert!(poll(next.as_mut(), &next_waker).is_pending());
    notify.notify_one();
    assert_eq!(first_wakes.count(), 1);
    assert_eq!(next_wakes.count(), 0);
    drop(first);
    assert_eq!(next_wakes.count(), 1);
    assert_eq!(poll(next.as_mut(), &next_waker), Poll::Ready(()));
}

#[test]
fn semaphore_is_fifo_and_cancellation_unblocks_the_next_request() {
    let semaphore = Semaphore::new(1);
    let (head_wakes, head_waker) = counter();
    let (tail_wakes, tail_waker) = counter();
    let mut head = Box::pin(semaphore.acquire(2));
    let mut tail = Box::pin(semaphore.acquire(1));
    assert!(poll(head.as_mut(), &head_waker).is_pending());
    assert!(poll(tail.as_mut(), &tail_waker).is_pending());
    assert_eq!(semaphore.available(), 1);
    assert_eq!(
        semaphore.try_acquire(1).unwrap_err(),
        TryAcquireError::NoPermits
    );
    drop(head);
    assert_eq!(head_wakes.count(), 0);
    assert_eq!(tail_wakes.count(), 1);
    let Poll::Ready(Ok(permit)) = poll(tail.as_mut(), &tail_waker) else {
        panic!("next request must inherit the available permit");
    };
    assert_eq!(semaphore.available(), 0);
    drop(permit);
    assert_eq!(semaphore.available(), 1);

    let mut first = Box::pin(semaphore.acquire(2));
    let mut second = Box::pin(semaphore.acquire(1));
    assert!(poll(first.as_mut(), &head_waker).is_pending());
    assert!(poll(second.as_mut(), &tail_waker).is_pending());
    semaphore.add_permits(1);
    assert_eq!(head_wakes.count(), 1);
    assert_eq!(tail_wakes.count(), 1);
    let Poll::Ready(Ok(permit)) = poll(first.as_mut(), &head_waker) else {
        panic!("head of the queue should receive both permits");
    };
    assert!(poll(second.as_mut(), &tail_waker).is_pending());
    drop(permit);
    assert_eq!(tail_wakes.count(), 2);
    let Poll::Ready(Ok(permit)) = poll(second.as_mut(), &tail_waker) else {
        panic!("second request should acquire after the head releases");
    };
    permit.forget();
    assert_eq!(semaphore.available(), 1);
}

#[test]
fn semaphore_close_and_owned_permits() {
    let semaphore = Arc::new(Semaphore::new(2));
    let owned = block_on(semaphore.clone().acquire_owned(2)).unwrap();
    assert_eq!(semaphore.available(), 0);
    thread::spawn(move || drop(owned)).join().unwrap();
    assert_eq!(semaphore.available(), 2);

    let owned = block_on(semaphore.clone().acquire_owned(2)).unwrap();
    let (wakes, waker) = counter();
    let mut waiting = Box::pin(semaphore.acquire(1));
    let mut waiting_owned = Box::pin(semaphore.clone().acquire_owned(1));
    assert!(poll(waiting.as_mut(), &waker).is_pending());
    assert!(poll(waiting_owned.as_mut(), &waker).is_pending());
    semaphore.close();
    assert_eq!(wakes.count(), 2);
    assert!(matches!(
        poll(waiting.as_mut(), &waker),
        Poll::Ready(Err(AcquireError))
    ));
    assert!(matches!(
        poll(waiting_owned.as_mut(), &waker),
        Poll::Ready(Err(AcquireError))
    ));
    assert_eq!(
        semaphore.try_acquire(0).unwrap_err(),
        TryAcquireError::Closed
    );
    owned.forget();
    assert_eq!(semaphore.available(), 0);
}

#[test]
fn semaphore_limits_cross_thread_concurrency() {
    let semaphore = Semaphore::new(3);
    let active = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..400 {
                    let permit = block_on(semaphore.acquire(1)).unwrap();
                    assert!(active.fetch_add(1, Ordering::SeqCst) < 3);
                    thread::yield_now();
                    completed.fetch_add(1, Ordering::Relaxed);
                    active.fetch_sub(1, Ordering::SeqCst);
                    drop(permit);
                }
            });
        }
    });
    assert_eq!(completed.load(Ordering::Relaxed), 3200);
    assert_eq!(semaphore.available(), 3);
}

#[test]
fn mailbox_coalesces_wakes_and_runs_handlers_outside_the_queue_lock() {
    let (mut inbox, postbox) = mailbox();
    let (wakes, waker) = counter();
    assert!(inbox.is_empty());
    postbox.post(1).unwrap();
    inbox.set_waker(&waker);
    inbox.set_waker(&waker);
    postbox.post(2).unwrap();
    assert_eq!(wakes.count(), 1);

    let mut values = Vec::new();
    assert_eq!(
        inbox.drain(|value| {
            values.push(value);
            if value == 1 {
                postbox.post(3).unwrap();
            }
        }),
        2
    );
    assert_eq!(values, [1, 2]);
    assert_eq!(wakes.count(), 2);
    assert_eq!(inbox.try_recv(), Some(3));
    assert!(inbox.is_empty());
    postbox.post(4).unwrap();
    assert_eq!(wakes.count(), 3);
    assert_eq!(block_on(inbox.recv()), Some(4));
    drop(inbox);
    assert_eq!(postbox.post(5), Err(5));
}

#[test]
fn mailbox_cross_thread_delivery_closes_after_last_sender() {
    const PRODUCERS: usize = 6;
    const MESSAGES: usize = 1500;
    let (mut inbox, postbox) = mailbox();
    thread::scope(|scope| {
        for sender in 0..PRODUCERS {
            let postbox = postbox.clone();
            scope.spawn(move || {
                for sequence in 0..MESSAGES {
                    postbox.post((sender, sequence)).unwrap();
                }
            });
        }
        drop(postbox);
        let mut counts = [0; PRODUCERS];
        while let Some((sender, sequence)) = block_on(inbox.recv()) {
            assert_eq!(sequence, counts[sender]);
            counts[sender] += 1;
        }
        assert_eq!(counts, [MESSAGES; PRODUCERS]);
    });
}

struct SemaphoreWake {
    semaphore: Arc<Semaphore>,
    count: Arc<WakeCount>,
}

impl Wake for SemaphoreWake {
    fn wake(self: Arc<Self>) {
        assert_eq!(self.semaphore.available(), 1);
        self.count.wake_by_ref();
    }
}

#[test]
fn a_replaced_waker_can_reenter_the_primitive() {
    let semaphore = Arc::new(Semaphore::new(0));
    let (old, old_waker) = counter();
    let count = Arc::new(WakeCount::default());
    let replacement = Arc::new(SemaphoreWake {
        semaphore: semaphore.clone(),
        count: count.clone(),
    });
    let waker = Waker::from(replacement.clone());
    let mut waiting = Box::pin(semaphore.acquire(1));
    assert!(poll(waiting.as_mut(), &old_waker).is_pending());
    assert!(poll(waiting.as_mut(), &waker).is_pending());
    assert_eq!(Arc::strong_count(&replacement), 3);
    assert!(poll(waiting.as_mut(), &waker).is_pending());
    assert_eq!(Arc::strong_count(&replacement), 3);

    let (done, finished) = std::sync::mpsc::channel();
    let signal = semaphore.clone();
    thread::spawn(move || {
        signal.add_permits(1);
        done.send(()).unwrap();
    });
    finished.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(old.count(), 0);
    assert_eq!(count.count(), 1);
    assert!(matches!(poll(waiting.as_mut(), &waker), Poll::Ready(Ok(_))));
}

#[test]
fn channels_accept_send_only_messages() {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send>() {}
    send_sync::<oneshot::Sender<Cell<u8>>>();
    send::<oneshot::Receiver<Cell<u8>>>();
    send_sync::<mpsc::Sender<Cell<u8>>>();
    send_sync::<mpsc::UnboundedSender<Cell<u8>>>();
    send::<mpsc::Receiver<Cell<u8>>>();
    send::<mpsc::UnboundedReceiver<Cell<u8>>>();
    send::<Mailbox<Cell<u8>>>();
    send_sync::<Postbox<Cell<u8>>>();
}

#[test]
fn writable_observer_respects_queued_senders_and_receiver_close() {
    let (tx, mut rx) = mpsc::bounded(1);
    let (hits, observer) = counter();
    let (_, waiter) = counter();
    assert!(tx.watch_writable(&observer));
    tx.try_send(1).unwrap();
    let mut send = Box::pin(tx.send(2));
    assert!(poll(send.as_mut(), &waiter).is_pending());
    assert!(!tx.watch_writable(&observer));
    assert_eq!(rx.try_recv(), Ok(1));
    assert_eq!(hits.count(), 0);
    drop(send);
    assert_eq!(hits.count(), 1);
    tx.try_send(3).unwrap();
    assert!(!tx.watch_writable(&observer));
    assert_eq!(rx.try_recv(), Ok(3));
    assert_eq!(hits.count(), 2);
    tx.try_send(4).unwrap();
    assert!(!tx.watch_writable(&observer));
    rx.close();
    assert_eq!(hits.count(), 3);
    assert!(tx.watch_writable(&observer));
}
