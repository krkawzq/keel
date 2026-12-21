use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake, Waker};

use keel_multithread::{Budget, BudgetError};

#[derive(Default)]
struct Wakes(AtomicUsize);

impl Wake for Wakes {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[tokio::test]
async fn permits_hold_capacity_until_dropped() {
    let budget = Budget::new(8);
    let first = budget.acquire(8).await.unwrap();
    assert_eq!(first.bytes(), 8);
    assert_eq!(budget.available(), 0);
    let pending = tokio::spawn(budget.acquire(3));
    tokio::task::yield_now().await;
    assert!(!pending.is_finished());
    drop(first);
    let second = pending.await.unwrap().unwrap();
    assert_eq!(budget.available(), 5);
    drop(second);
    assert_eq!(budget.available(), budget.capacity());
    assert_eq!(
        budget.acquire(9).await.unwrap_err(),
        BudgetError {
            requested: 9,
            capacity: 8
        }
    );
}

#[tokio::test]
async fn cancelling_the_head_wakes_eligible_followers() {
    let budget = Budget::new(8);
    let first = budget.acquire(5).await.unwrap();
    let mut head = Box::pin(budget.acquire(4));
    let mut follower = pin!(budget.acquire(3));
    let wakes = Arc::new(Wakes::default());
    let waker = Waker::from(wakes.clone());
    let cx = &mut Context::from_waker(&waker);
    assert!(head.as_mut().poll(cx).is_pending());
    assert!(follower.as_mut().poll(cx).is_pending());
    assert_eq!(budget.available(), 3);
    assert!(budget.try_acquire(3).unwrap().is_none());
    drop(head);
    assert_eq!(wakes.0.load(Ordering::Relaxed), 1);
    let Poll::Ready(Ok(second)) = follower.as_mut().poll(cx) else {
        panic!("eligible request was not granted");
    };
    assert_eq!(budget.available(), 0);
    drop((first, second));
    assert_eq!(budget.available(), 8);
}

#[test]
fn immediate_admission_distinguishes_busy_from_oversized_and_releases_on_unwind() {
    let budget = Budget::new(12);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _permit = budget.try_acquire(10).unwrap().unwrap();
        assert!(budget.try_acquire(3).unwrap().is_none());
        assert_eq!(budget.try_acquire(13).unwrap_err().capacity, 12);
        panic!("decode failed");
    }));
    assert!(result.is_err());
    assert_eq!(budget.available(), 12);
}
