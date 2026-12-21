use std::fmt;
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use crate::event_loop::LoopShared;
use crate::runtime::clock_now;
use crate::wheel::TimerKey;
use crate::{Local, now};

#[must_use = "futures do nothing unless polled"]
pub struct Sleep {
    at: Instant,
    entry: Option<(Weak<LoopShared>, TimerKey)>,
}

pub fn sleep(duration: Duration) -> Sleep {
    sleep_until(clock_now() + duration)
}

pub fn sleep_until(at: Instant) -> Sleep {
    Sleep { at, entry: None }
}

impl Sleep {
    pub fn reset(&mut self, at: Instant) {
        self.at = at;
        if let Some((owner, key)) = &self.entry {
            let key = *key;
            let reset =
                Local::with_current(|local| owns(owner, local) && local.reset_timer(key, at));
            if reset != Some(true) {
                self.entry = None;
            }
        }
    }

    pub fn deadline(&self) -> Instant {
        self.at
    }

    fn unregister(&mut self) {
        if let Some((owner, key)) = self.entry.take() {
            Local::with_current(|local| {
                if owns(&owner, local) {
                    local.cancel_timer(key);
                }
            });
        }
    }
}

fn owns(owner: &Weak<LoopShared>, local: &Local) -> bool {
    std::ptr::eq(owner.as_ptr(), Arc::as_ptr(local.shared()))
}

impl Future for Sleep {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let local = Local::current();
        if local.now() >= self.at {
            self.unregister();
            return Poll::Ready(());
        }
        if let Some((owner, key)) = &self.entry
            && owns(owner, &local)
            && local.update_sleep_waker(*key, cx.waker())
        {
            return Poll::Pending;
        }
        let key = local.sleep_timer(self.at, cx.waker().clone());
        self.entry = Some((Arc::downgrade(local.shared()), key));
        Poll::Pending
    }
}

impl Drop for Sleep {
    fn drop(&mut self) {
        self.unregister();
    }
}

pub struct Interval {
    next: Sleep,
    period: Duration,
}

pub fn interval(period: Duration) -> Interval {
    interval_at(clock_now(), period)
}

pub fn interval_at(start: Instant, period: Duration) -> Interval {
    assert!(!period.is_zero(), "interval period must be positive");
    Interval {
        next: sleep_until(start),
        period,
    }
}

impl Interval {
    pub async fn tick(&mut self) -> Instant {
        poll_fn(|cx| self.poll_tick(cx)).await
    }

    pub fn poll_tick(&mut self, cx: &mut Context<'_>) -> Poll<Instant> {
        if Pin::new(&mut self.next).poll(cx).is_pending() {
            return Poll::Pending;
        }
        let tick = self.next.deadline();
        let current = now();
        let late = current.duration_since(tick).as_nanos() % self.period.as_nanos();
        let remaining = self.period.as_nanos() - late;
        let remaining = Duration::new(
            (remaining / 1_000_000_000) as u64,
            (remaining % 1_000_000_000) as u32,
        );
        self.next.reset(current + remaining);
        Poll::Ready(tick)
    }
}

#[must_use = "futures do nothing unless polled"]
pub struct Timeout<F> {
    future: F,
    sleep: Sleep,
}

pub fn timeout<F: Future>(duration: Duration, future: F) -> Timeout<F> {
    timeout_at(clock_now() + duration, future)
}

pub fn timeout_at<F: Future>(at: Instant, future: F) -> Timeout<F> {
    Timeout {
        future,
        sleep: sleep_until(at),
    }
}

impl<F: Future> Future for Timeout<F> {
    type Output = Result<F::Output, Elapsed>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: future stays pinned in the Timeout, and Sleep is Unpin.
        let this = unsafe { self.get_unchecked_mut() };
        if let Poll::Ready(output) = unsafe { Pin::new_unchecked(&mut this.future) }.poll(cx) {
            this.sleep.unregister();
            return Poll::Ready(Ok(output));
        }
        Pin::new(&mut this.sleep).poll(cx).map(|()| Err(Elapsed))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Elapsed;

impl fmt::Display for Elapsed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("deadline elapsed")
    }
}

impl std::error::Error for Elapsed {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Deadline(Instant);

impl Deadline {
    pub fn at(at: Instant) -> Self {
        Self(at)
    }

    pub fn after(duration: Duration) -> Self {
        Self(clock_now() + duration)
    }

    pub fn remaining(self) -> Duration {
        self.0.saturating_duration_since(now())
    }

    pub fn is_expired(self) -> bool {
        now() >= self.0
    }

    pub fn sleep(self) -> Sleep {
        sleep_until(self.0)
    }

    pub fn timeout<F: Future>(self, future: F) -> Timeout<F> {
        timeout_at(self.0, future)
    }
}
