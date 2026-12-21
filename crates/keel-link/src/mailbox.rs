use std::collections::VecDeque;
use std::io;
use std::os::fd::BorrowedFd;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use parking_lot::Mutex;

use crate::spin::SpinState;
use crate::sys::{CounterFd, wait_readable};
use crate::{Incoming, Limits, Prio, Request, Spin};

// Admission is independent of caller-side call slots. A stalled receiver
// must stay bounded even as cancellation frees those slots for reuse.
const LOCAL_REQUESTS: usize = 1024;
const LOCAL_URGENT_REQUESTS: usize = 64;

#[derive(Default)]
struct LocalLoad {
    requests: usize,
    encoded_bytes: usize,
}

#[derive(Default)]
struct Queue {
    events: VecDeque<Incoming>,
    normal: LocalLoad,
    urgent: LocalLoad,
}

impl Queue {
    fn load(&mut self, prio: Prio) -> &mut LocalLoad {
        match prio {
            Prio::Normal => &mut self.normal,
            Prio::Urgent => &mut self.urgent,
        }
    }
}

pub(crate) struct Mailbox {
    queue: Mutex<Queue>,
    len: AtomicUsize,
    armed: AtomicBool,
    wake_written: AtomicBool,
    event: CounterFd,
    spin: SpinState,
}

impl Mailbox {
    pub(crate) fn new() -> io::Result<Self> {
        Ok(Self {
            queue: Mutex::default(),
            len: AtomicUsize::new(0),
            armed: AtomicBool::new(true),
            wake_written: AtomicBool::new(false),
            event: CounterFd::event()?,
            spin: SpinState::default(),
        })
    }

    pub(crate) fn push(&self, event: Incoming, notify: bool) {
        self.publish(&mut self.queue.lock(), event, notify);
    }

    pub(crate) fn try_local_request(
        &self,
        prio: Prio,
        charge: usize,
        limits: Limits,
        notify: bool,
        make: impl FnOnce() -> Request,
    ) -> bool {
        let (slots, bytes) = match prio {
            Prio::Normal => (LOCAL_REQUESTS, limits.recv_buffered),
            Prio::Urgent => (LOCAL_URGENT_REQUESTS, limits.urgent_limit),
        };
        let mut queue = self.queue.lock();
        let load = queue.load(prio);
        // A single valid encoded request can exceed the byte watermark.
        if load.requests >= slots
            || (load.requests != 0 && charge > bytes.saturating_sub(load.encoded_bytes))
        {
            return false;
        }
        load.requests += 1;
        load.encoded_bytes += charge;
        self.publish(&mut queue, Incoming::Request(make()), notify);
        true
    }

    fn publish(&self, queue: &mut Queue, event: Incoming, notify: bool) {
        queue.events.push_back(event);
        self.len.store(queue.events.len(), Ordering::Release);
        if notify && self.armed.load(Ordering::Relaxed) {
            self.armed.store(false, Ordering::Relaxed);
            // Keep wake_written and eventfd write atomic under the queue lock so
            // a level-triggered consumer never sees an un-flagged readable eventfd.
            self.wake_written.store(true, Ordering::Release);
            self.event.notify();
        }
    }

    pub(crate) fn drain_ready(&self) {
        self.wake_written.store(false, Ordering::Relaxed);
        self.event.drain();
    }

    pub(crate) fn pop(&self, arm: bool) -> Option<Incoming> {
        // An already armed consumer can return empty without changing the
        // wake protocol. A concurrent producer still owns the notification.
        if arm
            && self.armed.load(Ordering::Relaxed)
            && !self.wake_written.load(Ordering::Acquire)
            && self.len() == 0
        {
            return None;
        }
        let mut queue = self.queue.lock();
        let event = queue.events.pop_front();
        if event.is_some() {
            if let Some(Incoming::Request(req)) = &event
                && let Some(prio) = req.local_priority()
            {
                let load = queue.load(prio);
                load.requests -= 1;
                load.encoded_bytes -= req.body.encoded_charge();
            }
            self.len.store(queue.events.len(), Ordering::Release);
        } else {
            // Arming and draining under the queue lock cannot consume a new wakeup.
            self.armed.store(arm, Ordering::Relaxed);
            if self.wake_written.swap(false, Ordering::Acquire) {
                self.event.drain();
            }
        }
        event
    }

    pub(crate) fn fd(&self) -> BorrowedFd<'_> {
        self.event.fd()
    }

    pub(crate) fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    pub(crate) fn spin_wait(&self, policy: Spin, until: Option<Instant>) -> Option<Incoming> {
        let (spin, start) = self.spin.start(policy);
        if let Some(item) = self.pop(spin.is_zero()) {
            return Some(item);
        }
        if !spin.is_zero()
            && let Some(start) = start
        {
            let budget = until.map_or(spin, |end| spin.min(end.saturating_duration_since(start)));
            while self.len() == 0 && start.elapsed() < budget {
                std::hint::spin_loop();
            }
        }
        let item = loop {
            if let Some(item) = self.pop(true) {
                break Some(item);
            }
            if !wait_readable(self.fd(), until).unwrap_or(false) {
                break self.pop(true);
            }
        };
        if let (Spin::Adaptive(config), Some(start)) = (policy, start) {
            self.spin.observe(config, start, item.is_some());
        }
        item
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CallId, Error};

    #[test]
    fn inbox_wakes_only_when_armed() {
        let mail = Mailbox::new().unwrap();
        let event = || Incoming::Reply {
            call: CallId(1),
            result: Err(Error::Cancelled),
        };
        let ready = || wait_readable(mail.fd(), Some(Instant::now())).unwrap();

        assert!(mail.pop(false).is_none());
        mail.push(event(), true);
        assert!(!ready());
        assert!(mail.pop(false).is_some());

        assert!(mail.pop(true).is_none());
        mail.push(event(), true);
        assert!(ready());
        // Drain the only wakeup while the consumer is still active.
        mail.event.drain();
        mail.push(event(), true);
        assert!(!ready());
        assert!(mail.pop(true).is_some());
        assert!(mail.pop(true).is_some());
        assert!(mail.pop(true).is_none());
        mail.push(event(), true);
        assert!(ready());
    }
}
