//! One thread that runs callbacks at deadlines, for waits that no queue
//! revisits on its own (replies from a peer).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use parking_lot::{Condvar, Mutex};

use crate::threads::Threads;

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct State {
    heap: BinaryHeap<Reverse<(Instant, u64)>>,
    jobs: HashMap<u64, Job>,
    next: u64,
    closed: bool,
}

pub(crate) struct Timer {
    shared: Arc<(Mutex<State>, Condvar)>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Timer {
    /// Deadline delivery must be available before accepting submissions.
    pub fn new(threads: &Threads) -> crate::Result<Timer> {
        let shared: Arc<(Mutex<State>, Condvar)> = Arc::default();
        let state = Arc::clone(&shared);
        let h = threads
            .spawn("keel-timer".into(), move || run(&state))
            .map_err(|e| crate::Error::os("spawn timer", e))?;
        Ok(Timer {
            shared,
            thread: Mutex::new(Some(h)),
        })
    }

    /// Runs `f` on the timer thread at `when`, unless cancelled first.
    pub fn at(&self, when: Instant, f: Job) -> u64 {
        let id = {
            let mut st = self.shared.0.lock();
            if st.closed {
                return 0;
            }
            st.next += 1;
            let id = st.next;
            st.heap.push(Reverse((when, id)));
            st.jobs.insert(id, f);
            id
        };
        self.shared.1.notify_one();
        id
    }

    pub fn cancel(&self, id: u64) {
        if id == 0 || id == u64::MAX {
            return;
        }
        let mut st = self.shared.0.lock();
        let cancelled = st.jobs.remove(&id);
        // Long deadlines with quick replies must not retain one heap entry
        // per completed request until the deadline.
        if st.heap.len() > 2 * st.jobs.len() + 256 {
            let State { heap, jobs, .. } = &mut *st;
            heap.retain(|Reverse((_, id))| jobs.contains_key(id));
        }
        drop(st);
        drop(cancelled);
    }

    /// Drops pending callbacks and stops the thread.
    pub fn close(&self) {
        let jobs = {
            let mut st = self.shared.0.lock();
            st.closed = true;
            std::mem::take(&mut st.jobs)
        };
        self.shared.1.notify_all();
        drop(jobs);
        let h = self.thread.lock().take();
        if let Some(h) = h
            && h.thread().id() != std::thread::current().id()
        {
            let _ = h.join();
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        self.close();
    }
}

fn run(shared: &(Mutex<State>, Condvar)) {
    let mut st = shared.0.lock();
    loop {
        if st.closed {
            return;
        }
        let now = Instant::now();
        match st.heap.peek().copied() {
            Some(Reverse((when, id))) if when <= now => {
                st.heap.pop();
                if let Some(f) = st.jobs.remove(&id) {
                    drop(st);
                    f();
                    st = shared.0.lock();
                }
            }
            Some(Reverse((when, _))) => {
                shared.1.wait_until(&mut st, when);
            }
            None => shared.1.wait(&mut st),
        }
    }
}
