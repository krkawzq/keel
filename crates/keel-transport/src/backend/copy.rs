//! CPU copy threads, pinned per NUMA node.
//!
//! Every node with CPUs in `ThreadConfig::cpus` gets a lane (a priority
//! queue) and its own threads. A step goes to the lane of its NUMA hint; a
//! thread serves its own lane first within each priority class and takes
//! from other lanes only when its own has nothing of that class, so urgency
//! wins over locality and no thread idles while work is queued.
//!
//! New work wakes the most recently idled thread of its lane (its CPU is the
//! least likely to be in a deep idle state), and a thread spins for
//! `ThreadConfig::spin` before parking, so short requests do not pay wakeup
//! latency.
//!
//! Each lane may limit its background work (`QosConfig::copy`). Background
//! steps a lane's limit holds back stay queued; threads keep serving other
//! work, and when only held-back work is left they park, one of them with a
//! timeout at the moment the limit allows the next step.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{Backend, Side, Step, copy_extents, fill_extents};
use crate::Error;
use crate::metrics::{self, Meter, Metrics, PathKind};
use crate::qos::{Limiter, earliest};
use crate::queue::PrioQueue;
use crate::threads::{Threads, spin_until};

pub(crate) struct CopyPool {
    shared: Arc<Shared>,
    /// NUMA node id of each lane.
    lane_nodes: Vec<u16>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    next: AtomicUsize,
}

struct Shared {
    state: Mutex<State>,
    /// Steps queued over all lanes, readable without the lock.
    queued: AtomicUsize,
    /// Workers polling for work before they park.
    spinning: AtomicUsize,
    closed: AtomicBool,
    /// Handle and lane of every worker.
    workers: OnceLock<Vec<(Thread, usize)>>,
    metrics: Arc<Metrics>,
    /// Meter of each lane.
    meters: Vec<Arc<Meter>>,
    spin: Duration,
}

struct State {
    lanes: Vec<PrioQueue<Step>>,
    /// Background limit of each lane.
    limits: Vec<Option<Limiter>>,
    /// Parked workers per lane, most recently parked last.
    idle: Vec<Vec<usize>>,
    parked: Vec<bool>,
    /// The parked worker that wakes when a limit next allows background
    /// work.
    timer: Option<usize>,
}

impl CopyPool {
    /// One lane per NUMA node of the configured CPUs.
    pub fn start(
        threads_per_node: usize,
        threads: &Threads,
        limit: Option<u64>,
        metrics: Arc<Metrics>,
    ) -> std::io::Result<CopyPool> {
        let topo = threads.topology();
        let lanes = topo.nodes.len();
        let per_node: Vec<usize> = topo
            .nodes
            .iter()
            .map(|n| {
                if threads_per_node == 0 {
                    n.cpus.len().min(8)
                } else {
                    threads_per_node
                }
                .max(1)
            })
            .collect();
        let total = per_node.iter().sum();
        let names: Vec<String> = topo.nodes.iter().map(|n| format!("numa{}", n.id)).collect();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                lanes: (0..lanes).map(|_| PrioQueue::default()).collect(),
                limits: names
                    .iter()
                    .map(|r| Limiter::new(limit, || metrics.paths.qos("copy", r)))
                    .collect(),
                idle: vec![Vec::new(); lanes],
                parked: vec![false; total],
                timer: None,
            }),
            queued: AtomicUsize::new(0),
            spinning: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
            workers: OnceLock::new(),
            meters: names
                .iter()
                .map(|r| metrics.paths.meter(PathKind::HostCopy, r))
                .collect(),
            metrics,
            spin: threads.spin(),
        });
        let mut handles: Vec<JoinHandle<()>> = Vec::new();
        let mut workers = Vec::new();
        for (lane, node) in topo.nodes.iter().enumerate() {
            for t in 0..per_node[lane] {
                let (worker, id) = (shared.clone(), handles.len());
                let cpus = if threads.bind_numa() {
                    node.cpus.clone()
                } else {
                    threads.cpus().to_vec()
                };
                let spawned =
                    threads.spawn_on(format!("keel-copy-n{}-{t}", node.id), cpus, move || {
                        // Workers start once every handle is known.
                        while worker.workers.get().is_none() {
                            if worker.closed.load(Ordering::Acquire) {
                                return;
                            }
                            std::thread::park();
                        }
                        serve(&worker, id, lane);
                    });
                let h = match spawned {
                    Ok(h) => h,
                    Err(e) => {
                        // The startup barrier will never open.
                        shared.closed.store(true, Ordering::Release);
                        for h in handles {
                            h.thread().unpark();
                            let _ = h.join();
                        }
                        return Err(e);
                    }
                };
                workers.push((h.thread().clone(), lane));
                handles.push(h);
            }
        }
        let _ = shared.workers.set(workers);
        for h in &handles {
            h.thread().unpark();
        }
        Ok(CopyPool {
            shared,
            lane_nodes: topo.nodes.iter().map(|n| n.id).collect(),
            threads: Mutex::new(handles),
            next: AtomicUsize::new(0),
        })
    }

    pub fn threads(&self) -> usize {
        self.shared.workers.get().map_or(1, Vec::len)
    }

    fn lane(&self, numa: Option<u16>) -> usize {
        numa.and_then(|n| self.lane_nodes.iter().position(|&id| id == n))
            .unwrap_or_else(|| self.next.fetch_add(1, Ordering::Relaxed) % self.lane_nodes.len())
    }

    pub fn expire(&self) {
        let mut expired = Vec::new();
        {
            let mut st = self.shared.state.lock();
            for lane in &mut st.lanes {
                lane.retain(|s| s.gate.admit().is_ok(), &mut expired);
            }
            self.shared
                .queued
                .fetch_sub(expired.len(), Ordering::Relaxed);
        }
        for step in expired {
            let error = step.gate.admit().err().unwrap_or(Error::Cancelled);
            step.finish(Err(error));
        }
    }

    /// Runs what is queued (no longer limited), then stops the threads.
    pub fn close(&self) {
        self.shared.closed.store(true, Ordering::Release);
        {
            let mut st = self.shared.state.lock();
            for lane in &mut st.idle {
                lane.clear();
            }
            st.parked.iter_mut().for_each(|p| *p = false);
        }
        let me = std::thread::current().id();
        for t in self.threads.lock().drain(..) {
            t.thread().unpark();
            if t.thread().id() != me {
                let _ = t.join();
            }
        }
    }
}

impl Drop for CopyPool {
    fn drop(&mut self) {
        // Fabric construction may fail after the pool starts.
        self.close();
    }
}

impl Backend for CopyPool {
    fn submit(&self, step: Step) {
        self.submit_many(vec![step]);
    }

    fn submit_many(&self, steps: Vec<Step>) {
        if self.shared.closed.load(Ordering::Acquire) {
            for s in steps {
                s.finish(Err(Error::invalid("fabric is closed")));
            }
            return;
        }
        let n = steps.len();
        let mut steps = steps.into_iter();
        let Some(step) = steps.next() else { return };
        let first = self.lane(step.numa);
        let mut st = self.shared.state.lock();
        st.lanes[first].push(step.prio, step);
        for s in steps {
            let lane = self.lane(s.numa);
            st.lanes[lane].push(s.prio, s);
        }
        let queued = self.shared.queued.fetch_add(n, Ordering::Release) + n;
        // Spinning workers pick up as many steps as there are of them; wake
        // parked ones for the rest, starting with the first step's lane.
        let want = queued
            .saturating_sub(self.shared.spinning.load(Ordering::Acquire))
            .min(n);
        let wake = wake_idle(&mut st, first, want);
        drop(st);
        let workers = self.shared.workers.get().expect("workers started");
        for w in wake {
            workers[w].0.unpark();
        }
    }
}

/// Takes up to `n` parked workers off the idle lists, `lane`'s first.
fn wake_idle(st: &mut State, lane: usize, n: usize) -> Vec<usize> {
    let mut wake = Vec::new();
    while wake.len() < n {
        let Some(w) = st.idle[lane]
            .pop()
            .or_else(|| st.idle.iter_mut().find_map(Vec::pop))
        else {
            break;
        };
        st.parked[w] = false;
        wake.push(w);
    }
    wake
}

/// The most urgent step for a worker of lane `own`, and the lane it comes
/// from: own lane first within each class. Background steps of a lane run
/// only while its limit allows (limits are off once the pool closes).
/// Without a step: when a limit next allows one, if some are held back.
fn next_step(
    st: &mut State,
    own: usize,
    now: Instant,
    closed: bool,
) -> Result<(Step, usize), Option<Instant>> {
    let n = st.lanes.len();
    let mut held = None;
    for class in 0..3 {
        for k in 0..n {
            let lane = (own + k) % n;
            if class == 2
                && !closed
                && let Some(lim) = &mut st.limits[lane]
            {
                let Some(front) = st.lanes[lane].front_mut(2) else {
                    continue;
                };
                if !lim.admit(front, now) {
                    held = earliest(held, Some(lim.ready_at()));
                    continue;
                }
            }
            if let Some(s) = st.lanes[lane].pop_class(class) {
                return Ok((s, lane));
            }
        }
    }
    Err(held)
}

/// The next step for worker `id` and its lane, or `None` once the pool is
/// closed and drained.
fn take(shared: &Shared, id: usize, lane: usize) -> Option<(Step, usize)> {
    loop {
        {
            let mut st = shared.state.lock();
            if st.timer == Some(id) {
                st.timer = None;
            }
            let closed = shared.closed.load(Ordering::Acquire);
            match next_step(&mut st, lane, Instant::now(), closed) {
                Ok((s, from)) => {
                    shared.queued.fetch_sub(1, Ordering::Relaxed);
                    if st.parked[id] {
                        // Woken spuriously while still listed as idle.
                        st.parked[id] = false;
                        st.idle[lane].retain(|&w| w != id);
                    }
                    // A limit that admitted this background step may admit
                    // the next one too: hand it to a parked worker, since
                    // the submitter woke none for it.
                    let more = s.prio.index() == 2
                        && st.limits[from]
                            .as_ref()
                            .is_some_and(|l| l.ready_at() <= Instant::now())
                        && st.lanes[from].front_mut(2).is_some();
                    let wake = if more {
                        wake_idle(&mut st, from, 1)
                    } else {
                        Vec::new()
                    };
                    drop(st);
                    if let Some(workers) = shared.workers.get() {
                        for w in wake {
                            workers[w].0.unpark();
                        }
                    }
                    return Some((s, from));
                }
                Err(Some(at)) => {
                    // Park listed as idle, so new work wakes this worker; one
                    // worker also wakes when the limit allows more.
                    if !st.parked[id] {
                        st.parked[id] = true;
                        st.idle[lane].push(id);
                    }
                    let timed = st.timer.is_none();
                    if timed {
                        st.timer = Some(id);
                    }
                    drop(st);
                    if timed {
                        std::thread::park_timeout(at.saturating_duration_since(Instant::now()));
                    } else {
                        std::thread::park();
                    }
                    continue;
                }
                Err(None) if closed => return None,
                Err(None) => {}
            }
        }
        shared.spinning.fetch_add(1, Ordering::AcqRel);
        let ready = spin_until(shared.spin, || {
            shared.queued.load(Ordering::Acquire) > 0 || shared.closed.load(Ordering::Acquire)
        });
        shared.spinning.fetch_sub(1, Ordering::AcqRel);
        if ready {
            continue;
        }
        {
            let mut st = shared.state.lock();
            if shared.queued.load(Ordering::Acquire) > 0 || shared.closed.load(Ordering::Acquire) {
                continue;
            }
            if !st.parked[id] {
                st.parked[id] = true;
                st.idle[lane].push(id);
            }
        }
        std::thread::park();
    }
}

fn serve(shared: &Shared, id: usize, lane: usize) {
    while let Some((mut step, from)) = take(shared, id, lane) {
        if let Err(e) = step.gate.admit() {
            step.finish(Err(e));
            continue;
        }
        step.start(&shared.meters[from]);
        let result = match (&step.src, &step.dst) {
            (Side::Mem(src), Side::Mem(dst)) => {
                // SAFETY: the executor built both sides from live registered
                // regions held by the step's transfer until `done` runs.
                unsafe { copy_extents(src, dst) };
                Ok(())
            }
            (Side::Fill(byte), Side::Mem(dst)) => {
                // SAFETY: as for copies.
                unsafe { fill_extents(dst, *byte) };
                Ok(())
            }
            _ => Err(Error::invalid("copy threads move host memory only")),
        };
        if result.is_ok() {
            metrics::add(&shared.metrics.copy_bytes, step.len);
            metrics::add(&shared.metrics.copy_steps, 1);
        }
        step.finish(result);
    }
}
