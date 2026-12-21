//! The transport's threads: the CPUs they may run on and how idle polling
//! threads wait.
//!
//! Every thread of a fabric is started through [`Threads::spawn`] or
//! [`Threads::spawn_on`], which confine it to `ThreadConfig::cpus` (or a
//! part of them) before it runs anything. A thread serving a resource on a
//! NUMA node (copy threads, I/O rings, GPU threads, rails) runs on that
//! node's CPUs within the set when `ThreadConfig::bind_numa` is on
//! ([`Threads::near`]); when it cannot be bound, why is noted for
//! `Capabilities::unavailable`. Threads that native libraries start on their
//! own (such as the CUDA driver's
//! helpers) inherit the affinity of the thread that creates them, so the
//! calls that create them run on a bound thread or inside
//! [`Threads::confine`].
//!
//! Polling threads (copy threads, the GPU threads, the rail threads) wait
//! for work the same way: busy-poll for `ThreadConfig::spin`, then sleep
//! ([`Idle`]). A request arriving within the spin window is picked up
//! without a wake-up; past it the thread costs no CPU.

use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::config::ThreadConfig;
use crate::numa::Topology;
use crate::{Error, Result};

thread_local! {
    static IN_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn on_worker() -> bool {
    IN_WORKER.try_with(std::cell::Cell::get).unwrap_or(false)
}

pub(crate) struct Threads {
    /// CPUs every thread runs on, sorted.
    cpus: Vec<usize>,
    /// Their NUMA nodes.
    topo: Topology,
    spin: Duration,
    bind_numa: bool,
    /// Resources whose threads could not be bound to their node.
    notes: Mutex<Vec<String>>,
}

impl Threads {
    /// Checks the configuration; `cpus: None` keeps the CPUs the calling
    /// thread may run on.
    pub fn new(cfg: &ThreadConfig) -> Result<Threads> {
        let cpus = match &cfg.cpus {
            None => affinity().map_err(|e| Error::os("read the thread's CPU affinity", e))?,
            Some(list) => {
                let mut cpus = list.clone();
                cpus.sort_unstable();
                cpus.dedup();
                if cpus.is_empty() {
                    return Err(Error::invalid("ThreadConfig::cpus is empty"));
                }
                if let Some(&c) = cpus.iter().find(|&&c| c >= libc::CPU_SETSIZE as usize) {
                    return Err(Error::invalid(format!(
                        "ThreadConfig::cpus names CPU {c}, beyond the {} the kernel interface takes",
                        libc::CPU_SETSIZE
                    )));
                }
                // The kernel narrows a mask to the CPUs the process's cpuset
                // allows (and refuses one with none of them): what it keeps
                // is where threads will actually run.
                let saved =
                    affinity().map_err(|e| Error::os("read the thread's CPU affinity", e))?;
                set_affinity(&cpus).map_err(|e| {
                    Error::invalid(format!("ThreadConfig::cpus {cpus:?} cannot be used: {e}"))
                })?;
                let usable = affinity();
                let _ = set_affinity(&saved);
                usable.map_err(|e| Error::os("read the thread's CPU affinity", e))?
            }
        };
        let topo = Topology::of(&cpus);
        let t = Threads {
            cpus,
            topo,
            spin: cfg.spin,
            bind_numa: cfg.bind_numa,
            notes: Mutex::new(Vec::new()),
        };
        if t.bind_numa && !t.topo.numa {
            t.note("threads are not bound to NUMA nodes: the host reports none".into());
        }
        Ok(t)
    }

    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// NUMA nodes of the configured CPUs.
    pub fn topology(&self) -> &Topology {
        &self.topo
    }

    pub fn bind_numa(&self) -> bool {
        self.bind_numa
    }

    /// CPUs for the threads of a resource (`what`, for the note) on NUMA
    /// node `numa`: the node's CPUs within the set, else the whole set.
    pub fn near(&self, numa: Option<u16>, what: &str) -> Vec<usize> {
        if !self.bind_numa || !self.topo.numa {
            return self.cpus.clone();
        }
        let why = match numa {
            None => "its NUMA node is unknown".to_string(),
            Some(n) => match self.topo.nodes.iter().find(|x| x.id == n) {
                Some(node) => return node.cpus.clone(),
                None => format!("NUMA node {n} has no CPU in ThreadConfig::cpus"),
            },
        };
        self.note(format!(
            "threads: {what} is not bound to a NUMA node: {why}"
        ));
        self.cpus.clone()
    }

    fn note(&self, s: String) {
        let mut notes = self.notes.lock();
        if !notes.contains(&s) {
            notes.push(s);
        }
    }

    /// Why some resources' threads are not bound to their NUMA node.
    pub fn notes(&self) -> Vec<String> {
        self.notes.lock().clone()
    }

    pub fn spin(&self) -> Duration {
        self.spin
    }

    /// Starts a named thread on the configured CPUs.
    pub fn spawn<T, F>(&self, name: String, f: F) -> std::io::Result<JoinHandle<T>>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        self.spawn_on(name, self.cpus.clone(), f)
    }

    /// Starts a named thread on `cpus` (a subset of the configured CPUs,
    /// such as one NUMA node's).
    pub fn spawn_on<T, F>(
        &self,
        name: String,
        cpus: Vec<usize>,
        f: F,
    ) -> std::io::Result<JoinHandle<T>>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let set = cpu_set_of(&cpus);
        let h = std::thread::Builder::new().name(name).spawn(move || {
            // Before anything runs on the thread (threads it creates inherit
            // the mask). Only fails for CPUs that went offline since the
            // fabric started; the thread then keeps its creator's CPUs.
            let _ = set_affinity(&cpus);
            IN_WORKER.set(true);
            f()
        })?;
        // Also from here, so the mask holds once the call returns even if the
        // thread has not been scheduled yet.
        // SAFETY: a live thread's handle and a valid set.
        unsafe {
            libc::pthread_setaffinity_np(
                std::os::unix::thread::JoinHandleExt::as_pthread_t(&h),
                std::mem::size_of::<libc::cpu_set_t>(),
                &set,
            )
        };
        Ok(h)
    }

    /// Runs `f` with the calling thread confined to the configured CPUs, so
    /// threads that native libraries start inside it inherit them; restores
    /// the caller's affinity afterwards.
    pub fn confine<R>(&self, f: impl FnOnce() -> R) -> R {
        confine_to(&self.cpus, f)
    }

    /// An idle tracker with the configured spin.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn idle(&self) -> Idle {
        Idle {
            spin: self.spin,
            since: None,
        }
    }
}

/// Runs `f` with the calling thread confined to `cpus`; restores its
/// affinity afterwards.
pub(crate) fn confine_to<R>(cpus: &[usize], f: impl FnOnce() -> R) -> R {
    let saved = affinity().ok();
    let _ = set_affinity(cpus);
    let r = f();
    if let Some(saved) = saved {
        let _ = set_affinity(&saved);
    }
    r
}

/// When an idle polling thread stops spinning: work resets it, and the
/// first idle check starts the spin window.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Idle {
    spin: Duration,
    since: Option<Instant>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Idle {
    /// The thread did something; the next idle period spins again.
    pub fn busy(&mut self) {
        self.since = None;
    }

    /// Whether the current idle period is still in its spin window.
    pub fn spinning(&mut self) -> bool {
        !self.spin.is_zero() && self.since.get_or_insert_with(Instant::now).elapsed() < self.spin
    }
}

/// Polls `ready` for up to `spin`; returns its last value.
pub(crate) fn spin_until(spin: Duration, mut ready: impl FnMut() -> bool) -> bool {
    if spin.is_zero() {
        return ready();
    }
    let until = Instant::now() + spin;
    loop {
        if ready() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::hint::spin_loop();
    }
}

/// CPUs of the calling thread's affinity mask.
pub(crate) fn affinity() -> std::io::Result<Vec<usize>> {
    // SAFETY: a zeroed cpu_set_t is a valid empty set; the kernel fills it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok((0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect())
    }
}

/// The calling thread's affinity mask.
pub(crate) fn cpu_set() -> Option<libc::cpu_set_t> {
    // SAFETY: a zeroed cpu_set_t is a valid empty set; the kernel fills it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        (libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0)
            .then_some(set)
    }
}

fn cpu_set_of(cpus: &[usize]) -> libc::cpu_set_t {
    // SAFETY: CPU_SET stays within the zeroed set.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus.iter().filter(|&&c| c < libc::CPU_SETSIZE as usize) {
            libc::CPU_SET(c, &mut set);
        }
        set
    }
}

/// Confines the calling thread to `cpus`.
pub(crate) fn set_affinity(cpus: &[usize]) -> std::io::Result<()> {
    let set = cpu_set_of(cpus);
    // SAFETY: a valid set for the calling thread.
    if unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confine_restores_the_callers_cpus() {
        let mine = affinity().unwrap();
        let one = vec![*mine.last().unwrap()];
        let t = Threads::new(&ThreadConfig {
            cpus: Some(one.clone()),
            ..ThreadConfig::default()
        })
        .unwrap();
        assert_eq!(t.cpus(), &one[..]);
        assert_eq!(affinity().unwrap(), mine);
        let inside = t.confine(|| affinity().unwrap());
        assert_eq!(inside, one);
        assert_eq!(affinity().unwrap(), mine);
        let spawned = t
            .spawn("keel-test".into(), || affinity().unwrap())
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(spawned, one);
        assert!(
            Threads::new(&ThreadConfig {
                cpus: Some(Vec::new()),
                ..ThreadConfig::default()
            })
            .is_err()
        );
    }
}
