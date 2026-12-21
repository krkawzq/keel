//! Counters of the fabric, reported by [`Fabric::metrics`](crate::Fabric::metrics),
//! and the per-path meters behind [`Fabric::path_estimates`](crate::Fabric::path_estimates).
//!
//! Every resource that runs steps has a [`Meter`] per path class it serves
//! (a NUMA node's copy threads, a block device's rings, a GPU per
//! direction, a rail per direction). A step is started on the meter when
//! its backend begins running it and ends when it completes, which yields:
//!
//! - per path and priority: bytes, steps, time spent queued, failures;
//! - per meter: time with at least one step running (utilization);
//! - bandwidth: bytes of large steps over the time large steps were
//!   running, so it is the resource's aggregate throughput while busy
//!   (every thread, ring or request in flight together). Busy time is cut
//!   into windows of about [`WINDOW`]; each step's bytes are spread evenly
//!   over its running time, so a step spanning windows counts in each for
//!   its part, and a window is measured once no running step overlaps it
//!   (a tail shorter than a window joins the one before). Windows are
//!   averaged with weights growing with their length, the first few
//!   evenly;
//! - latency: the running time of small steps, i.e. the fixed cost of one
//!   request on the path.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::batch::Priority;

macro_rules! counters {
    ($($field:ident => $name:literal),* $(,)?) => {
        #[derive(Default)]
        pub(crate) struct Metrics {
            $(pub $field: AtomicU64,)*
            pub paths: Paths,
        }

        impl Metrics {
            pub fn snapshot(&self) -> Vec<(String, f64)> {
                let mut out = vec![$(($name.to_string(), self.$field.load(Ordering::Relaxed) as f64),)*];
                self.paths.snapshot(&mut out);
                out
            }
        }
    };
}

counters! {
    batches => "batches",
    batches_failed => "batches.not_ok",
    transfers_failed => "transfers.failed",
    copy_bytes => "copy.bytes",
    copy_steps => "copy.steps",
    file_read_bytes => "file.read.bytes",
    file_write_bytes => "file.write.bytes",
    file_steps => "file.steps",
    ring_retired => "file.rings_retired",
    quarantined_slots => "staging.quarantined_slots",
    quarantined_regions => "regions.quarantined",
    dma_unconfirmed => "net.dma_unconfirmed",
    broken_rails => "net.rails_retired",
    loopback_bytes => "loopback.bytes",
    remote_copies => "loopback.remote_copies",
    notifications_sent => "notifications.sent",
    notifications_received => "notifications.received",
    staging_waits => "staging.waits",
    net_read_bytes => "net.read.bytes",
    net_write_bytes => "net.write.bytes",
    net_requests => "net.requests",
    net_failures => "net.failures",
    net_register_failed => "net.register_failed",
    control_requests => "control.requests",
    control_rejected => "control.rejected",
    control_bytes => "control.queued_bytes",
    notifications_rejected => "notifications.rejected",
    forced_disconnects => "control.forced_disconnects",
    cuda_h2d_bytes => "cuda.h2d.bytes",
    cuda_d2h_bytes => "cuda.d2h.bytes",
    cuda_d2d_bytes => "cuda.d2d.bytes",
    cuda_steps => "cuda.steps",
    cuda_calls => "cuda.calls",
    cuda_engine_batches => "cuda.engine_batches",
    cuda_paired_calls => "cuda.paired_calls",
    cuda_rebuilds => "cuda.pipeline_rebuilds",
}

impl Metrics {
    /// Failure to prove DMA retirement outlives the individual ticket.
    pub(crate) fn mark_dma_unconfirmed(&self) {
        self.dma_unconfirmed.store(1, Ordering::Release);
    }

    pub(crate) fn dma_unconfirmed(&self) -> bool {
        self.dma_unconfirmed.load(Ordering::Acquire) != 0
    }

    /// Direct reads keep resource identities and per-path strings out of
    /// the periodic service export. Fabric::metrics provides the full view.
    pub fn observe(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        macro_rules! report {
            ($($field:ident),* $(,)?) => {
                $(out.counter(concat!("transport_", stringify!($field), "_total"),
                    self.$field.load(Ordering::Relaxed));)*
            };
        }
        report!(
            batches,
            batches_failed,
            transfers_failed,
            copy_bytes,
            file_read_bytes,
            file_write_bytes,
            ring_retired,
            quarantined_slots,
            quarantined_regions,
            dma_unconfirmed,
            broken_rails,
            loopback_bytes,
            remote_copies,
            notifications_sent,
            notifications_received,
            staging_waits,
            net_read_bytes,
            net_write_bytes,
            net_requests,
            net_failures,
            net_register_failed,
            control_requests,
            control_rejected,
            notifications_rejected,
            forced_disconnects,
            cuda_h2d_bytes,
            cuda_d2h_bytes,
            cuda_d2d_bytes,
            cuda_steps,
            cuda_calls,
            cuda_engine_batches,
            cuda_paired_calls,
            cuda_rebuilds,
        );
        out.gauge(
            "transport_control_queued_bytes",
            self.control_bytes.load(Ordering::Relaxed) as f64,
        );
        true
    }
}

pub(crate) fn add(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Ordering::Relaxed);
}

/// Steps at most this long measure latency.
pub(crate) const SMALL_STEP: u64 = 64 << 10;
/// Steps at least this long measure bandwidth.
pub(crate) const LARGE_STEP: u64 = 256 << 10;
/// Bandwidth measurement window while large steps keep a resource busy.
pub(crate) const WINDOW: Duration = Duration::from_millis(10);
/// Window length at which a bandwidth sample weighs a quarter of the average.
const WINDOW_TAU: Duration = Duration::from_millis(40);
/// Weight of one latency sample.
const LATENCY_ALPHA: f64 = 0.1;

/// Kind of path a step takes on one resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PathKind {
    /// CPU copy (or fill) between host memory, including loopback peers.
    HostCopy,
    /// Host memory to GPU memory.
    H2D,
    /// GPU memory to host memory.
    D2H,
    /// GPU memory to GPU memory on the same GPU.
    D2D,
    /// GPU memory to another GPU's memory over peer access.
    P2P,
    FileRead,
    FileWrite,
    /// One-sided RDMA read from a network peer.
    NetRead,
    /// One-sided RDMA write to a network peer.
    NetWrite,
}

impl PathKind {
    pub fn name(self) -> &'static str {
        match self {
            PathKind::HostCopy => "host_copy",
            PathKind::H2D => "h2d",
            PathKind::D2H => "d2h",
            PathKind::D2D => "d2d",
            PathKind::P2P => "p2p",
            PathKind::FileRead => "file_read",
            PathKind::FileWrite => "file_write",
            PathKind::NetRead => "net_read",
            PathKind::NetWrite => "net_write",
        }
    }
}

/// Measured bandwidth and latency of one path class on one resource.
#[derive(Clone, Debug, PartialEq)]
pub struct PathEstimate {
    pub path: PathKind,
    /// The resource: `numa<n>` (copy threads of a node), `blk<major>:<minor>`
    /// (a block device), `gpu<n>`, `gpu<a>->gpu<b>` (peer copies run by GPU
    /// `a` or `b`), or a NIC name (a rail).
    pub resource: String,
    /// Bytes per second the resource moves while busy with large steps (all
    /// its threads, rings or requests together); `None` before any.
    pub bandwidth: Option<f64>,
    /// Time one small step takes once running; `None` before any.
    pub latency: Option<Duration>,
    /// Measurement windows behind `bandwidth`.
    pub bandwidth_samples: u64,
    /// Small steps behind `latency`.
    pub latency_samples: u64,
}

fn prio_name(i: usize) -> &'static str {
    ["expedited", "normal", "background"][i]
}

#[derive(Default)]
struct PrioCounts {
    bytes: AtomicU64,
    steps: AtomicU64,
    queued_ns: AtomicU64,
    failed: AtomicU64,
}

#[derive(Default)]
struct Ema {
    value: f64,
    n: u64,
}

impl Ema {
    fn add(&mut self, x: f64, alpha: f64) {
        self.value = if self.n == 0 {
            x
        } else {
            self.value + alpha * (x - self.value)
        };
        self.n += 1;
    }
}

/// Part of a busy period of large steps; the last one is open while large
/// steps run.
struct Window {
    start: Instant,
    end: Option<Instant>,
    bytes: f64,
}

#[derive(Default)]
struct MeterState {
    /// Steps running, and since when at least one has been.
    running: u32,
    busy_since: Option<Instant>,
    busy: Duration,
    /// Start times of the large steps running.
    large: BTreeMap<Instant, u32>,
    /// Windows not yet measured, oldest first.
    windows: VecDeque<Window>,
    bandwidth: Ema,
    latency: Ema,
}

impl MeterState {
    /// Spreads `len` bytes of a step that ran over `[s, e]` across the
    /// windows by overlap.
    fn credit(&mut self, len: f64, s: Instant, e: Instant) {
        let total = e.saturating_duration_since(s).as_secs_f64();
        if total <= 0.0 {
            if let Some(w) = self.windows.back_mut() {
                w.bytes += len;
            }
            return;
        }
        for w in &mut self.windows {
            let (lo, hi) = (w.start.max(s), w.end.unwrap_or(e).min(e));
            if hi > lo {
                w.bytes += len * (hi - lo).as_secs_f64() / total;
            }
        }
    }

    /// Closes the open window at `now` when it is long enough or no large
    /// step runs any more (a short tail joins the window before it), then
    /// measures the windows no running step overlaps.
    fn roll(&mut self, now: Instant) {
        let Some(open) = self.windows.back() else {
            return;
        };
        let age = now.saturating_duration_since(open.start);
        if open.end.is_none() && (self.large.is_empty() || age >= WINDOW) {
            if self.large.is_empty() && age < WINDOW && self.windows.len() >= 2 {
                let tail = self.windows.pop_back().expect("open window");
                let prev = self.windows.back_mut().expect("two windows");
                prev.end = Some(now);
                prev.bytes += tail.bytes;
            } else {
                self.windows.back_mut().expect("open window").end = Some(now);
            }
            if !self.large.is_empty() {
                self.windows.push_back(Window {
                    start: now,
                    end: None,
                    bytes: 0.0,
                });
            }
        }
        // While busy, the newest closed window stays open to a short tail
        // at the end of the busy period.
        let keep = if self.large.is_empty() { 0 } else { 2 };
        let horizon = self.large.keys().next().copied();
        while self.windows.len() > keep
            && let Some(w) = self.windows.front()
        {
            let Some(end) = w.end else { break };
            if horizon.is_some_and(|h| h < end) {
                break;
            }
            let dt = end.saturating_duration_since(w.start).as_secs_f64();
            if w.bytes > 0.0 && dt > 0.0 {
                // The first samples are averaged evenly, so one slow start
                // (setup inside the first steps) does not linger.
                let n = (self.bandwidth.n + 1) as f64;
                let alpha = (dt / WINDOW_TAU.as_secs_f64()).clamp(0.1, 0.5).max(1.0 / n);
                self.bandwidth.add(w.bytes / dt, alpha);
            }
            self.windows.pop_front();
        }
    }
}

/// Measurements of one path class on one resource.
pub(crate) struct Meter {
    path: PathKind,
    resource: String,
    by_prio: [PrioCounts; 3],
    st: Mutex<MeterState>,
}

impl Meter {
    /// A step of `len` bytes made at `made` starts running now; returns the
    /// start time to hand back to [`end`](Self::end).
    pub fn start(&self, prio: Priority, len: u64, made: Instant) -> Instant {
        self.start_at(prio, len, made, Instant::now())
    }

    fn start_at(&self, prio: Priority, len: u64, made: Instant, now: Instant) -> Instant {
        add(
            &self.by_prio[prio.index()].queued_ns,
            now.saturating_duration_since(made).as_nanos() as u64,
        );
        let mut st = self.st.lock();
        if st.running == 0 {
            st.busy_since = Some(now);
        }
        st.running += 1;
        if len >= LARGE_STEP {
            if st.large.is_empty() {
                st.windows.push_back(Window {
                    start: now,
                    end: None,
                    bytes: 0.0,
                });
            }
            *st.large.entry(now).or_default() += 1;
        }
        now
    }

    /// A step started at `started` finished.
    pub fn end(&self, started: Instant, len: u64, prio: Priority, ok: bool) {
        self.end_at(started, len, prio, ok, Instant::now())
    }

    fn end_at(&self, started: Instant, len: u64, prio: Priority, ok: bool, now: Instant) {
        let c = &self.by_prio[prio.index()];
        add(&c.steps, 1);
        add(
            if ok { &c.bytes } else { &c.failed },
            if ok { len } else { 1 },
        );
        let mut st = self.st.lock();
        st.running -= 1;
        if st.running == 0
            && let Some(since) = st.busy_since.take()
        {
            st.busy += now.saturating_duration_since(since);
        }
        if len >= LARGE_STEP {
            if let Some(n) = st.large.get_mut(&started) {
                *n -= 1;
                if *n == 0 {
                    st.large.remove(&started);
                }
            }
            if ok {
                st.credit(len as f64, started, now);
            }
            st.roll(now);
        } else if len <= SMALL_STEP && ok {
            st.latency.add(
                now.saturating_duration_since(started).as_secs_f64(),
                LATENCY_ALPHA,
            );
        }
    }

    fn busy(&self, now: Instant) -> Duration {
        let st = self.st.lock();
        st.busy
            + st.busy_since
                .map_or(Duration::ZERO, |s| now.saturating_duration_since(s))
    }

    fn estimate(&self) -> Option<PathEstimate> {
        let st = self.st.lock();
        if st.bandwidth.n == 0 && st.latency.n == 0 {
            return None;
        }
        Some(PathEstimate {
            path: self.path,
            resource: self.resource.clone(),
            bandwidth: (st.bandwidth.n > 0).then_some(st.bandwidth.value),
            latency: (st.latency.n > 0).then(|| Duration::from_secs_f64(st.latency.value)),
            bandwidth_samples: st.bandwidth.n,
            latency_samples: st.latency.n,
        })
    }
}

/// Bandwidth limiting of one resource (see `qos`).
#[derive(Default)]
pub(crate) struct QosStats {
    class: &'static str,
    resource: String,
    /// Time background work at the head of the resource's queue waited for
    /// its limit.
    pub wait_ns: AtomicU64,
    /// Bytes of background steps that had to wait.
    pub throttled_bytes: AtomicU64,
}

/// The meters and limit statistics of one fabric.
pub(crate) struct Paths {
    start: Instant,
    meters: Mutex<Vec<Arc<Meter>>>,
    qos: Mutex<Vec<Arc<QosStats>>>,
}

impl Default for Paths {
    fn default() -> Self {
        Paths {
            start: Instant::now(),
            meters: Mutex::new(Vec::new()),
            qos: Mutex::new(Vec::new()),
        }
    }
}

impl Paths {
    /// The meter of `path` on `resource`, created on first use.
    pub fn meter(&self, path: PathKind, resource: &str) -> Arc<Meter> {
        let mut meters = self.meters.lock();
        if let Some(m) = meters
            .iter()
            .find(|m| m.path == path && m.resource == resource)
        {
            return m.clone();
        }
        let m = Arc::new(Meter {
            path,
            resource: resource.to_string(),
            by_prio: Default::default(),
            st: Mutex::new(MeterState::default()),
        });
        meters.push(m.clone());
        m
    }

    /// Limit statistics of a resource; `class` is `copy`, `file`, `gpu` or
    /// `rail`.
    pub fn qos(&self, class: &'static str, resource: &str) -> Arc<QosStats> {
        let mut all = self.qos.lock();
        if let Some(q) = all
            .iter()
            .find(|q| q.class == class && q.resource == resource)
        {
            return q.clone();
        }
        let q = Arc::new(QosStats {
            class,
            resource: resource.to_string(),
            ..QosStats::default()
        });
        all.push(q.clone());
        q
    }

    pub fn estimates(&self) -> Vec<PathEstimate> {
        self.meters
            .lock()
            .iter()
            .filter_map(|m| m.estimate())
            .collect()
    }

    fn snapshot(&self, out: &mut Vec<(String, f64)>) {
        let now = Instant::now();
        let meters: Vec<Arc<Meter>> = self.meters.lock().clone();
        // Per path and priority, summed over the resources.
        let mut kinds: Vec<PathKind> = Vec::new();
        for m in &meters {
            if !kinds.contains(&m.path) {
                kinds.push(m.path);
            }
        }
        for k in kinds {
            for (i, p) in (0..3).map(|i| (i, prio_name(i))) {
                let sum = |f: fn(&PrioCounts) -> &AtomicU64| -> u64 {
                    meters
                        .iter()
                        .filter(|m| m.path == k)
                        .map(|m| f(&m.by_prio[i]).load(Ordering::Relaxed))
                        .sum()
                };
                let path = k.name();
                out.push((format!("path.{path}.{p}.bytes"), sum(|c| &c.bytes) as f64));
                out.push((format!("path.{path}.{p}.steps"), sum(|c| &c.steps) as f64));
                out.push((
                    format!("path.{path}.{p}.queue_seconds"),
                    sum(|c| &c.queued_ns) as f64 * 1e-9,
                ));
                out.push((format!("path.{path}.{p}.failed"), sum(|c| &c.failed) as f64));
            }
        }
        let alive = now.saturating_duration_since(self.start).as_secs_f64();
        for m in &meters {
            let busy = m.busy(now).as_secs_f64();
            let key = format!("resource.{}.{}", m.path.name(), m.resource);
            out.push((format!("{key}.busy_seconds"), busy));
            out.push((
                format!("{key}.utilization"),
                if alive > 0.0 { busy / alive } else { 0.0 },
            ));
        }
        for q in self.qos.lock().iter() {
            let key = format!("qos.{}.{}", q.class, q.resource);
            out.push((
                format!("{key}.wait_seconds"),
                q.wait_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            ));
            out.push((
                format!("{key}.throttled_bytes"),
                q.throttled_bytes.load(Ordering::Relaxed) as f64,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meter_measures_busy_bandwidth_and_small_step_latency() {
        let paths = Paths::default();
        let m = paths.meter(PathKind::HostCopy, "numa0");
        assert!(Arc::ptr_eq(&m, &paths.meter(PathKind::HostCopy, "numa0")));
        assert!(paths.estimates().is_empty());
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let (bg, mib) = (Priority::Background, 1u64 << 20);
        let rate = |mibs: f64, ms: f64| mibs * mib as f64 / (ms / 1e3);
        // 0–25 ms: two 1 MiB steps side by side, ending at 20 and 25 ms. The
        // window closed at 20 ms waits for the second step, and the 5 ms
        // tail joins it: 2 MiB in 25 ms.
        let a = m.start_at(bg, mib, t0, at(0));
        let b = m.start_at(bg, mib, t0, at(0));
        m.end_at(a, mib, bg, true, at(20));
        assert!(paths.estimates().is_empty());
        m.end_at(b, mib, bg, true, at(25));
        let e = &paths.estimates()[0];
        let mut want = rate(2.0, 25.0);
        assert_eq!(e.bandwidth_samples, 1);
        assert!((e.bandwidth.unwrap() / want - 1.0).abs() < 1e-9, "{e:?}");
        // 100–140 ms: a 4 MiB step beside 1 MiB steps over 100–110 and
        // 110–130 ms. Windows close at 110, 130 and 140 ms; the long step's
        // bytes spread evenly over its 40 ms (1, 2 and 1 MiB).
        let long = m.start_at(bg, 4 * mib, t0, at(100));
        let c = m.start_at(bg, mib, t0, at(100));
        m.end_at(c, mib, bg, true, at(110));
        let d = m.start_at(bg, mib, t0, at(110));
        m.end_at(d, mib, bg, true, at(130));
        assert_eq!(
            paths.estimates()[0].bandwidth_samples,
            1,
            "windows wait for the long step"
        );
        m.end_at(long, 4 * mib, bg, true, at(140));
        // Weights: max(1/n, window/40 ms within [0.1, 0.5]).
        for (r, alpha) in [
            (rate(2.0, 10.0), 0.5),
            (rate(3.0, 20.0), 0.5),
            (rate(1.0, 10.0), 0.25),
        ] {
            want += alpha * (r - want);
        }
        let e = &paths.estimates()[0];
        assert_eq!(e.bandwidth_samples, 4);
        assert!(
            (e.bandwidth.unwrap() / want - 1.0).abs() < 1e-9,
            "{e:?} against {want}"
        );
        // Small steps: latency is their running time.
        let f = m.start_at(Priority::Normal, 4096, at(200), at(200));
        let t = m.start_at(Priority::Expedited, 4096, at(200), at(201));
        m.end_at(t, 4096, Priority::Expedited, true, at(203));
        m.end_at(f, 4096, Priority::Normal, false, at(205));
        let e = &paths.estimates()[0];
        assert_eq!(e.latency, Some(Duration::from_millis(2)));
        assert_eq!(e.latency_samples, 1);
        let snap: std::collections::HashMap<String, f64> = {
            let mut v = Vec::new();
            paths.snapshot(&mut v);
            v.into_iter().collect()
        };
        assert_eq!(snap["path.host_copy.background.bytes"], (8 * mib) as f64);
        assert_eq!(snap["path.host_copy.background.steps"], 5.0);
        assert!((snap["path.host_copy.expedited.queue_seconds"] - 0.001).abs() < 1e-12);
        assert_eq!(snap["path.host_copy.normal.failed"], 1.0);
        assert_eq!(snap["path.host_copy.normal.bytes"], 0.0);
        // Busy over 0–25, 100–140 and 200–205 ms.
        assert!((snap["resource.host_copy.numa0.busy_seconds"] - 0.070).abs() < 1e-9);
    }
}
