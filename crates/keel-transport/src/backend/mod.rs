//! Backends execute steps: one hop of one chunk between two sides.
//!
//! The executor (`exec`) plans each transfer as a chain of hops through
//! staging memory and hands every hop of every chunk to the backend that
//! owns the resource it uses. Each backend keeps its own priority queue and
//! threads. The GPU backend (`cuda`: copy engines and kernels, one thread
//! per GPU) and the RDMA backend plug in here with their own [`Side`]
//! variants.

pub(crate) mod copy;
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(not(feature = "cuda"))]
#[path = "cuda_off.rs"]
pub(crate) mod cuda;
pub(crate) mod file;
pub(crate) mod loopback;
pub(crate) mod rdma;

use std::sync::Arc;
use std::time::Instant;

use crate::Result;
use crate::batch::Priority;
use crate::loc::Shape;
use crate::metrics::Meter;
use crate::region::RemoteRegion;
use file::FileInner;

/// One end of a step, as extents in the order of the logical stream.
pub(crate) enum Side {
    /// Host addresses `(addr, len)` in this process.
    Mem(Vec<(usize, usize)>),
    /// A source of copies of one byte.
    Fill(u8),
    /// File offsets `(offset, len)`.
    File(Arc<FileInner>, Vec<(u64, u64)>),
    /// Offsets `(offset, len)` within a peer's region.
    Remote(RemoteRegion, Vec<(u64, u64)>),
    /// Logical bytes of a device region (see [`DevSide`]).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Device(DevSide),
}

/// Logical bytes `[start, start + len)` of a device location. Kept as the
/// location's shape rather than extents: the GPU backend hands page lists
/// to its kernels instead of expanding them.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct DevSide {
    pub breaks: Arc<[u64]>,
    pub gpu: u32,
    /// Device address of the region handle.
    pub base: u64,
    pub shape: Arc<Shape>,
    pub start: u64,
    pub len: u64,
    /// Index of the operation the bytes are moved for.
    pub op: u32,
    /// The batch's GPU tracking for `gpu_state` and `enqueue_wait`.
    pub batch: Arc<cuda::BatchGpu>,
    /// The GPU position the access waits for (`gpu_after`).
    pub after: Arc<cuda::GpuGate>,
}

impl DevSide {
    /// Device addresses `(addr, len)` of the bytes, in stream order.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn extents(&self) -> Vec<(u64, u64)> {
        self.shape
            .extents(self.start, self.len)
            .into_iter()
            .map(|(o, l)| (self.base + o, l))
            .collect()
    }
}

/// Decides, when a step is dequeued, whether it still runs.
pub(crate) trait Gate: Send + Sync {
    fn admit(&self) -> Result<()>;
    fn registration(&self, _address: u64) -> Option<&rdma::Reg> {
        None
    }
    /// A local QP fence alone cannot attest to completion at a remote target.
    fn unconfirmed_write(&self) {}
    /// Retire the resource of an unconfirmed one-sided transfer.
    fn quarantine(&self, _address: u64) {}
}

/// One unit of work for a backend. `done` runs exactly once, after the
/// backend no longer touches either side.
pub(crate) struct Step {
    pub src: Side,
    pub dst: Side,
    pub len: u64,
    pub prio: Priority,
    /// NUMA node where the step is best executed.
    pub numa: Option<u16>,
    pub gate: Arc<dyn Gate>,
    pub done: Box<dyn FnOnce(Result<()>) + Send>,
    /// When the step was made; its queueing time starts here.
    pub made: Instant,
    /// Since when a bandwidth limit holds it back (see `qos`).
    pub held: Option<Instant>,
    /// The meter of the resource running it, and when it started.
    run: Option<(Arc<Meter>, Instant)>,
}

impl Step {
    pub fn new(
        src: Side,
        dst: Side,
        len: u64,
        prio: Priority,
        numa: Option<u16>,
        gate: Arc<dyn Gate>,
        done: Box<dyn FnOnce(Result<()>) + Send>,
    ) -> Step {
        Step {
            src,
            dst,
            len,
            prio,
            numa,
            gate,
            done,
            made: Instant::now(),
            held: None,
            run: None,
        }
    }

    /// The backend begins running the step on the resource of `meter`.
    pub fn start(&mut self, meter: &Arc<Meter>) {
        let t = meter.start(self.prio, self.len, self.made);
        self.run = Some((meter.clone(), t));
    }

    pub fn finish(mut self, r: Result<()>) {
        if let Some((m, t)) = self.run.take() {
            m.end(t, self.len, self.prio, r.is_ok());
        }
        // The step lets go of its memory before reporting, so whoever learns
        // of the completion holds the last references.
        let Step {
            src,
            dst,
            gate,
            done,
            ..
        } = self;
        drop((src, dst, gate));
        done(r)
    }
}

/// A queue-owning executor of steps.
pub(crate) trait Backend: Send + Sync {
    fn submit(&self, step: Step);

    /// Queues several steps; backends with a shared queue take its lock once
    /// and wake as many threads as there is new work.
    fn submit_many(&self, steps: Vec<Step>) {
        for s in steps {
            self.submit(s);
        }
    }
}

// Host addresses can be shared across submissions and loopback fabrics.
// Large copies need contiguous memcpy runs. Small copies share the coarse
// locks and exclude writers at finer granularity, so adjacent pages can run
// concurrently. Always take the coarse pair first, in ascending index order.
const LARGE: usize = 2 << 20;
const SMALL: usize = 64 << 10;
type Locks = [parking_lot::RwLock<()>; 4096];
static COARSE: Locks = [const { parking_lot::RwLock::new(()) }; 4096];
static FINE: Locks = [const { parking_lot::RwLock::new(()) }; 4096];

fn with_pair(
    locks: &Locks,
    src: usize,
    dst: usize,
    size: usize,
    exclusive: bool,
    f: impl FnOnce(),
) {
    let read = (src / size) % locks.len();
    let write = (dst / size) % locks.len();
    let _first = (read < write).then(|| locks[read].read());
    let _dst = exclusive.then(|| locks[write].write());
    let _shared = (!exclusive).then(|| locks[write].read());
    let _last = (read > write).then(|| locks[read].read());
    f();
}

fn with_host_access(src: usize, dst: usize, len: usize, f: impl FnOnce(usize)) -> usize {
    if len > LARGE {
        return with_large_access(src, dst, len, f);
    }
    let size = if len <= SMALL { SMALL } else { LARGE };
    let n = len.min(size - src % size).min(size - dst % size);
    with_pair(&COARSE, src, dst, LARGE, size == LARGE, || {
        if size == SMALL {
            with_pair(&FINE, src, dst, SMALL, true, || f(n));
        } else {
            f(n);
        }
    });
    n
}

// Keep multi-megabyte copies contiguous for the libc streaming path.
// Each side covers at most four stripes, including a partial first stripe.
fn with_large_access(src: usize, dst: usize, len: usize, f: impl FnOnce(usize)) -> usize {
    let n = len.min(4 * LARGE - (src % LARGE).max(dst % LARGE));
    let mut keys = [(usize::MAX, false); 8];
    let mut used = 0;
    for (addr, write) in [(src, false), (dst, true)] {
        for block in addr / LARGE..=(addr + n - 1) / LARGE {
            // An exclusive request sorts before a read of the same stripe.
            keys[used] = (block % COARSE.len(), !write);
            used += 1;
        }
    }
    keys[..used].sort_unstable();
    let mut previous = usize::MAX;
    let _guards = keys.map(|(index, read)| {
        if index == usize::MAX || index == previous {
            return None;
        }
        previous = index;
        Some((
            read.then(|| COARSE[index].read()),
            (!read).then(|| COARSE[index].write()),
        ))
    });
    f(n);
    n
}

/// Copies between two host extent lists of equal total length.
///
/// # Safety
/// Every extent must be mapped memory; sources readable, destinations
/// writable. Aliases through other mappings and access outside the CPU
/// copy pool require ordering by the caller.
pub(crate) unsafe fn copy_extents(src: &[(usize, usize)], dst: &[(usize, usize)]) {
    let (mut i, mut j, mut si, mut dj) = (0, 0, 0, 0);
    while i < src.len() && j < dst.len() {
        let (a, b) = (src[i].0 + si, dst[j].0 + dj);
        let len = (src[i].1 - si).min(dst[j].1 - dj);
        let n = with_host_access(a, b, len, |n| {
            // SAFETY: the caller keeps both extents mapped and the destination is exclusive.
            unsafe { std::ptr::copy(a as *const u8, b as *mut u8, n) };
        });
        si += n;
        dj += n;
        if si == src[i].1 {
            i += 1;
            si = 0;
        }
        if dj == dst[j].1 {
            j += 1;
            dj = 0;
        }
    }
}

/// Fills host extents with `byte`.
///
/// # Safety
/// Every extent must be mapped writable memory. External access must
/// be ordered by the caller.
pub(crate) unsafe fn fill_extents(dst: &[(usize, usize)], byte: u8) {
    for &(a, l) in dst {
        let mut offset = 0;
        while offset < l {
            let addr = a + offset;
            offset += with_host_access(addr, addr, l - offset, |n| {
                // SAFETY: the caller keeps the extent mapped and the destination is exclusive.
                unsafe { std::ptr::write_bytes(addr as *mut u8, byte, n) };
            });
        }
    }
}

/// Cuts two extent lists of equal total length at the union of their
/// boundaries: `(a address, b address, length)` pieces, each contiguous on
/// both sides, in stream order.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn pieces(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64, u64)> {
    mapped_pieces(a, b, |&extent| extent, 0)
}

/// Translate addresses while pairing extents so network steps need no
/// intermediate host-address or remote-address lists.
fn mapped_pieces<A>(
    a: &[A],
    b: &[(u64, u64)],
    local: impl Fn(&A) -> (u64, u64),
    remote_base: u64,
) -> Vec<(u64, u64, u64)> {
    let mut out = Vec::with_capacity(a.len().max(b.len()));
    let (mut i, mut j, mut ai, mut bj) = (0, 0, 0, 0);
    // Matching KV layouts often have identical boundaries across the entire chunk.
    if a.len() == b.len() {
        for (x, &(offset, n)) in a.iter().zip(b) {
            let (addr, len) = local(x);
            if len != n {
                break;
            }
            if n > 0 {
                out.push((addr, remote_base + offset, n));
            }
            i += 1;
        }
        j = i;
    }
    while i < a.len() && j < b.len() {
        let (addr, len) = local(&a[i]);
        let n = (len - ai).min(b[j].1 - bj);
        if n > 0 {
            out.push((addr + ai, remote_base + b[j].0 + bj, n));
        }
        ai += n;
        bj += n;
        if ai == len {
            i += 1;
            ai = 0;
        }
        if bj == b[j].1 {
            j += 1;
            bj = 0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn paired_pages_can_diverge_after_a_matching_prefix() {
        let a = [(20usize, 4usize), (32, 0), (16, 3), (8, 5)];
        let b = [(28, 4), (0, 0), (4, 6), (18, 2)];
        let got = super::mapped_pieces(&a, &b, |&(p, n)| (p as u64, n as u64), 100);
        assert_eq!(got, [(20, 128, 4), (16, 104, 3), (8, 107, 3), (11, 118, 2)]);
    }

    #[test]
    fn pieces_follow_both_boundaries() {
        let a = [(100, 10), (200, 5), (300, 0), (400, 7)];
        let b = [(0, 4), (50, 18)];
        assert_eq!(
            super::pieces(&a, &b),
            vec![(100, 0, 4), (104, 50, 6), (200, 56, 5), (400, 61, 7)]
        );
        assert!(super::pieces(&[], &b).is_empty());
    }
}
