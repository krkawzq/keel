//! Transfers: resolution and validation of their ends, path planning, and
//! the chunk pipelines that run them.
//!
//! A transfer's logical stream is cut into chunks. Each chunk first runs the
//! transfer's *head* — zero or more hops through host staging slots, ending
//! at the relay point — and then its *tails*, one step from the relay point
//! to each destination, in parallel. The relay point is
//!
//! - the source itself ([`Relay::Each`]): every destination reads the
//!   source on its own path (one destination, or paths that need no
//!   staging);
//! - the last staging slot ([`Relay::Slot`]): the source is read once into
//!   staging and written from there to every destination;
//! - a destination ([`Relay::Dst`]): the head ends at that destination and
//!   the others are copied from it (GPU fan-out over peer access).
//!
//! A chunk keeps its slots until every tail has finished. Each hop is a
//! [`Step`] queued at the backend owning its resource, so chunks of one
//! transfer run concurrently and, on staged paths, the disk, the copy
//! threads, the GPU and the network work at the same time; the slot count
//! bounds the pipeline depth.
//!
//! Failures are kept per destination: a failed head (or relay) fails the
//! whole transfer, a failed tail only its destination.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::backend::cuda::{self, GpuGate};
use crate::backend::file::FileInner;
use crate::backend::{DevSide, Gate, Side, Step};
use crate::completion::Failure;
use crate::exec::{Ctl, dispatch};
use crate::fabric::Core;
use crate::loc::{INLINE_MAX, Loc, Shape, Source, Transfer};
use crate::region::{Body, Link, Region, RegionKind, RegionRef, RemoteRegion};
use crate::staging::Slot;
use crate::{Error, Result};

/// Smallest piece a host-to-host copy is split into for parallelism.
const MIN_COPY_PIECE: u64 = 256 << 10;

/// A resolved end of a transfer. Holding the region keeps it registered
/// (and its memory mapped) while the transfer runs.
pub(crate) enum End {
    /// `pinned`: registered with the GPU driver, so GPUs reach it directly.
    Host {
        _region: Region,
        base: usize,
        numa: Option<u16>,
        pinned: bool,
        shape: Arc<Shape>,
    },
    /// Bytes carried with the request.
    Inline(Arc<[u8]>),
    Fill(u8),
    /// `rdma` permits the rail to use this local device as an endpoint.
    /// Remote peers may still target its registration when staging locally.
    Device {
        _region: Region,
        gpu: u32,
        base: u64,
        numa: Option<u16>,
        rdma: bool,
        shape: Arc<Shape>,
    },
    /// `off`: where the region handle starts in the file.
    File {
        _region: Region,
        file: Arc<FileInner>,
        off: u64,
        shape: Arc<Shape>,
    },
    Remote {
        rr: RemoteRegion,
        shape: Arc<Shape>,
    },
}

impl End {
    fn side(&self, start: u64, len: u64, x: &XferExec) -> Side {
        match self {
            End::Host { base, shape, .. } => Side::Mem(
                shape
                    .extents(start, len)
                    .into_iter()
                    .map(|(o, l)| (base + o as usize, l as usize))
                    .collect(),
            ),
            End::Inline(b) => Side::Mem(vec![(b.as_ptr() as usize + start as usize, len as usize)]),
            End::Fill(byte) => Side::Fill(*byte),
            End::Device {
                gpu,
                base,
                shape,
                _region,
                ..
            } => Side::Device(DevSide {
                breaks: _region.device_breaks(),
                gpu: *gpu,
                base: *base,
                shape: shape.clone(),
                start,
                len,
                op: x.op,
                batch: x.ctl.gpu.clone(),
                after: x.gate.clone(),
            }),
            End::File {
                file, off, shape, ..
            } => Side::File(
                file.clone(),
                shape
                    .extents(start, len)
                    .into_iter()
                    .map(|(o, l)| (o + off, l))
                    .collect(),
            ),
            End::Remote { rr, shape } => Side::Remote(rr.clone(), shape.extents(start, len)),
        }
    }

    fn check_live(&self) -> Result<()> {
        match self {
            End::Host { _region: r, .. } | End::Device { _region: r, .. } => r.check_live(),
            _ => Ok(()),
        }
    }

    fn is_device(&self) -> bool {
        matches!(self, End::Device { .. })
    }

    /// Whether GPUs copy to and from this end directly: registered host
    /// memory in few extents or in extents long enough to be worth a copy
    /// request each (see `Cuda::host_direct`).
    fn gpu_direct(&self, core: &Core) -> bool {
        let End::Host {
            pinned: true,
            shape,
            ..
        } = self
        else {
            return false;
        };
        core.cuda.host_direct(shape.len(), shape.extent_count())
    }

    /// Largest chunk the GPU side of a transfer can take in one call.
    fn gpu_chunk(&self) -> u64 {
        match self {
            End::Device { shape, .. } => cuda::max_chunk(shape.dev_unit()),
            _ => u64::MAX,
        }
    }

    fn host_numa(&self) -> Option<u16> {
        match self {
            End::Host { numa, .. } => *numa,
            _ => None,
        }
    }

    /// NUMA node the end's data lives near.
    fn numa(&self) -> Option<u16> {
        match self {
            End::Host { numa, .. } | End::Device { numa, .. } => *numa,
            End::File { file, .. } => file.numa,
            _ => None,
        }
    }

    /// An end on a network peer.
    fn net(&self) -> bool {
        matches!(self, End::Remote { rr, .. } if matches!(rr.peer.0.link, Link::Net(_)))
    }

    /// Whether every host range satisfies O_DIRECT alignment `align`.
    fn host_aligned(&self, align: u64) -> bool {
        match self {
            End::Host { base, shape, .. } => {
                let mut ok = true;
                shape.visit(0, shape.len(), |o, l| {
                    ok = (*base as u64 + o).is_multiple_of(align) && l.is_multiple_of(align);
                    ok
                });
                ok
            }
            _ => false,
        }
    }

    fn file_align(&self) -> Option<u64> {
        match self {
            End::File { file, .. } => Some(file.align as u64),
            _ => None,
        }
    }
}

/// Identity of a region's memory for overlap checks: the registration (with
/// the handle's offset) or the peer's address space. Separately exported
/// slices have different ids even when they overlap.
#[derive(PartialEq, Eq)]
enum Key<'a> {
    Local(usize),
    Remote(&'a str, RegionKind, Option<u32>),
}

fn key_of(loc: &Loc) -> (Key<'_>, u64) {
    match loc.region() {
        RegionRef::Local(r) => (Key::Local(Arc::as_ptr(&r.0.inner) as usize), r.offset()),
        RegionRef::Remote(rr) => (
            Key::Remote(rr.peer.name(), rr.desc.kind, rr.desc.gpu),
            rr.desc.addr,
        ),
    }
}

/// Sorted absolute ranges of a location.
fn ranges(shape: &Shape, shift: u64) -> Vec<(u64, u64)> {
    let mut v = shape.extents(0, shape.len());
    for e in &mut v {
        e.0 += shift;
    }
    v.sort_unstable();
    v
}

fn overlap(x: &[(u64, u64)], y: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < x.len() && j < y.len() {
        let (a0, a1, b0, b1) = (x[i].0, x[i].0 + x[i].1, y[j].0, y[j].0 + y[j].1);
        if a0 < b1 && b0 < a1 {
            return true;
        }
        if a1 <= b1 { i += 1 } else { j += 1 }
    }
    false
}

fn resolve(core: &Core, loc: &Loc) -> Result<End> {
    let shape = Arc::new(Shape::of(loc)?);
    match loc.region() {
        RegionRef::Local(r) => {
            r.check_live()?;
            let inner = r.inner();
            if inner.fabric != core.id {
                return Err(Error::invalid(format!(
                    "region {} belongs to another fabric",
                    r.id()
                )));
            }
            match &inner.body {
                Body::Host(h) => {
                    shape.check(r.len(), None)?;
                    let base = h.mem.ptr() as usize + r.offset() as usize;
                    Ok(End::Host {
                        _region: r.clone(),
                        base,
                        numa: h.numa,
                        pinned: h.pin.is_pinned(),
                        shape,
                    })
                }
                Body::Device(d) => {
                    shape.check(r.len(), None)?;
                    if !d.segments.is_empty() {
                        for (off, n) in shape.extents(0, shape.len()) {
                            let mut start = d.ptr + r.offset() + off;
                            let end = start + n;
                            for &(a, len) in &d.segments {
                                if a <= start {
                                    start = start.max(a + len);
                                }
                            }
                            if start < end {
                                return Err(Error::invalid(
                                    "transfer touches an unmapped device segment",
                                ));
                            }
                        }
                    }
                    let rdma = inner.net.is_some();
                    Ok(End::Device {
                        _region: r.clone(),
                        gpu: d.gpu,
                        base: d.ptr + r.offset(),
                        numa: d.numa,
                        rdma,
                        shape,
                    })
                }
                Body::File(f) => {
                    shape.check(r.len(), Some(f.align as u64))?;
                    Ok(End::File {
                        _region: r.clone(),
                        file: f.clone(),
                        off: r.offset(),
                        shape,
                    })
                }
            }
        }
        RegionRef::Remote(rr) if rr.peer.0.fabric != core.id => {
            Err(Error::invalid("remote region belongs to another fabric"))
        }
        RegionRef::Remote(rr) => match rr.desc.kind {
            RegionKind::Host if rr.desc.addr == 0 || loc.version.is_some() => Err(
                Error::RegistrationInvalid("guarded spans require RemoteCopy".into()),
            ),
            RegionKind::File => Err(Error::invalid(
                "a remote file region is reachable only through RemoteCopy",
            )),
            RegionKind::Device if !matches!(rr.peer.0.link, Link::Net(_)) => Err(
                Error::Unsupported("remote device regions need a network peer".into()),
            ),
            RegionKind::Device if rr.desc.addr == 0 => Err(Error::Unsupported(
                "remote device region is not registered for GPUDirect RDMA".into(),
            )),
            RegionKind::Host | RegionKind::Device => {
                if let Link::Net(c) = &rr.peer.0.link {
                    c.check(rr.desc.id)?;
                }
                shape.check(rr.desc.len, None)?;
                Ok(End::Remote {
                    rr: rr.clone(),
                    shape,
                })
            }
        },
    }
}

/// Validates and plans transfer `index` of operation `op`. `None` when it
/// moves no bytes. Validation failures fail the whole transfer.
pub(crate) fn prepare(
    core: &Arc<Core>,
    ctl: &Arc<Ctl>,
    gate: &Arc<GpuGate>,
    op: u32,
    index: u32,
    t: Transfer,
) -> Result<Option<Arc<XferExec>>> {
    if t.dsts.is_empty() {
        return Err(Error::invalid("a transfer needs at least one destination"));
    }
    let len = t.src.len();
    let src = match &t.src {
        Source::Loc(l) => resolve(core, l)?,
        Source::Inline(b) if b.len() > INLINE_MAX => {
            return Err(Error::invalid(format!(
                "inline source of {} bytes exceeds {INLINE_MAX}",
                b.len()
            )));
        }
        Source::Inline(b) => End::Inline(b.clone()),
        Source::Fill { byte, .. } => End::Fill(*byte),
    };
    let mut dsts = Vec::with_capacity(t.dsts.len());
    for (i, d) in t.dsts.iter().enumerate() {
        if d.len() != len {
            return Err(Error::invalid(format!(
                "source holds {len} bytes, destination {i} {}",
                d.len()
            )));
        }
        dsts.push(resolve(core, d)?);
    }
    // Chunks run in parallel, so overlapping ends would give undefined
    // results.
    let shape = |e: &End| match e {
        End::Host { shape, .. }
        | End::Device { shape, .. }
        | End::File { shape, .. }
        | End::Remote { shape, .. } => Some(shape.clone()),
        _ => None,
    };
    let mut locs: Vec<(&Loc, Arc<Shape>)> = Vec::new();
    if let (Source::Loc(l), Some(s)) = (&t.src, shape(&src)) {
        locs.push((l, s));
    }
    for (l, e) in t.dsts.iter().zip(&dsts) {
        locs.push((l, shape(e).expect("destinations are locations")));
    }
    for a in 0..locs.len() {
        for b in a + 1..locs.len() {
            let ((ka, sa), (kb, sb)) = (key_of(locs[a].0), key_of(locs[b].0));
            if ka != kb {
                continue;
            }
            if let (RegionRef::Remote(x), RegionRef::Remote(y)) =
                (locs[a].0.region(), locs[b].0.region())
                && (sa + x.len() <= sb || sb + y.len() <= sa)
            {
                continue;
            }
            if overlap(&ranges(&locs[a].1, sa), &ranges(&locs[b].1, sb)) {
                let what = if a == 0 && matches!(t.src, Source::Loc(_)) {
                    "the source and a destination"
                } else {
                    "two destinations"
                };
                return Err(Error::invalid(format!("{what} overlap")));
            }
        }
    }
    if len == 0 {
        return Ok(None);
    }
    let plan = plan(core, &src, &dsts, len);
    let nchunks = len.div_ceil(plan.chunk);
    let x = XferExec {
        core: core.clone(),
        ctl: ctl.clone(),
        gate: gate.clone(),
        op,
        index,
        numa: dsts
            .iter()
            .find_map(End::host_numa)
            .or(src.host_numa())
            .or_else(|| dsts.iter().chain([&src]).find_map(End::numa)),
        dead: AtomicBool::new(false),
        dst_dead: (0..dsts.len()).map(|_| AtomicBool::new(false)).collect(),
        errors: Mutex::new((None, vec![None; dsts.len()])),
        chunks: nchunks,
        next: AtomicU64::new(nchunks.min(core.limits.chunks_per_transfer as u64)),
        remaining: AtomicU64::new(nchunks.min(core.limits.chunks_per_transfer as u64)),
        report: Mutex::new(None),
        src,
        dsts,
        plan,
        len,
    };
    // GPU steps per chunk, which `enqueue_wait` waits to see enqueued (a
    // network step on GPU memory counts once it has finished).
    ctl.gpu.expect(op, nchunks * x.gpu_steps_per_chunk());
    Ok(Some(Arc::new(x)))
}

/// Where a chunk's tails start (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Relay {
    Each,
    Slot,
    Dst(usize),
}

pub(crate) struct Plan {
    /// NUMA preference of each staging slot of the head.
    pub head: Vec<Option<u16>>,
    pub relay: Relay,
    pub chunk: u64,
}

/// Chunk of a host-to-host copy: split for the copy threads.
fn copy_chunk(core: &Core, len: u64) -> u64 {
    let lo = MIN_COPY_PIECE.min(core.chunk);
    (len / core.copy.threads().max(1) as u64).clamp(lo, core.chunk)
}

/// The staging hops and chunk size of a path from `src` to one destination.
///
/// | ends | hops |
/// | --- | --- |
/// | inline or fill → host | direct (CPU) |
/// | fill → GPU | direct (memset) |
/// | inline or fill → anything else | through a staging slot |
/// | GPU ↔ GPU, same GPU or peer access | direct (kernels, a GPU staging chunk for pages ↔ pages) |
/// | GPU ↔ GPU otherwise | through host staging |
/// | GPU ↔ registered host, long extents | direct (copy engine and kernel) |
/// | GPU ↔ other host, file, loopback peer | through host staging |
/// | host ↔ host or loopback peer | direct copy, split for parallelism |
/// | remote → remote | read into a bounded local slot, then write to the peer |
/// | file ↔ aligned host | direct I/O into the host memory |
/// | file ↔ unaligned host, file ↔ file, file ↔ remote | through staging |
/// | network peer ↔ host, network peer ↔ RDMA-registered GPU | one-sided, chunks striped over the rails |
/// | network peer ↔ other GPU | through host staging near the GPU |
fn route(core: &Core, src: &End, dst: &End, len: u64) -> (Vec<Option<u16>>, u64) {
    let chunk = core.chunk;
    if matches!((src, dst), (End::Remote { .. }, End::Remote { .. })) {
        // Both one-sided operations require a local registration. The batch
        // owns the relay slot until every fanout write has completed.
        return (vec![None], chunk);
    }
    let gpu_chunk = chunk.min(src.gpu_chunk()).min(dst.gpu_chunk());
    if matches!(src, End::Inline(_) | End::Fill(_)) {
        return match (src, dst) {
            (_, End::Host { .. }) => (Vec::new(), copy_chunk(core, len)),
            (End::Fill(_), End::Device { .. }) => (Vec::new(), gpu_chunk),
            _ => (vec![dst.numa()], gpu_chunk),
        };
    }
    if src.net() || dst.net() {
        let lo = MIN_COPY_PIECE.min(chunk);
        let striped = (len / (2 * core.rails() as u64)).clamp(lo, chunk);
        return match (src, dst) {
            (
                End::Device {
                    rdma: false, numa, ..
                },
                _,
            )
            | (
                _,
                End::Device {
                    rdma: false, numa, ..
                },
            ) => (vec![*numa], gpu_chunk),
            (End::File { file, .. }, _) | (_, End::File { file, .. }) => (vec![file.numa], chunk),
            _ => (Vec::new(), striped),
        };
    }
    match (src, dst) {
        (
            End::Device {
                gpu: a, numa: na, ..
            },
            End::Device {
                gpu: b, numa: nb, ..
            },
        ) => {
            if core.cuda.route(*a, *b).is_some() {
                (Vec::new(), gpu_chunk)
            } else {
                (vec![nb.or(*na)], gpu_chunk)
            }
        }
        (End::Device { numa, .. }, other) | (other, End::Device { numa, .. }) => match other {
            _ if other.gpu_direct(core) => (Vec::new(), gpu_chunk),
            End::File { file, .. } => (vec![file.numa.or(*numa)], gpu_chunk),
            _ => (vec![numa.or(other.host_numa())], gpu_chunk),
        },
        (End::File { file, .. }, End::File { .. })
        | (End::File { file, .. }, End::Remote { .. })
        | (End::Remote { .. }, End::File { file, .. }) => (vec![file.numa], chunk),
        (End::File { file, .. }, host @ End::Host { .. })
        | (host @ End::Host { .. }, End::File { file, .. }) => {
            if host.host_aligned(file.align as u64) {
                (Vec::new(), chunk)
            } else {
                (vec![file.numa.or(host.host_numa())], chunk)
            }
        }
        _ => (Vec::new(), copy_chunk(core, len)),
    }
}

/// The destination GPU fan-out relays through, when one should: a host or
/// remote source to several GPUs (all destinations GPU memory) reaches one GPU
/// once and the others over peer access, by `CudaConfig::fanout` (see
/// `Cuda::fanout_relay`).
fn gpu_relay(core: &Core, src: &End, dsts: &[End]) -> Option<usize> {
    #[cfg(test)]
    if tests::FORCE_RELAY.with(|f| f.get()) && dsts.len() > 1 {
        return Some(0);
    }
    if dsts.len() < 2 || !matches!(src, End::Host { .. } | End::Remote { .. }) {
        return None;
    }
    let gpus: Vec<(u32, Option<u16>)> = dsts
        .iter()
        .map(|d| match d {
            End::Device { gpu, numa, .. } => Some((*gpu, *numa)),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let pinned_span = match src {
        End::Host {
            pinned: true,
            shape,
            ..
        } if shape.is_span()
            && dsts
                .iter()
                .all(|d| matches!(d, End::Device { shape, .. } if shape.is_span())) =>
        {
            Some(shape.len())
        }
        _ => None,
    };
    core.cuda.fanout_relay(src.numa(), &gpus, pinned_span)
}

/// Plans a transfer from `src` to `dsts`.
///
/// | destinations | relay point |
/// | --- | --- |
/// | one | the source, or the last staging slot of its path |
/// | several, some path through staging | the last staging slot: read once, write to each |
/// | several GPUs relaying (see [`gpu_relay`]) | that GPU |
/// | several, no staging | the source: one independent path each |
fn plan(core: &Core, src: &End, dsts: &[End], len: u64) -> Plan {
    let routes: Vec<(Vec<Option<u16>>, u64)> =
        dsts.iter().map(|d| route(core, src, d, len)).collect();
    let mut chunk = routes.iter().map(|r| r.1).min().unwrap_or(core.chunk);
    let relay_dst = if dsts.len() > 1 {
        gpu_relay(core, src, dsts)
    } else {
        None
    };
    if let Some(r) = relay_dst {
        // Tails copy from the relay destination: each such copy names pages
        // of both destinations in one call.
        for (_, d) in dsts.iter().enumerate().filter(|&(i, _)| i != r) {
            chunk = chunk.min(route(core, &dsts[r], d, len).1);
        }
    }
    // Chunk edges must stay on every file's alignment.
    for a in dsts.iter().chain([src]).filter_map(End::file_align) {
        chunk = (chunk / a * a).max(a);
    }
    let (head, relay) = if dsts.len() == 1 {
        let head = routes[0].0.clone();
        let relay = if head.is_empty() {
            Relay::Each
        } else {
            Relay::Slot
        };
        (head, relay)
    } else if let Some(r) = relay_dst {
        (routes[r].0.clone(), Relay::Dst(r))
    } else if let Some(numa) = routes.iter().find_map(|r| r.0.first().copied()) {
        (vec![src.numa().or(numa)], Relay::Slot)
    } else {
        (Vec::new(), Relay::Each)
    };
    Plan { head, relay, chunk }
}

type Report = Box<dyn FnOnce(Vec<Failure>) + Send>;

/// A planned transfer, then in flight.
pub(crate) struct XferExec {
    core: Arc<Core>,
    ctl: Arc<Ctl>,
    /// GPU position device steps wait for.
    gate: Arc<GpuGate>,
    op: u32,
    index: u32,
    src: End,
    dsts: Vec<End>,
    plan: Plan,
    len: u64,
    /// NUMA hint of steps that touch no staging slot.
    numa: Option<u16>,
    /// The whole transfer failed.
    dead: AtomicBool,
    dst_dead: Vec<AtomicBool>,
    /// First whole-transfer error, first error per destination.
    errors: Mutex<(Option<Error>, Vec<Option<Error>>)>,
    chunks: u64,
    next: AtomicU64,
    /// Outstanding positions in the sliding window, including any refill.
    remaining: AtomicU64,
    report: Mutex<Option<Report>>,
}

impl Gate for XferExec {
    fn registration(&self, address: u64) -> Option<&crate::backend::rdma::Reg> {
        self.dsts.iter().chain([&self.src]).find_map(|end| {
            let (base, region) = match end {
                End::Host { base, _region, .. } => (*base as u64, _region),
                End::Device { base, _region, .. } => (*base, _region),
                _ => return None,
            };
            if address.checked_sub(base)? >= region.len() {
                return None;
            }
            region.inner().net.as_ref()
        })
    }

    fn unconfirmed_write(&self) {
        self.ctl.dma_unconfirmed.store(true, Ordering::Release);
    }

    fn quarantine(&self, address: u64) {
        self.ctl.dma_unconfirmed.store(true, Ordering::Release);
        if self.core.staging.quarantine(address as usize) {
            return;
        }
        for end in self.dsts.iter().chain([&self.src]) {
            if let End::Host { _region: r, .. } | End::Device { _region: r, .. } = end {
                let base = match r.info() {
                    crate::RegionInfo::Host { addr, .. }
                    | crate::RegionInfo::Device { addr, .. } => addr,
                    _ => continue,
                };
                if address.checked_sub(base).is_some_and(|n| n < r.len()) && r.quarantine() {
                    crate::metrics::add(&self.core.metrics.quarantined_regions, 1);
                }
            }
        }
    }

    /// Steps every destination needs: refused once nothing can succeed.
    fn admit(&self) -> Result<()> {
        if self.dead.load(Ordering::Acquire)
            || self.dst_dead.iter().all(|d| d.load(Ordering::Acquire))
        {
            // Not recorded: an error is already held.
            return Err(Error::Cancelled);
        }
        self.src.check_live()?;
        if self.dsts.len() == 1 {
            self.dsts[0].check_live()?;
        } else if let Relay::Dst(i) = self.plan.relay {
            self.dsts[i].check_live()?;
        }
        self.ctl.admit()
    }
}

/// Gate of a tail step: only its destination's state matters.
struct TailGate {
    x: Arc<XferExec>,
    dst: usize,
}

impl Gate for TailGate {
    fn registration(&self, address: u64) -> Option<&crate::backend::rdma::Reg> {
        self.x.registration(address)
    }

    fn unconfirmed_write(&self) {
        self.x.unconfirmed_write();
    }

    fn quarantine(&self, address: u64) {
        self.x.quarantine(address);
    }

    fn admit(&self) -> Result<()> {
        if self.x.dead.load(Ordering::Acquire) || self.x.dst_dead[self.dst].load(Ordering::Acquire)
        {
            return Err(Error::Cancelled);
        }
        match self.x.plan.relay {
            Relay::Each => self.x.src.check_live()?,
            Relay::Dst(i) => self.x.dsts[i].check_live()?,
            Relay::Slot => {}
        }
        self.x.dsts[self.dst].check_live()?;
        self.x.ctl.admit()
    }
}

/// The tails of one chunk still running, and the slots they read from.
struct Tails {
    left: AtomicUsize,
    slots: Mutex<Vec<Slot>>,
}

impl XferExec {
    /// A blocked slot has no progress deadline of its own.
    pub(crate) fn uses_staging(&self) -> bool {
        !self.plan.head.is_empty()
    }

    /// Start one bounded window. Each completed chunk can launch one more.
    pub fn start(self: &Arc<Self>, report: Report) {
        *self.report.lock() = Some(report);
        let n = self.remaining.load(Ordering::Acquire);
        for c in 0..n {
            self.clone().acquire(c, Vec::new());
        }
    }

    fn head_hops(&self) -> usize {
        self.plan.head.len() + usize::from(matches!(self.plan.relay, Relay::Dst(_)))
    }

    /// Destinations served by tails.
    fn tail_dsts(&self) -> impl Iterator<Item = usize> + '_ {
        let skip = match self.plan.relay {
            Relay::Dst(r) => Some(r),
            _ => None,
        };
        (0..self.dsts.len()).filter(move |&i| Some(i) != skip)
    }

    fn gpu_steps_per_chunk(&self) -> u64 {
        let mut n = 0;
        let hops = self.head_hops();
        for h in 0..hops {
            let src_dev = h == 0 && self.src.is_device();
            let dst_dev = match self.plan.relay {
                Relay::Dst(r) if h + 1 == hops => self.dsts[r].is_device(),
                _ => false,
            };
            n += u64::from(src_dev || dst_dev);
        }
        let relay_dev = match self.plan.relay {
            Relay::Each => self.src.is_device(),
            Relay::Slot => false,
            Relay::Dst(r) => self.dsts[r].is_device(),
        };
        for i in self.tail_dsts() {
            n += u64::from(relay_dev || self.dsts[i].is_device());
        }
        n
    }

    fn chunk_range(&self, c: u64) -> (u64, u64) {
        let start = c * self.plan.chunk;
        (start, self.plan.chunk.min(self.len - start))
    }

    /// Records a failure of the whole transfer (`None`) or of one
    /// destination; the first error of each wins. With one destination every
    /// failure is the whole transfer's.
    fn fail(&self, dst: Option<usize>, e: Error) {
        let dst = if self.dsts.len() == 1 { None } else { dst };
        let mut errs = self.errors.lock();
        if self.dead.load(Ordering::Acquire) {
            return;
        }
        match dst {
            None => {
                if self.dst_dead.iter().all(|d| d.load(Ordering::Acquire)) {
                    return;
                }
                errs.0 = Some(e);
                self.dead.store(true, Ordering::Release);
            }
            Some(i) => {
                if self.dst_dead[i].load(Ordering::Acquire) {
                    return;
                }
                errs.1[i] = Some(e);
                self.dst_dead[i].store(true, Ordering::Release);
            }
        }
    }

    /// Takes the chunk's staging slots one at a time, then runs its head.
    fn acquire(self: Arc<Self>, c: u64, mut slots: Vec<Slot>) {
        let Some(&numa) = self.plan.head.get(slots.len()) else {
            return self.run_head(c, 0, slots);
        };
        let pool = self.core.staging.pool(numa).clone();
        let (gate, prio): (Arc<dyn Gate>, _) = (self.clone(), self.ctl.prio);
        pool.acquire(
            prio,
            gate,
            Box::new(move |r| match r {
                Ok(slot) => {
                    slots.push(slot);
                    self.acquire(c, slots);
                }
                Err(e) => {
                    drop(slots);
                    self.fail(None, e);
                    self.chunk_end();
                }
            }),
        );
    }

    fn run_head(self: Arc<Self>, c: u64, hop: usize, slots: Vec<Slot>) {
        let hops = self.head_hops();
        if hop == hops {
            return self.run_tails(c, slots);
        }
        let (start, len) = self.chunk_range(c);
        let src = if hop == 0 {
            self.src.side(start, len, &self)
        } else {
            Side::Mem(vec![(slots[hop - 1].addr(), len as usize)])
        };
        let dst = match (hop < self.plan.head.len(), self.plan.relay) {
            (true, _) => Side::Mem(vec![(slots[hop].addr(), len as usize)]),
            (false, Relay::Dst(r)) => self.dsts[r].side(start, len, &self),
            (false, _) => unreachable!("only a destination relay ends the head past the slots"),
        };
        // Run near the staging slot the hop touches, else near the host end.
        let numa = self
            .plan
            .head
            .get(hop)
            .copied()
            .flatten()
            .or_else(|| hop.checked_sub(1).and_then(|h| self.plan.head[h]))
            .or(self.numa);
        let core = self.core.clone();
        let (gate, prio): (Arc<dyn Gate>, _) = (self.clone(), self.ctl.prio);
        let done = Box::new(move |r| match r {
            Ok(()) => self.run_head(c, hop + 1, slots),
            Err(e) => {
                drop(slots);
                self.fail(None, e);
                self.chunk_end();
            }
        });
        let step = Step::new(src, dst, len, prio, numa, gate, done);
        dispatch(&core, step);
    }

    fn run_tails(self: Arc<Self>, c: u64, mut slots: Vec<Slot>) {
        let (start, len) = self.chunk_range(c);
        // Single destinations need neither a shared countdown nor a
        // destination-specific gate. The callback owns the slot directly.
        if self.dsts.len() == 1 {
            let src = match slots.last() {
                Some(slot) => Side::Mem(vec![(slot.addr(), len as usize)]),
                None => self.src.side(start, len, &self),
            };
            let dst = self.dsts[0].side(start, len, &self);
            let numa = self.plan.head.last().copied().flatten().or(self.numa);
            let x = self.clone();
            let done = Box::new(move |r: Result<()>| {
                if let Err(e) = r {
                    x.fail(None, e);
                }
                drop(slots);
                x.chunk_end();
            });
            let step = Step::new(src, dst, len, self.ctl.prio, numa, self.clone(), done);
            return dispatch(&self.core, step);
        }
        let targets: Vec<usize> = self
            .tail_dsts()
            .filter(|&i| !self.dst_dead[i].load(Ordering::Acquire))
            .collect();
        if let Relay::Dst(_) = self.plan.relay {
            // The relay destination holds the chunk now.
            slots.clear();
        }
        if targets.is_empty() {
            drop(slots);
            return self.chunk_end();
        }
        let slot = slots.last().map(|s| s.addr());
        let numa = self.plan.head.last().copied().flatten().or(self.numa);
        let tails = Arc::new(Tails {
            left: AtomicUsize::new(targets.len()),
            slots: Mutex::new(slots),
        });
        for i in targets {
            let src = match self.plan.relay {
                Relay::Each => self.src.side(start, len, &self),
                Relay::Slot => {
                    Side::Mem(vec![(slot.expect("a slot relay has slots"), len as usize)])
                }
                Relay::Dst(r) => self.dsts[r].side(start, len, &self),
            };
            let dst = self.dsts[i].side(start, len, &self);
            let (x, t) = (self.clone(), tails.clone());
            let done = Box::new(move |r: Result<()>| {
                if let Err(e) = r {
                    x.fail(Some(i), e);
                }
                if t.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    t.slots.lock().clear();
                    x.chunk_end();
                }
            });
            let step = Step::new(
                src,
                dst,
                len,
                self.ctl.prio,
                numa,
                Arc::new(TailGate {
                    x: self.clone(),
                    dst: i,
                }),
                done,
            );
            dispatch(&self.core, step);
        }
    }

    fn chunk_end(self: &Arc<Self>) {
        if self.next.load(Ordering::Relaxed) < self.chunks {
            let c = self.next.fetch_add(1, Ordering::Relaxed);
            if c < self.chunks {
                match self.admit() {
                    Ok(()) => return self.clone().acquire(c, Vec::new()),
                    Err(e) => self.fail(None, e),
                }
            }
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        let (shared, per) = std::mem::take(&mut *self.errors.lock());
        let failure = |dst: Option<u32>, error: Error| Failure {
            op: self.op,
            transfer: self.index,
            dst,
            error,
        };
        let fails = match shared {
            Some(e) => vec![failure(None, e)],
            None => per
                .into_iter()
                .enumerate()
                .filter_map(|(i, e)| Some(failure(Some(i as u32), e?)))
                .collect(),
        };
        let report = self.report.lock().take();
        if let Some(r) = report {
            r(fails);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    use crate::{Batch, Fabric, FabricConfig, HostOpts, Loc, Op, SubmitOpts, Transfer};

    thread_local! {
        /// Makes fan-out planned on this thread relay through destination 0.
        pub(crate) static FORCE_RELAY: Cell<bool> = const { Cell::new(false) };
    }

    /// The relay-through-a-destination pipeline (planned for GPU fan-out)
    /// on host memory: the head writes destination 0, tails copy from it.
    #[test]
    fn destination_relay_delivers_to_every_destination() {
        let f = Fabric::new(FabricConfig {
            name: format!("relay-unit-{}", std::process::id()),
            ..FabricConfig::default()
        })
        .unwrap();
        let len: u64 = 3 << 20;
        let src = f.alloc_host(len, HostOpts::default()).unwrap();
        let dsts: Vec<_> = (0..3)
            .map(|_| f.alloc_host(len, HostOpts::default()).unwrap())
            .collect();
        // SAFETY: no batch runs on the region yet.
        let s = unsafe { std::slice::from_raw_parts_mut(src.host_ptr().unwrap(), len as usize) };
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        let pages: Vec<u32> = (0..(len / 4096) as u32).rev().collect();
        let t = Transfer::fanout(
            Loc::span(&src, 0, len),
            vec![
                Loc::span(&dsts[0], 0, len),
                Loc::pages(&dsts[1], 0, 4096, 4096, pages.clone()),
                Loc::span(&dsts[2], 0, len),
            ],
        );
        FORCE_RELAY.with(|r| r.set(true));
        let c = f
            .submit(Batch::new(vec![Op::moves(vec![t])]), SubmitOpts::default())
            .wait();
        FORCE_RELAY.with(|r| r.set(false));
        assert!(c.is_ok(), "{c:?}");
        let view = |r: &crate::Region| {
            unsafe { std::slice::from_raw_parts(r.host_ptr().unwrap(), len as usize) }.to_vec()
        };
        assert_eq!(view(&dsts[0]), s);
        assert_eq!(view(&dsts[2]), s);
        let d1 = view(&dsts[1]);
        for (k, &p) in pages.iter().enumerate() {
            let p = p as usize * 4096;
            assert_eq!(&d1[p..p + 4096], &s[k * 4096..(k + 1) * 4096]);
        }
    }
}
