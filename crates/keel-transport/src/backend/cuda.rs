//! GPU backend: device regions and the paths between GPU memory and host
//! memory, built on keel-cuda.
//!
//! - **Activation.** The driver is loaded when the fabric starts, but no GPU
//!   context is touched until the first `register_device`: a process that
//!   never registers GPU memory pays nothing on its GPUs. Opening the first
//!   GPU also registers the host staging memory and every locked host region
//!   with the driver (`CudaConfig::pin_host`), so copies between them and
//!   GPUs run as direct DMA; regions locked later are registered when made.
//! - **Steps.** The executor hands this backend steps between a device side
//!   and contiguous host memory (a registered host region or a staging slot)
//!   or another device side. Paths through files, peers or unregistered
//!   memory reach it as two hops through host staging.
//! - **One thread per GPU** enqueues the steps on keel-cuda [`kc::Stager`]
//!   pipelines and completes them when their events have fired. Queues are
//!   kept per lane (pipeline × direction) and each lane has a bounded number
//!   of calls in flight, so priorities decide the order in which waiting
//!   work reaches the GPU. Expedited work has its own pipeline on
//!   high-priority streams; normal and background work share the other.
//!   Consecutive host ↔ device steps of a lane are merged into one call (one
//!   descriptor, one kernel per chunk), which keeps many small transfers
//!   cheap. Steps between host memory and a GPU, or between two GPUs, whose
//!   ranges are few or long on average (at least
//!   `CudaConfig::direct_min_extent`) go to the copy engines. Single-span
//!   steps can share a batch when their writes are disjoint. Matching
//!   device page runs can share a kernel that copies each page directly.
//!   Other layouts use gather and scatter through a temporary chunk.
//! - **Errors.** Driver failures complete the affected steps with
//!   [`Error::Io`] (out of memory with [`Error::NoSpace`]); a pipeline that
//!   failed mid-enqueue is dropped and rebuilt on next use.
//! - **Threads and limits.** GPU threads run on `ThreadConfig::cpus` and
//!   poll for `ThreadConfig::spin` before napping. Background work of the
//!   normal pipeline may be limited per direction (`QosConfig::gpu`); a
//!   lane whose limit holds its background work back keeps serving the
//!   other lanes.
//! - **Caller streams.** A `GpuWait` (`SubmitOpts::gpu_after`, or an
//!   operation's own) is captured as an event of the fabric when the batch
//!   is submitted (a stream by a record, an event by a snapshot), and every
//!   GPU access it covers waits for it ([`GpuGate`]).
//!   `Ticket::try_enqueue_wait` makes a stream wait for the events of a
//!   batch, or of some of its operations, once all their GPU work is
//!   enqueued (see [`BatchGpu`]).
//! - **Sharing.** Device regions are shared with other processes of the
//!   node through CUDA IPC (`share_device` / `import_device`).

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::os::fd::OwnedFd;
use std::sync::{Arc, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use keel_cuda as kc;
use parking_lot::{Condvar, Mutex};

use super::rdma::{GpuPlaces, topo};
use super::{DevSide, Side, Step};
use crate::batch::{GpuWait, Priority};
use crate::completion::GpuState;
use crate::config::{CudaConfig, FanoutPolicy, StreamPriority};
use crate::fabric::{CudaCaps, GpuCaps};
use crate::loc::{DevPart, IdsSlice};
use crate::metrics::{self, Meter, Metrics, PathKind};
use crate::qos::{Limiter, earliest};
use crate::region::{Body, DeviceBody, HostBody, Owner, Region, RegionInner};
use crate::staging::{SlotPool, Staging};
use crate::threads::{Idle, Threads};
use crate::{Error, Result};

/// Descriptor area of each pipeline direction.
const DESC_BYTES: u64 = 4 << 20;
/// Descriptor bytes one call may use, so several calls fit in flight.
const CALL_DESC: u64 = DESC_BYTES / 8;
/// Pages one call may name.
const CALL_PAGES: u64 = CALL_DESC / 4 - 256;
/// Largest merged call.
const MERGE_BYTES: u64 = 64 << 20;
const MERGE_STEPS: usize = 256;
/// Calls in flight per lane: enough to keep copy engine and kernels busy,
/// few enough that newly queued urgent work is not stuck behind a backlog.
const LANE_CALLS: usize = 4;
/// GPU staging chunks for device page ↔ device page copies.
const TEMP_SLOTS: usize = 4;
/// How long the GPU thread naps between event polls once past its spin.
const NAP: Duration = Duration::from_micros(50);
/// Fills of at most this many device ranges are memsets; more are a memset
/// of a GPU staging chunk scattered by a kernel.
const FILL_MEMSETS: u64 = 16;
/// Host ↔ GPU transfers of at most this many ranges go directly (and to the
/// copy engines) whatever their lengths: a few copy requests cost less than
/// a hop through host staging.
const FEW_RANGES: u64 = 8;
/// Hard cap on copy descriptors handed to a single copy-engine batch call
/// (`cuMemcpyBatchAsync`). Larger multi-layer or scattered transfers stay on
/// the scatter/gather kernels so the GPU pushbuffer never receives large
/// per-page or multi-layer descriptor batches.
const MAX_ENGINE_COPIES: u64 = 16;

/// Largest chunk of a transfer whose device side is described in units of
/// `unit` bytes (see `Shape::dev_unit`), so one call's descriptor fits its
/// budget with room for the tensor descriptors.
pub(crate) fn max_chunk(unit: u64) -> u64 {
    (CALL_PAGES / 2).saturating_mul(unit.max(1))
}

/// A GPU position that device accesses wait for: none, a captured event,
/// or the reason the requested position cannot be used.
pub(crate) struct GpuGate(Result<Option<Arc<kc::Event>>>);

impl GpuGate {
    pub fn none() -> Arc<GpuGate> {
        Arc::new(GpuGate(Ok(None)))
    }

    fn event(&self) -> Option<&Arc<kc::Event>> {
        self.0.as_ref().ok().and_then(Option::as_ref)
    }

    /// Fails when the position is unusable.
    fn check(&self) -> Result<()> {
        self.0.as_ref().map(|_| ()).map_err(Clone::clone)
    }

    /// Whether another backend may now access the memory directly (the NIC,
    /// through GPUDirect RDMA): the position has been reached.
    pub fn reached(&self) -> Result<bool> {
        match &self.0 {
            Err(e) => Err(e.clone()),
            Ok(None) => Ok(true),
            Ok(Some(ev)) => ev.query().map_err(map_err),
        }
    }
}

pub(crate) fn map_err(e: kc::Error) -> Error {
    match e {
        kc::Error::DriverUnavailable(m)
        | kc::Error::KernelsUnavailable(m)
        | kc::Error::Unsupported(m) => Error::Unsupported(m),
        kc::Error::InvalidArgument(m) => Error::Invalid(m),
        // CUDA_ERROR_OUT_OF_MEMORY
        kc::Error::Cuda { code: 2, .. } => Error::NoSpace(e.to_string()),
        e => Error::Io(format!("GPU: {e}")),
    }
}

/// Driver registration state of a locked host region.
#[derive(Default)]
pub(crate) struct HostPin(OnceLock<Pin>);

enum Pin {
    Registered(#[allow(dead_code)] kc::HostRegistration),
    /// Registered by someone else (e.g. the CUDA runtime's pinned allocator).
    External,
    Failed,
}

impl HostPin {
    /// Whether GPUs can copy to and from the memory directly.
    pub fn is_pinned(&self) -> bool {
        matches!(self.0.get(), Some(Pin::Registered(_) | Pin::External))
    }
}

/// The GPU side of the fabric; inert when CUDA is disabled or unavailable.
pub(crate) struct Cuda {
    inner: Option<Arc<Inner>>,
    /// Why GPU features are unavailable.
    why: String,
}

struct Inner {
    driver: Arc<kc::Driver>,
    caps: kc::CudaCaps,
    places: GpuPlaces,
    pin_host: bool,
    peer_access: bool,
    max_ctas: u32,
    expedited_priority: kc::StreamPriority,
    direct_min_extent: u64,
    pinned_direct_min_extent: u64,
    fanout: FanoutPolicy,
    chunk: u64,
    stager_slots: usize,
    metrics: Arc<Metrics>,
    threads: Arc<Threads>,
    /// Background limit per GPU and direction, bytes per second.
    limit: Option<u64>,
    gpus: Mutex<HashMap<u32, Arc<Gpu>>>,
    act: Mutex<Activation>,
    /// Kept alive until the staging registrations in `act` are gone.
    staging: Vec<Arc<SlotPool>>,
}

#[derive(Default)]
struct Activation {
    /// Device whose context registers host memory, once a GPU is open.
    anchor: Option<kc::Device>,
    staging_pins: Vec<kc::HostRegistration>,
    /// Locked host regions made before activation.
    pending: Vec<Weak<RegionInner>>,
}

impl Cuda {
    pub fn new(
        cfg: Option<&CudaConfig>,
        chunk: u64,
        device_bytes: u64,
        staging: &Staging,
        metrics: Arc<Metrics>,
        threads: Arc<Threads>,
        limit: Option<u64>,
    ) -> Cuda {
        let off = |why: String| Cuda { inner: None, why };
        let Some(cfg) = cfg else {
            return off("CUDA is disabled in the fabric configuration".into());
        };
        let build = kc::kernel_build();
        if !build.available() {
            return off(format!(
                "keel-cuda was built without its kernels: {}",
                build.note
            ));
        }
        let driver = match kc::Driver::load(cfg.lib_path.as_deref()) {
            Ok(d) => d,
            Err(e) => return off(e.to_string()),
        };
        let caps = match kc::probe(&driver) {
            Ok(c) if !c.gpus.is_empty() => c,
            Ok(_) => return off("no visible GPU".into()),
            Err(e) => return off(e.to_string()),
        };
        let stager_slots = (device_bytes / (4 * chunk)).max(2) as usize;
        Cuda {
            inner: Some(Arc::new(Inner {
                driver,
                places: caps
                    .gpus
                    .iter()
                    .map(|g| (topo::pci_path(&g.pci_bus_id), g.numa_node))
                    .collect(),
                caps,
                pin_host: cfg.pin_host,
                peer_access: cfg.peer_access,
                max_ctas: cfg.max_ctas,
                expedited_priority: match cfg.expedited_priority {
                    StreamPriority::High => kc::StreamPriority::High,
                    StreamPriority::Normal => kc::StreamPriority::Normal,
                },
                direct_min_extent: cfg.direct_min_extent,
                pinned_direct_min_extent: cfg.pinned_direct_min_extent,
                fanout: cfg.fanout,
                chunk,
                stager_slots,
                metrics,
                threads,
                limit,
                gpus: Mutex::new(HashMap::new()),
                act: Mutex::new(Activation::default()),
                staging: staging.pools().to_vec(),
            })),
            why: String::new(),
        }
    }

    fn unavailable(&self) -> Error {
        Error::Unsupported(format!(
            "CUDA is not available in this process: {}",
            self.why
        ))
    }

    /// Why GPU support is off, when it is.
    pub fn off_reason(&self) -> Option<&str> {
        self.inner.is_none().then_some(self.why.as_str())
    }

    /// Where each GPU sits (PCI path, NUMA node), for the network backend's
    /// NIC affinity.
    pub fn places(&self) -> GpuPlaces {
        let Some(inner) = &self.inner else {
            return Vec::new();
        };
        inner.places.clone()
    }

    pub fn caps(&self) -> Option<CudaCaps> {
        let c = &self.inner.as_ref()?.caps;
        Some(CudaCaps {
            gpus: c
                .gpus
                .iter()
                .map(|g| GpuCaps {
                    ordinal: g.ordinal,
                    name: g.name.clone(),
                    numa: g.numa_node,
                    memory: g.total_memory,
                })
                .collect(),
            p2p: c.p2p.clone(),
        })
    }

    /// Probe only endpoints of committed ranges in the reservation.
    pub fn register_device_segmented(
        &self,
        gpu: u32,
        ptr: u64,
        len: u64,
        segments: &[(u64, u64)],
    ) -> Result<DeviceBody> {
        let mut segments = segments.to_vec();
        segments.sort_unstable();
        let mut last = ptr;
        let mut body = None;
        let mut breaks = vec![];
        let end = ptr
            .checked_add(len)
            .ok_or_else(|| Error::invalid("device VA overflow"))?;
        for &(a, n) in &segments {
            if a < last || n == 0 || a.checked_add(n).is_none_or(|v| v > end) {
                return Err(Error::invalid("invalid device segment"));
            }
            body = Some(self.register_device(gpu, a, n)?);
            last = a + n;
            breaks.extend([a, last]);
        }
        breaks.dedup();
        let mut body = body.ok_or_else(|| Error::invalid("empty segments"))?;
        body.ptr = ptr;
        body.segments = segments;
        body.breaks = breaks.into();
        Ok(body)
    }
    pub fn register_device(&self, gpu: u32, ptr: u64, len: u64) -> Result<DeviceBody> {
        let inner = self.inner.as_ref().ok_or_else(|| self.unavailable())?;
        let count = inner.caps.gpus.len() as u32;
        if gpu >= count {
            return Err(Error::invalid(format!(
                "GPU {gpu} does not exist ({count} visible)"
            )));
        }
        let last = match len.checked_sub(1).and_then(|l| ptr.checked_add(l)) {
            Some(last) if ptr != 0 => last,
            _ => {
                return Err(Error::invalid(
                    "device region needs a non-null address and a positive length",
                ));
            }
        };
        let g = inner.gpu(gpu)?;
        // The kernels do not know region bounds, so a region must really be
        // memory of its GPU; both ends are checked.
        for p in [ptr, last] {
            match g.dev.pointer_device(p) {
                Ok(o) if o == gpu => {}
                Ok(o) => {
                    return Err(Error::invalid(format!(
                        "address {p:#x} is memory of GPU {o}, not GPU {gpu}"
                    )));
                }
                Err(e) => {
                    return Err(Error::invalid(format!(
                        "address {p:#x} is not GPU memory: {e}"
                    )));
                }
            }
        }
        Ok(DeviceBody {
            segments: vec![],
            breaks: Arc::default(),
            gpu,
            ptr,
            numa: g.numa,
        })
    }

    /// Whether `pin_host` is enabled and an anchor GPU context is already open
    /// so new locked host regions will be registered with `cuMemHostRegister`
    /// immediately.
    pub fn pin_host_active(&self) -> bool {
        self.inner
            .as_ref()
            .is_some_and(|inner| inner.pin_host && inner.act.lock().anchor.is_some())
    }

    /// Registers a locked host body immediately if an anchor GPU context is
    /// open, returning `true` when the memory is pinned by CUDA.
    pub fn pin_host_body(&self, h: &HostBody) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        if !inner.pin_host || !h.locked {
            return false;
        }
        let anchor = inner.act.lock().anchor.clone();
        let Some(anchor) = anchor else { return false };
        pin(&anchor, h);
        h.pin.is_pinned()
    }

    /// Registers a new locked host region with the driver, now or when the
    /// first GPU opens.
    pub fn host_created(&self, r: &Region) {
        let Some(inner) = &self.inner else { return };
        let Body::Host(h) = &r.inner().body else {
            return;
        };
        if !inner.pin_host || !h.locked || h.pin.is_pinned() {
            return;
        }
        let anchor = {
            let mut act = inner.act.lock();
            match &act.anchor {
                Some(anchor) => Some(anchor.clone()),
                None => {
                    act.pending.retain(|w| w.strong_count() > 0);
                    act.pending.push(Arc::downgrade(&r.0.inner));
                    None
                }
            }
        };
        if let Some(anchor) = anchor {
            pin(&anchor, h);
        }
    }

    /// The GPU that runs a copy from GPU `src` to GPU `dst`; `None` when
    /// neither can reach the other's memory and the copy goes through host
    /// staging.
    pub fn route(&self, src: u32, dst: u32) -> Option<u32> {
        let inner = self.inner.as_ref()?;
        inner.route(src, dst)
    }

    /// Whether `len` bytes of registered host memory in `ranges` coalesced
    /// ranges are copied to and from GPUs directly: few ranges, or ranges of
    /// at least the effective direct threshold on average. Otherwise the CPU
    /// gathers them into host staging, which costs less than a copy request
    /// per range.
    pub fn host_direct(&self, len: u64, ranges: u64) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        let min =
            effective_host_direct_min(inner.direct_min_extent, inner.pinned_direct_min_extent);
        host_direct_eligible(len, ranges, min)
    }

    /// The destination a host source's fan-out to the GPUs `gpus` (ordinal,
    /// NUMA node) relays through, by `CudaConfig::fanout`: the destination
    /// closest to the source's NUMA node `numa` among those whose GPU runs
    /// copies to every other destination's GPU. `None`: every destination
    /// reads the source itself.
    pub fn fanout_relay(
        &self,
        numa: Option<u16>,
        gpus: &[(u32, Option<u16>)],
        pinned_span: Option<u64>,
    ) -> Option<usize> {
        let inner = self.inner.as_ref()?;
        let reaches_all = |r: u32| gpus.iter().all(|&(g, _)| inner.route(r, g).is_some());
        match inner.fanout {
            FanoutPolicy::Parallel => return None,
            FanoutPolicy::Auto if !gpus.iter().all(|&(g, _)| reaches_all(g)) => return None,
            // For short contiguous copies, independent PCIe uplinks on
            // the source node can start together without a relay barrier.
            FanoutPolicy::Auto
                if pinned_span.is_some_and(|n| n <= 128 << 20)
                    && independent_uplinks(&inner.places, numa, gpus) =>
            {
                return None;
            }
            FanoutPolicy::Auto | FanoutPolicy::Relay => {}
        }
        let mut order: Vec<usize> = (0..gpus.len()).collect();
        order.sort_by_key(|&i| numa.is_none() || gpus[i].1 != numa);
        order.into_iter().find(|&i| reaches_all(gpus[i].0))
    }

    /// Captures the current position of the caller's stream.
    fn mark(&self, s: u64) -> Result<Option<Arc<kc::Event>>> {
        let Some(inner) = &self.inner else {
            return Ok(None);
        };
        let Some(g) = inner.gpu_of_stream(s)? else {
            return Ok(None);
        };
        let ev = g.dev.event(false).map_err(map_err)?;
        ev.record(s)
            .map_err(|e| Error::invalid(format!("stream {s:#x}: {e}")))?;
        Ok(Some(Arc::new(ev)))
    }

    /// Captures the work of the caller event's latest record. The snapshot
    /// is taken on the lowest open GPU: an event may be waited for from any
    /// device, and no driver call names the context an event belongs to.
    fn snapshot(&self, e: u64) -> Result<Option<Arc<kc::Event>>> {
        let Some(inner) = &self.inner else {
            return Ok(None);
        };
        // Without an open GPU no batch can touch GPU memory.
        let Some(g) = inner
            .gpus
            .lock()
            .values()
            .min_by_key(|g| g.ordinal)
            .cloned()
        else {
            return Ok(None);
        };
        let ev = g
            .dev
            .snapshot(e)
            .map_err(|err| Error::invalid(format!("event {e:#x}: {err}")))?;
        Ok(Some(Arc::new(ev)))
    }

    /// Captures `w` now, for the device accesses that wait for it.
    pub fn gate(&self, w: Option<GpuWait>) -> Arc<GpuGate> {
        match w {
            None => GpuGate::none(),
            Some(GpuWait::Stream(s)) => Arc::new(GpuGate(self.mark(s))),
            Some(GpuWait::Event(e)) => Arc::new(GpuGate(self.snapshot(e))),
        }
    }

    /// GPU tracking of a new batch.
    pub fn batch(&self) -> Arc<BatchGpu> {
        Arc::new(BatchGpu {
            cuda: self.inner.as_ref().map(Arc::downgrade),
            st: Mutex::new(Track::default()),
            cv: Condvar::new(),
        })
    }

    /// Opens GPU `gpu` and builds what its first transfers would otherwise
    /// build (pipelines, streams, GPU staging, kernels, peer access to the
    /// other open GPUs). Those allocations synchronise the device, so doing
    /// them before serving keeps them from stalling behind running kernels.
    pub fn warm(&self, gpu: u32) -> Result<()> {
        let inner = self.inner.as_ref().ok_or_else(|| self.unavailable())?;
        let count = inner.caps.gpus.len() as u32;
        if gpu >= count {
            return Err(Error::invalid(format!(
                "GPU {gpu} does not exist ({count} visible)"
            )));
        }
        let g = inner.gpu(gpu)?;
        let w = Arc::new(Warm::default());
        {
            let mut q = g.q.lock();
            if q.closed {
                return Err(Error::invalid("fabric is closed"));
            }
            q.warm.push(w.clone());
        }
        g.cv.notify_one();
        let mut r = w.result.lock();
        while r.is_none() {
            w.cv.wait(&mut r);
        }
        r.take().expect("set before the wakeup")
    }

    /// Exports device memory `[ptr, ptr + len)` of `gpu` for another
    /// process: the serialised description, and for memory of the virtual
    /// memory management API the file descriptor that carries it.
    pub fn share_device(&self, gpu: u32, ptr: u64, len: u64) -> Result<(Vec<u8>, Option<OwnedFd>)> {
        let inner = self.inner.as_ref().ok_or_else(|| self.unavailable())?;
        let g = inner.gpu(gpu)?;
        let e = g.dev.ipc_export(ptr, len).map_err(map_err)?;
        Ok((e.desc.to_bytes(), e.fd))
    }

    /// Maps device memory shared by another process into the GPU with the
    /// same PCI address: `(gpu, address, length, mapping)`. The mapping keeps
    /// the memory mapped while it lives.
    pub fn import_device(
        &self,
        desc: &[u8],
        fd: Option<&OwnedFd>,
    ) -> Result<(u32, u64, u64, Owner)> {
        let inner = self.inner.as_ref().ok_or_else(|| self.unavailable())?;
        let desc = kc::IpcDesc::from_bytes(desc).map_err(map_err)?;
        let bus = desc.pci_bus_id();
        let gpu = inner
            .caps
            .gpus
            .iter()
            .find(|g| g.pci_bus_id.eq_ignore_ascii_case(bus))
            .map(|g| g.ordinal)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "the shared memory is on GPU {bus}, which this process does not see"
                ))
            })?;
        let fd = match fd {
            Some(fd) => Some(
                fd.try_clone()
                    .map_err(|e| Error::os("dup shared device memory descriptor", e))?,
            ),
            None => None,
        };
        let g = inner.gpu(gpu)?;
        let m = g
            .dev
            .ipc_import(&kc::IpcExport { desc, fd })
            .map_err(map_err)?;
        let (ptr, len) = (m.ptr(), m.len());
        Ok((gpu, ptr, len, Arc::new(m)))
    }

    /// Keeps both the VMM allocation and the imported mapping live for the check.
    pub fn with_imported_vram_probe<T>(
        &self,
        gpu: u32,
        check: impl FnOnce(u64, u64, Owner) -> T,
    ) -> Result<T> {
        let inner = self.inner.as_ref().ok_or_else(|| self.unavailable())?;
        let g = inner.gpu(gpu)?;
        let len = 2 << 20;
        let buffer = g.dev.alloc_shareable_with(len, true).map_err(map_err)?;
        let export = g.dev.ipc_export(buffer.ptr(), len).map_err(map_err)?;
        let mapping = g.dev.ipc_import(&export).map_err(map_err)?;
        Ok(check(
            mapping.ptr(),
            mapping.len(),
            Arc::new((mapping, buffer)),
        ))
    }

    pub fn submit_many(&self, steps: Vec<Step>) {
        let Some(inner) = &self.inner else {
            for s in steps {
                s.finish(Err(self.unavailable()));
            }
            return;
        };
        let mut by_gpu: Vec<(Arc<Gpu>, Vec<Job>)> = Vec::new();
        for step in steps {
            let found = inner.classify(&step).and_then(|(gpu, kind)| {
                let g = inner.gpus.lock().get(&gpu).cloned();
                g.map(|g| (g, kind))
                    .ok_or_else(|| Error::invalid("a GPU of the step has no registered regions"))
            });
            let (g, kind) = match found {
                Ok(x) => x,
                Err(e) => {
                    for side in [&step.src, &step.dst] {
                        if let Side::Device(d) = side {
                            d.batch.settle(d.op, None);
                            break;
                        }
                    }
                    step.finish(Err(e));
                    continue;
                }
            };
            let lane = lane_of(step.prio, kind);
            let via = inner.via(&step, kind);
            let job = Job {
                step,
                kind,
                lane,
                via,
            };
            match by_gpu.iter_mut().find(|(x, _)| Arc::ptr_eq(x, &g)) {
                Some((_, v)) => v.push(job),
                None => by_gpu.push((g, vec![job])),
            }
        }
        for (g, jobs) in by_gpu {
            g.push(jobs);
        }
    }

    pub fn expire(&self) {
        let Some(inner) = &self.inner else { return };
        let gpus: Vec<_> = inner.gpus.lock().values().cloned().collect();
        for gpu in gpus {
            let mut expired = Vec::new();
            {
                let mut q = gpu.q.lock();
                for lane in &mut q.lanes {
                    let background = &mut lane[Priority::Background.index()];
                    for _ in 0..background.len() {
                        let job = background.pop_front().unwrap();
                        match job.step.gate.admit() {
                            Ok(()) => background.push_back(job),
                            Err(e) => expired.push((job, e)),
                        }
                    }
                }
                q.queued -= expired.len();
            }
            for (job, e) in expired {
                job.fail(e);
            }
        }
    }

    /// Runs what is queued, then stops the GPU threads.
    pub fn close(&self) {
        let Some(inner) = &self.inner else { return };
        let gpus: Vec<Arc<Gpu>> = inner.gpus.lock().values().cloned().collect();
        for g in gpus {
            g.q.lock().closed = true;
            g.cv.notify_all();
            if let Some(t) = g.thread.lock().take()
                && t.thread().id() != std::thread::current().id()
            {
                let _ = t.join();
            }
        }
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        self.close();
    }
}

/// Registers a host region's memory with the driver (once).
fn pin(anchor: &kc::Device, h: &HostBody) {
    h.pin.0.get_or_init(|| {
        // SAFETY: the region's memory stays mapped while its body (which
        // holds this registration, dropped before the memory) exists.
        match unsafe { anchor.register_host(h.mem.ptr(), h.mem.len() as u64) } {
            Ok(r) => Pin::Registered(r),
            Err(e) if e.is_already_registered() => Pin::External,
            Err(_) => Pin::Failed,
        }
    });
}

fn pin_pending(
    mut act: parking_lot::MutexGuard<'_, Activation>,
    mut register: impl FnMut(&HostBody),
) {
    let pending = std::mem::take(&mut act.pending);
    // Upgrading a weak reference can make us the last owner. Neither driver
    // calls nor arbitrary owner destructors may run under the activation lock.
    drop(act);
    for w in pending {
        if let Some(r) = w.upgrade()
            && let Body::Host(h) = &r.body
        {
            register(h);
        }
    }
}

impl Inner {
    /// GPU `ordinal`, opened (and the backend activated) on first use.
    fn gpu(self: &Arc<Self>, ordinal: u32) -> Result<Arc<Gpu>> {
        if let Some(g) = self.gpus.lock().get(&ordinal) {
            return Ok(g.clone());
        }
        // Serialise openings and activation.
        let mut act = self.act.lock();
        if let Some(g) = self.gpus.lock().get(&ordinal) {
            return Ok(g.clone());
        }
        let numa = self
            .caps
            .gpus
            .get(ordinal as usize)
            .and_then(|g| g.numa_node);
        let cpus = self.threads.near(numa, &format!("GPU {ordinal}"));
        // The driver's own threads for the context inherit the CPUs.
        let dev = crate::threads::confine_to(&cpus, || kc::Device::open(&self.driver, ordinal))
            .map_err(map_err)?;
        let g = Arc::new(Gpu {
            ordinal,
            dev: dev.clone(),
            numa,
            q: Mutex::new(Queue::default()),
            cv: Condvar::new(),
            thread: Mutex::new(None),
        });
        let (me, gg) = (self.clone(), g.clone());
        let t = self
            .threads
            .spawn_on(format!("keel-gpu-{ordinal}"), cpus, move || {
                Worker::new(me, gg).run()
            })
            .map_err(|e| Error::os("spawn GPU thread", e))?;
        *g.thread.lock() = Some(t);
        self.gpus.lock().insert(ordinal, g.clone());
        if act.anchor.is_none() && self.pin_host {
            for pool in &self.staging {
                let (ptr, len) = pool.range();
                // SAFETY: staging memory outlives the registration (`staging`
                // is dropped after `act`).
                if let Ok(r) = unsafe { dev.register_host(ptr as *mut u8, len as u64) } {
                    act.staging_pins.push(r);
                }
            }
        }
        if act.anchor.is_none() {
            act.anchor = Some(dev.clone());
            pin_pending(act, |h| pin(&dev, h));
        }
        Ok(g)
    }

    fn route(&self, src: u32, dst: u32) -> Option<u32> {
        if src == dst {
            return Some(src);
        }
        if !self.peer_access {
            return None;
        }
        let p2p = &self.caps.p2p;
        let can = |a: u32, b: u32| {
            p2p.get(a as usize)
                .and_then(|r| r.get(b as usize))
                .copied()
                .unwrap_or(false)
        };
        // The destination GPU runs it when it can read the source: its
        // kernels then write local memory.
        if can(dst, src) {
            Some(dst)
        } else if can(src, dst) {
            Some(src)
        } else {
            None
        }
    }

    /// The open GPU whose context `stream` belongs to; `None` while no GPU
    /// is open (no batch can then touch GPU memory).
    fn gpu_of_stream(&self, stream: u64) -> Result<Option<Arc<Gpu>>> {
        let gpus = self.gpus.lock();
        if gpus.is_empty() {
            return Ok(None);
        }
        let ctx = self
            .driver
            .stream_context(stream)
            .map_err(|e| Error::invalid(format!("stream {stream:#x}: {e}")))?;
        gpus.values()
            .find(|g| g.dev.context_handle() == ctx)
            .cloned()
            .map(Some)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "stream {stream:#x} belongs to a GPU without registered regions"
                ))
            })
    }

    /// The GPU that runs a step, and what it does.
    fn classify(&self, step: &Step) -> Result<(u32, Kind)> {
        match (&step.src, &step.dst) {
            (Side::Mem(_), Side::Device(d)) => Ok((d.gpu, Kind::H2D)),
            (Side::Device(s), Side::Mem(_)) => Ok((s.gpu, Kind::D2H)),
            (Side::Device(s), Side::Device(d)) => {
                let gpu = self.route(s.gpu, d.gpu).ok_or_else(|| {
                    Error::invalid(format!("GPU {} cannot reach GPU {} directly", s.gpu, d.gpu))
                })?;
                let src = s.shape.dev_parts(s.start, s.len);
                let dst = d.shape.dev_parts(d.start, d.len);
                let kind = match (&src[..], &dst[..]) {
                    (_, [DevPart::Bytes { .. }]) => Kind::Gather,
                    ([DevPart::Bytes { .. }], _) => Kind::Scatter,
                    // The two sides cover the same byte count, so equal
                    // whole-page lengths imply equal page counts.
                    ([DevPart::Pages { len: a, .. }], [DevPart::Pages { len: b, .. }])
                        if a == b =>
                    {
                        Kind::Paired
                    }
                    _ => Kind::Both,
                };
                Ok((gpu, kind))
            }
            (Side::Fill(_), Side::Device(d)) => Ok((d.gpu, Kind::Fill)),
            _ => Err(Error::invalid(
                "the GPU backend moves between GPU memory and host memory",
            )),
        }
    }

    /// How a classified step is carried out.
    fn via(&self, step: &Step, kind: Kind) -> Via {
        if kind == Kind::Fill {
            return match &step.dst {
                Side::Device(d) if dev_ranges(d) <= FILL_MEMSETS => Via::Memset(d.extents()),
                _ => Via::Kernel,
            };
        }
        match engine_copies(
            &step.src,
            &step.dst,
            step.len,
            self.direct_min_extent,
            self.pinned_direct_min_extent,
        ) {
            Some(c) => Via::Engine(c),
            None => Via::Kernel,
        }
    }
}

fn independent_uplinks(places: &GpuPlaces, numa: Option<u16>, gpus: &[(u32, Option<u16>)]) -> bool {
    if numa.is_none() || !(2..=4).contains(&gpus.len()) {
        return false;
    }
    let path = |gpu: u32| places.get(gpu as usize).and_then(|(p, _)| p.as_deref());
    gpus.iter().enumerate().all(|(i, &(gpu, node))| {
        let Some(p) = path(gpu) else { return false };
        node == numa
            && gpus[..i]
                .iter()
                .all(|&(other, _)| path(other).is_some_and(|q| topo::closeness(p, q) <= 4))
    })
}

/// Device ranges of a device side as the kernels would see them (each page
/// of a page run, each other range), without expanding page lists.
fn dev_ranges(d: &DevSide) -> u64 {
    d.shape
        .dev_parts(d.start, d.len)
        .iter()
        .map(|p| match p {
            DevPart::Bytes { .. } => 1,
            DevPart::Pages {
                ids: IdsSlice::List(_, r),
                ..
            } => r.len() as u64,
            DevPart::Pages {
                ids: IdsSlice::Range { count, .. },
                ..
            } => *count as u64,
        })
        .sum::<u64>()
        .max(1)
}

/// Effective minimum average coalesced extent for direct registered-host transfers.
fn effective_host_direct_min(direct_min_extent: u64, pinned_direct_min_extent: u64) -> u64 {
    if pinned_direct_min_extent == 0 {
        direct_min_extent
    } else {
        pinned_direct_min_extent.min(direct_min_extent)
    }
}

/// Pure eligibility predicate for direct pinned-host ↔ GPU transfers.
fn host_direct_eligible(len: u64, ranges: u64, min_extent: u64) -> bool {
    let ranges = ranges.max(1);
    ranges <= MAX_ENGINE_COPIES && (ranges <= FEW_RANGES || len / ranges >= min_extent)
}

/// The copies `(dst, src, len)` of a step for the copy engines, when the
/// coalesced ranges it splits into are few or long enough on average and stay
/// within `MAX_ENGINE_COPIES`; otherwise `None` and the kernels move it.
/// Copies within one GPU and scattered multi-page GPU ↔ GPU transfers stay
/// with the kernels. Contiguous physical page runs are coalesced before
/// checking eligibility without expanding uncoalesceable page lists.
fn engine_copies(
    src: &Side,
    dst: &Side,
    len: u64,
    direct_min: u64,
    pinned_direct_min: u64,
) -> Option<Vec<(u64, u64, u64)>> {
    if len == 0 {
        return None;
    }
    if let (Side::Device(s), Side::Device(d)) = (src, dst)
        && s.gpu == d.gpu
    {
        return None;
    }
    // A multi-extent `Side::Mem` entering the CUDA backend comes from a
    // registered pinned host region (staging slots are always a single span).
    // Allow direct batched DMA down to `pinned_direct_min` only when explicitly
    // configured and bounded by `MAX_ENGINE_COPIES`.
    let discrete_pinned_host = match (src, dst) {
        (Side::Mem(m), Side::Device(_)) | (Side::Device(_), Side::Mem(m)) => {
            let n = m.len() as u64;
            n > FEW_RANGES && len / n < direct_min
        }
        _ => false,
    };
    let min = if discrete_pinned_host {
        effective_host_direct_min(direct_min, pinned_direct_min)
    } else {
        direct_min
    };
    let worth = |ranges: u64| host_direct_eligible(len, ranges, min);
    let max_worth = FEW_RANGES
        .max(len.checked_div(min).unwrap_or(u64::MAX))
        .min(MAX_ENGINE_COPIES);
    let is_d2d = matches!((src, dst), (Side::Device(_), Side::Device(_)));
    let extents = |side: &Side| -> Option<Vec<(u64, u64)>> {
        match side {
            Side::Device(d) => {
                if is_d2d && !worth(dev_ranges(d)) {
                    return None;
                }
                d.shape
                    .coalesced_extent_count_capped(d.start, d.len, max_worth)?;
                Some(d.extents())
            }
            Side::Mem(m) => {
                if (m.len() as u64) > max_worth {
                    return None;
                }
                Some(m.iter().map(|&(a, l)| (a as u64, l as u64)).collect())
            }
            _ => None,
        }
    };
    let copies = super::pieces(&extents(dst)?, &extents(src)?);
    worth(copies.len() as u64).then_some(copies)
}

fn independent_writes(copies: &[(u64, u64, u64)]) -> bool {
    if copies.windows(2).all(|w| w[0].0 + w[0].2 <= w[1].0) {
        return true;
    }
    let mut ranges: Vec<_> = copies.iter().map(|&(d, _, n)| (d, n)).collect();
    ranges.sort_unstable();
    ranges.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0)
}

/// What a GPU does for a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A byte → device ranges.
    Fill,
    /// Host bytes → device pages (H2D, scatter).
    H2D,
    /// Device pages → host bytes (gather, D2H).
    D2H,
    /// Device pages → contiguous device bytes (one gather kernel).
    Gather,
    /// Contiguous device bytes → device pages (one scatter kernel).
    Scatter,
    /// Matching page runs with a different permutation or stride.
    Paired,
    /// Device pages → device pages, through a GPU staging chunk.
    Both,
}

impl Kind {
    /// Whether the GPU writes through the inbound direction of a pipeline.
    fn inbound(self) -> bool {
        matches!(
            self,
            Kind::H2D | Kind::Scatter | Kind::Paired | Kind::Both | Kind::Fill
        )
    }

    fn device_to_device(self) -> bool {
        matches!(
            self,
            Kind::Gather | Kind::Scatter | Kind::Paired | Kind::Both
        )
    }
}

/// How a step is carried out.
enum Via {
    /// keel-cuda's staged pipelines: copies through GPU staging and the
    /// scatter and gather kernels (a fill: a memset of a GPU staging chunk,
    /// then a scatter).
    Kernel,
    /// One copy-engine batch of `(dst, src, len)`.
    Engine(Vec<(u64, u64, u64)>),
    /// Memsets of device ranges `(address, len)`.
    Memset(Vec<(u64, u64)>),
}

/// Lane of a step: pipeline (1 for expedited work) × direction.
fn lane_of(prio: Priority, kind: Kind) -> usize {
    let pipeline = usize::from(prio == Priority::Expedited);
    pipeline * 2 + usize::from(!kind.inbound())
}

struct Job {
    step: Step,
    kind: Kind,
    lane: usize,
    via: Via,
}

impl Job {
    fn dev(&self, src: bool) -> &DevSide {
        match (src, &self.step.src, &self.step.dst) {
            (true, Side::Device(d), _) | (false, _, Side::Device(d)) => d,
            _ => unreachable!("classified steps have a device side here"),
        }
    }

    /// The device side the step reads or writes (the first for device ↔
    /// device steps).
    fn any_dev(&self) -> &DevSide {
        match (&self.step.src, &self.step.dst) {
            (Side::Device(d), _) | (_, Side::Device(d)) => d,
            _ => unreachable!("classified steps have a device side"),
        }
    }

    fn copies(&self) -> &[(u64, u64, u64)] {
        let Via::Engine(copies) = &self.via else {
            unreachable!("engine jobs share one route")
        };
        copies
    }

    fn host(&self) -> &[(usize, usize)] {
        match (&self.step.src, &self.step.dst) {
            (Side::Mem(m), _) | (_, Side::Mem(m)) => m,
            _ => &[],
        }
    }

    /// Descriptor bytes the step's device side needs from the kernels or copy engines.
    fn desc_bytes(&self) -> u64 {
        match &self.via {
            Via::Kernel if self.kind == Kind::Paired => 128 + 8 * dev_ranges(self.any_dev()),
            Via::Kernel => parts(self.any_dev()).desc_bytes(),
            Via::Engine(copies) => copies.len() as u64 * 24,
            Via::Memset(_) => 0,
        }
    }

    fn engine_copy_count(&self) -> u64 {
        match &self.via {
            Via::Engine(copies) => copies.len() as u64,
            _ => 0,
        }
    }

    /// Whether the step's call needs a GPU staging chunk.
    fn needs_temp(&self) -> bool {
        matches!(self.via, Via::Kernel) && matches!(self.kind, Kind::Both | Kind::Fill)
    }

    /// Whether the step still runs: its batch's gate, and a usable GPU
    /// position to order after.
    fn admit(&self) -> Result<()> {
        self.step.gate.admit()?;
        self.any_dev().after.check()
    }

    fn after(&self) -> Option<&Arc<kc::Event>> {
        self.any_dev().after.event()
    }

    /// Tells the batch this step was enqueued (with its lane's event) or
    /// will not be; called once per job.
    fn settle(&self, ev: Option<(LaneKey, &Arc<kc::Event>)>) {
        let d = self.any_dev();
        d.batch.settle(d.op, ev);
    }

    /// Fails the step without enqueueing it.
    fn fail(self, e: Error) {
        self.settle(None);
        self.step.finish(Err(e));
    }

    /// Steps sharing one call do the same kind of work the same way and
    /// order after the same stream position.
    fn merges_with(&self, other: &Job) -> bool {
        let how = match (&self.via, &other.via) {
            (Via::Kernel, Via::Kernel) => matches!(self.kind, Kind::H2D | Kind::D2H | Kind::Paired),
            (Via::Engine(_), Via::Engine(_)) | (Via::Memset(_), Via::Memset(_)) => true,
            _ => false,
        };
        self.kind == other.kind
            && how
            && (!self.kind.device_to_device()
                || (self.dev(true).gpu == other.dev(true).gpu
                    && self.dev(false).gpu == other.dev(false).gpu))
            && match (self.after(), other.after()) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

static ONE_PAGE: [u32; 1] = [0];

/// keel-cuda tensors of a device side: each run of whole pages of one
/// `Pages` piece stays a page list (several pieces give several tensors),
/// every other range is a single page.
struct Parts {
    items: Vec<Item>,
    /// Page numbers of `Ids::Range` runs, which have no list to borrow.
    owned: Vec<Vec<u32>>,
}

enum Item {
    One(u64, u64),
    Pages {
        base: u64,
        stride: u64,
        len: u64,
        ids: PageList,
    },
}

enum PageList {
    Shared(Arc<[u32]>, Range<usize>),
    Owned(usize),
}

fn parts(d: &DevSide) -> Parts {
    let mut p = Parts {
        items: Vec::new(),
        owned: Vec::new(),
    };
    for part in d.shape.dev_parts(d.start, d.len) {
        p.items.push(match part {
            DevPart::Bytes { offset, len } => Item::One(d.base + offset, len),
            DevPart::Pages {
                base,
                stride,
                len,
                ids,
            } => {
                let ids = match ids {
                    IdsSlice::List(l, r) => PageList::Shared(l, r),
                    IdsSlice::Range { first, count } => {
                        p.owned.push((0..count).map(|i| first + i).collect());
                        PageList::Owned(p.owned.len() - 1)
                    }
                };
                Item::Pages {
                    base: d.base + base,
                    stride,
                    len,
                    ids,
                }
            }
        });
    }
    p
}

impl Parts {
    fn paged(&self) -> Vec<kc::Paged<'_>> {
        self.items
            .iter()
            .map(|it| match it {
                Item::One(addr, len) => kc::Paged {
                    base: *addr,
                    stride: *len,
                    page_len: *len,
                    pages: &ONE_PAGE,
                },
                Item::Pages {
                    base,
                    stride,
                    len,
                    ids,
                } => {
                    let pages = match ids {
                        PageList::Shared(l, r) => &l[r.clone()],
                        PageList::Owned(i) => &self.owned[*i][..],
                    };
                    kc::Paged {
                        base: *base,
                        stride: *stride,
                        page_len: *len,
                        pages,
                    }
                }
            })
            .collect()
    }

    /// The address of a side that is one contiguous range.
    fn contiguous(&self) -> Option<u64> {
        match self.items.as_slice() {
            [Item::One(addr, _)] => Some(*addr),
            _ => None,
        }
    }

    /// Descriptor bytes: a tensor descriptor each, plus the page numbers.
    fn desc_bytes(&self) -> u64 {
        self.items
            .iter()
            .map(|it| match it {
                Item::One(..) => 64 + 4,
                Item::Pages {
                    ids: PageList::Shared(_, r),
                    ..
                } => 64 + 4 * r.len() as u64,
                Item::Pages {
                    ids: PageList::Owned(i),
                    ..
                } => 64 + 4 * self.owned[*i].len() as u64,
            })
            .sum()
    }
}

/// One GPU: its device, queue and thread.
struct Gpu {
    ordinal: u32,
    dev: kc::Device,
    numa: Option<u16>,
    q: Mutex<Queue>,
    cv: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// Waiting jobs per lane and priority class.
#[derive(Default)]
struct Queue {
    lanes: [[VecDeque<Job>; 3]; 4],
    queued: usize,
    closed: bool,
    /// `Fabric::warm_gpu` requests for the GPU thread.
    warm: Vec<Arc<Warm>>,
}

/// A request to build a GPU's resources, answered by its thread.
#[derive(Default)]
struct Warm {
    result: Mutex<Option<Result<()>>>,
    cv: Condvar,
}

impl Warm {
    fn answer(&self, r: Result<()>) {
        *self.result.lock() = Some(r);
        self.cv.notify_all();
    }
}

/// An in-order queue of GPU work that `BatchGpu` keeps one event of: a
/// direction of a pipeline's stager, or one of its streams.
type LaneKey = (usize, u8);

impl Queue {
    fn front_class(&self, lane: usize) -> Option<usize> {
        (0..3).find(|&c| !self.lanes[lane][c].is_empty())
    }
}

impl Gpu {
    fn push(&self, jobs: Vec<Job>) {
        let mut q = self.q.lock();
        if q.closed {
            drop(q);
            for j in jobs {
                j.fail(Error::invalid("fabric is closed"));
            }
            return;
        }
        q.queued += jobs.len();
        for j in jobs {
            let c = j.step.prio.index();
            q.lanes[j.lane][c].push_back(j);
        }
        drop(q);
        self.cv.notify_one();
    }
}

/// Calls the GPU thread has enqueued and not yet completed.
struct Flight {
    /// Recorded after the call's last work.
    done: Arc<kc::Event>,
    jobs: Vec<Job>,
    lane: usize,
    temp: Option<usize>,
    bytes: u64,
    kind: Kind,
    pipeline: usize,
    /// Keeps a replaced pipeline's memory until its last call completes.
    pipe: Arc<Pipe>,
}

/// One pipeline of a GPU: the staged transfers of keel-cuda and two streams
/// (inbound, outbound) for copy-engine batches and memsets. Never the
/// legacy default stream, which serialises with other work and on which
/// batched copies fall back to SM-driven copies.
struct Pipe {
    stager: kc::Stager,
    streams: [kc::Stream; 2],
}

impl Pipe {
    // Other flights may retain this pipe after it is replaced. Their
    // references cannot protect a failed job's regions or temporary slot.
    fn drain(&self) {
        for stream in &self.streams {
            let _ = stream.synchronize();
        }
        let _ = self.stager.synchronize();
    }

    fn key(self: &Arc<Self>, which: u8) -> LaneKey {
        (Arc::as_ptr(self) as usize, which)
    }
}

impl Drop for Pipe {
    /// Work on the streams may still use memory of the pipeline's calls.
    fn drop(&mut self) {
        for s in &self.streams {
            let _ = s.synchronize();
        }
    }
}

struct Temp {
    buf: kc::DeviceBuffer,
    free: Vec<usize>,
}

struct Worker {
    inner: Arc<Inner>,
    gpu: Arc<Gpu>,
    pipes: [Option<Arc<Pipe>>; 2],
    built: [bool; 2],
    flights: Vec<Flight>,
    busy: [usize; 4],
    temp: Option<Temp>,
    peers: HashMap<u32, Result<()>>,
    /// Background limits of the normal pipeline's lanes (inbound,
    /// outbound), and when they next allow held-back work.
    limits: [Option<Limiter>; 2],
    held: Option<Instant>,
    idle: Idle,
    meters: HashMap<(PathKind, u32, u32), Arc<Meter>>,
}

/// A call on the GPU: the event recorded after it, the in-order queue it
/// went to, and its pipeline.
struct Enqueued {
    done: Arc<kc::Event>,
    key: LaneKey,
    pipe: Arc<Pipe>,
}

/// Jobs for one call, with the GPU staging chunk reserved for it.
struct Group {
    jobs: Vec<Job>,
    temp: Option<usize>,
}

enum Taken {
    Groups(Vec<Group>),
    Exit,
}

impl Worker {
    fn new(inner: Arc<Inner>, gpu: Arc<Gpu>) -> Worker {
        let limit = |dir: &str| {
            Limiter::new(inner.limit, || {
                inner
                    .metrics
                    .paths
                    .qos("gpu", &format!("gpu{}.{dir}", gpu.ordinal))
            })
        };
        let limits = [limit("in"), limit("out")];
        let idle = inner.threads.idle();
        Worker {
            limits,
            held: None,
            idle,
            meters: HashMap::new(),
            inner,
            gpu,
            pipes: [None, None],
            built: [false; 2],
            flights: Vec::new(),
            busy: [0; 4],
            temp: None,
            peers: HashMap::new(),
        }
    }

    fn run(mut self) {
        // Naps between event polls should last what they ask for.
        // SAFETY: prctl on the calling thread with an integer argument.
        unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1000u64) };
        loop {
            let mut progress = self.reap();
            let block = !self.idle.spinning();
            match self.take(block) {
                Taken::Exit => return,
                Taken::Groups(groups) => {
                    progress |= !groups.is_empty();
                    for g in groups {
                        self.issue(g);
                    }
                }
            }
            if progress {
                self.idle.busy();
            } else if self.idle.spinning() {
                std::thread::yield_now();
            } else {
                let mut q = self.gpu.q.lock();
                if (q.queued == 0 || self.held.is_some()) && !q.closed {
                    // Only held-back work and nothing in flight: sleep until
                    // the limit allows it (new work wakes the thread).
                    let nap = match self.held {
                        Some(at) if self.flights.is_empty() => {
                            at.saturating_duration_since(Instant::now())
                        }
                        _ => NAP,
                    };
                    self.gpu.cv.wait_for(&mut q, nap);
                }
            }
        }
    }

    /// Completes the calls whose events have fired.
    fn reap(&mut self) -> bool {
        let mut done = Vec::new();
        let mut i = 0;
        while i < self.flights.len() {
            match self.flights[i].done.query() {
                Ok(false) => i += 1,
                r => done.push((self.flights.swap_remove(i), r.map(|_| ()))),
            }
        }
        let any = !done.is_empty();
        for (f, r) in done {
            self.busy[f.lane] -= 1;
            let m = &self.inner.metrics;
            match &r {
                Ok(()) => {
                    let c = match f.kind {
                        Kind::H2D => &m.cuda_h2d_bytes,
                        Kind::D2H => &m.cuda_d2h_bytes,
                        _ => &m.cuda_d2d_bytes,
                    };
                    metrics::add(c, f.bytes);
                }
                // A failed event leaves the pipeline's streams unusable.
                Err(_) => {
                    f.pipe.drain();
                    if self.pipes[f.pipeline]
                        .as_ref()
                        .is_some_and(|p| Arc::ptr_eq(p, &f.pipe))
                    {
                        self.pipes[f.pipeline] = None;
                    }
                }
            }
            self.free_temp(f.temp);
            let r = r.map_err(map_err);
            for j in f.jobs {
                j.step.finish(r.clone());
            }
        }
        any
    }

    /// Takes runnable jobs, most urgent pipeline first, up to each lane's
    /// limit; merges consecutive jobs of a lane that one call can serve.
    /// Answers warm-up requests. With `block`, waits while there is nothing
    /// to do at all.
    fn take(&mut self, block: bool) -> Taken {
        let mut refused = Vec::new();
        let mut groups = Vec::new();
        let warm;
        self.held = None;
        {
            let gpu = self.gpu.clone();
            let mut q = gpu.q.lock();
            loop {
                if q.queued > 0 || !self.flights.is_empty() || !q.warm.is_empty() {
                    break;
                }
                if q.closed {
                    return Taken::Exit;
                }
                if !block {
                    break;
                }
                gpu.cv.wait(&mut q);
            }
            let now = Instant::now();
            warm = std::mem::take(&mut q.warm);
            for lane in [2, 3, 0, 1] {
                while self.busy[lane] < LANE_CALLS {
                    let Some(class) = q.front_class(lane) else {
                        break;
                    };
                    // A job that cannot reserve a slot must not consume a
                    // second bandwidth allowance when retried.
                    if self.temp.as_ref().is_some_and(|t| t.free.is_empty())
                        && q.lanes[lane][class].front().is_some_and(Job::needs_temp)
                    {
                        break;
                    }
                    // Background work of a limited lane waits for its
                    // allowance; the other lanes go on.
                    let limited = class == 2
                        && !q.closed
                        && self.limits.get(lane).is_some_and(Option::is_some);
                    if limited {
                        let lim = self.limits[lane].as_mut().expect("limited lane");
                        let front = q.lanes[lane][class].front_mut().expect("front class");
                        if !lim.admit(&mut front.step, now) {
                            self.held = earliest(self.held, Some(lim.ready_at()));
                            break;
                        }
                    }
                    let job = q.lanes[lane][class].pop_front().unwrap();
                    q.queued -= 1;
                    if let Err(e) = job.admit() {
                        refused.push((job, e));
                        continue;
                    }
                    let mut temp = None;
                    if job.needs_temp() {
                        match self.temp_slot() {
                            Ok(Some(t)) => temp = Some(t),
                            // Every chunk is in flight; one frees up soon.
                            Ok(None) => {
                                q.lanes[lane][class].push_front(job);
                                q.queued += 1;
                                break;
                            }
                            Err(e) => {
                                refused.push((job, e));
                                continue;
                            }
                        }
                    }
                    let mut jobs = vec![job];
                    let mut bytes = jobs[0].step.len;
                    let mut desc = if matches!(jobs[0].via, Via::Engine(_))
                        || matches!(jobs[0].kind, Kind::H2D | Kind::D2H | Kind::Paired)
                    {
                        jobs[0].desc_bytes()
                    } else {
                        0
                    };
                    let mut engine_copies_total = jobs[0].engine_copy_count();
                    while jobs.len() < MERGE_STEPS {
                        let Some(next) = q.lanes[lane][class].front() else {
                            break;
                        };
                        let cap = if limited {
                            self.limits[lane]
                                .as_ref()
                                .map_or(MERGE_BYTES, |l| l.burst().max(jobs[0].step.len))
                        } else {
                            MERGE_BYTES
                        };
                        if !jobs[0].merges_with(next)
                            || bytes + next.step.len > cap.min(MERGE_BYTES)
                        {
                            break;
                        }
                        let next_desc = next.desc_bytes();
                        if desc + next_desc > CALL_DESC {
                            break;
                        }
                        let next_engine_copies = next.engine_copy_count();
                        if next_engine_copies > 0
                            && engine_copies_total + next_engine_copies > MAX_ENGINE_COPIES
                        {
                            break;
                        }
                        let mut next = q.lanes[lane][class].pop_front().unwrap();
                        q.queued -= 1;
                        if let Err(e) = next.admit() {
                            refused.push((next, e));
                            continue;
                        }
                        if limited {
                            self.limits[lane]
                                .as_mut()
                                .expect("limited lane")
                                .charge(&mut next.step, now);
                        }
                        bytes += next.step.len;
                        desc += next_desc;
                        engine_copies_total += next_engine_copies;
                        jobs.push(next);
                    }
                    self.busy[lane] += 1;
                    groups.push(Group { jobs, temp });
                }
            }
        }
        for (job, e) in refused {
            job.fail(e);
        }
        for w in warm {
            w.answer(self.warm());
        }
        Taken::Groups(groups)
    }

    /// Builds both pipelines, the GPU staging chunks and peer access to the
    /// open GPUs whose copies with this one it runs.
    fn warm(&mut self) -> Result<()> {
        for i in 0..2 {
            self.pipe(i)?;
        }
        self.temp_buf()?;
        let me = self.gpu.ordinal;
        let others: Vec<u32> = self
            .inner
            .gpus
            .lock()
            .keys()
            .copied()
            .filter(|&o| o != me)
            .collect();
        for o in others {
            if self.inner.route(o, me) == Some(me) || self.inner.route(me, o) == Some(me) {
                self.peer(o)?;
            }
        }
        Ok(())
    }

    /// The GPU staging chunks, allocated on first use.
    fn temp_buf(&mut self) -> Result<&mut Temp> {
        if self.temp.is_none() {
            let buf = self
                .gpu
                .dev
                .alloc(self.inner.chunk * TEMP_SLOTS as u64)
                .map_err(map_err)?;
            self.temp = Some(Temp {
                buf,
                free: (0..TEMP_SLOTS).rev().collect(),
            });
        }
        Ok(self.temp.as_mut().expect("allocated above"))
    }

    /// A free GPU staging chunk; `None` while all are in flight.
    fn temp_slot(&mut self) -> Result<Option<usize>> {
        Ok(self.temp_buf()?.free.pop())
    }

    fn free_temp(&mut self, t: Option<usize>) {
        if let (Some(t), Some(temp)) = (t, self.temp.as_mut()) {
            temp.free.push(t);
        }
    }

    /// Pipeline `i` (1: expedited), built on first use and after a failure.
    fn pipe(&mut self, i: usize) -> Result<Arc<Pipe>> {
        if let Some(p) = &self.pipes[i] {
            return Ok(p.clone());
        }
        let priority = if i == 1 {
            self.inner.expedited_priority
        } else {
            kc::StreamPriority::Normal
        };
        let cfg = kc::StagerConfig {
            chunk_bytes: self.inner.chunk,
            slots: self.inner.stager_slots,
            desc_bytes: DESC_BYTES,
            max_ctas: self.inner.max_ctas,
            priority,
            numa: self.gpu.numa,
            ..kc::StagerConfig::default()
        };
        let dev = &self.gpu.dev;
        let stream = || dev.stream(priority).map_err(map_err);
        let p = Arc::new(Pipe {
            stager: kc::Stager::new(dev, cfg).map_err(map_err)?,
            streams: [stream()?, stream()?],
        });
        if self.built[i] {
            metrics::add(&self.inner.metrics.cuda_rebuilds, 1);
        }
        self.built[i] = true;
        self.pipes[i] = Some(p.clone());
        Ok(p)
    }

    /// Lets this GPU's kernels reach GPU `other`'s memory.
    fn peer(&mut self, other: u32) -> Result<()> {
        if other == self.gpu.ordinal {
            return Ok(());
        }
        if let Some(r) = self.peers.get(&other) {
            return r.clone();
        }
        let r = match self.inner.gpus.lock().get(&other).cloned() {
            Some(o) => self.gpu.dev.enable_peer_access(&o.dev).map_err(map_err),
            None => Err(Error::invalid(format!(
                "GPU {other} has no registered regions"
            ))),
        };
        self.peers.insert(other, r.clone());
        r
    }

    /// The meter of the path a job takes.
    fn meter(&mut self, j: &Job) -> Arc<Meter> {
        let (path, a, b) = match j.kind {
            Kind::H2D => (PathKind::H2D, self.gpu.ordinal, self.gpu.ordinal),
            Kind::D2H => (PathKind::D2H, self.gpu.ordinal, self.gpu.ordinal),
            Kind::Fill => (PathKind::D2D, self.gpu.ordinal, self.gpu.ordinal),
            _ => {
                let (a, b) = (j.dev(true).gpu, j.dev(false).gpu);
                (if a == b { PathKind::D2D } else { PathKind::P2P }, a, b)
            }
        };
        let paths = &self.inner.metrics.paths;
        self.meters
            .entry((path, a, b))
            .or_insert_with(|| {
                paths.meter(
                    path,
                    &if a == b {
                        format!("gpu{a}")
                    } else {
                        format!("gpu{a}->gpu{b}")
                    },
                )
            })
            .clone()
    }

    /// Enqueues one call for a group (one job, or merged jobs).
    fn issue(&mut self, mut g: Group) {
        let (lane, kind) = (g.jobs[0].lane, g.jobs[0].kind);
        let pipeline = lane / 2;
        let bytes: u64 = g.jobs.iter().map(|j| j.step.len).sum();
        let m = self.inner.metrics.clone();
        let enqueued = self.enqueue(&g, pipeline);
        // Metered from here: one-time setup inside the enqueue (pipelines,
        // peer access) is not the path's speed.
        let meter = self.meter(&g.jobs[0]);
        for j in &mut g.jobs {
            j.step.start(&meter);
        }
        match enqueued {
            Ok(Enqueued { done, key, pipe }) => {
                metrics::add(&m.cuda_calls, 1);
                metrics::add(&m.cuda_steps, g.jobs.len() as u64);
                for j in &g.jobs {
                    j.settle(Some((key, &done)));
                }
                self.flights.push(Flight {
                    done,
                    jobs: g.jobs,
                    lane,
                    temp: g.temp,
                    bytes,
                    kind,
                    pipeline,
                    pipe,
                });
            }
            Err((e, broken)) => {
                self.busy[lane] -= 1;
                // A gather or memset may already be writing the temporary
                // slot even when the following scatter rejects its descriptor.
                if let Some(pipe) = &self.pipes[pipeline]
                    && (broken || g.temp.is_some())
                {
                    pipe.drain();
                }
                if broken {
                    self.pipes[pipeline] = None;
                }
                self.free_temp(g.temp);
                for j in g.jobs {
                    j.fail(e.clone());
                }
            }
        }
    }

    /// The keel-cuda call(s) of a group. On failure, also says whether the
    /// pipeline may hold half-enqueued work and must be replaced (a refused
    /// request leaves it as it was).
    fn enqueue(&mut self, g: &Group, pipeline: usize) -> Result<Enqueued, (Error, bool)> {
        let fail = |e: kc::Error| {
            let broken = !matches!(e, kc::Error::InvalidArgument(_));
            (map_err(e), broken)
        };
        let pipe = self.pipe(pipeline).map_err(|e| (e, false))?;
        #[cfg(test)]
        if tests::FAIL_NEXT.swap(false, std::sync::atomic::Ordering::AcqRel) {
            return Err(fail(kc::Error::Broken(Box::new(
                kc::Error::InvalidArgument("injected failure".into()),
            ))));
        }
        let first = &g.jobs[0];
        for j in g.jobs.iter().filter(|j| j.kind.device_to_device()) {
            for other in [j.dev(true).gpu, j.dev(false).gpu] {
                self.peer(other).map_err(|e| (e, false))?;
            }
        }
        let dev = &self.gpu.dev;
        let out = u8::from(!first.kind.inbound());
        let stream = pipe.streams[out as usize].handle();
        if !matches!(first.via, Via::Kernel) {
            let done = Arc::new(dev.event(false).map_err(|e| (map_err(e), false))?);
            if let Some(ev) = first.after() {
                dev.stream_wait_event(stream, ev).map_err(fail)?;
            }
            // SAFETY: as for the kernel paths below; every range was resolved
            // from regions the steps hold until they complete.
            match &first.via {
                Via::Engine(_) => {
                    let submit = |copies: &[(u64, u64, u64)]| -> Result<(), (Error, bool)> {
                        if independent_writes(copies) {
                            unsafe { dev.memcpy_batch_async(copies, stream) }.map_err(fail)?;
                            metrics::add(&self.inner.metrics.cuda_engine_batches, 1);
                        } else {
                            for copy in copies {
                                unsafe {
                                    dev.memcpy_batch_async(std::slice::from_ref(copy), stream)
                                }
                                .map_err(fail)?;
                            }
                            metrics::add(
                                &self.inner.metrics.cuda_engine_batches,
                                copies.len() as u64,
                            );
                        }
                        Ok(())
                    };
                    // Merge single spans. Keep multi-extent engine batches
                    // separate to avoid large descriptor lists on the driver.
                    if g.jobs.len() > 1 && g.jobs.iter().all(|j| j.copies().len() == 1) {
                        let merged: Vec<_> = g.jobs.iter().map(|j| j.copies()[0]).collect();
                        submit(&merged)?;
                    } else {
                        for j in &g.jobs {
                            submit(j.copies())?;
                        }
                    }
                }
                Via::Memset(_) => {
                    for j in &g.jobs {
                        let Via::Memset(ext) = &j.via else {
                            unreachable!()
                        };
                        let Side::Fill(byte) = j.step.src else {
                            unreachable!("memsets fill")
                        };
                        for &(a, l) in ext {
                            unsafe { dev.memset_async(a, byte, l, stream) }.map_err(fail)?;
                        }
                    }
                }
                Via::Kernel => unreachable!("kernel steps do not merge with others"),
            }
            done.record(stream).map_err(fail)?;
            let key = pipe.key(2 + out);
            return Ok(Enqueued { done, key, pipe });
        }
        let stager = &pipe.stager;
        let order = kc::Order {
            after: None,
            after_event: first.after().map(|e| e.handle()),
        };
        let len = first.step.len;
        // SAFETY (all calls): the executor built every side from registered
        // regions that its transfers hold until the steps complete; staging
        // chunks belong to this call until it completes; peer access to
        // the other GPU is enabled above.
        let p = match first.kind {
            Kind::H2D => {
                let srcs: Vec<(*const u8, u64)> = g
                    .jobs
                    .iter()
                    .flat_map(|j| j.host().iter().map(|&(a, l)| (a as *const u8, l as u64)))
                    .collect();
                let ps: Vec<Parts> = g.jobs.iter().map(|j| parts(j.dev(false))).collect();
                let dst: Vec<kc::Paged<'_>> = ps.iter().flat_map(Parts::paged).collect();
                unsafe { stager.host_to_paged_v(&srcs, &dst, order) }.map_err(fail)?
            }
            Kind::D2H => {
                let dsts: Vec<(*mut u8, u64)> = g
                    .jobs
                    .iter()
                    .flat_map(|j| j.host().iter().map(|&(a, l)| (a as *mut u8, l as u64)))
                    .collect();
                let ps: Vec<Parts> = g.jobs.iter().map(|j| parts(j.dev(true))).collect();
                let src: Vec<kc::Paged<'_>> = ps.iter().flat_map(Parts::paged).collect();
                unsafe { stager.paged_to_host_v(&src, &dsts, order) }.map_err(fail)?
            }
            Kind::Gather => {
                let dst = parts(first.dev(false))
                    .contiguous()
                    .expect("classified as contiguous");
                let src = parts(first.dev(true));
                unsafe { stager.paged_to_device(&src.paged(), dst, len, order) }.map_err(fail)?
            }
            Kind::Scatter => {
                let src = parts(first.dev(true))
                    .contiguous()
                    .expect("classified as contiguous");
                let dst = parts(first.dev(false));
                unsafe { stager.device_to_paged(src, len, &dst.paged(), order) }.map_err(fail)?
            }
            Kind::Paired => {
                let pairs: Vec<_> = g
                    .jobs
                    .iter()
                    .map(|j| (parts(j.dev(true)), parts(j.dev(false))))
                    .collect();
                let src: Vec<_> = pairs.iter().flat_map(|(s, _)| s.paged()).collect();
                let dst: Vec<_> = pairs.iter().flat_map(|(_, d)| d.paged()).collect();
                let pending = unsafe { stager.paged_to_paged(&src, &dst, order) }.map_err(fail)?;
                metrics::add(&self.inner.metrics.cuda_paired_calls, 1);
                pending
            }
            Kind::Both => {
                let t = g.temp.expect("reserved when taken");
                let addr = self
                    .temp
                    .as_ref()
                    .expect("allocated with the reservation")
                    .buf
                    .ptr()
                    + t as u64 * self.inner.chunk;
                let (src, dst) = (parts(first.dev(true)), parts(first.dev(false)));
                let gathered = unsafe { stager.paged_to_device(&src.paged(), addr, len, order) }
                    .map_err(fail)?;
                let then = kc::Order {
                    after: None,
                    after_event: Some(gathered.event().handle()),
                };
                unsafe { stager.device_to_paged(addr, len, &dst.paged(), then) }.map_err(fail)?
            }
            Kind::Fill => {
                let Side::Fill(byte) = first.step.src else {
                    unreachable!("fills have a fill source")
                };
                let t = g.temp.expect("reserved when taken");
                let addr = self
                    .temp
                    .as_ref()
                    .expect("allocated with the reservation")
                    .buf
                    .ptr()
                    + t as u64 * self.inner.chunk;
                if let Some(ev) = first.after() {
                    dev.stream_wait_event(stream, ev).map_err(fail)?;
                }
                unsafe { dev.memset_async(addr, byte, len, stream) }.map_err(fail)?;
                let filled = dev.event(false).map_err(fail)?;
                filled.record(stream).map_err(fail)?;
                let then = kc::Order {
                    after: None,
                    after_event: Some(filled.handle()),
                };
                unsafe { stager.device_to_paged(addr, len, &parts(first.dev(false)).paged(), then) }
                    .map_err(fail)?
            }
        };
        let key = pipe.key(out);
        Ok(Enqueued {
            done: p.event_arc().clone(),
            key,
            pipe: pipe.clone(),
        })
    }
}

/// GPU tracking of one batch and of each of its operations, for
/// `Ticket::gpu_state` and `try_enqueue_wait`.
///
/// A caller's stream is made to wait only on events of GPU work already
/// enqueued: the wait is inserted once every GPU step of the scope has been
/// enqueued (or the scope has finished). Making the stream wait instead on
/// a host-memory flag set at completion would let it run ahead, but a
/// stream stalled on the host can deadlock the device: driver calls that
/// synchronise the context (module loads, frees) then wait for it while
/// holding locks the fabric's own GPU thread needs to finish the batch.
pub(crate) struct BatchGpu {
    cuda: Option<Weak<Inner>>,
    st: Mutex<Track>,
    cv: Condvar,
}

#[derive(Default)]
struct Track {
    done: bool,
    /// Per operation index, grown as operations register GPU steps.
    ops: Vec<OpTrack>,
    /// Order in which events were settled; a later event of a lane covers
    /// the earlier ones of that lane.
    seq: u64,
}

#[derive(Default)]
struct OpTrack {
    /// GPU steps expected but not yet enqueued (or refused).
    unissued: u64,
    finished: bool,
    /// Latest completion event per lane holding work of the operation.
    events: Vec<(LaneKey, u64, Arc<kc::Event>)>,
}

impl Track {
    fn op(&mut self, op: u32) -> &mut OpTrack {
        let i = op as usize;
        if self.ops.len() <= i {
            self.ops.resize_with(i + 1, OpTrack::default);
        }
        &mut self.ops[i]
    }

    /// Operations of a scope that have GPU tracking (others have no GPU
    /// work and never hold a scope back).
    fn scope<'a>(&'a self, scope: Option<&'a [u32]>) -> Box<dyn Iterator<Item = &'a OpTrack> + 'a> {
        match scope {
            None => Box::new(self.ops.iter()),
            Some(ops) => Box::new(ops.iter().filter_map(|&o| self.ops.get(o as usize))),
        }
    }

    fn state(&self, scope: Option<&[u32]>) -> GpuState {
        let all_finished = match scope {
            None => false,
            Some(ops) => ops
                .iter()
                .all(|&o| self.ops.get(o as usize).is_some_and(|t| t.finished)),
        };
        if self.done || all_finished {
            GpuState::Done
        } else if self.scope(scope).any(|o| !o.finished && o.unissued > 0) {
            GpuState::Pending
        } else {
            GpuState::Enqueued
        }
    }

    /// The events a stream waits on for the scope: the latest of each lane.
    fn events(&self, scope: Option<&[u32]>) -> Vec<Arc<kc::Event>> {
        let mut latest: Vec<(LaneKey, u64, &Arc<kc::Event>)> = Vec::new();
        for o in self.scope(scope).filter(|o| !o.finished) {
            for (lane, seq, ev) in &o.events {
                match latest.iter_mut().find(|(l, ..)| l == lane) {
                    Some(e) if e.1 < *seq => *e = (*lane, *seq, ev),
                    Some(_) => {}
                    None => latest.push((*lane, *seq, ev)),
                }
            }
        }
        latest.into_iter().map(|(_, _, e)| e.clone()).collect()
    }
}

impl BatchGpu {
    /// Expects `n` more GPU steps of operation `op`; called before they are
    /// dispatched.
    pub fn expect(&self, op: u32, n: u64) {
        if n > 0 {
            self.st.lock().op(op).unissued += n;
        }
    }

    /// One expected GPU step of `op` was enqueued (with the event of its
    /// lane) or will not be.
    fn settle(&self, op: u32, ev: Option<(LaneKey, &Arc<kc::Event>)>) {
        let mut st = self.st.lock();
        st.seq += 1;
        let seq = st.seq;
        let o = st.op(op);
        o.unissued = o.unissued.saturating_sub(1);
        if let Some((lane, ev)) = ev {
            match o.events.iter_mut().find(|(l, ..)| *l == lane) {
                Some(e) => *e = (lane, seq, ev.clone()),
                None => o.events.push((lane, seq, ev.clone())),
            }
        }
        if o.unissued == 0 {
            self.cv.notify_all();
        }
    }

    /// One expected GPU step of `op` was run by another backend (the NIC,
    /// through GPUDirect RDMA) and has finished, or will not run: its bytes
    /// are in place, so streams have nothing to wait on for it.
    pub fn settle_outside(&self, op: u32) {
        self.settle(op, None);
    }

    /// Operation `op` has finished: none of its GPU work is left to wait
    /// for, including steps that will never be dispatched (a failed chunk,
    /// a skipped operation).
    pub fn op_finished(&self, op: u32) {
        let mut st = self.st.lock();
        let o = st.op(op);
        o.finished = true;
        o.unissued = 0;
        o.events.clear();
        self.cv.notify_all();
    }

    /// Called once when the batch completes.
    pub fn complete(&self) {
        let mut st = self.st.lock();
        st.done = true;
        st.ops.clear();
        self.cv.notify_all();
    }

    /// `Done` once the batch, or every operation of `scope`, has finished;
    /// `Pending` while a GPU step of the scope is not enqueued.
    pub fn state(&self, scope: Option<&[u32]>) -> GpuState {
        self.st.lock().state(scope)
    }

    /// Makes `stream` wait for the GPU work of `scope` once it is all
    /// enqueued (see the type's documentation); `false` while it is not.
    /// A finished scope adds nothing.
    pub fn try_enqueue_wait(&self, stream: u64, scope: Option<&[u32]>) -> Result<bool> {
        self.enqueue_wait_inner(stream, scope, false)
    }

    /// [`try_enqueue_wait`](Self::try_enqueue_wait), blocking until the work
    /// is enqueued.
    pub fn enqueue_wait(&self, stream: u64, scope: Option<&[u32]>) -> Result<()> {
        self.enqueue_wait_inner(stream, scope, true).map(drop)
    }

    fn enqueue_wait_inner(&self, stream: u64, scope: Option<&[u32]>, block: bool) -> Result<bool> {
        let Some(cuda) = &self.cuda else {
            return Err(Error::Unsupported(
                "CUDA is not available in this process".into(),
            ));
        };
        let events = {
            let mut st = self.st.lock();
            loop {
                match st.state(scope) {
                    GpuState::Done => return Ok(true),
                    GpuState::Enqueued => break st.events(scope),
                    GpuState::Pending if !block => return Ok(false),
                    GpuState::Pending => self.cv.wait(&mut st),
                }
            }
        };
        // The fabric is gone only once every batch completed.
        let Some(inner) = cuda.upgrade() else {
            return Ok(true);
        };
        // Without an open GPU the batch cannot touch GPU memory.
        let Some(g) = inner.gpu_of_stream(stream)? else {
            return Ok(true);
        };
        for ev in events {
            g.dev.stream_wait_event(stream, &ev).map_err(map_err)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::loc::{Ids, Piece, Shape};
    use crate::{Batch, Fabric, FabricConfig, Loc, Op, Status, SubmitOpts, Transfer};

    /// Makes the next call a GPU thread enqueues fail as a broken pipeline.
    pub(crate) static FAIL_NEXT: AtomicBool = AtomicBool::new(false);

    fn side(pieces: Vec<Piece>, start: u64, len: u64) -> DevSide {
        let pieces: Arc<[Piece]> = pieces.into();
        let total = pieces.iter().map(Piece::len).sum();
        let cuda = Cuda {
            inner: None,
            why: String::new(),
        };
        DevSide {
            breaks: Arc::default(),
            gpu: 0,
            base: 1 << 40,
            shape: Arc::new(Shape::new(&pieces, 0, total).unwrap()),
            start,
            len,
            op: 0,
            batch: cuda.batch(),
            after: GpuGate::none(),
        }
    }

    /// Expands tensors into per-byte device addresses.
    fn bytes_of(ps: &[kc::Paged<'_>]) -> Vec<u64> {
        let mut out = Vec::new();
        for p in ps {
            for &pg in p.pages {
                let b = p.base + pg as u64 * p.stride;
                out.extend(b..b + p.page_len);
            }
        }
        out
    }

    #[test]
    fn pending_registration_can_reenter_activation_and_skips_expired_regions() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let region = fabric
            .alloc_host(
                4096,
                crate::HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let act = Mutex::new(Activation::default());
        act.lock()
            .pending
            .extend([Weak::new(), Arc::downgrade(&region.0.inner)]);
        let mut count = 0;
        pin_pending(act.lock(), |_| {
            assert!(act.try_lock().unwrap().pending.is_empty());
            count += 1;
        });
        assert_eq!(count, 1);
    }

    #[test]
    fn batch_writes_require_disjoint_destinations() {
        assert!(independent_writes(&[(32, 100, 16), (0, 100, 32)]));
        assert!(!independent_writes(&[(32, 100, 16), (0, 200, 33)]));
        assert!(!independent_writes(&[(0, 100, 8), (0, 100, 8)]));
    }

    #[test]
    fn parallel_fanout_requires_distinct_local_uplinks() {
        let gpu = |path: &str| (Some(std::path::PathBuf::from(path)), Some(0));
        let places = vec![
            gpu("/sys/devices/pci0000:15/0000:15:01.0/0000:18:00.0"),
            gpu("/sys/devices/pci0000:26/0000:26:01.0/0000:2a:00.0"),
            gpu("/sys/devices/pci0000:15/0000:15:01.0/0000:19:00.0"),
            (None, Some(0)),
        ];
        let pair = |i| [(0, Some(0)), (i, Some(0))];
        assert!(independent_uplinks(&places, Some(0), &pair(1)));
        assert!(!independent_uplinks(&places, Some(0), &pair(2)));
        assert!(!independent_uplinks(&places, Some(0), &pair(3)));
        assert!(!independent_uplinks(&places, Some(1), &pair(1)));
        assert!(!independent_uplinks(&places, None, &pair(1)));
    }

    #[test]
    fn dense_list_dma_checks_every_page_in_the_window() {
        let mut ids: Vec<_> = (17..40).collect();
        ids[0] = 3;
        ids[22] = 8;
        let page = 4032;
        let pieces = vec![Piece::Pages {
            base: 7,
            stride: page,
            len: page,
            ids: Ids::List(ids.into()),
        }];
        let start = page + 9;
        let len = 21 * page - 10;
        let d = side(pieces.clone(), start, len);
        let addr = d.base + 7 + 18 * page + 9;
        let host = Side::Mem(vec![(0x1000, len as usize)]);
        let copies = engine_copies(&Side::Device(d), &host, len, 128 << 10, 2 << 10).unwrap();
        assert_eq!(copies, [(0x1000, addr, len)]);
        // Crossing either non-contiguous boundary splits cleanly at the discontinuity.
        let d_head = side(pieces.clone(), 0, len);
        let head_copies =
            engine_copies(&Side::Device(d_head), &host, len, 128 << 10, 2 << 10).unwrap();
        assert_eq!(head_copies.len(), 2);
        assert_eq!(head_copies[0].2, page);
        assert_eq!(head_copies[1].2, len - page);
        // Scattered pages exceeding FEW_RANGES with average extent < direct_min fall back to kernel.
        let scattered: Vec<u32> = (0..20).map(|i| i * 3).collect();
        let scattered_pieces = vec![Piece::Pages {
            base: 0,
            stride: page,
            len: page,
            ids: Ids::List(scattered.into()),
        }];
        let scattered_len = 20 * page;
        let d_scat = side(scattered_pieces, 0, scattered_len);
        let host_scat = Side::Mem(vec![(0x1000, scattered_len as usize)]);
        assert!(
            engine_copies(
                &Side::Device(d_scat),
                &host_scat,
                scattered_len,
                128 << 10,
                2 << 10
            )
            .is_none()
        );
    }

    #[test]
    fn coalesced_extents_and_pinned_direct_path_support_paged_parts() {
        let cfg = CudaConfig::default();
        assert_eq!(cfg.max_ctas, 20);
        assert_eq!(cfg.direct_min_extent, 128 << 10);
        assert_eq!(cfg.pinned_direct_min_extent, 0);
        assert_eq!(
            crate::StagingConfig::default().host_bytes_per_numa,
            512 << 20
        );

        // 1. Contiguous sequential pages across multiple layers coalesce into multi-MB extents.
        let page_part = 12_288u64; // 12 KiB page part
        let seq_ids: Arc<[u32]> = (100..356).collect::<Vec<_>>().into(); // 256 contiguous pages = 3 MiB/layer
        let multi_layer: Arc<[Piece]> = (0..4)
            .map(|layer| Piece::Pages {
                base: layer * (512 * page_part),
                stride: page_part,
                len: page_part,
                ids: Ids::List(seq_ids.clone()),
            })
            .collect::<Vec<_>>()
            .into();
        let total = 4 * 256 * page_part;
        let shape = Shape::new(&multi_layer, 0, total).unwrap();
        // Coalesces 1024 page entries down to 4 multi-MB layer extents!
        assert_eq!(shape.extent_count(), 4);
        let host_extents: Vec<(usize, usize)> = shape
            .extents(0, total)
            .into_iter()
            .map(|(o, l)| (0x20_0000 + o as usize, l as usize))
            .collect();
        let dev = side(multi_layer.to_vec(), 0, total);
        let copies = engine_copies(
            &Side::Mem(host_extents),
            &Side::Device(dev),
            total,
            cfg.direct_min_extent,
            cfg.pinned_direct_min_extent,
        )
        .unwrap();
        assert_eq!(copies.len(), 4);
        assert!(copies.iter().all(|c| c.2 == 256 * page_part));

        // 2. By default (pinned_direct_min_extent = 0), finely fragmented paged extents
        // stay on staged/kernel paths; opting into 2 KiB permits bounded batches up to MAX_ENGINE_COPIES.
        let default_min =
            effective_host_direct_min(cfg.direct_min_extent, cfg.pinned_direct_min_extent);
        assert_eq!(default_min, 128 << 10);
        let opt_in_min = effective_host_direct_min(cfg.direct_min_extent, 2 << 10);
        for part_bytes in [2_560u64, 12_288u64] {
            let n_pages = MAX_ENGINE_COPIES;
            let frag_ids: Arc<[u32]> = (0..n_pages as u32)
                .map(|i| i * 2)
                .collect::<Vec<_>>()
                .into();
            let pieces: Arc<[Piece]> = vec![Piece::Pages {
                base: 0,
                stride: part_bytes,
                len: part_bytes,
                ids: Ids::List(frag_ids),
            }]
            .into();
            let len = n_pages * part_bytes;
            let frag_shape = Shape::new(&pieces, 0, len).unwrap();
            assert_eq!(frag_shape.extent_count(), n_pages);
            assert!(!host_direct_eligible(
                len,
                frag_shape.extent_count(),
                default_min
            ));
            assert!(host_direct_eligible(
                len,
                frag_shape.extent_count(),
                opt_in_min
            ));

            let host_mem: Vec<(usize, usize)> = frag_shape
                .extents(0, len)
                .into_iter()
                .map(|(o, l)| (0x40_0000 + o as usize, l as usize))
                .collect();
            let dev_side = side(pieces.to_vec(), 0, len);
            assert!(
                engine_copies(
                    &Side::Mem(host_mem.clone()),
                    &Side::Device(side(pieces.to_vec(), 0, len)),
                    len,
                    cfg.direct_min_extent,
                    cfg.pinned_direct_min_extent,
                )
                .is_none()
            );
            let direct_copies = engine_copies(
                &Side::Mem(host_mem),
                &Side::Device(dev_side),
                len,
                cfg.direct_min_extent,
                2 << 10,
            )
            .unwrap();
            assert_eq!(direct_copies.len(), n_pages as usize);
        }

        // Transfers exceeding MAX_ENGINE_COPIES always stay on scatter/gather kernels.
        let over_pages = MAX_ENGINE_COPIES + 1;
        let over_ids: Arc<[u32]> = (0..over_pages as u32)
            .map(|i| i * 2)
            .collect::<Vec<_>>()
            .into();
        let over_pieces: Arc<[Piece]> = vec![Piece::Pages {
            base: 0,
            stride: page_part,
            len: page_part,
            ids: Ids::List(over_ids),
        }]
        .into();
        let over_len = over_pages * page_part;
        let over_shape = Shape::new(&over_pieces, 0, over_len).unwrap();
        assert!(!host_direct_eligible(
            over_len,
            over_shape.extent_count(),
            opt_in_min
        ));
        let over_host: Vec<(usize, usize)> = over_shape
            .extents(0, over_len)
            .into_iter()
            .map(|(o, l)| (0x80_0000 + o as usize, l as usize))
            .collect();
        assert!(
            engine_copies(
                &Side::Mem(over_host),
                &Side::Device(side(over_pieces.to_vec(), 0, over_len)),
                over_len,
                cfg.direct_min_extent,
                2 << 10,
            )
            .is_none()
        );

        // Multi-page GPU <-> GPU transfers stay on scatter/gather kernels.
        let mut dst_gpu = side(multi_layer.to_vec(), 0, total);
        dst_gpu.gpu = 1;
        assert!(
            engine_copies(
                &Side::Device(side(multi_layer.to_vec(), 0, total)),
                &Side::Device(dst_gpu),
                total,
                cfg.direct_min_extent,
                2 << 10,
            )
            .is_none()
        );

        // Sub-2KiB fragmented extents do not qualify for pinned direct bypass.
        assert!(!host_direct_eligible(64 * 1024, 64, opt_in_min));
    }

    #[test]
    fn strided_range_includes_the_last_u32_page() {
        let ids = Ids::Range {
            first: u32::MAX - 1,
            count: 2,
        };
        let d = side(
            vec![Piece::Pages {
                base: 0,
                stride: 8,
                len: 4,
                ids,
            }],
            0,
            8,
        );
        assert_eq!(parts(&d).paged()[0].pages, &[u32::MAX - 1, u32::MAX]);
    }

    #[test]
    fn parts_keep_pages_as_lists_per_piece() {
        let ids: Arc<[u32]> = vec![7, 2, 9, 0, 4].into();
        let pieces = vec![
            Piece::Pages {
                base: 3,
                stride: 16,
                len: 10,
                ids: Ids::List(ids.clone()),
            },
            Piece::Span {
                offset: 4000,
                len: 7,
            },
            Piece::Pages {
                base: 1000,
                stride: 32,
                len: 10,
                ids: Ids::List(ids),
            },
            Piece::Pages {
                base: 2000,
                stride: 12,
                len: 6,
                ids: Ids::Range { first: 1, count: 4 },
            },
        ];
        let full = side(pieces.clone(), 0, 131);
        let all = bytes_of(&parts(&full).paged());
        assert_eq!(all.len(), 131);
        let whole = parts(&full);
        // One tensor per piece: page runs stay lists, the span is one range.
        assert_eq!(whole.items.len(), 4);
        for start in 0..131 {
            for len in [1, 9, 25, 131 - start] {
                let len = len.min(131 - start);
                let d = side(pieces.clone(), start, len);
                let p = parts(&d);
                assert_eq!(
                    bytes_of(&p.paged()),
                    all[start as usize..(start + len) as usize],
                    "start {start} len {len}"
                );
            }
        }
        let one = side(
            vec![Piece::Span {
                offset: 5,
                len: 100,
            }],
            20,
            30,
        );
        assert_eq!(parts(&one).contiguous(), Some((1 << 40) + 25));
        let within = side(
            vec![Piece::Pages {
                base: 0,
                stride: 64,
                len: 32,
                ids: Ids::List(vec![3, 1].into()),
            }],
            33,
            20,
        );
        assert_eq!(parts(&within).contiguous(), Some((1 << 40) + 64 + 1));
        let strided = side(
            vec![Piece::Pages {
                base: 8,
                stride: 32,
                len: 32,
                ids: Ids::Range { first: 2, count: 3 },
            }],
            0,
            96,
        );
        assert_eq!(parts(&strided).contiguous(), Some((1 << 40) + 72));
    }

    #[test]
    fn broken_pipeline_fails_its_steps_and_is_rebuilt() {
        let Ok(driver) = kc::Driver::load(None) else {
            return;
        };
        if driver.device_count().unwrap_or(0) == 0 || !kc::kernel_build().available() {
            return;
        }
        let dev = kc::Device::open(&driver, 0).unwrap();
        let buf = dev.alloc(1 << 20).unwrap();
        let f = Fabric::new(FabricConfig {
            name: format!("cuda-unit-{}", std::process::id()),
            ..FabricConfig::default()
        })
        .unwrap();
        let host = f.alloc_host(1 << 20, Default::default()).unwrap();
        // SAFETY: `buf` outlives the region and the batches below.
        let gpu = unsafe { f.register_device(0, buf.ptr(), 1 << 20, None) }.unwrap();
        let one = || {
            Batch::new(vec![Op::moves(vec![Transfer::new(
                Loc::span(&host, 0, 4096),
                Loc::span(&gpu, 0, 4096),
            )])])
        };
        assert!(f.submit(one(), SubmitOpts::default()).wait().is_ok());
        FAIL_NEXT.store(true, Ordering::Release);
        let c = f.submit(one(), SubmitOpts::default()).wait();
        assert_eq!(c.status, Status::Failed);
        assert!(matches!(c.failed[0].error, Error::Io(_)), "{c:?}");
        assert!(f.submit(one(), SubmitOpts::default()).wait().is_ok());
        let rebuilds = f
            .metrics()
            .into_iter()
            .find(|(k, _)| k == "cuda.pipeline_rebuilds")
            .unwrap()
            .1;
        assert_eq!(rebuilds, 1.0);
    }
}
