//! The per-process fabric: registration, sharing, peers, submission.

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::net::SocketAddr;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Weak};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::admission::{Admission, FabricLimits};
use crate::backend::copy::CopyPool;
use crate::backend::cuda::{Cuda, HostPin};
use crate::backend::file::{FileDevice, FileInner};
use crate::backend::loopback::{self, Loopback};
use crate::backend::rdma::{Mem, Rdma};
use crate::batch::{Batch, SubmitOpts};
use crate::completion::{Completion, CompletionQueue, EventFd, Ticket};
use crate::config::{FabricConfig, FileOpts, HostOpts, IoConfig, QosConfig};
use crate::control::Control;
use crate::exec::{self, Ctl, Sink, Submit};
use crate::host::HostMem;
use crate::metrics::{self, Metrics, PathEstimate};
use crate::numa::{self, Topology};
use crate::region::{
    Body, DeviceShare, Exports, HostBody, Link, Owner, Peer, PeerAddr, PeerInner, Region,
    RegionDesc, RegionInner, RemoteRegion,
};
use crate::staging::Staging;
use crate::threads::Threads;
use crate::wire::Blob;
use crate::{Error, Result};

static NEXT_FABRIC: AtomicU64 = AtomicU64::new(1);

/// Fabrics of this process by name, for loopback peers.
static REGISTRY: LazyLock<Mutex<HashMap<String, Weak<Core>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// What this process can do, probed at startup.
#[derive(Clone, Debug)]
pub struct Capabilities {
    /// GPUs; `None` when CUDA is unavailable.
    pub cuda: Option<CudaCaps>,
    /// Whether the file backend runs on io_uring (otherwise it uses
    /// `preadv`/`pwritev`, or is disabled when `FabricConfig::io` is `None`).
    pub io_uring: bool,
    /// RDMA NICs and transports; `None` without RDMA.
    pub rdma: Option<RdmaCaps>,
    /// Control channel listen address, when listening.
    pub control: Option<SocketAddr>,
    /// NUMA nodes with CPUs this process may use; empty when the host has no
    /// NUMA information.
    pub numa: Vec<NumaCaps>,
    /// Why configured backends are not available (one line each).
    pub unavailable: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct NumaCaps {
    pub node: u16,
    pub cpus: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct CudaCaps {
    pub gpus: Vec<GpuCaps>,
    /// `p2p[a][b]`: GPU `a` can access GPU `b` directly.
    pub p2p: Vec<Vec<bool>>,
}

#[derive(Clone, Debug)]
pub struct GpuCaps {
    pub ordinal: u32,
    pub name: String,
    pub numa: Option<u16>,
    pub memory: u64,
}

#[derive(Clone, Debug)]
pub struct RdmaCaps {
    /// The active transport provider.
    pub provider: String,
    /// One per rail, in rail order.
    pub nics: Vec<NicCaps>,
    /// Whether each rail takes new transfers (see
    /// [`Fabric::set_nic_enabled`]).
    pub enabled: Vec<bool>,
    /// Device memory is registered for direct NIC↔GPU transfers.
    pub gpudirect_rdma: bool,
    /// The kernel mechanism found for it (`nvidia_peermem`, `nv_peer_mem`,
    /// `dmabuf`), even when it is turned off.
    pub gpudirect: Option<String>,
    /// The latest imported VRAM registration result per visible GPU ordinal.
    pub imported_vram: Vec<ImportedVramRegistration>,
    /// The 32 most recent failed device registrations, oldest first.
    pub registration_failures: Vec<DeviceRegistrationFailure>,
}

/// Whether the current Fabric's rails can register imported device memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedVramRegistration {
    /// No registration has been attempted for this GPU.
    Untested,
    /// The last attempt registered the mapping on every rail.
    Supported,
    /// At least one rail rejected the last attempted registration.
    Unsupported,
}

impl ImportedVramRegistration {
    pub(crate) fn from_registered(registered: bool) -> Self {
        if registered {
            Self::Supported
        } else {
            Self::Unsupported
        }
    }
}

/// Diagnostic for a failed VRAM registration with the network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceRegistrationFailure {
    /// CUDA ordinal in this process.
    pub gpu: u32,
    /// Whether the Fabric mapped the memory through CUDA IPC.
    pub imported: bool,
    /// The failing rail and the error returned by RDMA.
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct NicCaps {
    pub name: String,
    pub gbps: f64,
    pub link_layer: String,
    /// GPUs that prefer this NIC (under the same PCIe switch, else on the
    /// same NUMA node).
    pub gpus: Vec<u32>,
    pub numa: Option<u16>,
}

/// A message from a peer's `Notify`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Notification {
    /// Name of the sending fabric.
    pub from: String,
    pub payload: Vec<u8>,
}

/// Received notifications; the eventfd is readable while some may be queued.
pub(crate) struct Notes {
    q: Mutex<NoteQueue>,
    cv: Condvar,
    fd: EventFd,
}

#[derive(Default)]
struct NoteQueue {
    pending: VecDeque<Notification>,
    bytes: usize,
}

impl NoteQueue {
    fn pop(&mut self) -> Option<Notification> {
        let note = self.pending.pop_front()?;
        self.bytes -= note.payload.len() + note.from.len();
        Some(note)
    }
}

pub(crate) struct Core {
    pub id: u64,
    pub name: String,
    pub chunk: u64,
    topo: Topology,
    pub copy: CopyPool,
    pub staging: Staging,
    pub cuda: Cuda,
    pub loopback: Loopback,
    io: Option<IoConfig>,
    io_uring: bool,
    threads: Arc<Threads>,
    qos: QosConfig,
    devices: Mutex<HashMap<u64, Arc<FileDevice>>>,
    exports: Arc<Exports>,
    pub completions: Arc<CompletionQueue>,
    notes: Notes,
    pub metrics: Arc<Metrics>,
    pub limits: FabricLimits,
    pub admission: Admission,
    closed: AtomicBool,
    rdma: Option<Arc<Rdma>>,
    pub control: Arc<Control>,
    unavailable: Vec<String>,
}

impl Core {
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub fn rdma(&self) -> Option<&Arc<Rdma>> {
        self.rdma.as_ref()
    }

    /// Rails in service, for striping (1 without RDMA).
    pub fn rails(&self) -> usize {
        self.rdma.as_ref().map_or(1, |n| n.rail_count())
    }

    pub(crate) fn import_shared_host(
        &self,
        fd: OwnedFd,
        len: u64,
        numa: Option<u16>,
    ) -> Result<Region> {
        let len_usize = host_len(len)?;
        // SAFETY: the received descriptor is live. HostMem::map_fd verifies
        // the shrink seal before the mapping can be registered.
        let mem = HostMem::map_fd(fd, len_usize, false)?;
        let body = HostBody {
            pin: HostPin::default(),
            mem: Arc::new(mem),
            numa,
            locked: false,
            shareable: true,
        };
        self.region(len, Body::Host(body), None)
    }

    /// A region's registration with the rails, for a peer to load.
    pub fn region_md(&self, r: &Region) -> Result<Vec<Blob>> {
        if r.read_guard().is_some() {
            return Ok(Vec::new());
        }
        match (&self.rdma, &r.inner().net) {
            (Some(n), Some(reg)) => Ok(n.region_md(reg)?.into_iter().map(Blob).collect()),
            _ => Ok(Vec::new()),
        }
    }

    /// An exported region that is still registered.
    pub fn exported(&self, id: u64) -> Option<Region> {
        let region = self
            .exports
            .lock()
            .get(&id)
            .and_then(Weak::upgrade)
            .map(Region);
        region.filter(|r| !r.is_quarantined())
    }

    pub fn export_region(&self, r: &Region) -> Result<RegionDesc> {
        self.export_for(r, false)
    }

    pub(crate) fn export_for(&self, r: &Region, _local: bool) -> Result<RegionDesc> {
        if r.inner().fabric != self.id {
            return Err(Error::invalid(format!(
                "region {} belongs to another fabric",
                r.id()
            )));
        }
        r.check_live()?;
        r.allow_plain_export()?;
        Ok(self.publish(r))
    }

    fn publish(&self, r: &Region) -> RegionDesc {
        self.exports.lock().insert(r.id(), Arc::downgrade(&r.0));
        self.describe(r)
    }

    pub(crate) fn describe(&self, r: &Region) -> RegionDesc {
        let (addr, gpu) = match r.info() {
            crate::RegionInfo::Host { .. } if r.read_guard().is_some() => (0, None),
            crate::RegionInfo::Host { addr, .. } => (addr, None),
            crate::RegionInfo::Device { gpu, addr, .. } => {
                (if r.inner().net.is_none() { 0 } else { addr }, Some(gpu))
            }
            crate::RegionInfo::File { .. } => (0, None),
        };
        RegionDesc {
            owner: self.name.clone(),
            id: r.id(),
            kind: r.kind(),
            len: r.len(),
            addr,
            gpu,
            align: r.align(),
            segment_breaks: match r.info() {
                crate::RegionInfo::Device { addr, .. } => r
                    .device_breaks()
                    .iter()
                    .filter_map(|&a| a.checked_sub(addr))
                    .filter(|&b| b > 0 && b < r.len())
                    .collect(),
                _ => vec![],
            },
        }
    }

    pub fn connect(self: &Arc<Self>, addr: &PeerAddr) -> Result<Peer> {
        self.connect_timeout(addr, self.control.timeout())
    }

    pub fn connect_timeout(self: &Arc<Self>, addr: &PeerAddr, timeout: Duration) -> Result<Peer> {
        match addr {
            PeerAddr::Loopback(name) => {
                let weak = REGISTRY.lock().get(name).cloned();
                let live = weak
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .filter(|c| !c.is_closed());
                if live.is_none() {
                    return Err(Error::PeerUnreachable(format!(
                        "no fabric named {name:?} in this process"
                    )));
                }
                Ok(Peer(Arc::new(PeerInner {
                    fabric: self.id,
                    name: name.clone(),
                    addr: addr.clone(),
                    link: Link::Loopback(weak.unwrap()),
                })))
            }
            PeerAddr::Tcp(_) | PeerAddr::Unix(_) => {
                self.control.connect_timeout(self, addr, timeout)
            }
        }
    }

    pub fn deliver(&self, n: Notification) -> Result<()> {
        let mut q = self.notes.q.lock();
        let len = n.payload.len() + n.from.len();
        if q.pending.len() >= self.limits.notifications
            || len > self.limits.notification_bytes - q.bytes
        {
            metrics::add(&self.metrics.notifications_rejected, 1);
            return Err(Error::NoSpace("notification queue is full".into()));
        }
        q.bytes += len;
        q.pending.push_back(n);
        if q.pending.len() == 1 {
            self.notes.fd.signal();
        }
        drop(q);
        self.notes.cv.notify_one();
        metrics::add(&self.metrics.notifications_received, 1);
        Ok(())
    }

    /// A new region; host memory is registered with the network rails.
    fn region(&self, len: u64, body: Body, owner: Option<Owner>) -> Result<Region> {
        let net = match (&body, &self.rdma) {
            (Body::Host(h), Some(n)) => {
                let backing: Owner = owner.clone().unwrap_or_else(|| h.mem.clone());
                Some(n.register(Mem::Dram, h.mem.ptr() as u64, len, Some(backing))?)
            }
            _ => None,
        };
        Ok(self.region_with(len, body, owner, net))
    }

    fn region_with(
        &self,
        len: u64,
        body: Body,
        owner: Option<Owner>,
        net: Option<crate::backend::rdma::Reg>,
    ) -> Region {
        self.region_view(len, body, owner, net, None)
    }

    // Different MR descriptions can cover the same physical base. They have
    // independent release receipts but cannot disagree on whether DMA is safe.
    fn region_view(
        &self,
        len: u64,
        body: Body,
        owner: Option<Owner>,
        net: Option<crate::backend::rdma::Reg>,
        base: Option<&Region>,
    ) -> Region {
        let exports = Arc::downgrade(&self.exports);
        Region::new(RegionInner {
            fabric: self.id,
            quarantined: base
                .map(|r| r.inner().quarantined.clone())
                .unwrap_or_default(),
            len,
            body,
            exports,
            net,
            _owner: owner,
            released: Default::default(),
            access: Default::default(),
        })
    }

    /// The rings of block device `dev` (on NUMA node `numa`), started on
    /// first use.
    fn device(&self, dev: u64, numa: Option<u16>, cfg: &IoConfig) -> Result<Arc<FileDevice>> {
        let mut devices = self.devices.lock();
        if let Some(d) = devices.get(&dev) {
            return Ok(d.clone());
        }
        let d = FileDevice::start(
            dev,
            cfg.clone(),
            self.staging.slots(),
            self.io_uring,
            numa,
            &self.threads,
            self.qos.file,
            self.metrics.clone(),
        )?;
        devices.insert(dev, d.clone());
        Ok(d)
    }

    pub fn limited(&self) -> bool {
        let q = &self.qos;
        q.copy.is_some() || q.file.is_some() || q.rail.is_some() || q.gpu.is_some()
    }

    /// A resource sleeping on a bandwidth debt may not dequeue for hours.
    /// Remove refused work on cancellation or expiry, never in-flight I/O.
    pub fn expire_queued(&self) {
        self.staging.expire();
        if self.qos.copy.is_some() {
            self.copy.expire();
        }
        if self.qos.file.is_some() {
            let devices: Vec<_> = self.devices.lock().values().cloned().collect();
            for d in devices {
                d.expire();
            }
        }
        if self.qos.rail.is_some()
            && let Some(n) = self.rdma()
        {
            n.expire();
        }
        if self.qos.gpu.is_some() {
            self.cuda.expire();
        }
    }

    /// Stops accepting batches, waits for the ones in flight, stops threads.
    fn shutdown(&self) {
        self.closed.store(true, Ordering::Release);
        {
            let mut reg = REGISTRY.lock();
            if reg
                .get(&self.name)
                .is_some_and(|w| std::ptr::eq(w.as_ptr(), self))
            {
                reg.remove(&self.name);
            }
        }
        if !self
            .admission
            .wait(Instant::now().checked_add(self.limits.shutdown_grace))
        {
            self.admission.cancel();
            self.control.disconnect();
            self.admission.wait(None);
        }
        self.copy.close();
        for (_, d) in self.devices.lock().drain() {
            d.close();
        }
        self.control.close();
        if let Some(n) = &self.rdma {
            n.close();
        }
        self.cuda.close();
    }
}

/// One per process: registers regions, connects peers and runs batches.
///
/// Dropping the fabric drains batches for [`FabricLimits::shutdown_grace`],
/// cancels remaining requests, then waits for local I/O before freeing memory.
pub struct Fabric {
    core: Arc<Core>,
}

impl Drop for Fabric {
    fn drop(&mut self) {
        // Completion callbacks and retained owners can drop the last handle
        // on a thread needed to drain another ticket, including on a peer.
        if crate::threads::on_worker() {
            self.core.closed.store(true, Ordering::Release);
            let core = self.core.clone();
            if std::thread::Builder::new()
                .name("keel-transport-drain".into())
                .spawn(move || core.shutdown())
                .is_ok()
            {
                return;
            }
        }
        self.core.shutdown();
    }
}

impl Fabric {
    pub fn new(cfg: FabricConfig) -> Result<Arc<Fabric>> {
        Self::with_limits(cfg, FabricLimits::default())
    }

    /// Constructs a fabric with explicit bounds for local and peer submissions.
    pub fn with_limits(cfg: FabricConfig, limits: FabricLimits) -> Result<Arc<Fabric>> {
        limits.validate()?;
        let chunk = cfg.staging.chunk_bytes;
        if !chunk.is_power_of_two() || !(64 << 10..=64 << 20).contains(&chunk) {
            return Err(Error::invalid(format!(
                "chunk_bytes {chunk} must be a power of two in [64 KiB, 64 MiB]"
            )));
        }
        if cfg
            .io
            .as_ref()
            .is_some_and(|io| io.max_io_bytes == 0 || io.queue_depth == 0)
        {
            return Err(Error::invalid(
                "io max_io_bytes and queue_depth must be positive",
            ));
        }
        let q = &cfg.qos;
        if [q.copy, q.file, q.gpu, q.rail].contains(&Some(0)) {
            return Err(Error::invalid(
                "QosConfig limits must be positive (None leaves a resource unlimited)",
            ));
        }
        let threads = Arc::new(Threads::new(&cfg.threads)?);
        let id = NEXT_FABRIC.fetch_add(1, Ordering::Relaxed);
        let name = if cfg.name.is_empty() {
            format!("keel-{}-{id}", std::process::id())
        } else {
            cfg.name.clone()
        };
        let topo = Topology::detect();
        let metrics = Arc::new(Metrics::default());
        let staging = Staging::new(
            &topo,
            cfg.staging.host_bytes_per_numa,
            chunk,
            metrics.clone(),
        )?;
        let copy = CopyPool::start(
            cfg.threads.copy_threads_per_numa,
            &threads,
            q.copy,
            metrics.clone(),
        )
        .map_err(|e| Error::os("spawn copy threads", e))?;
        let io_uring = cfg.io.is_some() && io_uring::IoUring::new(2).is_ok();
        let completions = Arc::new(CompletionQueue::new()?);
        let notes = Notes {
            q: Mutex::new(NoteQueue::default()),
            cv: Condvar::new(),
            fd: EventFd::new()?,
        };
        let control = Control::new(cfg.control.as_ref(), threads.clone())?;
        let mut unavailable = Vec::new();
        // Serialize process-wide driver initialization.
        static NATIVE_INIT: Mutex<()> = Mutex::new(());
        let init = NATIVE_INIT.lock();
        // Threads the driver and RDMA start here inherit the fabric's CPUs.
        let cuda = threads.confine(|| {
            Cuda::new(
                cfg.cuda.as_ref(),
                chunk,
                cfg.staging.device_bytes_per_gpu,
                &staging,
                metrics.clone(),
                threads.clone(),
                q.gpu,
            )
        });
        if cfg.cuda.is_some()
            && let Some(why) = cuda.off_reason()
        {
            unavailable.push(format!("cuda: {why}"));
        }
        let rdma = match &cfg.rdma {
            Some(nc) => {
                match threads.confine(|| {
                    Rdma::start(nc, &cuda.places(), threads.clone(), q.rail, metrics.clone())
                }) {
                    Ok(n) => {
                        let pools = staging.pools();
                        if let Err(e) = pools.iter().try_for_each(|p| {
                            let (addr, len) = p.range();
                            n.register_static(addr as u64, len as u64, p.clone())
                        }) {
                            n.close();
                            return Err(e);
                        }
                        Some(n)
                    }
                    Err(e) => {
                        unavailable.push(format!("rdma: {e}"));
                        None
                    }
                }
            }
            None => None,
        };
        drop(init);
        let core = Arc::new_cyclic(|me| Core {
            id,
            name: name.clone(),
            chunk,
            topo,
            copy,
            staging,
            cuda,
            loopback: Loopback { core: me.clone() },
            io: cfg.io.clone(),
            io_uring,
            threads,
            qos: cfg.qos.clone(),
            devices: Mutex::new(HashMap::new()),
            exports: Arc::new(Exports::default()),
            completions,
            notes,
            metrics,
            limits,
            admission: Admission::default(),
            closed: AtomicBool::new(false),
            rdma,
            control: Arc::new(control.with_core(me.clone())),
            unavailable,
        });
        {
            let control = Arc::downgrade(&core.control);
            let _ = core.exports.on_drop.set(Box::new(move |id| {
                if let Some(c) = control.upgrade() {
                    c.revoke(id);
                }
            }));
        }
        let fabric = Arc::new(Fabric { core });
        // On failure, dropping `fabric` stops every thread started so far.
        fabric.core.control.start()?;
        {
            let mut reg = REGISTRY.lock();
            if reg
                .get(&name)
                .and_then(Weak::upgrade)
                .is_some_and(|c| !c.is_closed())
            {
                drop(reg);
                // Dropping `fabric` stops the threads just started.
                return Err(Error::invalid(format!(
                    "a fabric named {name:?} already exists in this process"
                )));
            }
            reg.insert(name, Arc::downgrade(&fabric.core));
        }
        keel_observability::sources::register(&fabric.core, |c, out| c.admission.observe(out));
        keel_observability::sources::register(&fabric.core.metrics, Metrics::observe);
        Ok(fabric)
    }

    /// Sticky loss of a native DMA fence. Stop accepting KV work and
    /// retire the session without returning the affected pages for reuse.
    pub fn dma_unconfirmed(&self) -> bool {
        self.core.metrics.dma_unconfirmed()
    }

    /// Name peers use to reach this fabric.
    pub fn name(&self) -> &str {
        &self.core.name
    }

    pub fn capabilities(&self) -> Capabilities {
        let c = &self.core;
        let numa = if c.topo.numa {
            c.topo
                .nodes
                .iter()
                .map(|n| NumaCaps {
                    node: n.id,
                    cpus: n.cpus.clone(),
                })
                .collect()
        } else {
            Vec::new()
        };
        Capabilities {
            cuda: c.cuda.caps(),
            io_uring: c.io_uring,
            rdma: c.rdma.as_ref().map(|n| n.caps()),
            control: c.control.tcp_addr(),
            numa,
            unavailable: c
                .unavailable
                .iter()
                .cloned()
                .chain(c.threads.notes())
                .collect(),
        }
    }

    /// Allocates host memory (memfd-backed when shareable), bound to
    /// `opts.numa` and locked when requested.
    pub fn alloc_host(&self, len: u64, opts: HostOpts) -> Result<Region> {
        let mut regions = self.alloc_host_batch(&[(len, opts)])?;
        Ok(regions
            .pop()
            .expect("single host allocation returns one region"))
    }

    /// Allocates a batch of host regions in a single phased pipeline:
    /// 1. Reserves all mappings, NUMA bindings, and adaptive THP advice up front
    ///    so all `mmap_write_lock` setup finishes in sub-millisecond time.
    /// 2. Faults pages in parallel (`MADV_POPULATE_WRITE`) and pipelines
    ///    concurrent RDMA registration + CUDA host pinning without
    ///    starving `mmap_lock` readers (such as control-plane heartbeat threads).
    pub fn alloc_host_batch(&self, specs: &[(u64, HostOpts)]) -> Result<Vec<Region>> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let mut lens = Vec::with_capacity(specs.len());
        let mut total_bytes = 0u64;
        for &(len, _) in specs {
            lens.push(host_len(len)?);
            total_bytes = total_bytes.saturating_add(len);
        }

        // Fast path for small allocations (unit tests, small staging buffers):
        // avoid thread-pool and channel overhead.
        if total_bytes < (64 << 20) {
            let mut thp = crate::host::ThpBudget::detect();
            let mut out = Vec::with_capacity(specs.len());
            for (&(len, opts), len_usize) in specs.iter().zip(lens) {
                let mem =
                    HostMem::reserve(len_usize, opts.numa, opts.shareable, "keel-host", &mut thp)?;
                if opts.lock {
                    mem.populate_parallel(1)?;
                    mem.lock()?;
                }
                let numa = opts.numa.or_else(|| {
                    if opts.lock {
                        numa::page_node(mem.ptr())
                    } else {
                        None
                    }
                });
                let body = HostBody {
                    pin: HostPin::default(),
                    mem: Arc::new(mem),
                    numa,
                    locked: opts.lock,
                    shareable: opts.shareable,
                };
                out.push(self.host_region(len, body, None)?);
            }
            return Ok(out);
        }

        let started = Instant::now();
        let mut populate_time = Duration::ZERO;
        let mut lock_time = Duration::ZERO;
        let mut rdma_time = Duration::ZERO;
        let mut cuda_time = Duration::ZERO;
        // Phase 1: perform all mmap / mbind / madvise (mmap_write_lock) operations
        // up front before any long mmap_read_lock faulting or pinning begins.
        let mut thp = crate::host::ThpBudget::detect();
        let mut bodies = Vec::with_capacity(specs.len());
        for (&(_, opts), len_usize) in specs.iter().zip(lens) {
            let mem =
                HostMem::reserve(len_usize, opts.numa, opts.shareable, "keel-host", &mut thp)?;
            bodies.push(HostBody {
                pin: HostPin::default(),
                mem: Arc::new(mem),
                numa: opts.numa,
                locked: opts.lock,
                shareable: opts.shareable,
            });
        }

        let has_rdma = self.core.rdma().is_some();
        let any_locked = specs.iter().any(|&(_, opts)| opts.lock);
        let total_locked_4k: usize = bodies
            .iter()
            .filter(|b| b.locked)
            .map(|b| b.mem.map_len().saturating_sub(b.mem.thp_len()))
            .sum();
        let fault_workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(16);
        let mut order: Vec<usize> = (0..specs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(specs[i].0));

        // Workspace binding may open the anchor while the first region is
        // faulting. Decide whether CUDA can supply the lock only after that
        // work, without opening a GPU on behalf of a host-only caller.
        let first = order[0];
        if specs[first].1.lock || has_rdma {
            let start = Instant::now();
            bodies[first].mem.populate_parallel(fault_workers)?;
            populate_time += start.elapsed();
        }
        let cuda_active = self.core.cuda.pin_host_active();
        let defer_mlock_to_cuda =
            cuda_active && total_locked_4k >= (1 << 30) && crate::host::rlimit_memlock_unlimited();

        let mut net_regs: Vec<Option<crate::backend::rdma::Reg>> =
            (0..specs.len()).map(|_| None).collect();

        if !defer_mlock_to_cuda {
            // Complete all fault + chunked mlock before starting RDMA/CUDA so mlock's
            // mmap_write_lock never collides with long RDMA/GPU pinning calls.
            for &idx in &order {
                let opts = specs[idx].1;
                if idx != first && (opts.lock || has_rdma) {
                    let start = Instant::now();
                    bodies[idx].mem.populate_parallel(fault_workers)?;
                    populate_time += start.elapsed();
                }
                if opts.lock {
                    let start = Instant::now();
                    bodies[idx].mem.lock()?;
                    lock_time += start.elapsed();
                }
            }
        }

        // Close both queues before joining, including on a fault or registration error.
        // All registrations must retire before any mapping is released.
        let bodies_ref = &bodies;
        let registrations = std::thread::scope(|s| -> Result<Vec<_>> {
            let (rdma_tx, rdma_rx) = std::sync::mpsc::channel::<usize>();
            let rdma_elapsed = &mut rdma_time;
            let rdma_h = self
                .core
                .rdma()
                .map(|rdma| {
                    std::thread::Builder::new().spawn_scoped(s, move || -> Result<Vec<_>> {
                        let mut regs = Vec::with_capacity(specs.len());
                        for idx in rdma_rx {
                            let mem = &bodies_ref[idx].mem;
                            let start = Instant::now();
                            let reg = rdma.register(
                                Mem::Dram,
                                mem.ptr() as u64,
                                specs[idx].0,
                                Some(mem.clone()),
                            )?;
                            *rdma_elapsed += start.elapsed();
                            regs.push((idx, reg));
                        }
                        Ok(regs)
                    })
                })
                .transpose()
                .map_err(|e| Error::os("spawn RDMA registration worker", e))?;
            let (cuda_tx, cuda_rx) = std::sync::mpsc::channel::<usize>();
            let cuda_elapsed = &mut cuda_time;
            let lock_elapsed = &mut lock_time;
            let cuda_h = (cuda_active && any_locked)
                .then(|| {
                    std::thread::Builder::new().spawn_scoped(s, move || -> Result<()> {
                        for idx in cuda_rx {
                            let start = Instant::now();
                            let pinned = self.core.cuda.pin_host_body(&bodies_ref[idx]);
                            *cuda_elapsed += start.elapsed();
                            if !pinned && defer_mlock_to_cuda {
                                let start = Instant::now();
                                bodies_ref[idx].mem.lock()?;
                                *lock_elapsed += start.elapsed();
                            }
                        }
                        Ok(())
                    })
                })
                .transpose()
                .map_err(|e| Error::os("spawn CUDA registration worker", e))?;

            let mut fault = Ok(());
            for idx in order {
                let locked = specs[idx].1.lock;
                if idx != first && defer_mlock_to_cuda && (locked || has_rdma) {
                    let start = Instant::now();
                    if let Err(e) = bodies[idx].mem.populate_parallel(fault_workers) {
                        fault = Err(e);
                        break;
                    }
                    populate_time += start.elapsed();
                }
                if (has_rdma && rdma_tx.send(idx).is_err())
                    || (cuda_active && locked && cuda_tx.send(idx).is_err())
                {
                    break;
                }
            }
            drop(rdma_tx);
            drop(cuda_tx);
            let net = rdma_h.map(|h| h.join());
            let cuda = cuda_h.map(|h| h.join());
            fault?;
            if let Some(result) = cuda {
                result
                    .map_err(|_| Error::Io("CUDA batch registration thread panicked".into()))??;
            }
            match net {
                Some(result) => result
                    .map_err(|_| Error::Io("RDMA batch registration thread panicked".into()))?,
                None => Ok(Vec::new()),
            }
        })?;
        for (idx, reg) in registrations {
            net_regs[idx] = Some(reg);
        }

        let mut out = Vec::with_capacity(specs.len());
        for ((&(len, opts), mut body), net_reg) in specs.iter().zip(bodies).zip(net_regs) {
            if body.numa.is_none() && opts.lock {
                body.numa = numa::page_node(body.mem.ptr());
            }
            let r = self.core.region_with(len, Body::Host(body), None, net_reg);
            if opts.lock && !cuda_active {
                self.core.cuda.host_created(&r);
            }
            out.push(r);
        }
        keel_observability::Event::new("transport", "transport.host_batch")
            .num("bytes", total_bytes)
            .num("regions", specs.len() as u64)
            .num("non_thp_locked_bytes", total_locked_4k as u64)
            .flag("cuda_active", cuda_active)
            .flag("defer_mlock_to_cuda", defer_mlock_to_cuda)
            .duration("populate_us", populate_time)
            .duration("mlock_us", lock_time)
            .duration("rdma_us", rdma_time)
            .duration("cuda_us", cuda_time)
            .duration("duration_us", started.elapsed())
            .emit();
        Ok(out)
    }

    /// Registers caller memory. `opts.shareable` is not allowed: only memory
    /// from [`alloc_host`](Self::alloc_host) can be shared. The region holds
    /// `owner` (whatever keeps the memory alive) until the region and every
    /// operation using it are gone, so the caller may drop its own handle on
    /// the memory early.
    ///
    /// # Safety
    /// `[ptr, ptr + len)` must stay mapped and writable while `owner` lives
    /// (for all time when `owner` is `None`).
    pub unsafe fn register_host(
        &self,
        ptr: *mut u8,
        len: u64,
        opts: HostOpts,
        owner: Option<Owner>,
    ) -> Result<Region> {
        if opts.shareable {
            return Err(Error::invalid(
                "registered memory cannot be shared; allocate it with alloc_host",
            ));
        }
        // SAFETY: forwarded caller contract.
        let mem = unsafe { HostMem::borrowed(ptr, host_len(len)?, opts.lock)? };
        let numa = opts.numa.or_else(|| {
            if opts.lock {
                numa::page_node(ptr)
            } else {
                None
            }
        });
        let body = HostBody {
            pin: HostPin::default(),
            mem: Arc::new(mem),
            numa,
            locked: opts.lock,
            shareable: false,
        };
        self.host_region(len, body, owner)
    }

    /// A host region, registered with the network rails, and with the GPU
    /// driver when locked.
    fn host_region(&self, len: u64, body: HostBody, owner: Option<Owner>) -> Result<Region> {
        let r = self.core.region(len, Body::Host(body), owner)?;
        self.core.cuda.host_created(&r);
        Ok(r)
    }

    /// Registers GPU memory, such as an engine's KV tensors: `len` bytes at
    /// device address `ptr` on visible GPU `gpu` (the CUDA ordinal, as in
    /// `tensor.device.index`). Both ends of the range must be memory of that
    /// GPU. The region holds `owner` (such as a Python tensor) until the
    /// region and every operation using it are gone; the fabric never frees
    /// the memory. The first registration on a GPU opens its primary
    /// context (the one PyTorch uses) and starts its thread; the first on any
    /// GPU also registers locked host memory with the driver
    /// (`CudaConfig::pin_host`).
    ///
    /// With GPUDirect RDMA the memory is also registered with the network
    /// rails, so peers reach it one-sided and network transfers to and from
    /// it skip host staging; when that registration fails the region still
    /// works through staging.
    ///
    /// # Safety
    /// `[ptr, ptr + len)` must stay allocated on `gpu` while `owner` lives
    /// (for all time when `owner` is `None`).
    pub unsafe fn register_device(
        &self,
        gpu: u32,
        ptr: u64,
        len: u64,
        owner: Option<Owner>,
    ) -> Result<Region> {
        // SAFETY: forwarded caller contract.
        unsafe { self.device_region(gpu, ptr, len, owner, false) }
    }

    /// Registers device memory for one-sided peer access. A peer cannot
    /// stage through this process's host memory if registration fails.
    ///
    /// # Safety
    /// The same allocation and lifetime requirements as [`Self::register_device`] apply.
    pub unsafe fn register_device_rdma(
        &self,
        gpu: u32,
        ptr: u64,
        len: u64,
        owner: Option<Owner>,
    ) -> Result<Region> {
        let rdma = self
            .core
            .rdma
            .as_ref()
            .filter(|n| n.direct())
            .ok_or_else(|| Error::Unsupported("GPUDirect RDMA is unavailable".into()))?;
        let body = self.core.cuda.register_device(gpu, ptr, len)?;
        let net = rdma.register_device(gpu, ptr, len, false, owner.clone())?;
        Ok(self
            .core
            .region_with(len, Body::Device(body), owner, Some(net)))
    }

    /// Publish an exact mapped subset of a reserved VA. With a base, only
    /// additional segments acquire new registrations.
    ///
    /// # Safety
    /// Supply absolute addresses and split at allocation boundaries. Each
    /// segment must satisfy [`register_device`](Self::register_device) until
    /// its registration and all users have retired.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn register_device_segmented(
        &self,
        gpu: u32,
        ptr: u64,
        len: u64,
        segments: &[(u64, u64)],
        owner: Owner,
        rdma: bool,
        base: Option<&Region>,
    ) -> Result<Region> {
        let body = self
            .core
            .cuda
            .register_device_segmented(gpu, ptr, len, segments)?;
        let mut fresh = body.segments.clone();
        if let Some(base) = base {
            base.check_live()?;
            let Body::Device(b) = &base.inner().body else {
                return Err(Error::invalid("expected device base"));
            };
            if base.inner().fabric != self.core.id
                || b.gpu != gpu
                || b.ptr != ptr
                || base.len() != len
                || b.segments.is_empty()
                || b.segments.iter().any(|s| !fresh.contains(s))
                || (rdma && base.inner().net.is_none())
            {
                return Err(Error::invalid("incompatible base registration"));
            }
            fresh.retain(|s| !b.segments.contains(s));
        }
        let owner: Owner = if let Some(base) = base {
            Arc::new((owner, base.clone()))
        } else {
            owner
        };
        let net = if rdma {
            let rdma = self
                .core
                .rdma
                .as_ref()
                .filter(|n| n.direct())
                .ok_or_else(|| Error::Unsupported("GPUDirect RDMA unavailable".into()))?;
            Some(rdma.register_segments(
                crate::backend::rdma::Mem::Vram(gpu),
                &fresh,
                base.and_then(|r| r.inner().net.as_ref()),
                Some(owner.clone()),
            )?)
        } else {
            None
        };
        let view = self
            .core
            .region_view(len, Body::Device(body), Some(owner), net, base);
        view.check_live()?;
        Ok(view)
    }
    /// # Safety
    /// As [`register_device`](Self::register_device).
    unsafe fn device_region(
        &self,
        gpu: u32,
        ptr: u64,
        len: u64,
        owner: Option<Owner>,
        imported: bool,
    ) -> Result<Region> {
        let body = self.core.cuda.register_device(gpu, ptr, len)?;
        let net = match &self.core.rdma {
            Some(n) if n.direct() => n
                .register_device(gpu, ptr, len, imported, owner.clone())
                .ok(),
            _ => None,
        };
        Ok(self.core.region_with(len, Body::Device(body), owner, net))
    }

    /// Opens (creating if allowed) `path` as a region of `len` bytes, extending
    /// the file when it is shorter. Uses `O_DIRECT` when `opts.direct` is
    /// `true` (the default); `len`, every offset, and every transfer length
    /// must be multiples of the effective alignment.
    pub fn open_file(&self, path: &Path, len: u64, opts: FileOpts) -> Result<Region> {
        let Some(io) = &self.core.io else {
            return Err(Error::Unsupported("the file backend is disabled".into()));
        };
        let default_align = if opts.direct { 4096 } else { 1 };
        let min_align = if opts.direct { 512 } else { 1 };
        let align = opts.align.unwrap_or(default_align);
        if !align.is_power_of_two() || align < min_align || align as u64 > self.core.chunk {
            return Err(Error::invalid(format!(
                "file alignment {align} must be a power of two in [{min_align}, chunk_bytes]"
            )));
        }
        if len > i64::MAX as u64 {
            return Err(Error::invalid(
                "file region exceeds the signed file offset range",
            ));
        }
        if len == 0 || !len.is_multiple_of(align as u64) {
            return Err(Error::invalid(format!(
                "file region length {len} must be a positive multiple of {align}"
            )));
        }
        let open_flags = if opts.direct {
            libc::O_DIRECT | libc::O_CLOEXEC
        } else {
            libc::O_CLOEXEC
        };
        let mut open = OpenOptions::new();
        open.read(true).write(true);
        let file = if opts.ephemeral {
            if !opts.create {
                return Err(Error::invalid("ephemeral storage requires create"));
            }
            // Never resolve the diagnostic name or expose a linked inode, even during allocation.
            let dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            open.mode(0o600)
                .custom_flags(open_flags | libc::O_TMPFILE | libc::O_EXCL)
                .open(dir)
        } else {
            open.create(opts.create)
                .mode(0o644)
                .custom_flags(open_flags)
                .open(path)
        }
        .map_err(|e| match e.raw_os_error() {
            Some(libc::EINVAL | libc::EOPNOTSUPP) if opts.direct => Error::Unsupported(format!(
                "{}: the filesystem does not support O_DIRECT",
                path.display()
            )),
            _ => Error::os(format!("open {}", path.display()), e),
        })?;
        let meta = file
            .metadata()
            .map_err(|e| Error::os(format!("stat {}", path.display()), e))?;
        if opts.preallocate {
            // An existing sparse file can still run out of blocks during eviction.
            loop {
                // SAFETY: the descriptor is live and len fits off_t.
                if unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, len as libc::off_t) } == 0 {
                    break;
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                if !matches!(err.raw_os_error(), Some(libc::EOPNOTSUPP | libc::ENOSYS)) {
                    return Err(Error::os(
                        format!("preallocate {} to {len} bytes", path.display()),
                        err,
                    ));
                }
                if meta.len() < len {
                    file.set_len(len)
                        .map_err(|e| Error::os(format!("extend {}", path.display()), e))?;
                }
                break;
            }
        } else if meta.len() < len {
            file.set_len(len)
                .map_err(|e| Error::os(format!("extend {}", path.display()), e))?;
        }
        let numa = opts.numa.or_else(|| numa::block_device_node(meta.dev()));
        let dev = self.core.device(meta.dev(), numa, io)?;
        let inner = FileInner {
            file,
            path: path.to_path_buf(),
            align,
            direct: opts.direct,
            numa,
            dev,
            fixed_ok: AtomicBool::new(true),
        };
        self.core.region(len, Body::File(Arc::new(inner)), None)
    }

    /// A descriptor of a shareable host region's memory, for another
    /// process to [`import_host`](Self::import_host) (pass it with
    /// [`fdpass::send_fds`](crate::fdpass::send_fds)). The descriptor maps
    /// the memory from its start, so a slice must start there too.
    pub fn share_host(&self, r: &Region) -> Result<OwnedFd> {
        r.check_live()?;
        if r.inner().fabric != self.core.id {
            return Err(Error::invalid("region belongs to another fabric"));
        }
        let fd = r
            .host()
            .and_then(|h| h.mem.fd())
            .ok_or_else(|| Error::invalid("region is not shareable host memory"))?;
        if r.offset() != 0 {
            return Err(Error::invalid(
                "only a region handle starting at its memory's start can be shared",
            ));
        }
        r.allow_plain_export()?;
        fd.try_clone()
            .map_err(|e| Error::os("dup shared memory descriptor", e))
    }

    /// Maps the first `len` bytes of shared host memory received from another
    /// process. `fd` must be a memfd sealed against shrinking, as returned by
    /// [`share_host`](Self::share_host). The result is shareable in turn.
    pub fn import_host(&self, fd: OwnedFd, len: u64, opts: HostOpts) -> Result<Region> {
        let mem = HostMem::map_fd(fd, host_len(len)?, opts.lock)?;
        let numa = opts.numa.or_else(|| {
            if opts.lock {
                numa::page_node(mem.ptr())
            } else {
                None
            }
        });
        let body = HostBody {
            pin: HostPin::default(),
            mem: Arc::new(mem),
            numa,
            locked: opts.lock,
            shareable: true,
        };
        self.host_region(len, body, None)
    }

    /// Shares a device region's memory (a slice shares its range only) with
    /// another process of this node, which maps it with
    /// [`import_device`](Self::import_device). Memory from `cudaMalloc` /
    /// `cuMemAlloc`, and virtual memory management allocations created
    /// exportable as POSIX file descriptors, can be shared; the range must
    /// lie within one allocation (one mapping for the latter). Memory-pool
    /// allocations are [`Error::Unsupported`].
    ///
    /// The importer maps the whole allocation and may address the shared
    /// range only. The memory must stay allocated until every importer has
    /// released its region: freeing `cudaMalloc` memory that another process
    /// still maps is undefined behaviour.
    pub fn share_device(&self, r: &Region) -> Result<DeviceShare> {
        r.check_live()?;
        if r.inner().fabric != self.core.id {
            return Err(Error::invalid(format!(
                "region {} belongs to another fabric",
                r.id()
            )));
        }
        let crate::RegionInfo::Device { gpu, addr, len } = r.info() else {
            return Err(Error::invalid("region is not device memory"));
        };
        let (desc, fd) = self.core.cuda.share_device(gpu, addr, len)?;
        Ok(DeviceShare { desc, fd })
    }

    /// Maps device memory another process shared with
    /// [`share_device`](Self::share_device) into the GPU with the same PCI
    /// address, as a device region of its range. The region keeps the
    /// mapping until it and every operation using it are gone; each
    /// allocation is mapped once per process however often it is imported.
    /// The file descriptor of `s` is duplicated, so `s` may be dropped
    /// afterwards.
    pub fn import_device(&self, s: &DeviceShare) -> Result<Region> {
        let (gpu, ptr, len, mapping) = self.core.cuda.import_device(&s.desc, s.fd.as_ref())?;
        // SAFETY: the mapping, held as the region's owner, keeps the memory
        // mapped on `gpu` while the region lives.
        unsafe { self.device_region(gpu, ptr, len, Some(mapping), true) }
    }

    /// Import a complete, size-sealed shared allocation. Subranges belong to the layout.
    pub fn import_host_exact(&self, fd: OwnedFd, len: u64, opts: HostOpts) -> Result<Region> {
        use std::os::fd::AsRawFd;
        let raw = fd.as_raw_fd();
        let required = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK;
        // SAFETY: fd is owned for both queries and fstat initializes st on success.
        unsafe {
            let mut st = std::mem::zeroed();
            let seals = libc::fcntl(raw, libc::F_GET_SEALS);
            if seals < 0
                || seals & required != required
                || libc::fstat(raw, &mut st) != 0
                || len == 0
                || u64::try_from(st.st_size) != Ok(len)
                || libc::fcntl(raw, libc::F_GETFL) & libc::O_ACCMODE != libc::O_RDWR
            {
                return Err(Error::invalid(
                    "expected an exact read/write size-sealed memfd",
                ));
            }
        }
        self.import_host(fd, len, opts)
    }

    /// Register a locally imported mapping. The IPC owner outlives all Fabric readers.
    pub fn import_device_exact(
        &self,
        s: &DeviceShare,
        expected_gpu: u32,
        expected_len: u64,
        rdma: bool,
    ) -> Result<Region> {
        let (gpu, ptr, len, owner) = self.core.cuda.import_device(&s.desc, s.fd.as_ref())?;
        if gpu != expected_gpu || ptr == 0 || len != expected_len || len == 0 {
            return Err(Error::invalid("imported device or logical extent mismatch"));
        }
        if rdma {
            let rdma = self
                .core
                .rdma
                .as_ref()
                .filter(|n| n.direct())
                .ok_or_else(|| Error::Unsupported("GPUDirect RDMA is unavailable".into()))?;
            let body = self.core.cuda.register_device(gpu, ptr, len)?;
            let net = rdma.register_device(gpu, ptr, len, true, Some(owner.clone()))?;
            return Ok(self
                .core
                .region_with(len, Body::Device(body), Some(owner), Some(net)));
        }
        // SAFETY: the local mapping is retained through owner.
        unsafe { self.device_region(gpu, ptr, len, Some(owner), true) }
    }

    /// Tests a POSIX-fd VMM mapping on `gpu` by allocating it with the
    /// GPUDirect RDMA flag, exporting it and importing it in this process.
    /// Opens a CUDA context if needed. Returns an error if the allocation
    /// or import cannot run, or if GPUDirect is disabled. The result of an
    /// attempted registration is also recorded in `RdmaCaps::imported_vram`.
    pub fn probe_imported_vram(&self, gpu: u32) -> Result<ImportedVramRegistration> {
        let n = self
            .core
            .rdma
            .as_ref()
            .filter(|n| n.direct())
            .ok_or_else(|| Error::Unsupported("GPUDirect RDMA is not available".into()))?;
        self.core
            .cuda
            .with_imported_vram_probe(gpu, |ptr, len, owner| {
                ImportedVramRegistration::from_registered(
                    n.register_device(gpu, ptr, len, true, Some(owner)).is_ok(),
                )
            })
    }

    /// Opens GPU `gpu` and builds what its first transfers would otherwise
    /// build: the transfer pipelines and their streams, GPU staging, the
    /// kernels, peer access to the other open GPUs. These allocations
    /// synchronise the device implicitly, so a server calls this for each
    /// of its GPUs before taking traffic; batches afterwards do not stall
    /// behind the caller's running kernels. Blocks until done.
    pub fn warm_gpu(&self, gpu: u32) -> Result<()> {
        self.core.cuda.warm(gpu)
    }

    /// Makes `r` addressable by peers. The description is valid while the
    /// region is registered.
    pub fn export(&self, r: &Region) -> Result<RegionDesc> {
        self.core.export_region(r)
    }

    /// Exports a fresh host registration for read-only, versioned RemoteCopy sources.
    /// The guard receives (offset, length, epoch, generation). It must check the
    /// version and pin the bytes atomically, without waiting for transport work.
    /// Return None only for a definitively stale span ([`Error::StaleRead`]),
    /// never for temporary contention. A returned owner is held until the
    /// batch stops accessing memory. Capture the registration weakly to avoid cycles.
    /// Neither this registration nor its slices can also be exported for plain access.
    pub fn export_guarded(
        &self,
        r: &Region,
        guard: impl Fn(u64, u64, u64, u64) -> Option<Owner> + Send + Sync + 'static,
    ) -> Result<RegionDesc> {
        if r.inner().fabric != self.core.id || r.kind() != crate::RegionKind::Host {
            return Err(Error::invalid(
                "guarded export requires this fabric's host memory",
            ));
        }
        r.check_live()?;
        r.inner()
            .access
            .set(Some(Box::new(guard)))
            .map_err(|_| Error::invalid("registration already exported"))?;
        Ok(self.core.publish(r))
    }

    /// Makes a registration addressable for copies executed by this Fabric
    /// through its Unix listener. Device addresses stay in this process.
    pub fn export_local(&self, r: &Region) -> Result<RegionDesc> {
        self.core.export_for(r, true)
    }

    /// Retire the control connections of a quiescent, dedicated workload.
    /// Listeners remain available. Peers must reconnect and import fresh
    /// registrations before they can transfer data for the next assignment.
    pub fn disconnect_peers(&self) {
        self.core.control.disconnect();
    }

    pub fn connect(&self, addr: &PeerAddr) -> Result<Peer> {
        self.core.connect(addr)
    }

    /// Connects to `addr` with an explicit upper bound on dial and hello handshake time.
    pub fn connect_timeout(&self, addr: &PeerAddr, timeout: Duration) -> Result<Peer> {
        self.core.connect_timeout(addr, timeout)
    }

    /// Maximum duration of a single control operation on this fabric.
    pub fn control_timeout(&self) -> Duration {
        self.core.control.timeout()
    }

    /// A peer's region from its description.
    pub fn import(&self, peer: &Peer, d: &RegionDesc) -> Result<RemoteRegion> {
        self.import_timeout(peer, d, self.core.control.timeout())
    }

    /// Resolve a remote region within the caller's remaining budget. The
    /// fabric control timeout still bounds an individual network request.
    pub fn import_timeout(
        &self,
        peer: &Peer,
        d: &RegionDesc,
        timeout: Duration,
    ) -> Result<RemoteRegion> {
        if timeout.is_zero() {
            return Err(Error::TimedOut);
        }
        peer.check_fabric(self.core.id)?;
        d.validate_import()?;
        if d.owner != peer.name() {
            return Err(Error::invalid(format!(
                "region of {:?} imported from peer {:?}",
                d.owner,
                peer.name()
            )));
        }
        if let Link::Net(conn) = &peer.0.link {
            return crate::control::import(&self.core, conn, peer, d, timeout);
        }
        let pc = loopback::peer_core(peer)?;
        match pc.exported(d.id) {
            Some(r) if pc.describe(&r) == *d => {}
            _ => {
                return Err(Error::RegistrationInvalid(format!(
                    "{} does not export region {}",
                    peer.name(),
                    d.id
                )));
            }
        }
        Ok(RemoteRegion {
            peer: peer.clone(),
            desc: d.clone(),
        })
    }

    /// Starts a batch; never blocks. Errors, including malformed transfers,
    /// are reported in its [`Completion`]. GPU positions in
    /// `opts.gpu_after` and the operations' `gpu_after` are captured now.
    pub fn submit(&self, batch: Batch, opts: SubmitOpts) -> Ticket {
        exec::submit(&self.core, batch, self.submission(opts))
    }

    /// As [`submit`](Self::submit), returning admission errors immediately.
    /// Rejection creates no completion and sends no notification.
    pub fn try_submit(&self, batch: Batch, opts: SubmitOpts) -> Result<Ticket> {
        exec::try_submit(&self.core, batch, self.submission(opts))
    }

    /// Waits for the currently active fabric to become idle. New submissions
    /// remain possible. A timeout leaves every outstanding ticket live.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        self.core
            .admission
            .wait(Instant::now().checked_add(timeout))
    }

    fn submission(&self, opts: SubmitOpts) -> Submit {
        let ctl = Arc::new(Ctl::new(
            opts.deadline,
            opts.priority,
            self.core.cuda.batch(),
        ));
        let sink = Sink::Queue {
            queue: self.core.completions.clone(),
            notify: opts.notify,
        };
        Submit {
            ctl,
            gpu_after: opts.gpu_after,
            after: opts.after,
            sink,
        }
    }

    /// Readable (an eventfd) when completions may be queued.
    pub fn completion_fd(&self) -> RawFd {
        self.core.completions.fd()
    }

    /// Completions not yet taken through their [`Ticket`], in completion
    /// order. Re-arms [`completion_fd`](Self::completion_fd).
    pub fn drain_completions(&self) -> Vec<Completion> {
        self.core.completions.drain()
    }

    /// Readable (an eventfd) when notifications may be queued.
    pub fn notification_fd(&self) -> RawFd {
        self.core.notes.fd.raw()
    }

    pub fn drain_notifications(&self) -> Vec<Notification> {
        let mut q = self.core.notes.q.lock();
        self.core.notes.fd.reset();
        q.bytes = 0;
        q.pending.drain(..).collect()
    }

    /// Takes the oldest notification, waiting up to `timeout` (forever when
    /// `None`).
    pub fn wait_notification(&self, timeout: Option<Duration>) -> Option<Notification> {
        let until = timeout.and_then(|t| Instant::now().checked_add(t));
        let mut q = self.core.notes.q.lock();
        loop {
            if let Some(n) = q.pop() {
                if q.pending.is_empty() {
                    self.core.notes.fd.reset();
                }
                return Some(n);
            }
            match until {
                Some(u) => {
                    if self.core.notes.cv.wait_until(&mut q, u).timed_out() && q.pending.is_empty()
                    {
                        return None;
                    }
                }
                None => self.core.notes.cv.wait(&mut q),
            }
        }
    }

    /// Bandwidth and latency of each path class on each resource that has
    /// run steps (see [`PathEstimate`]), measured from completed steps.
    pub fn path_estimates(&self) -> Vec<PathEstimate> {
        self.core.metrics.paths.estimates()
    }

    /// Counters, gauges and measurements, by name:
    ///
    /// - `path.<path>.<priority>.{bytes,steps,queue_seconds,failed}`: per
    ///   path class (`host_copy`, `h2d`, `d2h`, `d2d`, `p2p`, `file_read`,
    ///   `file_write`, `net_read`, `net_write`) and priority, the bytes and
    ///   steps (chunk hops) that ran, the time steps waited in queues before
    ///   running, and the steps that failed;
    /// - `resource.<path>.<resource>.{busy_seconds,utilization}`: time some
    ///   step was running on the resource, also as a fraction of the
    ///   fabric's lifetime;
    /// - `qos.<class>.<resource>.{wait_seconds,throttled_bytes}`: for
    ///   resources with a background limit, how long background work at the
    ///   head of the queue waited for allowance, and the bytes that waited;
    /// - `inflight.{batches,destinations,bytes}` and `admission.rejected`;
    /// - `control.{queued_bytes,rejected,forced_disconnects}`, `notifications.rejected`;
    /// - backend counters: `copy.*`, `file.*`, `net.*`, `cuda.*` and others.
    pub fn metrics(&self) -> Vec<(String, f64)> {
        let mut out = self.core.metrics.snapshot();
        self.core.admission.metrics(&mut out);
        out
    }

    /// Takes a NIC's rail out of service for new transfers, or back in.
    /// Transfers already posted on it finish; peers keep using the other
    /// rails.
    pub fn set_nic_enabled(&self, nic: &str, enabled: bool) -> Result<()> {
        let n = self
            .core
            .rdma
            .as_ref()
            .ok_or_else(|| Error::Unsupported("the RDMA backend is not running".into()))?;
        n.set_enabled(nic, enabled)
    }

    /// Makes the NIC's rail fail its next transfers to every connected peer,
    /// as a broken link would. For fault-isolation tests.
    #[doc(hidden)]
    pub fn break_nic(&self, nic: &str) {
        if let Some(n) = &self.core.rdma {
            n.break_rail(nic);
        }
    }

    /// Unix socket path of the control channel, when listening on one.
    pub fn control_path(&self) -> Option<&Path> {
        self.core.control.unix_path().map(|p| p.as_path())
    }
}

fn host_len(len: u64) -> Result<usize> {
    usize::try_from(len)
        .ok()
        .filter(|&len| len > 0 && len <= isize::MAX as usize)
        .ok_or_else(|| Error::invalid("invalid host region length"))
}

#[cfg(test)]
mod allocation_tests {
    use super::*;

    #[cfg(feature = "rdma-mock")]
    fn simulated_fabric() -> Arc<Fabric> {
        use crate::{ControlConfig, RdmaConfig};
        let mut cfg = FabricConfig {
            cuda: None,
            rdma: Some(RdmaConfig {
                nics: vec!["mock".into()],
                gpudirect: false,
                ..Default::default()
            }),
            control: Some(ControlConfig {
                listen: Some("127.0.0.1:0".parse().unwrap()),
                ..Default::default()
            }),
            ..Default::default()
        };
        cfg.staging.host_bytes_per_numa = cfg.staging.chunk_bytes;
        Fabric::new(cfg).unwrap()
    }

    #[cfg(feature = "rdma-mock")]
    #[test]
    fn partial_post_without_a_fence_preserves_guard_and_denies_remote_reuse() {
        use crate::{Loc, Op, Transfer};
        let a = simulated_fabric();
        let b = simulated_fabric();
        let local = a.alloc_host(4096, HostOpts::default()).unwrap();
        let arena = b.alloc_host(4096, HostOpts::default()).unwrap();
        let pin = Arc::new(());
        let guard = Arc::downgrade(&pin);
        let desc = b
            .export_guarded(&arena, move |_, _, _, _| {
                guard.upgrade().map(|p| p as Owner)
            })
            .unwrap();
        let peer = a
            .connect(&PeerAddr::Tcp(b.capabilities().control.unwrap()))
            .unwrap();
        let remote = a.import(&peer, &desc).unwrap();
        b.core.rdma().unwrap().fail_fence();
        let op = Op::remote_copy(
            peer.clone(),
            vec![Transfer::new(
                Loc::guarded_span(&remote, 0, 4096, 1, 1),
                Loc::span(&local, 0, 4096),
            )],
        );
        let ticket = a.submit(Batch::new(vec![op]), SubmitOpts::default());
        let outcome = ticket.wait_timeout(Duration::from_secs(5)).unwrap();
        assert!(!outcome.is_ok());
        assert!(ticket.dma_unconfirmed() && local.is_quarantined());
        assert!(!peer.is_connected());
        assert!(b.wait_idle(Duration::from_secs(5)));
        assert!(b.dma_unconfirmed() && arena.is_quarantined());
        assert_eq!(Arc::strong_count(&pin), 2);
        assert!(
            b.try_submit(Batch::new(vec![]), SubmitOpts::default())
                .is_err()
        );
    }

    #[cfg(feature = "rdma-mock")]
    #[test]
    fn lost_write_completion_fences_remote_lease_but_releases_local_registration() {
        use crate::{Loc, Op, Transfer};
        let a = simulated_fabric();
        let b = simulated_fabric();
        let src = a.alloc_host(4096, HostOpts::default()).unwrap();
        let dst = b.alloc_host(4096, HostOpts::default()).unwrap();
        let peer = a
            .connect(&PeerAddr::Tcp(b.capabilities().control.unwrap()))
            .unwrap();
        let remote = a.import(&peer, &b.export(&dst).unwrap()).unwrap();
        a.core.rdma().unwrap().fail_write();
        let op = Op::moves(vec![Transfer::new(
            Loc::span(&src, 0, 4096),
            Loc::span(remote, 0, 4096),
        )]);
        let ticket = a.submit(Batch::new(vec![op]), SubmitOpts::default());
        assert!(!ticket.wait_timeout(Duration::from_secs(5)).unwrap().is_ok());
        assert!(ticket.dma_unconfirmed());
        assert!(!src.is_quarantined() && !a.dma_unconfirmed());
        assert!(!peer.is_connected());
    }

    #[cfg(feature = "rdma-mock")]
    #[test]
    fn unconfirmed_staging_write_is_visible_beyond_the_slot() {
        use crate::{Loc, Op, Transfer};
        let a = simulated_fabric();
        let b = simulated_fabric();
        let dst = b.alloc_host(4096, HostOpts::default()).unwrap();
        let peer = a
            .connect(&PeerAddr::Tcp(b.capabilities().control.unwrap()))
            .unwrap();
        let remote = a.import(&peer, &b.export(&dst).unwrap()).unwrap();
        a.core.rdma().unwrap().fail_fence();
        let op = Op::moves(vec![Transfer::fill(9, Loc::span(remote, 0, 4096))]);
        let ticket = a.submit(Batch::new(vec![op]), SubmitOpts::default());
        assert!(!ticket.wait_timeout(Duration::from_secs(5)).unwrap().is_ok());
        assert!(ticket.dma_unconfirmed() && a.dma_unconfirmed());
        assert!(
            a.metrics()
                .iter()
                .any(|(n, v)| n == "staging.quarantined_slots" && *v == 1.0)
        );
    }

    #[test]
    fn batch_preserves_input_order_and_releases_partial_reservations() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let opts = HostOpts {
            lock: false,
            shareable: true,
            numa: None,
        };
        assert!(
            fabric
                .alloc_host_batch(&[(64 << 20, opts), (isize::MAX as u64, opts)])
                .is_err()
        );
        let regions = fabric
            .alloc_host_batch(&[(4096, opts), (64 << 20, opts)])
            .unwrap();
        assert_eq!(regions[0].len(), 4096);
        assert_eq!(regions[1].len(), 64 << 20);
        assert!(fabric.share_host(&regions[1]).is_ok());
    }

    #[test]
    fn stalled_staging_waiters_settle_without_reusing_the_busy_slot() {
        use crate::{Loc, Op, Priority, Status, Transfer};

        let mut config = FabricConfig::default();
        config.staging.host_bytes_per_numa = config.staging.chunk_bytes;
        let fabric = Fabric::new(config).unwrap();
        let peer = fabric
            .connect(&PeerAddr::Loopback(fabric.name().to_owned()))
            .unwrap();
        let target = fabric.alloc_host(4096, HostOpts::default()).unwrap();
        let remote = fabric
            .import(&peer, &fabric.export(&target).unwrap())
            .unwrap();
        let held = fabric
            .core
            .staging
            .pools()
            .iter()
            .map(|pool| {
                let (tx, rx) = std::sync::mpsc::channel();
                let gate = Arc::new(Ctl::new(None, Priority::Normal, fabric.core.cuda.batch()));
                pool.acquire(
                    Priority::Normal,
                    gate,
                    Box::new(move |slot| tx.send(slot).unwrap()),
                );
                rx.recv().unwrap().unwrap()
            })
            .collect::<Vec<_>>();
        let submit = |deadline| {
            let transfer = Transfer::fill(7, Loc::span(&remote, 0, 4096));
            fabric.submit(
                Batch::new(vec![Op::moves(vec![transfer])]),
                SubmitOpts {
                    priority: Priority::Expedited,
                    deadline,
                    ..Default::default()
                },
            )
        };
        let cancelled = submit(None);
        assert!(cancelled.try_get().is_none());
        cancelled.cancel();
        let timed = submit(Some(Instant::now() + Duration::from_millis(25)));
        assert_eq!(
            cancelled
                .wait_timeout(Duration::from_secs(1))
                .unwrap()
                .status,
            Status::Cancelled
        );
        assert_eq!(
            timed.wait_timeout(Duration::from_secs(1)).unwrap().status,
            Status::TimedOut
        );
        let live = submit(None);
        assert!(live.try_get().is_none());
        drop(held);
        assert!(live.wait_timeout(Duration::from_secs(1)).unwrap().is_ok());
    }

    #[test]
    fn rejects_unrepresentable_file_offsets_before_creating_the_file() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let opts = FileOpts {
            direct: false,
            ..Default::default()
        };
        assert!(matches!(
            fabric.open_file(Path::new("/dev/null/invalid"), 1 << 63, opts),
            Err(Error::Invalid(_))
        ));
    }
}
