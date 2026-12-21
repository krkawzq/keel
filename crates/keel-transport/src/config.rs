use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

/// Configuration of one [`Fabric`](crate::Fabric).
#[derive(Clone, Debug)]
pub struct FabricConfig {
    /// Unique name of this process in the cluster; peers address it by this
    /// name. Empty picks `keel-<pid>-<n>`.
    pub name: String,
    pub threads: ThreadConfig,
    pub staging: StagingConfig,
    /// File backend; `None` disables files.
    pub io: Option<IoConfig>,
    pub cuda: Option<CudaConfig>,
    /// Cross-node backend; `None` disables it.
    pub rdma: Option<RdmaConfig>,
    /// Control channel listeners; `None` listens nowhere (this fabric can
    /// still connect to others).
    pub control: Option<ControlConfig>,
    /// Bandwidth limits of background work.
    pub qos: QosConfig,
}

impl Default for FabricConfig {
    fn default() -> Self {
        FabricConfig {
            name: String::new(),
            threads: ThreadConfig::default(),
            staging: StagingConfig::default(),
            io: Some(IoConfig::default()),
            cuda: Some(CudaConfig::default()),
            rdma: None,
            control: None,
            qos: QosConfig::default(),
        }
    }
}

/// The transport's own threads: copy threads, I/O rings, GPU threads,
/// rails, control connections and listeners, the timer, and the threads
/// RDMA workers and the CUDA driver start for the fabric.
#[derive(Clone, Debug)]
pub struct ThreadConfig {
    /// CPU copy threads per NUMA node of `cpus` (see `bind_numa`). 0 picks
    /// `min(8, CPUs of the node in cpus)`.
    pub copy_threads_per_numa: usize,
    /// CPUs every thread of the transport runs on, such as the cores left
    /// over by the caller's scheduler threads. Copy threads get one group per
    /// NUMA node in this set, pinned to that node's CPUs in it. `None` uses
    /// the CPUs the thread creating the fabric may run on.
    pub cpus: Option<Vec<usize>>,
    /// How long an idle polling thread (copy threads, GPU threads, rails)
    /// keeps polling for work or completions before it sleeps; zero sleeps
    /// at once. Work arriving within it starts without a thread wake-up
    /// (tens of microseconds); each idle period costs up to this much CPU
    /// per thread.
    pub spin: Duration,
    /// Run the threads serving a resource on its NUMA node's CPUs within
    /// `cpus`: copy threads per node, I/O rings by block device, GPU threads
    /// by GPU, rails by NIC.
    /// A resource without a known node, or whose node has no CPU in `cpus`,
    /// is served from all of `cpus`, noted in `Capabilities::unavailable`.
    /// Control connections, listeners and the timer only keep to `cpus`.
    pub bind_numa: bool,
}

impl Default for ThreadConfig {
    fn default() -> Self {
        ThreadConfig {
            copy_threads_per_numa: 0,
            cpus: None,
            spin: Duration::from_micros(50),
            bind_numa: true,
        }
    }
}

/// Bandwidth limits of `Background` work, in bytes per second per resource
/// instance; `None` leaves the resource unlimited. `Expedited` and `Normal`
/// work is never limited, and a resource whose background work is out of
/// allowance keeps serving more urgent work in the meantime.
#[derive(Clone, Debug, Default)]
pub struct QosConfig {
    /// Copy threads of each NUMA node.
    pub copy: Option<u64>,
    /// I/O rings of each block device (reads and writes together).
    pub file: Option<u64>,
    /// Each GPU, per direction (into the GPU, out of it).
    pub gpu: Option<u64>,
    /// Each network rail (reads and writes together).
    pub rail: Option<u64>,
}

/// Staging memory for paths that need an intermediate hop, and the chunk
/// size of pipelined transfers.
#[derive(Clone, Debug)]
pub struct StagingConfig {
    /// Locked host staging memory per NUMA node, split into chunk-sized
    /// slots; it bounds how many chunks of staged paths are in flight.
    pub host_bytes_per_numa: u64,
    /// GPU staging memory per device, used by the GPU pipelines of each
    /// device that has registered regions (see `CudaConfig`).
    pub device_bytes_per_gpu: u64,
    /// Pipeline chunk: a power of two in [64 KiB, 64 MiB]; 4–16 MiB lets
    /// disks, copies and links overlap without long queues.
    pub chunk_bytes: u64,
}

impl Default for StagingConfig {
    fn default() -> Self {
        StagingConfig {
            host_bytes_per_numa: 512 << 20,
            device_bytes_per_gpu: 64 << 20,
            chunk_bytes: 8 << 20,
        }
    }
}

/// io_uring settings of the file backend.
#[derive(Clone, Debug)]
pub struct IoConfig {
    /// Rings (one thread each) per block device.
    pub rings_per_device: usize,
    /// Submission queue depth of each ring.
    pub queue_depth: u32,
    /// Largest single read or write; a chunk is split into I/Os of at most
    /// this size so one ring keeps several in flight.
    pub max_io_bytes: u32,
}

impl Default for IoConfig {
    fn default() -> Self {
        IoConfig {
            rings_per_device: 4,
            queue_depth: 64,
            max_io_bytes: 1 << 20,
        }
    }
}

/// GPU support. `FabricConfig::cuda = None` disables it; otherwise the
/// driver is loaded when the fabric starts, and a missing driver only makes
/// `Capabilities::cuda` `None`.
#[derive(Clone, Debug)]
pub struct CudaConfig {
    /// `libcuda.so.1` to load; `None` searches the usual locations.
    pub lib_path: Option<PathBuf>,
    /// Register locked host regions (`HostOpts::lock`) and the host staging
    /// memory with the driver once a GPU is in use, so copies between them
    /// and GPUs run as direct DMA. Without it every host ↔ GPU transfer is
    /// staged through host staging by the CPU.
    pub pin_host: bool,
    /// Let one GPU's kernels reach another's memory directly (NVLink or
    /// PCIe peer access) for GPU ↔ GPU transfers; otherwise they are staged
    /// through host memory.
    pub peer_access: bool,
    /// Grid cap of every scatter and gather kernel the fabric launches; 0
    /// means one block per SM. Defaults to 20 to bound SM preemption of
    /// concurrent decode CUDA graphs during background transfers and fanout.
    pub max_ctas: u32,
    /// Scheduling priority of the streams of the `Expedited` pipeline.
    pub expedited_priority: StreamPriority,
    /// Smallest average coalesced extent length for handing host ↔ GPU and
    /// GPU ↔ GPU copies to the copy engines (`cuMemcpyBatchAsync`) rather
    /// than the scatter and gather kernels. A transfer of a few ranges
    /// (at most 8) qualifies whatever their lengths; copies within one GPU
    /// always use the kernels.
    pub direct_min_extent: u64,
    /// Smallest average coalesced extent length for registered pinned host
    /// regions to bypass the CPU staging bounce buffer and transfer directly
    /// with GPUs. Defaults to 0, inheriting `direct_min_extent` so finely
    /// paged host transfers use staged scatter/gather kernels rather than
    /// large scattered copy-engine batches.
    pub pinned_direct_min_extent: u64,
    /// How a transfer from host memory to several GPUs reaches them.
    pub fanout: FanoutPolicy,
}

impl Default for CudaConfig {
    fn default() -> Self {
        CudaConfig {
            lib_path: None,
            pin_host: true,
            peer_access: true,
            max_ctas: 20,
            expedited_priority: StreamPriority::High,
            direct_min_extent: 128 << 10,
            pinned_direct_min_extent: 0,
            fanout: FanoutPolicy::Auto,
        }
    }
}

/// Scheduling priority of the fabric's GPU streams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StreamPriority {
    /// The context's greatest priority: scheduled ahead of normal-priority
    /// work such as most model kernels.
    #[default]
    High,
    Normal,
}

/// Fan-out of one host source to several GPUs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FanoutPolicy {
    /// Parallel for pinned spans up to 128 MiB on two to four local
    /// GPUs with independent PCIe uplinks. Otherwise relay if every
    /// destination pair has peer access, or read in parallel.
    #[default]
    Auto,
    /// One host-to-GPU copy into the destination GPU closest to the source's
    /// NUMA node, forwarded from there to the others over peer access.
    /// Falls back to `Parallel` when no destination GPU reaches all others.
    Relay,
    /// Every GPU reads the source over its own link.
    Parallel,
}

/// The cross-node backend.
#[derive(Clone, Debug)]
pub struct RdmaConfig {
    /// One port per NIC. An empty list or `auto` selects fast physical ports.
    pub nics: Vec<String>,
    /// Override the local RoCE source GID index. None prefers an IPv4 RoCE v2 GID.
    pub gid_index: Option<u8>,
    /// Register device memory for direct NIC↔GPU transfers when the host
    /// supports GPUDirect RDMA; otherwise network transfers to and from GPU
    /// memory go through host staging.
    pub gpudirect: bool,
    /// Requests each rail keeps posted; further chunks wait in the rail's
    /// priority queue.
    pub inflight_per_rail: usize,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        RdmaConfig {
            gid_index: None,
            nics: Vec::new(),
            gpudirect: true,
            inflight_per_rail: 16,
        }
    }
}

/// The control channel.
#[derive(Clone, Debug)]
pub struct ControlConfig {
    /// TCP listen address (port 0 picks one; see
    /// [`Capabilities::control`](crate::Capabilities::control)).
    pub listen: Option<SocketAddr>,
    /// Unix socket path to listen on, for peers on this node.
    pub unix: Option<PathBuf>,
    /// Limit on connecting, setup requests, stalled writes and the
    /// acknowledgement of a cancelled remote copy.
    pub timeout: Duration,
}

impl Default for ControlConfig {
    fn default() -> Self {
        ControlConfig {
            listen: None,
            unix: None,
            timeout: Duration::from_secs(10),
        }
    }
}

/// Options of host memory regions.
#[derive(Clone, Copy, Debug)]
pub struct HostOpts {
    /// NUMA node to bind new memory to; for registered or imported memory
    /// it only declares the node (detected from the first page when `None`).
    pub numa: Option<u16>,
    /// Lock the pages (`mlock`), which also faults them in.
    pub lock: bool,
    /// Back new memory with a memfd so [`Fabric::share_host`](crate::Fabric::share_host)
    /// can hand it to other processes. Private fabric allocations are excluded
    /// from forked children, including during pre-exec callbacks.
    pub shareable: bool,
}

impl Default for HostOpts {
    fn default() -> Self {
        HostOpts {
            numa: None,
            lock: true,
            shareable: false,
        }
    }
}

/// Options of file regions.
#[derive(Clone, Copy, Debug)]
pub struct FileOpts {
    /// Allocate an unnamed inode in the parent directory. The path is diagnostic only.
    pub ephemeral: bool,
    /// Create the file when missing.
    pub create: bool,
    /// Reserve blocks for the whole region up front (`fallocate`), so later
    /// writes cannot run out of space; otherwise the file is only extended.
    pub preallocate: bool,
    /// Open with `O_DIRECT` (default `true`). When `false`, opens buffered so
    /// sub-block extents (such as 2176-byte KV parts) or filesystems without
    /// `O_DIRECT` work transparently, with page-cache eviction hints on I/O.
    pub direct: bool,
    /// Alignment of file offsets, lengths and memory addresses: a power of two
    /// of at least 512 when `direct` is `true` (`None` uses 4096), or at least
    /// 1 when `direct` is `false` (`None` uses 1).
    pub align: Option<u32>,
    /// NUMA node of the device; `None` reads it from sysfs when possible.
    pub numa: Option<u16>,
}

impl Default for FileOpts {
    fn default() -> Self {
        FileOpts {
            ephemeral: false,
            create: true,
            preallocate: true,
            direct: true,
            align: None,
            numa: None,
        }
    }
}
