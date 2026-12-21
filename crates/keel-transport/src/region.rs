//! Registered regions, their serialisable descriptions, peers and imported
//! remote regions.

use std::collections::HashMap;
use std::fmt;
use std::net::SocketAddr;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::backend::cuda::HostPin;
use crate::backend::file::FileInner;
use crate::backend::rdma::Reg;
use crate::control::Conn;
use crate::fabric::Core;
use crate::host::HostMem;
use crate::{Error, Result};

// A peer may reconnect to the same name, port and VA after process
// replacement. Randomize the ID sequence once, outside the transfer path.
static NEXT_REGION: std::sync::LazyLock<AtomicU64> = std::sync::LazyLock::new(|| {
    use std::hash::{BuildHasher, Hasher, RandomState};
    AtomicU64::new(RandomState::new().build_hasher().finish().max(1))
});

pub(crate) fn next_region_id() -> u64 {
    loop {
        let id = NEXT_REGION.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

/// Regions a fabric exported, by id. Weak: exporting does not keep a region
/// alive, and a dropped region stops resolving for its peers (who are told,
/// through `on_drop`, so they stop using it before touching the memory).
#[derive(Default)]
pub(crate) struct Exports {
    map: Mutex<HashMap<u64, Weak<View>>>,
    pub on_drop: std::sync::OnceLock<Box<dyn Fn(u64) + Send + Sync>>,
}

impl Exports {
    pub fn lock(&self) -> parking_lot::MutexGuard<'_, HashMap<u64, Weak<View>>> {
        self.map.lock()
    }
}

/// A registered location, or a sub-range of one ([`Region::slice`]).
/// Cloning is cheap; the registration (and the memory of regions the fabric
/// allocated) lives until the last handle and the last in-flight operation
/// using it are gone.
#[derive(Clone)]
pub struct Region(pub(crate) Arc<View>);

/// One handle's view of a registration: a range of it with its own id, so
/// a slice can be exported on its own.
pub(crate) struct View {
    pub id: u64,
    /// Offset of the view within the registration.
    pub offset: u64,
    pub len: u64,
    pub inner: Arc<RegionInner>,
}

/// A registration has one remote access policy shared by all of its views.
/// A plain alias would otherwise allow an unguarded read of a recycled slot.
pub(crate) type ReadGuard = Box<dyn Fn(u64, u64, u64, u64) -> Option<Owner> + Send + Sync>;

pub(crate) struct RegionInner {
    pub access: std::sync::OnceLock<Option<ReadGuard>>,
    /// Id of the owning fabric.
    pub fabric: u64,
    pub quarantined: Arc<AtomicBool>,
    /// Length of the whole registration.
    pub len: u64,
    pub body: Body,
    pub exports: Weak<Exports>,
    /// Registration with the network rails; released before the memory.
    pub net: Option<Reg>,
    /// Whatever keeps registered caller memory alive.
    pub _owner: Option<Owner>,
    /// Dropped after the mapping and caller allocation have been released.
    pub released: ReleaseSignal,
}

#[derive(Default)]
pub(crate) struct ReleaseSignal(std::sync::OnceLock<Arc<AtomicBool>>);

impl Drop for ReleaseSignal {
    fn drop(&mut self) {
        if let Some(marker) = self.0.get() {
            marker.store(true, Ordering::Release);
        }
    }
}

#[cfg(feature = "cuda")]
fn cuda_release_confirmed(marker: &AtomicBool, result: Option<&keel_cuda::Result<()>>) -> bool {
    match result {
        None => false,
        Some(Ok(())) => true,
        Some(Err(error)) => {
            // Every observer of this registration shares one failure report.
            if marker.swap(false, Ordering::AcqRel) {
                keel_observability::Event::new("transport", "transport.cuda_release_failed")
                    .label("error_code", "cuda_release_failed")
                    .text("error", &error.to_string())
                    .error()
                    .emit();
            }
            false
        }
    }
}

/// An object that keeps memory or other resources alive for the transport:
/// the owner of registered caller memory (such as a Python buffer), or
/// anything a batch holds until it completes (such as a page set).
pub type Owner = Arc<dyn std::any::Any + Send + Sync>;

pub(crate) enum Body {
    Host(HostBody),
    Device(DeviceBody),
    File(Arc<FileInner>),
}

pub(crate) struct HostBody {
    /// Driver registration for direct DMA; declared before `mem` so it is
    /// removed before the memory is unmapped.
    pub pin: HostPin,
    pub mem: Arc<HostMem>,
    pub numa: Option<u16>,
    pub locked: bool,
    pub shareable: bool,
}

/// GPU memory of the caller; the fabric never frees it.
pub(crate) struct DeviceBody {
    pub segments: Vec<(u64, u64)>,
    pub breaks: Arc<[u64]>,
    pub gpu: u32,
    pub ptr: u64,
    /// NUMA node of the GPU.
    pub numa: Option<u16>,
}

impl Drop for View {
    fn drop(&mut self) {
        if let Some(exports) = self.inner.exports.upgrade()
            && exports.lock().remove(&self.id).is_some()
            && let Some(f) = exports.on_drop.get()
        {
            f(self.id);
        }
    }
}

impl Drop for RegionInner {
    fn drop(&mut self) {
        // Peers lose access before the memory goes away.
        if let Some(mut registration) = self.net.take()
            && !registration.deregister()
        {
            self.released.0.take();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegionKind {
    Host,
    Device,
    File,
}

/// Attributes of a region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionInfo {
    Host {
        addr: u64,
        len: u64,
        numa: Option<u16>,
        locked: bool,
        shareable: bool,
    },
    Device {
        gpu: u32,
        addr: u64,
        len: u64,
    },
    /// `offset` is where the handle's range starts in the file.
    File {
        path: PathBuf,
        offset: u64,
        len: u64,
        align: u32,
        numa: Option<u16>,
    },
}

impl Region {
    pub(crate) fn new(inner: RegionInner) -> Region {
        let len = inner.len;
        Region(Arc::new(View {
            id: next_region_id(),
            offset: 0,
            len,
            inner: Arc::new(inner),
        }))
    }

    pub(crate) fn device_breaks(&self) -> Arc<[u64]> {
        match &self.inner().body {
            Body::Device(d) => d.breaks.clone(),
            _ => Arc::default(),
        }
    }
    pub(crate) fn inner(&self) -> &RegionInner {
        &self.0.inner
    }

    /// Observe release of this local registration without retaining the memory.
    /// All slices share the probe. It becomes true after the transport drops its
    /// owner and mapping and deregisters every rail. A DeviceBuffer or IpcMapping
    /// owner must also confirm final CUDA release. Failed teardown keeps it false.
    /// This does not certify completion of any peer's transfers.
    pub fn released_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static {
        let marker = self
            .inner()
            .released
            .0
            .get_or_init(|| Arc::new(AtomicBool::new(false)))
            .clone();
        #[cfg(feature = "cuda")]
        let cuda = self.inner()._owner.as_deref().and_then(|owner| {
            owner
                .downcast_ref::<keel_cuda::DeviceBuffer>()
                .map(keel_cuda::DeviceBuffer::release_probe)
                .or_else(|| {
                    owner
                        .downcast_ref::<keel_cuda::IpcMapping>()
                        .map(keel_cuda::IpcMapping::release_probe)
                })
        });
        move || {
            if !marker.load(Ordering::Acquire) {
                return false;
            }
            #[cfg(feature = "cuda")]
            if let Some(probe) = &cuda {
                return cuda_release_confirmed(&marker, probe.result());
            }
            true
        }
    }

    /// An unconfirmed peer access affects every slice of the registration.
    /// Retire it from use until the caller can replace the backing memory.
    pub fn is_quarantined(&self) -> bool {
        self.inner().quarantined.load(Ordering::Acquire)
    }

    pub(crate) fn check_live(&self) -> Result<()> {
        if self.is_quarantined() {
            return Err(Error::RegistrationInvalid(format!(
                "region {} has unconfirmed DMA",
                self.id()
            )));
        }
        Ok(())
    }

    pub(crate) fn quarantine(&self) -> bool {
        !self.inner().quarantined.swap(true, Ordering::AcqRel)
    }

    /// Marks this region quarantined so future transfers and hot rebinds refuse it
    /// until its backing memory is replaced via cold rebuild.
    pub fn mark_quarantined(&self) -> bool {
        self.quarantine()
    }

    pub(crate) fn allow_plain_export(&self) -> Result<()> {
        if self.inner().access.get_or_init(|| None).is_some() {
            return Err(Error::RegistrationInvalid(
                "guarded registration cannot be exposed directly".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn read_guard(&self) -> Option<&ReadGuard> {
        self.inner().access.get()?.as_ref()
    }

    /// Offset of this handle's range within its registration.
    pub(crate) fn offset(&self) -> u64 {
        self.0.offset
    }

    /// Process-unique id of this handle's range (a slice has its own).
    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub fn len(&self) -> u64 {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    pub fn kind(&self) -> RegionKind {
        match &self.inner().body {
            Body::Host(_) => RegionKind::Host,
            Body::Device(_) => RegionKind::Device,
            Body::File(_) => RegionKind::File,
        }
    }

    /// Observe file ownership without pinning any transfer or region.
    pub fn file_release_probe(&self) -> Option<impl Fn() -> bool + Send + Sync + use<>> {
        let Body::File(file) = &self.inner().body else {
            return None;
        };
        let file = Arc::downgrade(file);
        Some(move || file.strong_count() == 0)
    }

    /// Attributes of this handle's range.
    pub fn info(&self) -> RegionInfo {
        let (off, len) = (self.0.offset, self.0.len);
        match &self.inner().body {
            Body::Host(h) => RegionInfo::Host {
                addr: h.mem.ptr() as u64 + off,
                len,
                numa: h.numa,
                locked: h.locked,
                shareable: h.shareable,
            },
            Body::Device(d) => RegionInfo::Device {
                gpu: d.gpu,
                addr: d.ptr + off,
                len,
            },
            Body::File(f) => RegionInfo::File {
                path: f.path.clone(),
                offset: off,
                len,
                align: f.align,
                numa: f.numa,
            },
        }
    }

    /// NUMA node of the memory, the GPU or the file's device.
    pub fn numa(&self) -> Option<u16> {
        match &self.inner().body {
            Body::Host(h) => h.numa,
            Body::Device(d) => d.numa,
            Body::File(f) => f.numa,
        }
    }

    /// Start of a host region's memory (of this handle's range).
    pub fn host_ptr(&self) -> Option<*mut u8> {
        match &self.inner().body {
            // SAFETY: the offset lies within the mapping.
            Body::Host(h) => Some(unsafe { h.mem.ptr().add(self.0.offset as usize) }),
            _ => None,
        }
    }

    /// Alignment required of offsets, lengths and memory addresses that
    /// transfers use on this region (1 when there is no requirement).
    pub fn align(&self) -> u32 {
        match &self.inner().body {
            Body::File(f) => f.align,
            _ => 1,
        }
    }

    /// A handle on bytes `[offset, offset + len)` of this region, sharing its
    /// registration. Offsets of transfers on it count from its start and are
    /// bounded by its length; exported, it gives peers access to that range
    /// only. File slices must keep the file's alignment.
    pub fn slice(&self, offset: u64, len: u64) -> Result<Region> {
        match offset.checked_add(len) {
            Some(end) if end <= self.0.len => {}
            _ => {
                return Err(Error::invalid(format!(
                    "slice [{offset}, +{len}) exceeds the region's {} bytes",
                    self.0.len
                )));
            }
        }
        let align = self.align() as u64;
        if !offset.is_multiple_of(align) || !len.is_multiple_of(align) {
            return Err(Error::invalid(format!(
                "a file region slice must be aligned to {align} bytes"
            )));
        }
        Ok(Region(Arc::new(View {
            id: next_region_id(),
            offset: self.0.offset + offset,
            len,
            inner: self.0.inner.clone(),
        })))
    }

    pub(crate) fn host(&self) -> Option<&HostBody> {
        match &self.inner().body {
            Body::Host(h) => Some(h),
            _ => None,
        }
    }
}

impl fmt::Debug for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Region({}, {:?})", self.0.id, self.info())
    }
}

/// GPU memory of a region shared with another process of this node (see
/// [`Fabric::share_device`](crate::Fabric::share_device)).
///
/// `desc` is plain bytes that go to the other process any way the caller
/// likes. Memory allocated with `cudaMalloc` / `cuMemAlloc` is shared
/// through a CUDA IPC handle inside `desc`; memory of the virtual memory
/// management API (`cuMemCreate`, made exportable as a POSIX file
/// descriptor) also needs `fd`, which goes over a Unix socket with
/// [`fdpass::send_fds`](crate::fdpass::send_fds) next to `desc`.
#[derive(Debug)]
pub struct DeviceShare {
    /// How the memory is shared, the GPU's PCI address, and the range within
    /// its allocation.
    pub desc: Vec<u8>,
    /// The allocation's file descriptor, for virtual memory management
    /// allocations only.
    pub fd: Option<OwnedFd>,
}

/// What a peer needs to address a region remotely.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionDesc {
    /// Name of the exporting fabric.
    pub owner: String,
    pub id: u64,
    pub kind: RegionKind,
    pub len: u64,
    /// Host or device address; 0 for files or when direct access is unavailable.
    pub addr: u64,
    /// GPU ordinal of device regions.
    pub gpu: Option<u32>,
    pub align: u32,
    #[serde(default)]
    pub segment_breaks: Vec<u64>,
}

impl RegionDesc {
    /// A guarded Host descriptor omits its address. Only import can
    /// authenticate it against the owner's current exported view.
    pub(crate) fn validate_import(&self) -> Result<()> {
        if self.kind == RegionKind::Host && self.addr == 0 && self.gpu.is_none() && self.align == 1
        {
            return Ok(());
        }
        self.validate()
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let valid = match self.kind {
            RegionKind::Host => self.addr != 0 && self.gpu.is_none() && self.align == 1,
            RegionKind::Device => self.gpu.is_some() && self.align == 1,
            RegionKind::File => {
                self.addr == 0 && self.gpu.is_none() && self.align.is_power_of_two()
            }
        };
        if self.segment_breaks.windows(2).any(|w| w[0] >= w[1])
            || self.segment_breaks.iter().any(|&b| b == 0 || b >= self.len)
            || !valid
            || self.addr.checked_add(self.len).is_none()
        {
            return Err(Error::invalid(
                "inconsistent region description or overflowing address range",
            ));
        }
        Ok(())
    }

    /// msgpack encoding, the control channel's format.
    pub fn to_bytes(&self) -> Vec<u8> {
        rmp_serde::to_vec(self).expect("RegionDesc always serialises")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<RegionDesc> {
        rmp_serde::from_slice(bytes)
            .map_err(|e| Error::invalid(format!("malformed region description: {e}")))
    }
}

/// Address of a peer fabric.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PeerAddr {
    /// A fabric of this process, by name. Peers reached this way behave as
    /// remote ones (export, import, one-sided access, `RemoteCopy`,
    /// `Notify`) without a network; tests use it for remote semantics.
    Loopback(String),
    /// Control channel of a fabric on another node.
    Tcp(SocketAddr),
    /// Control channel of a fabric on this node.
    Unix(PathBuf),
}

impl FromStr for PeerAddr {
    type Err = Error;

    /// `loopback:<name>`, `unix:<path>` or `<host>:<port>` (a host name is
    /// resolved now).
    fn from_str(s: &str) -> Result<PeerAddr> {
        if let Some(name) = s.strip_prefix("loopback:") {
            return Ok(PeerAddr::Loopback(name.to_string()));
        }
        if let Some(path) = s.strip_prefix("unix:") {
            return Ok(PeerAddr::Unix(PathBuf::from(path)));
        }
        if let Ok(mut addrs) = std::net::ToSocketAddrs::to_socket_addrs(s)
            && let Some(a) = addrs.next()
        {
            return Ok(PeerAddr::Tcp(a));
        }
        s.parse::<SocketAddr>()
            .map(PeerAddr::Tcp)
            .map_err(|_| Error::invalid(format!("bad peer address {s:?}")))
    }
}

impl fmt::Display for PeerAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PeerAddr::Loopback(name) => write!(f, "loopback:{name}"),
            PeerAddr::Tcp(addr) => write!(f, "{addr}"),
            PeerAddr::Unix(path) => write!(f, "unix:{}", path.display()),
        }
    }
}

/// A connected peer fabric.
#[derive(Clone)]
pub struct Peer(pub(crate) Arc<PeerInner>);

pub(crate) struct PeerInner {
    pub fabric: u64,
    pub name: String,
    pub addr: PeerAddr,
    pub link: Link,
}

pub(crate) enum Link {
    Loopback(Weak<Core>),
    /// A control connection (with its RDMA rails).
    Net(Arc<Conn>),
}

impl Peer {
    /// The peer fabric's name.
    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub fn addr(&self) -> &PeerAddr {
        &self.0.addr
    }

    /// Snapshot of the current connection. A new connection to the same
    /// address never revives handles from an earlier session.
    pub fn is_connected(&self) -> bool {
        match &self.0.link {
            Link::Loopback(core) => core.upgrade().is_some_and(|c| !c.is_closed()),
            Link::Net(conn) => conn.alive(),
        }
    }

    /// Whether this peer has a working data transfer path (`Loopback`, local `Unix`
    /// shared-host FD passing, or negotiated RDMA rails).
    ///
    /// A TCP control connection where either side has RDMA disabled can still exchange
    /// control RPCs and `Notify` messages, but host/device `RemoteCopy` and one-sided
    /// transfers will fail with [`Error::Unsupported`].
    pub fn has_data_path(&self) -> bool {
        match &self.0.link {
            Link::Loopback(_) => self.is_connected(),
            Link::Net(conn) => conn.alive() && (conn.is_local() || conn.net().is_some()),
        }
    }

    pub(crate) fn same(&self, other: &Peer) -> bool {
        match (&self.0.link, &other.0.link) {
            (Link::Loopback(a), Link::Loopback(b)) => Weak::ptr_eq(a, b),
            (Link::Net(a), Link::Net(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    pub(crate) fn check_fabric(&self, id: u64) -> Result<()> {
        if self.0.fabric != id {
            return Err(Error::invalid("peer belongs to another fabric"));
        }
        Ok(())
    }
}

impl fmt::Debug for Peer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Peer({} at {})", self.0.name, self.0.addr)
    }
}

/// A region of a peer, imported from its [`RegionDesc`].
#[derive(Clone, Debug)]
pub struct RemoteRegion {
    pub(crate) peer: Peer,
    pub(crate) desc: RegionDesc,
}

impl RemoteRegion {
    /// A cache hint only. Submission must still check for concurrent revocation.
    pub fn is_live(&self) -> bool {
        match &self.peer.0.link {
            Link::Loopback(core) => core
                .upgrade()
                .is_some_and(|c| !c.is_closed() && c.exported(self.desc.id).is_some()),
            Link::Net(conn) => conn.check(self.desc.id).is_ok(),
        }
    }

    pub fn peer(&self) -> &Peer {
        &self.peer
    }

    pub fn desc(&self) -> &RegionDesc {
        &self.desc
    }

    pub fn len(&self) -> u64 {
        self.desc.len
    }

    pub fn is_empty(&self) -> bool {
        self.desc.len == 0
    }
}

/// Either end of a [`Loc`](crate::Loc).
#[derive(Clone, Debug)]
pub enum RegionRef {
    Local(Region),
    Remote(RemoteRegion),
}

impl From<Region> for RegionRef {
    fn from(r: Region) -> Self {
        RegionRef::Local(r)
    }
}

impl From<&Region> for RegionRef {
    fn from(r: &Region) -> Self {
        RegionRef::Local(r.clone())
    }
}

impl From<&RegionRef> for RegionRef {
    fn from(r: &RegionRef) -> Self {
        r.clone()
    }
}

impl From<RemoteRegion> for RegionRef {
    fn from(r: RemoteRegion) -> Self {
        RegionRef::Remote(r)
    }
}

impl From<&RemoteRegion> for RegionRef {
    fn from(r: &RemoteRegion) -> Self {
        RegionRef::Remote(r.clone())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod release_tests {
    use super::*;

    #[test]
    fn registration_drop_does_not_certify_cuda_release() {
        let marker = AtomicBool::new(true);
        assert!(!cuda_release_confirmed(&marker, None));
        assert!(marker.load(Ordering::Acquire));
        let error = Err(keel_cuda::Error::DriverUnavailable("injected".into()));
        assert!(!cuda_release_confirmed(&marker, Some(&error)));
        assert!(!marker.load(Ordering::Acquire));
        assert!(!cuda_release_confirmed(&marker, Some(&error)));
    }
}

#[test]
fn segment_boundaries_roundtrip() {
    let d = RegionDesc {
        owner: "split".into(),
        id: 4,
        kind: RegionKind::Device,
        len: 64,
        addr: 256,
        gpu: Some(0),
        align: 1,
        segment_breaks: vec![16, 32, 48],
    };
    assert_eq!(RegionDesc::from_bytes(&d.to_bytes()).unwrap(), d);
    let old = rmp_serde::to_vec(&(&d.owner, d.id, d.kind, d.len, d.addr, d.gpu, d.align)).unwrap();
    assert!(
        RegionDesc::from_bytes(&old)
            .unwrap()
            .segment_breaks
            .is_empty()
    );
}
