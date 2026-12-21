//! Sharing device memory with other processes of the same node.
//!
//! Two kinds of allocation can be shared, told apart by pointer attributes:
//!
//! - `cuMemAlloc` / `cudaMalloc` memory, through legacy CUDA IPC: the
//!   exporter takes a 64-byte handle of the whole allocation
//!   (`cuIpcGetMemHandle`), the importer opens it (`cuIpcOpenMemHandle`).
//! - Virtual memory management allocations (`cuMemCreate`) created with the
//!   POSIX file descriptor handle type: the exporter retains the physical
//!   allocation behind the pointer's mapping and exports it as a file
//!   descriptor; the importer imports it, reserves an address range, maps
//!   it and grants read-write access to the importing device and every
//!   device that can reach it peer to peer.
//!
//! Memory-pool allocations (`cudaMallocAsync`) and VMM allocations without
//! the file descriptor handle type are refused with
//! [`Error::Unsupported`].
//!
//! An [`IpcExport`] is a byte-serialisable [`IpcDesc`] plus, for VMM memory,
//! the file descriptor, which the caller passes over a Unix socket
//! (`SCM_RIGHTS`) next to the bytes. Each process maps a given allocation
//! once per device: imports of the same allocation share one mapping,
//! released with the last [`IpcMapping`].

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::device::Device;
use crate::driver::{self, CUdeviceptr, CUipcMemHandle};
use crate::error::{Error, Result, invalid, unsupported};
use crate::release::{Release, ReleaseProbe, ReleaseSignal};

/// How an exported allocation is shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IpcKind {
    /// Legacy CUDA IPC handle of a `cuMemAlloc` allocation.
    Legacy,
    /// POSIX file descriptor of a `cuMemCreate` allocation.
    Vmm,
}

/// The serialisable part of an export: what the importer needs besides the
/// file descriptor of a VMM allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IpcDesc {
    kind: IpcKind,
    /// The exporting process, with a per-process random token so that a
    /// reused pid is not mistaken for the same process.
    pid: u32,
    token: u64,
    /// The exporter's identifier of the allocation: the legacy handle, or
    /// the VMM memory block id (in the low 8 bytes).
    handle: [u8; 64],
    /// Size of the shared allocation (legacy) or mapping (VMM).
    alloc_len: u64,
    offset: u64,
    len: u64,
    pci_bus_id: String,
}

/// An exported device range: the description and, for [`IpcKind::Vmm`],
/// the file descriptor that carries the allocation.
#[derive(Debug)]
pub struct IpcExport {
    pub desc: IpcDesc,
    /// Set exactly for [`IpcKind::Vmm`]. Each export holds its own
    /// descriptor; closing it after the import is fine.
    pub fd: Option<OwnedFd>,
}

const MAGIC: &[u8; 4] = b"KIPC";
const VERSION: u8 = 1;

impl IpcDesc {
    pub fn kind(&self) -> IpcKind {
        self.kind
    }

    /// Offset of the exported range within the shared allocation.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Length of the exported range.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Size of the shared allocation (all of it is mapped on import).
    pub fn alloc_len(&self) -> u64 {
        self.alloc_len
    }

    /// PCI address of the GPU holding the memory, e.g. `0000:19:00.0`, to
    /// pick the importing device whatever the processes' device ordering.
    pub fn pci_bus_id(&self) -> &str {
        &self.pci_bus_id
    }

    /// Process id of the exporter.
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// Fixed little-endian encoding, read back by [`IpcDesc::from_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(128 + self.pci_bus_id.len());
        b.extend_from_slice(MAGIC);
        b.push(VERSION);
        b.push(match self.kind {
            IpcKind::Legacy => 0,
            IpcKind::Vmm => 1,
        });
        b.extend_from_slice(&self.pid.to_le_bytes());
        b.extend_from_slice(&self.token.to_le_bytes());
        b.extend_from_slice(&self.handle);
        b.extend_from_slice(&self.alloc_len.to_le_bytes());
        b.extend_from_slice(&self.offset.to_le_bytes());
        b.extend_from_slice(&self.len.to_le_bytes());
        b.push(self.pci_bus_id.len() as u8);
        b.extend_from_slice(self.pci_bus_id.as_bytes());
        b
    }

    /// Decodes [`IpcDesc::to_bytes`]; malformed input is
    /// [`Error::InvalidArgument`].
    pub fn from_bytes(b: &[u8]) -> Result<IpcDesc> {
        let bad = || Error::InvalidArgument("malformed IPC descriptor".into());
        let mut r = Reader(b);
        if r.take(4).ok_or_else(bad)? != MAGIC || r.u8().ok_or_else(bad)? != VERSION {
            return Err(bad());
        }
        let kind = match r.u8().ok_or_else(bad)? {
            0 => IpcKind::Legacy,
            1 => IpcKind::Vmm,
            _ => return Err(bad()),
        };
        let pid = u32::from_le_bytes(r.array().ok_or_else(bad)?);
        let token = r.u64().ok_or_else(bad)?;
        let handle: [u8; 64] = r.array().ok_or_else(bad)?;
        let alloc_len = r.u64().ok_or_else(bad)?;
        let offset = r.u64().ok_or_else(bad)?;
        let len = r.u64().ok_or_else(bad)?;
        let n = r.u8().ok_or_else(bad)? as usize;
        let pci_bus_id = std::str::from_utf8(r.take(n).ok_or_else(bad)?)
            .map_err(|_| bad())?
            .to_string();
        if !r.0.is_empty()
            || alloc_len == 0
            || offset.checked_add(len).is_none_or(|e| e > alloc_len)
        {
            return Err(bad());
        }
        Ok(IpcDesc {
            kind,
            pid,
            token,
            handle,
            alloc_len,
            offset,
            len,
            pci_bus_id,
        })
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u8(&mut self) -> Option<u8> {
        self.array().map(|[byte]| byte)
    }

    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }
}

/// A random token identifying this process among those with the same pid.
fn process_token() -> u64 {
    static TOKEN: OnceLock<u64> = OnceLock::new();
    *TOKEN.get_or_init(|| {
        let mut t = 0u64;
        // SAFETY: writes at most 8 bytes into `t`.
        let n = unsafe { libc::getrandom(&mut t as *mut u64 as *mut c_void, 8, 0) };
        if n != 8 {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            t = now.as_nanos() as u64 ^ (std::process::id() as u64).rotate_left(32);
        }
        t
    })
}

/// What identifies a mapping in this process: the importing context and
/// the exporter's identity of the allocation.
type Key = (u64, IpcKind, u32, u64, [u8; 64]);

struct Cache {
    next_gen: u64,
    live: HashMap<Key, (u64, Weak<Mapped>)>,
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(Cache {
            next_gen: 0,
            live: HashMap::new(),
        })
    })
}

/// One imported allocation, unmapped when the last [`IpcMapping`] goes.
struct Mapped {
    dev: Device,
    key: Key,
    generation: u64,
    kind: IpcKind,
    base: u64,
    size: u64,
    released: ReleaseSignal,
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // Under the cache lock, so that a concurrent import of the same
        // allocation either finds this mapping alive or maps after it is
        // gone.
        let mut c = cache().lock().unwrap_or_else(|p| p.into_inner());
        if c.live
            .get(&self.key)
            .is_some_and(|(g, _)| *g == self.generation)
        {
            c.live.remove(&self.key);
        }
        let op = match self.kind {
            IpcKind::Legacy => Release::CloseIpc,
            IpcKind::Vmm => Release::Unmap(self.size as usize),
        };
        self.released.retire(&self.dev, self.base, op);
    }
}

/// An imported device range, valid while this value lives. Clones share
/// the mapping.
#[derive(Clone)]
pub struct IpcMapping {
    mapped: Arc<Mapped>,
    offset: u64,
    len: u64,
}

impl IpcMapping {
    /// All imports of this same mapping share the final driver's receipt.
    pub fn release_probe(&self) -> ReleaseProbe {
        self.mapped.released.probe()
    }

    /// Device address of the exported range in this process.
    pub fn ptr(&self) -> u64 {
        self.mapped.base + self.offset
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn kind(&self) -> IpcKind {
        self.mapped.kind
    }

    /// Device address where the whole shared allocation is mapped.
    pub fn base(&self) -> u64 {
        self.mapped.base
    }

    /// The importing device.
    pub fn device(&self) -> &Device {
        &self.mapped.dev
    }

    /// Whether two mappings share the same underlying import.
    pub fn same_mapping(&self, other: &IpcMapping) -> bool {
        Arc::ptr_eq(&self.mapped, &other.mapped)
    }
}

impl std::fmt::Debug for IpcMapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IpcMapping")
            .field("kind", &self.mapped.kind)
            .field("ptr", &format_args!("{:#x}", self.ptr()))
            .field("len", &self.len)
            .finish()
    }
}

fn contains_export(base: u64, size: u64, ptr: u64, end: u64) -> bool {
    base <= ptr && ptr <= end && base.checked_add(size).is_some_and(|limit| end <= limit)
}

fn close_on_exec(fd: OwnedFd) -> Result<OwnedFd> {
    // SAFETY: the descriptor is exclusively owned until the export is published.
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
        return unsupported(format!(
            "cannot set close-on-exec on VMM export: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(fd)
}

impl Device {
    fn pointer_attr<T: Default>(&self, attr: c_int, ptr: u64) -> Result<T> {
        let mut v = T::default();
        self.call("cuPointerGetAttribute", |a| unsafe {
            (a.pointer_get_attribute)(&mut v as *mut T as *mut c_void, attr, ptr)
        })?;
        Ok(v)
    }

    /// Exports the device range `ptr..ptr + len` for another process of this
    /// node (see the module documentation). The range must lie in one
    /// allocation of this device; the whole allocation becomes accessible
    /// to the importer, which is told the range's offset and length.
    ///
    /// The exporter keeps the memory allocated until every importer has
    /// dropped its mapping: freeing legacy IPC memory that another process
    /// still maps is undefined behaviour, while a VMM allocation stays alive
    /// until the importers unmap it.
    pub fn ipc_export(&self, ptr: u64, len: u64) -> Result<IpcExport> {
        let end = ptr
            .checked_add(len)
            .ok_or_else(|| Error::InvalidArgument(format!("range {ptr:#x}+{len} overflows")))?;
        let owner = self.pointer_device(ptr)?;
        if owner != self.ordinal() {
            return invalid(format!(
                "{ptr:#x} is memory of device {owner}, not {}",
                self.ordinal()
            ));
        }
        let info = self.info()?;
        // Read into a zeroed wide word: the driver writes a boolean.
        let legacy: u64 =
            self.pointer_attr(driver::CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, ptr)?;
        if legacy != 0 {
            return self.export_legacy(ptr, end, info.pci_bus_id);
        }
        let api = &self.drv().api;
        let retain = self.drv().need(
            api.mem_retain_allocation_handle,
            "cuMemRetainAllocationHandle",
        )?;
        let release = self.drv().need(api.mem_release, "cuMemRelease")?;
        let mut handle = 0;
        let r = {
            let _g = self.guard()?;
            // SAFETY: valid out-pointer; the driver checks the address.
            unsafe { retain(&mut handle, ptr as *mut c_void) }
        };
        if r != driver::CUDA_SUCCESS {
            return unsupported(format!(
                "{ptr:#x} is neither a cuMemAlloc nor a cuMemCreate allocation \
                 (memory pools cannot be exported)"
            ));
        }
        let out = self.export_vmm(handle, ptr, end, info.pci_bus_id);
        self.call("cuMemRelease", |_| unsafe { release(handle) })?;
        out
    }

    fn export_legacy(&self, ptr: u64, end: u64, pci_bus_id: String) -> Result<IpcExport> {
        let get = self
            .drv()
            .need(self.drv().api.ipc_get_mem_handle, "cuIpcGetMemHandle")?;
        let (mut base, mut size) = (0 as CUdeviceptr, 0usize);
        self.call("cuMemGetAddressRange", |a| unsafe {
            (a.mem_get_address_range)(&mut base, &mut size, ptr)
        })?;
        if !contains_export(base, size as u64, ptr, end) {
            return invalid(format!(
                "range ends at {end:#x}, beyond its allocation {base:#x}+{size}"
            ));
        }
        let mut h = CUipcMemHandle { reserved: [0; 64] };
        self.call("cuIpcGetMemHandle", |_| unsafe { get(&mut h, base) })?;
        Ok(IpcExport {
            desc: IpcDesc {
                kind: IpcKind::Legacy,
                pid: std::process::id(),
                token: process_token(),
                handle: h.reserved,
                alloc_len: size as u64,
                offset: ptr - base,
                len: end - ptr,
                pci_bus_id,
            },
            fd: None,
        })
    }

    fn export_vmm(
        &self,
        handle: driver::CUmemGenericAllocationHandle,
        ptr: u64,
        end: u64,
        pci_bus_id: String,
    ) -> Result<IpcExport> {
        let types: u64 =
            self.pointer_attr(driver::CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, ptr)?;
        if types & driver::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR as u64 == 0 {
            return unsupported(format!(
                "the cuMemCreate allocation at {ptr:#x} was not created with the POSIX \
                 file descriptor handle type"
            ));
        }
        let base: u64 = self.pointer_attr(driver::CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR, ptr)?;
        let size: u64 = self.pointer_attr(driver::CU_POINTER_ATTRIBUTE_MAPPING_SIZE, ptr)?;
        if !contains_export(base, size, ptr, end) {
            return invalid(format!(
                "range ends at {end:#x}, beyond its mapping {base:#x}+{size}"
            ));
        }
        self.export_vmm_handle(handle, ptr, base, size, end, pci_bus_id)
    }
    pub(crate) fn export_vmm_handle(
        &self,
        handle: driver::CUmemGenericAllocationHandle,
        ptr: u64,
        base: u64,
        size: u64,
        end: u64,
        pci_bus_id: String,
    ) -> Result<IpcExport> {
        let fd = self.export_vmm_fd(handle)?;
        self.describe_vmm_fd(fd, ptr, base, size, end, pci_bus_id)
    }

    pub(crate) fn export_vmm_fd(
        &self,
        handle: driver::CUmemGenericAllocationHandle,
    ) -> Result<OwnedFd> {
        let export = self.drv().need(
            self.drv().api.mem_export_to_shareable_handle,
            "cuMemExportToShareableHandle",
        )?;
        let mut fd: c_int = -1;
        self.call("cuMemExportToShareableHandle", |_| unsafe {
            export(
                &mut fd as *mut c_int as *mut c_void,
                handle,
                driver::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                0,
            )
        })?;
        if fd < 0 {
            return invalid("CUDA returned an invalid export descriptor");
        }
        // SAFETY: the driver returned a new descriptor that we now own.
        close_on_exec(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    pub(crate) fn describe_vmm_fd(
        &self,
        fd: OwnedFd,
        ptr: u64,
        base: u64,
        size: u64,
        end: u64,
        pci_bus_id: String,
    ) -> Result<IpcExport> {
        let block: u64 = self.pointer_attr(driver::CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID, ptr)?;
        let mut id = [0u8; 64];
        id[..8].copy_from_slice(&block.to_le_bytes());
        Ok(IpcExport {
            desc: IpcDesc {
                kind: IpcKind::Vmm,
                pid: std::process::id(),
                token: process_token(),
                handle: id,
                alloc_len: size,
                offset: ptr - base,
                len: end - ptr,
                pci_bus_id,
            },
            fd: Some(fd),
        })
    }

    /// Maps an export of another process into this device's context, or
    /// reuses this process's existing mapping of the same allocation.
    /// Memory on another GPU is reached through peer access, which must be
    /// possible between the two devices. The returned [`IpcMapping`] keeps
    /// the mapping; the last one to go unmaps it.
    pub fn ipc_import(&self, e: &IpcExport) -> Result<IpcMapping> {
        let desc = &e.desc;
        if desc
            .offset
            .checked_add(desc.len)
            .is_none_or(|end| end > desc.alloc_len)
        {
            return invalid("IPC descriptor range outside its allocation");
        }
        if (desc.kind == IpcKind::Vmm) != e.fd.is_some() {
            return invalid("only VMM exports require a file descriptor");
        }
        let key: Key = (
            self.context_handle(),
            desc.kind,
            desc.pid,
            desc.token,
            desc.handle,
        );
        let mut c = cache().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = c.live.get(&key).and_then(|(_, w)| w.upgrade()) {
            // The final strong reference may now be ours. Mapped::drop
            // takes this lock too, including on validation failure.
            drop(c);
            if m.size < desc.alloc_len {
                return invalid("IPC descriptor larger than the allocation already mapped");
            }
            return Ok(IpcMapping {
                mapped: m,
                offset: desc.offset,
                len: desc.len,
            });
        }
        let base = match desc.kind {
            IpcKind::Legacy => self.open_legacy(desc)?,
            IpcKind::Vmm => {
                let fd = e.fd.as_ref().ok_or_else(|| {
                    Error::InvalidArgument("a VMM export needs its file descriptor".into())
                })?;
                self.map_vmm(fd.as_raw_fd(), desc.alloc_len)?
            }
        };
        let generation = c.next_gen;
        c.next_gen += 1;
        let mapped = Arc::new(Mapped {
            dev: self.clone(),
            key,
            generation,
            kind: desc.kind,
            base,
            size: desc.alloc_len,
            released: ReleaseSignal::default(),
        });
        c.live.insert(key, (generation, Arc::downgrade(&mapped)));
        Ok(IpcMapping {
            mapped,
            offset: desc.offset,
            len: desc.len,
        })
    }

    fn open_legacy(&self, desc: &IpcDesc) -> Result<u64> {
        let open = self
            .drv()
            .need(self.drv().api.ipc_open_mem_handle, "cuIpcOpenMemHandle")?;
        let close = self
            .drv()
            .need(self.drv().api.ipc_close_mem_handle, "cuIpcCloseMemHandle")?;
        let mut base = 0;
        let h = CUipcMemHandle {
            reserved: desc.handle,
        };
        self.call("cuIpcOpenMemHandle", |_| unsafe {
            open(&mut base, h, driver::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
        })?;
        // The descriptor comes from another process. Bound it by the
        // driver's allocation before the range can enter the cache.
        let (mut start, mut size) = (0, 0usize);
        let check = self
            .call("cuMemGetAddressRange", |a| unsafe {
                (a.mem_get_address_range)(&mut start, &mut size, base)
            })
            .and_then(|()| {
                if start != base || desc.alloc_len > size as u64 {
                    return invalid("IPC descriptor exceeds the opened allocation");
                }
                Ok(())
            });
        if let Err(e) = check {
            let _ = self.call("cuIpcCloseMemHandle", |_| unsafe { close(base) });
            return Err(e);
        }
        Ok(base)
    }

    fn map_vmm(&self, fd: c_int, size: u64) -> Result<u64> {
        let d = self.drv();
        let api = &d.api;
        let import = d.need(
            api.mem_import_from_shareable_handle,
            "cuMemImportFromShareableHandle",
        )?;
        let reserve = d.need(api.mem_address_reserve, "cuMemAddressReserve")?;
        let free = d.need(api.mem_address_free, "cuMemAddressFree")?;
        let map = d.need(api.mem_map, "cuMemMap")?;
        let unmap = d.need(api.mem_unmap, "cuMemUnmap")?;
        let set_access = d.need(api.mem_set_access, "cuMemSetAccess")?;
        let release = d.need(api.mem_release, "cuMemRelease")?;
        let size = usize::try_from(size)
            .map_err(|_| Error::InvalidArgument(format!("mapping of {size} bytes")))?;
        let _g = self.guard()?;
        let mut handle = 0;
        // SAFETY: for the file descriptor type the OS handle is the
        // descriptor itself, passed by value in the pointer argument.
        d.check("cuMemImportFromShareableHandle", unsafe {
            import(
                &mut handle,
                fd as isize as *mut c_void,
                driver::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            )
        })?;
        let mut ptr = 0;
        // SAFETY: each step undoes the earlier ones on failure; the imported
        // handle is released once mapped, the mapping keeping it alive.
        unsafe {
            if let Err(e) = d.check("cuMemAddressReserve", reserve(&mut ptr, size, 0, 0, 0)) {
                release(handle);
                return Err(e);
            }
            if let Err(e) = d.check("cuMemMap", map(ptr, size, 0, handle, 0)) {
                free(ptr, size);
                release(handle);
                return Err(e);
            }
            if let Err(e) = d.check("cuMemRelease", release(handle)) {
                if unmap(ptr, size) == driver::CUDA_SUCCESS {
                    free(ptr, size);
                }
                return Err(e);
            }
            let access = self.vmm_access();
            if let Err(e) = d.check(
                "cuMemSetAccess",
                set_access(ptr, size, access.as_ptr(), access.len()),
            ) {
                if unmap(ptr, size) == driver::CUDA_SUCCESS {
                    free(ptr, size);
                }
                return Err(e);
            }
        }
        Ok(ptr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc() -> IpcDesc {
        IpcDesc {
            kind: IpcKind::Vmm,
            pid: 1234,
            token: 0xdead_beef_1234_5678,
            handle: [7; 64],
            alloc_len: 2 << 20,
            offset: 4096,
            len: 8192,
            pci_bus_id: "0000:19:00.0".into(),
        }
    }

    #[test]
    fn export_ranges_and_descriptors_preserve_wide_offsets() {
        assert!(contains_export(4096, 1 << 34, 1 << 33, (1 << 33) + 1));
        assert!(!contains_export(4096, u64::MAX, 4096, 4097));
        assert!(!contains_export(4096, 64, 4095, 4096));
        let mut d = desc();
        d.alloc_len = 1 << 34;
        d.offset = 1 << 33;
        let bytes = d.to_bytes();
        assert_eq!(IpcDesc::from_bytes(&bytes).unwrap(), d);
        for end in 0..bytes.len() {
            assert!(IpcDesc::from_bytes(&bytes[..end]).is_err());
        }
    }

    #[test]
    fn vmm_export_descriptor_is_close_on_exec() {
        // SAFETY: eventfd returns a fresh descriptor on success.
        let raw = unsafe { libc::eventfd(0, 0) };
        assert!(raw >= 0);
        let fd = close_on_exec(unsafe { OwnedFd::from_raw_fd(raw) }).unwrap();
        // SAFETY: the descriptor is live.
        assert_eq!(
            unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) },
            libc::FD_CLOEXEC
        );
    }

    #[test]
    fn descriptor_round_trips_through_bytes() {
        let d = desc();
        assert_eq!(IpcDesc::from_bytes(&d.to_bytes()).unwrap(), d);
    }

    #[test]
    fn malformed_descriptors_are_rejected() {
        let b = desc().to_bytes();
        for cut in [0, 4, 20, b.len() - 1] {
            assert!(IpcDesc::from_bytes(&b[..cut]).is_err(), "cut at {cut}");
        }
        let mut extra = b.clone();
        extra.push(0);
        assert!(IpcDesc::from_bytes(&extra).is_err());
        let mut empty = desc();
        empty.alloc_len = 0;
        empty.offset = 0;
        empty.len = 0;
        assert!(IpcDesc::from_bytes(&empty.to_bytes()).is_err());
        let mut d = desc();
        d.offset = d.alloc_len;
        assert!(IpcDesc::from_bytes(&d.to_bytes()).is_err());
    }
}
