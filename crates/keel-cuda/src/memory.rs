//! Device allocations and page-locked host memory.

use std::ffi::c_void;
use std::mem::ManuallyDrop;

use crate::device::Device;
use crate::driver;
use crate::error::{Error, Result, invalid};
use crate::release::{Release, ReleaseProbe, ReleaseSignal};

/// A device allocation, freed on drop: `cuMemAlloc` memory from
/// [`Device::alloc`], or a virtual-memory allocation from
/// [`Device::alloc_shareable`].
pub struct DeviceBuffer {
    dev: Device,
    ptr: u64,
    len: u64,
    /// Mapped size of a virtual-memory allocation; 0 for `cuMemAlloc`.
    mapped: u64,
    released: ReleaseSignal,
}

/// Physical charge for one nonempty VMM allocation.
pub fn vmm_charge(logical: u64, granularity: u64) -> Result<u64> {
    if granularity == 0 || logical == 0 {
        return Err(Error::InvalidArgument(
            "zero VMM length or granularity".into(),
        ));
    }
    logical
        .checked_next_multiple_of(granularity)
        .ok_or_else(|| {
            Error::InvalidArgument(format!("VMM rounding overflow: {logical} / {granularity}"))
        })
}

impl Device {
    pub fn free_bytes(&self) -> Result<u64> {
        let _g = self.guard()?;
        let d = self.drv();
        let (mut free, mut total) = (0, 0);
        // SAFETY: both outputs are live size_t values and the context is current.
        d.check("cuMemGetInfo", unsafe {
            (d.api.mem_get_info)(&mut free, &mut total)
        })?;
        Ok(free as u64)
    }

    /// Query the exact properties used by alloc_shareable_with (POSIX FD).
    pub fn shareable_granularity(&self, gpu_direct_rdma: bool) -> Result<u64> {
        self.vmm_properties(gpu_direct_rdma).map(|(_, g)| g)
    }
    fn vmm_properties(&self, gpu_direct_rdma: bool) -> Result<(driver::CUmemAllocationProp, u64)> {
        let d = self.drv();
        let api = &d.api;
        let granularity = d.need(
            api.mem_get_allocation_granularity,
            "cuMemGetAllocationGranularity",
        )?;
        let location = driver::CUmemLocation {
            kind: driver::CU_MEM_LOCATION_TYPE_DEVICE,
            id: self.raw_device(),
        };
        let prop = driver::CUmemAllocationProp {
            kind: driver::CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: driver::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            location,
            gpu_direct_rdma_capable: gpu_direct_rdma as u8,
            ..Default::default()
        };
        let _g = self.guard()?;
        let mut g = 0usize;
        // SAFETY: valid property and out-pointer.
        d.check("cuMemGetAllocationGranularity", unsafe {
            granularity(&mut g, &prop, driver::CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        })?;
        Ok((prop, g as u64))
    }

    /// Allocates `len` bytes of device memory (256-byte aligned).
    pub fn alloc(&self, len: u64) -> Result<DeviceBuffer> {
        let mut ptr = 0;
        self.call("cuMemAlloc", |a| unsafe {
            (a.mem_alloc)(&mut ptr, len.max(1) as usize)
        })?;
        Ok(DeviceBuffer {
            dev: self.clone(),
            ptr,
            len,
            mapped: 0,
            released: ReleaseSignal::default(),
        })
    }

    /// Allocates `len` bytes of device memory through the virtual memory
    /// management API (`cuMemCreate`), exportable to other processes as a
    /// POSIX file descriptor (see [`Device::ipc_export`]). The size is
    /// rounded up to the allocation granularity; the memory is mapped
    /// read-write for this device and every device that can reach it peer to
    /// peer.
    pub fn alloc_shareable(&self, len: u64) -> Result<DeviceBuffer> {
        self.alloc_shareable_with(len, false)
    }

    /// As [`Device::alloc_shareable`]; `gpu_direct_rdma` sets the
    /// allocation's `gpuDirectRDMACapable` flag, declaring it a target of
    /// GPUDirect RDMA.
    pub fn alloc_shareable_with(&self, len: u64, gpu_direct_rdma: bool) -> Result<DeviceBuffer> {
        let d = self.drv();
        let api = &d.api;
        let create = d.need(api.mem_create, "cuMemCreate")?;
        let reserve = d.need(api.mem_address_reserve, "cuMemAddressReserve")?;
        let free = d.need(api.mem_address_free, "cuMemAddressFree")?;
        let map = d.need(api.mem_map, "cuMemMap")?;
        let unmap = d.need(api.mem_unmap, "cuMemUnmap")?;
        let set_access = d.need(api.mem_set_access, "cuMemSetAccess")?;
        let release = d.need(api.mem_release, "cuMemRelease")?;
        let (prop, granularity) = self.vmm_properties(gpu_direct_rdma)?;
        let size = usize::try_from(vmm_charge(len, granularity)?)
            .map_err(|_| Error::InvalidArgument("VMM mapping exceeds address space".into()))?;
        let _g = self.guard()?;
        let mut handle = 0;
        // SAFETY: valid property and out-pointer.
        d.check("cuMemCreate", unsafe {
            create(&mut handle, size, &prop, 0)
        })?;
        let mut ptr = 0;
        // SAFETY: each step undoes the earlier ones on failure; the handle
        // is released once mapped, the mapping keeping the memory alive.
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
        Ok(DeviceBuffer {
            dev: self.clone(),
            ptr,
            len,
            mapped: size as u64,
            released: ReleaseSignal::default(),
        })
    }

    /// Read-write access to a virtual-memory mapping of this device's
    /// memory for this device and every device that can reach it peer to
    /// peer, so copies and kernels on those devices can use it as they can
    /// `cuMemAlloc` memory once peer access is enabled.
    pub(crate) fn vmm_access(&self) -> Vec<driver::CUmemAccessDesc> {
        let d = self.drv();
        let rw = |id| driver::CUmemAccessDesc {
            location: driver::CUmemLocation {
                kind: driver::CU_MEM_LOCATION_TYPE_DEVICE,
                id,
            },
            flags: driver::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let me = self.raw_device();
        let mut out = vec![rw(me)];
        let mut n = 0;
        // SAFETY: valid out-pointers and device handles.
        unsafe {
            if (d.api.device_get_count)(&mut n) != driver::CUDA_SUCCESS {
                return out;
            }
            for i in 0..n {
                let mut other = 0;
                if (d.api.device_get)(&mut other, i) != driver::CUDA_SUCCESS || other == me {
                    continue;
                }
                let mut ok = 0;
                if (d.api.device_can_access_peer)(&mut ok, other, me) == driver::CUDA_SUCCESS
                    && ok != 0
                {
                    out.push(rw(other));
                }
            }
        }
        out
    }

    /// Allocates `len` bytes of page-locked host memory, placed on NUMA node
    /// `numa` when given (best effort), registered with the driver for every
    /// context and mapped into the device address space.
    pub fn alloc_pinned(&self, len: u64, numa: Option<u16>) -> Result<PinnedBuffer> {
        let map_len = usize::try_from(len.max(1))
            .ok()
            .and_then(|l| l.checked_next_multiple_of(HUGE))
            .ok_or_else(|| Error::InvalidArgument(format!("pinned size {len} too large")))?;
        // SAFETY: anonymous private mapping; unmapped in Drop or on failure.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return invalid(format!(
                "mmap of {map_len} bytes: {}",
                std::io::Error::last_os_error()
            ));
        }
        let ptr = ptr as *mut u8;
        // SAFETY: the range is our fresh mapping; placement must precede the
        // first touch, which the zeroing below performs.
        unsafe {
            libc::madvise(ptr as *mut c_void, map_len, libc::MADV_HUGEPAGE);
            if let Some(node) = numa {
                // Placement is a preference: a process confined to other
                // nodes still gets working, if remote, memory.
                let _ = bind_preferred(ptr, map_len, node);
            }
            std::ptr::write_bytes(ptr, 0, map_len);
        }
        let flags = driver::CU_MEMHOSTREGISTER_PORTABLE | driver::CU_MEMHOSTREGISTER_DEVICEMAP;
        if let Err(e) = self.call("cuMemHostRegister", |a| unsafe {
            (a.mem_host_register)(ptr as *mut c_void, map_len, flags)
        }) {
            // SAFETY: our mapping, never registered.
            unsafe { libc::munmap(ptr as *mut c_void, map_len) };
            return Err(e);
        }
        Ok(PinnedBuffer {
            reg: ManuallyDrop::new(HostRegistration {
                dev: self.clone(),
                ptr,
                len: map_len,
            }),
            len: len as usize,
        })
    }

    /// Page-locks and registers caller-owned host memory with the driver for
    /// every context, so that async copies from or to it overlap with other
    /// work. Unregistered on drop.
    ///
    /// # Safety
    /// `ptr..ptr + len` must be a mapped range that stays mapped until the
    /// registration is dropped.
    pub unsafe fn register_host(&self, ptr: *mut u8, len: u64) -> Result<HostRegistration> {
        let flags = driver::CU_MEMHOSTREGISTER_PORTABLE | driver::CU_MEMHOSTREGISTER_DEVICEMAP;
        self.call("cuMemHostRegister", |a| unsafe {
            (a.mem_host_register)(ptr as *mut c_void, len as usize, flags)
        })?;
        Ok(HostRegistration {
            dev: self.clone(),
            ptr,
            len: len as usize,
        })
    }
}

impl DeviceBuffer {
    /// Observe the final driver release without keeping the buffer alive.
    pub fn release_probe(&self) -> ReleaseProbe {
        self.released.probe()
    }

    pub fn mapped_bytes(&self) -> u64 {
        self.mapped
    }
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    fn check_range(&self, offset: u64, len: usize) -> Result<()> {
        match offset.checked_add(len as u64) {
            Some(end) if end <= self.len => Ok(()),
            _ => invalid(format!(
                "range {offset}+{len} outside a {}-byte device buffer",
                self.len
            )),
        }
    }

    /// Copies `data` to `offset`, synchronously with respect to the host.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.check_range(offset, data.len())?;
        self.dev.call("cuMemcpyHtoD", |a| unsafe {
            (a.memcpy_htod)(
                self.ptr + offset,
                data.as_ptr() as *const c_void,
                data.len(),
            )
        })?;
        // A pageable source can be staged before the device copy finishes.
        // A NIC consumer has no implicit dependency on CUDA's default stream.
        self.dev.synchronize_stream(0)
    }

    /// Copies from `offset` into `out`, synchronously with respect to the host.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.check_range(offset, out.len())?;
        self.dev.call("cuMemcpyDtoH", |a| unsafe {
            (a.memcpy_dtoh)(
                out.as_mut_ptr() as *mut c_void,
                self.ptr + offset,
                out.len(),
            )
        })
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        let op = if self.mapped == 0 {
            Release::Free
        } else {
            Release::Unmap(self.mapped as usize)
        };
        self.released.retire(&self.dev, self.ptr, op);
    }
}

const HUGE: usize = 2 << 20;

const MPOL_PREFERRED: libc::c_long = 1;

fn bind_preferred(addr: *mut u8, len: usize, node: u16) -> std::io::Result<()> {
    let mut mask = [0u64; 16];
    let n = node as usize;
    if n >= mask.len() * 64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "NUMA node out of range",
        ));
    }
    mask[n / 64] |= 1 << (n % 64);
    // SAFETY: mbind on our own mapping with a valid node mask.
    let r = unsafe {
        libc::syscall(
            libc::SYS_mbind,
            addr as libc::c_long,
            len as libc::c_long,
            MPOL_PREFERRED,
            mask.as_ptr() as libc::c_long,
            (mask.len() * 64 + 1) as libc::c_long,
            0 as libc::c_long,
        )
    };
    if r != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// A driver registration of host memory (`cuMemHostRegister`), removed on
/// drop.
pub struct HostRegistration {
    dev: Device,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the registration only records an address range.
unsafe impl Send for HostRegistration {}
unsafe impl Sync for HostRegistration {}

impl HostRegistration {
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> u64 {
        self.len as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device address that maps the host range, for kernels that read
    /// or write host memory directly.
    pub fn device_ptr(&self) -> Result<u64> {
        let mut p = 0;
        self.dev.call("cuMemHostGetDevicePointer", |a| unsafe {
            (a.mem_host_get_device_pointer)(&mut p, self.ptr as *mut c_void, 0)
        })?;
        Ok(p)
    }
}

impl Drop for HostRegistration {
    fn drop(&mut self) {
        let _ = self.dev.call("cuMemHostUnregister", |a| unsafe {
            (a.mem_host_unregister)(self.ptr as *mut c_void)
        });
    }
}

/// Page-locked host memory owned by this crate (see [`Device::alloc_pinned`]).
///
/// Async copies read and write it behind the borrow checker's back: the
/// caller keeps slices and in-flight transfers apart.
pub struct PinnedBuffer {
    reg: ManuallyDrop<HostRegistration>,
    len: usize,
}

impl PinnedBuffer {
    pub fn as_ptr(&self) -> *const u8 {
        self.reg.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.reg.ptr
    }

    /// Requested length; the mapping is rounded up to 2 MiB.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: our mapping of at least `len` initialised bytes.
        unsafe { std::slice::from_raw_parts(self.reg.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.reg.ptr, self.len) }
    }

    pub fn device_ptr(&self) -> Result<u64> {
        self.reg.device_ptr()
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let (ptr, len) = (self.reg.ptr, self.reg.len);
        // Unregister before unmapping.
        // SAFETY: the registration is dropped exactly once, here; then the
        // mapping it covered is released.
        unsafe {
            ManuallyDrop::drop(&mut self.reg);
            libc::munmap(ptr as *mut c_void, len);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSpan {
    pub va_offset: u64,
    pub base_len: u64,
    pub ext_len: u64,
}
impl PlaneSpan {
    pub fn validate(total: u64, planes: &[Self], g: u64) -> Result<()> {
        if g == 0
            || !total.is_multiple_of(g)
            || planes.is_empty()
            || usize::try_from(total).is_err()
        {
            return invalid("invalid segmented VA size");
        }
        let mut sorted = planes.to_vec();
        sorted.sort_by_key(|p| p.va_offset);
        let mut end = 0;
        for p in sorted {
            if p.va_offset < end
                || p.base_len == 0
                || p.ext_len == 0
                || ![p.va_offset, p.base_len, p.ext_len]
                    .iter()
                    .all(|x| x.is_multiple_of(g))
            {
                return invalid("overlapping or misaligned VMM planes");
            }
            end = p
                .va_offset
                .checked_add(p.base_len)
                .and_then(|v| v.checked_add(p.ext_len))
                .filter(|&v| v <= total)
                .ok_or_else(|| Error::InvalidArgument("VMM plane exceeds VA".into()))?;
        }
        Ok(())
    }
}

/// Each entry in mapped corresponds to exactly one successful cuMemMap.
pub struct SegmentedVmmBuffer {
    dev: Device,
    ptr: u64,
    total: u64,
    planes: Vec<PlaneSpan>,
    rdma: bool,
    mapped: std::sync::Mutex<Vec<(u64, u64)>>,
    released: ReleaseSignal,
}
impl Device {
    pub fn alloc_segmented_vmm(
        &self,
        total: u64,
        planes: &[PlaneSpan],
        map_ext_initially: bool,
        rdma: bool,
    ) -> Result<SegmentedVmmBuffer> {
        let g = self.shareable_granularity(rdma)?;
        PlaneSpan::validate(total, planes, g)?;
        let d = self.drv();
        let reserve = d.need(d.api.mem_address_reserve, "cuMemAddressReserve")?;
        d.need(d.api.mem_address_free, "cuMemAddressFree")?;
        d.need(d.api.mem_unmap, "cuMemUnmap")?;
        let mut ptr = 0;
        // SAFETY: checked VA size and device granularity, fresh output address.
        self.call("cuMemAddressReserve", |_| unsafe {
            reserve(&mut ptr, total as usize, g as usize, 0, 0)
        })?;
        let buf = SegmentedVmmBuffer {
            dev: self.clone(),
            ptr,
            total,
            planes: planes.to_vec(),
            rdma,
            mapped: std::sync::Mutex::new(Vec::with_capacity(2 * planes.len())),
            released: ReleaseSignal::default(),
        };
        buf.map_planes(&mut buf.mapped.lock().unwrap(), buf.base_segments(), false)?;
        if map_ext_initially {
            buf.map_extension_planes()?;
        }
        Ok(buf)
    }
}
impl SegmentedVmmBuffer {
    pub fn ptr(&self) -> u64 {
        self.ptr
    }
    pub fn release_probe(&self) -> ReleaseProbe {
        self.released.probe()
    }
    pub fn base_segments(&self) -> Vec<(u64, u64)> {
        self.planes
            .iter()
            .map(|p| (self.ptr + p.va_offset, p.base_len))
            .collect()
    }
    pub fn ext_segments(&self) -> Vec<(u64, u64)> {
        self.planes
            .iter()
            .map(|p| (self.ptr + p.va_offset + p.base_len, p.ext_len))
            .collect()
    }
    pub fn active_segments(&self) -> Vec<(u64, u64)> {
        self.mapped.lock().unwrap().clone()
    }
    pub fn segment_breaks(&self) -> Vec<u64> {
        let mut v: Vec<_> = self
            .mapped
            .lock()
            .unwrap()
            .iter()
            .flat_map(|&(a, n)| [a - self.ptr, a - self.ptr + n])
            .filter(|&x| x > 0 && x < self.total)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
    pub fn ext_mapped(&self) -> bool {
        self.mapped.lock().unwrap().len() == 2 * self.planes.len()
    }

    fn export_planes(&self, ranges: &[(u64, u64)]) -> Result<Vec<crate::IpcExport>> {
        let d = self.dev.drv();
        let retain = d.need(
            d.api.mem_retain_allocation_handle,
            "cuMemRetainAllocationHandle",
        )?;
        let release = d.need(d.api.mem_release, "cuMemRelease")?;
        let pci = self.dev.info()?.pci_bus_id;
        ranges
            .iter()
            .map(|&(ptr, size)| {
                let mut handle = 0;
                // SAFETY: each address starts a complete, live mapping.
                self.dev.call("cuMemRetainAllocationHandle", |_| unsafe {
                    retain(&mut handle, ptr as *mut c_void)
                })?;
                let out =
                    self.dev
                        .export_vmm_handle(handle, ptr, ptr, size, ptr + size, pci.clone());
                // SAFETY: release exactly the retained reference even on export failure.
                self.dev
                    .call("cuMemRelease", |_| unsafe { release(handle) })?;
                out
            })
            .collect()
    }

    pub fn export_base_planes(&self) -> Result<Vec<crate::IpcExport>> {
        self.export_planes(&self.base_segments())
    }

    pub fn export_extension_planes(&self) -> Result<Vec<crate::IpcExport>> {
        let mapped = self.mapped.lock().unwrap();
        if mapped.len() != 2 * self.planes.len() {
            return invalid("extension not mapped");
        }
        self.export_planes(&mapped[self.planes.len()..])
    }

    fn map_planes(
        &self,
        mapped: &mut Vec<(u64, u64)>,
        ranges: Vec<(u64, u64)>,
        export: bool,
    ) -> Result<Vec<crate::IpcExport>> {
        let (prop, _) = self.dev.vmm_properties(self.rdma)?;
        let d = self.dev.drv();
        let create = d.need(d.api.mem_create, "cuMemCreate")?;
        let release = d.need(d.api.mem_release, "cuMemRelease")?;
        let map = d.need(d.api.mem_map, "cuMemMap")?;
        let access = d.need(d.api.mem_set_access, "cuMemSetAccess")?;
        let rights = self.dev.vmm_access();
        let pci = if export {
            Some(self.dev.info()?.pci_bus_id)
        } else {
            None
        };
        let mut exports = Vec::new();
        let _guard = self.dev.guard()?;
        for (ptr, len) in ranges {
            let bytes = len as usize;
            let mut handle = 0;
            // SAFETY: each disjoint VA range maps one entire allocation at offset zero.
            unsafe {
                d.check("cuMemCreate", create(&mut handle, bytes, &prop, 0))?;
                let result = (|| -> Result<()> {
                    let fd = pci
                        .as_ref()
                        .map(|_| self.dev.export_vmm_fd(handle))
                        .transpose()?;
                    d.check("cuMemMap", map(ptr, bytes, 0, handle, 0))?;
                    mapped.push((ptr, len));
                    d.check(
                        "cuMemSetAccess",
                        access(ptr, bytes, rights.as_ptr(), rights.len()),
                    )?;
                    // The block ID is a pointer attribute and requires a live mapping.
                    if let (Some(fd), Some(pci)) = (fd, &pci) {
                        exports.push(self.dev.describe_vmm_fd(
                            fd,
                            ptr,
                            ptr,
                            len,
                            ptr + len,
                            pci.clone(),
                        )?);
                    }
                    Ok(())
                })();
                result.and(d.check("cuMemRelease", release(handle)))?;
            }
        }
        Ok(exports)
    }

    pub fn map_extension_planes(&self) -> Result<Vec<crate::IpcExport>> {
        let mut mapped = self.mapped.lock().unwrap();
        if mapped.len() != self.planes.len() {
            return invalid("extension already mapped");
        }
        let result = self.map_planes(&mut mapped, self.ext_segments(), true);
        if result.is_err() {
            self.unmap_tail(&mut mapped)?;
        }
        result
    }

    pub fn unmap_extension(&self) -> Result<()> {
        self.unmap_tail(&mut self.mapped.lock().unwrap())
    }

    fn unmap_tail(&self, mapped: &mut Vec<(u64, u64)>) -> Result<()> {
        let d = self.dev.drv();
        let unmap = d.need(d.api.mem_unmap, "cuMemUnmap")?;
        let mut result = Ok(());
        for i in (self.planes.len()..mapped.len()).rev() {
            let (ptr, len) = mapped[i];
            // SAFETY: callers fence consumers before releasing each exact mapping.
            match self
                .dev
                .call("cuMemUnmap", |_| unsafe { unmap(ptr, len as usize) })
            {
                Ok(()) => {
                    mapped.remove(i);
                }
                Err(e) => result = result.and(Err(e)),
            }
        }
        result
    }
}
impl Drop for SegmentedVmmBuffer {
    fn drop(&mut self) {
        self.released.retire(
            &self.dev,
            self.ptr,
            Release::UnmapSegmented {
                total_va_len: self.total as usize,
                mapped_ranges: self.mapped.get_mut().unwrap_or_else(|e| e.into_inner()),
            },
        );
    }
}
#[test]
fn segmented_bounds() {
    let p = PlaneSpan {
        va_offset: 0,
        base_len: 4,
        ext_len: 8,
    };
    assert!(PlaneSpan::validate(32, &[p, PlaneSpan { va_offset: 16, ..p }], 4).is_ok());
    for offset in [4, 13, 24, u64::MAX - 3] {
        assert!(
            PlaneSpan::validate(
                32,
                &[
                    p,
                    PlaneSpan {
                        va_offset: offset,
                        ..p
                    }
                ],
                4
            )
            .is_err()
        );
    }
    assert!(PlaneSpan::validate(31, &[p], 4).is_err());
}
