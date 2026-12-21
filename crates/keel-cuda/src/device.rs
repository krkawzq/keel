//! A device and its primary context, with the stream-ordered copy primitives.

use std::ffi::{CStr, c_char, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use crate::driver::{self, CUcontext, CUdevice, CUstream, Driver};
use crate::error::{Error, Result, invalid};
use crate::kernels::{KernelSource, Kernels};

/// One GPU, through its primary context (the one the CUDA runtime and
/// PyTorch use). Cheap to clone; the context is released when the last clone
/// and every object made from it are gone.
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<DeviceInner>,
}

pub(crate) struct DeviceInner {
    pub(crate) driver: Arc<Driver>,
    ordinal: u32,
    dev: CUdevice,
    ctx: CUcontext,
    source: KernelSource,
    kernels: OnceLock<Result<Kernels>>,
    sms: OnceLock<u32>,
    /// Streams used only to snapshot events (see [`Device::snapshot`]).
    /// Raw handles: a [`crate::Stream`] would keep the device alive.
    pub(crate) capture: Mutex<CapturePool>,
}

#[derive(Default)]
pub(crate) struct CapturePool {
    pub(crate) streams: Vec<CUstream>,
    pub(crate) next: usize,
}

// SAFETY: the device and context handles are process-wide driver objects that
// may be used from any thread once the context is current, which every call
// arranges through `CtxGuard`.
unsafe impl Send for DeviceInner {}
unsafe impl Sync for DeviceInner {}

/// Static properties of a GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    /// Ordinal among the visible devices.
    pub ordinal: u32,
    pub name: String,
    /// Compute capability as (major, minor).
    pub compute_capability: (u32, u32),
    pub sm_count: u32,
    pub total_memory: u64,
    /// PCI address, e.g. `0000:19:00.0`.
    pub pci_bus_id: String,
    /// NUMA node of the PCI device, when the platform reports one.
    pub numa_node: Option<u16>,
}

/// Makes a context current for its lifetime and restores the previous one,
/// so calls work from any thread without disturbing the caller's context.
pub(crate) struct CtxGuard<'a> {
    driver: &'a Driver,
}

impl Drop for CtxGuard<'_> {
    fn drop(&mut self) {
        let mut old = std::ptr::null_mut();
        // SAFETY: pops the context this guard pushed.
        unsafe { (self.driver.api.ctx_pop)(&mut old) };
    }
}

impl Device {
    /// Opens visible device `ordinal`, retaining its primary context.
    /// Kernels are loaded on first use, preferring a cubin built for the
    /// device and otherwise JIT-compiling the embedded PTX.
    pub fn open(driver: &Arc<Driver>, ordinal: u32) -> Result<Device> {
        Self::open_with(driver, ordinal, KernelSource::Auto)
    }

    /// Like [`Device::open`], choosing which embedded kernel image to load.
    pub fn open_with(driver: &Arc<Driver>, ordinal: u32, source: KernelSource) -> Result<Device> {
        let count = driver.device_count()?;
        if ordinal >= count {
            return Err(Error::InvalidArgument(format!(
                "device {ordinal} does not exist ({count} visible)"
            )));
        }
        let mut dev = 0;
        let mut ctx = std::ptr::null_mut();
        // SAFETY: valid out-pointers; the context is released in Drop.
        unsafe {
            driver.check(
                "cuDeviceGet",
                (driver.api.device_get)(&mut dev, ordinal as i32),
            )?;
            driver.check(
                "cuDevicePrimaryCtxRetain",
                (driver.api.primary_ctx_retain)(&mut ctx, dev),
            )?;
        }
        Ok(Device {
            inner: Arc::new(DeviceInner {
                driver: driver.clone(),
                ordinal,
                dev,
                ctx,
                source,
                kernels: OnceLock::new(),
                sms: OnceLock::new(),
                capture: Mutex::new(CapturePool::default()),
            }),
        })
    }

    pub fn ordinal(&self) -> u32 {
        self.inner.ordinal
    }

    pub fn driver(&self) -> &Arc<Driver> {
        &self.inner.driver
    }

    pub(crate) fn drv(&self) -> &Driver {
        &self.inner.driver
    }

    pub(crate) fn guard(&self) -> Result<CtxGuard<'_>> {
        let d = self.drv();
        // SAFETY: the primary context is retained for the device's lifetime.
        d.check("cuCtxPushCurrent", unsafe {
            (d.api.ctx_push)(self.inner.ctx)
        })?;
        Ok(CtxGuard { driver: d })
    }

    /// Runs one driver call with this device's context current.
    pub(crate) fn call(
        &self,
        name: &'static str,
        f: impl FnOnce(&driver::Api) -> driver::CUresult,
    ) -> Result<()> {
        let _g = self.guard()?;
        self.drv().check(name, f(&self.drv().api))
    }

    pub(crate) fn raw_device(&self) -> CUdevice {
        self.inner.dev
    }

    pub(crate) fn raw_ctx(&self) -> CUcontext {
        self.inner.ctx
    }

    /// The primary context's handle, comparable with
    /// [`Driver::stream_context`] to find the device a stream belongs to.
    pub fn context_handle(&self) -> u64 {
        self.inner.ctx as u64
    }

    /// Ordinal of the device whose memory holds `ptr` (any visible device,
    /// through unified addressing). Fails for addresses that are not device
    /// memory, including host memory mapped into the device address space.
    pub fn pointer_device(&self, ptr: u64) -> Result<u32> {
        let mut kind: std::ffi::c_uint = 0;
        self.call("cuPointerGetAttribute", |a| unsafe {
            (a.pointer_get_attribute)(
                &mut kind as *mut _ as *mut c_void,
                driver::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                ptr,
            )
        })?;
        if kind != driver::CU_MEMORYTYPE_DEVICE {
            return invalid(format!(
                "{ptr:#x} is not device memory (memory type {kind})"
            ));
        }
        let mut ordinal: std::ffi::c_int = -1;
        self.call("cuPointerGetAttribute", |a| unsafe {
            (a.pointer_get_attribute)(
                &mut ordinal as *mut _ as *mut c_void,
                driver::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                ptr,
            )
        })?;
        u32::try_from(ordinal)
            .map_err(|_| Error::InvalidArgument(format!("{ptr:#x} is not device memory")))
    }

    /// Number of streaming multiprocessors.
    pub fn sm_count(&self) -> Result<u32> {
        if let Some(&n) = self.inner.sms.get() {
            return Ok(n);
        }
        let n = sm_count(self.drv(), self.inner.dev)?;
        Ok(*self.inner.sms.get_or_init(|| n))
    }

    /// Static properties of the device.
    pub fn info(&self) -> Result<GpuInfo> {
        gpu_info(self.drv(), self.inner.ordinal, self.inner.dev)
    }

    /// NUMA node of the device, if known.
    pub fn numa_node(&self) -> Option<u16> {
        pci_bus_id(self.drv(), self.inner.dev)
            .ok()
            .and_then(|b| pci_numa_node(&b))
    }

    /// The device's transfer kernels, loading them on first use.
    pub fn kernels(&self) -> Result<&Kernels> {
        self.inner
            .kernels
            .get_or_init(|| {
                let _g = self.guard()?;
                let (major, minor) = compute_capability(self.drv(), self.inner.dev)?;
                Kernels::load(self.drv(), major * 10 + minor, self.inner.source)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Waits for all work on the device's primary context.
    pub fn synchronize(&self) -> Result<()> {
        self.call("cuCtxSynchronize", |a| unsafe { (a.ctx_synchronize)() })
    }

    /// Enqueues a host-to-device copy on `stream`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes and `dst` a device allocation of
    /// this context with `len` bytes, both until the copy has run. Pageable
    /// `src` works but makes the call return only after the driver has
    /// buffered the data; pinned memory gives a truly asynchronous copy.
    pub unsafe fn h2d_async(&self, dst: u64, src: *const u8, len: u64, stream: u64) -> Result<()> {
        self.call("cuMemcpyHtoDAsync", |a| unsafe {
            (a.memcpy_htod_async)(dst, src as *const c_void, len as usize, stream as _)
        })
    }

    /// Enqueues a device-to-host copy on `stream`.
    ///
    /// # Safety
    /// As [`Device::h2d_async`], with `dst` writable host memory.
    pub unsafe fn d2h_async(&self, dst: *mut u8, src: u64, len: u64, stream: u64) -> Result<()> {
        self.call("cuMemcpyDtoHAsync", |a| unsafe {
            (a.memcpy_dtoh_async)(dst as *mut c_void, src, len as usize, stream as _)
        })
    }

    /// Enqueues a device-to-device copy within this device (or across
    /// devices with peer access enabled) on `stream`.
    ///
    /// # Safety
    /// Both ranges must be valid device memory until the copy has run.
    pub unsafe fn d2d_async(&self, dst: u64, src: u64, len: u64, stream: u64) -> Result<()> {
        self.call("cuMemcpyDtoDAsync", |a| unsafe {
            (a.memcpy_dtod_async)(dst, src, len as usize, stream as _)
        })
    }

    /// Enqueues setting `len` bytes at `dst` to `value` on `stream`.
    ///
    /// # Safety
    /// `dst` must be valid device memory until the operation has run.
    pub unsafe fn memset_async(&self, dst: u64, value: u8, len: u64, stream: u64) -> Result<()> {
        self.call("cuMemsetD8Async", |a| unsafe {
            (a.memset_d8_async)(dst, value, len as usize, stream as _)
        })
    }

    /// Enqueues the copies `(dst, src, len)` on `stream` as one batch. Each
    /// side is a device pointer or a host pointer (unified addressing), so
    /// one batch may mix host-to-device, device-to-host and device-to-device
    /// copies, including across devices with peer access.
    ///
    /// The batch runs in stream order: it starts after earlier work on
    /// `stream` and later work waits for all of it, and sources are read in
    /// stream order. Copies within the batch run in no particular order, so
    /// none may write what another reads or writes. Zero-length copies are
    /// skipped.
    ///
    /// The driver's `cuMemcpyBatchAsync` hands the copies to the copy
    /// engines with one call, flagged to overlap with compute, so they
    /// leave the SMs to the caller's kernels; this holds for copies within
    /// one device too, which complete while kernels occupy every SM. Without
    /// that entry point, or on a legacy default stream (0 or 1), which it
    /// does not accept, the copies are enqueued one by one with
    /// `cuMemcpyAsync`, with the same ordering; there a copy within one
    /// device runs as a driver kernel and competes for SMs.
    ///
    /// # Safety
    /// Every range must be valid memory until the copies have run. Host
    /// memory should be pinned or registered; pageable memory makes the call
    /// wait for the host side of the copy.
    pub unsafe fn memcpy_batch_async(&self, copies: &[(u64, u64, u64)], stream: u64) -> Result<()> {
        let mut dsts = Vec::with_capacity(copies.len());
        let mut srcs = Vec::with_capacity(copies.len());
        let mut sizes = Vec::with_capacity(copies.len());
        for &(dst, src, len) in copies {
            if len == 0 {
                continue;
            }
            let len = usize::try_from(len)
                .map_err(|_| Error::InvalidArgument(format!("copy of {len} bytes")))?;
            dsts.push(dst);
            srcs.push(src);
            sizes.push(len);
        }
        if sizes.is_empty() {
            return Ok(());
        }
        let api = &self.drv().api;
        static DISABLE_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disable_batch = *DISABLE_BATCH.get_or_init(|| {
            std::env::var("KEEL_CUDA_DISABLE_MEMCPY_BATCH")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
                .unwrap_or(false)
        });
        let batched = !disable_batch
            && sizes.len() > 1
            && stream > 1
            && (api.memcpy_batch_async_v2.is_some() || api.memcpy_batch_async_v1.is_some());
        if batched {
            // Keep each driver batch call bounded so large scattered copy lists
            // cannot overflow the GPU pushbuffer.
            const MAX_BATCH_COPIES: usize = 64;
            let mut attrs = driver::CUmemcpyAttributes {
                src_access_order: driver::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                flags: driver::CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE,
                ..Default::default()
            };
            let _g = self.guard()?;
            let mut offset = 0usize;
            let mut supported = true;
            while offset < sizes.len() {
                let n = (sizes.len() - offset).min(MAX_BATCH_COPIES);
                let mut first = 0usize;
                let (d, s, z) = unsafe {
                    (
                        dsts.as_mut_ptr().add(offset),
                        srcs.as_mut_ptr().add(offset),
                        sizes.as_mut_ptr().add(offset),
                    )
                };
                // SAFETY: three arrays of `n` entries and one attribute applying
                // from copy 0 of this chunk; the context is current.
                let r = unsafe {
                    match (api.memcpy_batch_async_v2, api.memcpy_batch_async_v1) {
                        (Some(f), _) => f(d, s, z, n, &mut attrs, &mut first, 1, stream as _),
                        (None, Some(f)) => {
                            let mut fail = usize::MAX;
                            f(
                                d,
                                s,
                                z,
                                n,
                                &mut attrs,
                                &mut first,
                                1,
                                &mut fail,
                                stream as _,
                            )
                        }
                        (None, None) => unreachable!(),
                    }
                };
                if r == driver::CUDA_ERROR_NOT_SUPPORTED {
                    supported = false;
                    break;
                }
                self.drv().check("cuMemcpyBatchAsync", r)?;
                offset += n;
            }
            if supported {
                return Ok(());
            }
            for i in offset..sizes.len() {
                // SAFETY: per the caller's contract; the context is current.
                self.drv().check("cuMemcpyAsync", unsafe {
                    (api.memcpy_async)(dsts[i], srcs[i], sizes[i], stream as _)
                })?;
            }
            return Ok(());
        }
        let _g = self.guard()?;
        for i in 0..sizes.len() {
            // SAFETY: per the caller's contract; the context is current.
            self.drv().check("cuMemcpyAsync", unsafe {
                (api.memcpy_async)(dsts[i], srcs[i], sizes[i], stream as _)
            })?;
        }
        Ok(())
    }

    /// Whether this device can access `peer`'s memory directly (NVLink or
    /// PCIe peer-to-peer).
    pub fn can_access_peer(&self, peer: &Device) -> Result<bool> {
        let d = self.drv();
        let mut ok = 0;
        // SAFETY: valid out-pointer and device handles.
        d.check("cuDeviceCanAccessPeer", unsafe {
            (d.api.device_can_access_peer)(&mut ok, self.inner.dev, peer.inner.dev)
        })?;
        Ok(ok != 0)
    }

    /// Lets kernels and copies in this device's context access `peer`'s
    /// memory. Enabling an already enabled pair succeeds.
    pub fn enable_peer_access(&self, peer: &Device) -> Result<()> {
        let _g = self.guard()?;
        let d = self.drv();
        // SAFETY: both contexts are retained.
        match unsafe { (d.api.ctx_enable_peer_access)(peer.inner.ctx, 0) } {
            driver::CUDA_SUCCESS | driver::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => Ok(()),
            r => d.check("cuCtxEnablePeerAccess", r),
        }
    }

    /// Enqueues a copy from `src` on device `from` to `dst` on this device,
    /// on `stream` (a stream of either device). Uses the direct link when
    /// peer access is enabled, otherwise the driver stages through the host.
    ///
    /// # Safety
    /// Both ranges must be valid device memory of their devices until the
    /// copy has run.
    pub unsafe fn copy_peer_async(
        &self,
        dst: u64,
        from: &Device,
        src: u64,
        len: u64,
        stream: u64,
    ) -> Result<()> {
        let (dctx, sctx) = (self.raw_ctx(), from.raw_ctx());
        self.call("cuMemcpyPeerAsync", |a| unsafe {
            (a.memcpy_peer_async)(dst, dctx, src, sctx, len as usize, stream as _)
        })
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        let d = &self.driver;
        let capture = std::mem::take(
            &mut self
                .capture
                .get_mut()
                .unwrap_or_else(|p| p.into_inner())
                .streams,
        );
        let kernels = self.kernels.take();
        // SAFETY: the context is still retained; the module and the streams
        // belong to it.
        unsafe {
            if (!capture.is_empty() || matches!(kernels, Some(Ok(_))))
                && d.check("cuCtxPushCurrent", (d.api.ctx_push)(self.ctx))
                    .is_ok()
            {
                for s in capture {
                    (d.api.stream_destroy)(s);
                }
                if let Some(Ok(k)) = kernels {
                    k.unload(d);
                }
                let mut old = std::ptr::null_mut();
                (d.api.ctx_pop)(&mut old);
            }
            (d.api.primary_ctx_release)(self.dev);
        }
    }
}

pub(crate) fn compute_capability(d: &Driver, dev: CUdevice) -> Result<(u32, u32)> {
    let (mut major, mut minor) = (0, 0);
    // SAFETY: valid out-pointers.
    unsafe {
        d.check(
            "cuDeviceGetAttribute",
            (d.api.device_get_attribute)(
                &mut major,
                driver::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            ),
        )?;
        d.check(
            "cuDeviceGetAttribute",
            (d.api.device_get_attribute)(
                &mut minor,
                driver::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            ),
        )?;
    }
    Ok((major as u32, minor as u32))
}

pub(crate) fn sm_count(d: &Driver, dev: CUdevice) -> Result<u32> {
    let mut n = 0;
    // SAFETY: valid out-pointer.
    d.check("cuDeviceGetAttribute", unsafe {
        (d.api.device_get_attribute)(
            &mut n,
            driver::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            dev,
        )
    })?;
    Ok(n.max(1) as u32)
}

fn pci_bus_id(d: &Driver, dev: CUdevice) -> Result<String> {
    let mut bus = [0 as c_char; 32];
    // SAFETY: the buffer length is passed along.
    d.check("cuDeviceGetPCIBusId", unsafe {
        (d.api.device_get_pci_bus_id)(bus.as_mut_ptr(), bus.len() as i32, dev)
    })?;
    // SAFETY: the driver NUL-terminates within the buffer.
    Ok(unsafe { CStr::from_ptr(bus.as_ptr()) }
        .to_string_lossy()
        .into_owned())
}

/// NUMA node of a PCI device given its bus id (`0000:19:00.0`), if known.
pub fn pci_numa_node(bus_id: &str) -> Option<u16> {
    let s = std::fs::read_to_string(format!(
        "/sys/bus/pci/devices/{}/numa_node",
        bus_id.to_ascii_lowercase()
    ))
    .ok()?;
    u16::try_from(s.trim().parse::<i32>().ok()?).ok()
}

pub(crate) fn gpu_info(d: &Driver, ordinal: u32, dev: CUdevice) -> Result<GpuInfo> {
    let mut name = [0 as c_char; 256];
    let mut total = 0usize;
    // SAFETY: valid buffers and out-pointers.
    unsafe {
        d.check(
            "cuDeviceGetName",
            (d.api.device_get_name)(name.as_mut_ptr(), name.len() as i32, dev),
        )?;
        d.check(
            "cuDeviceTotalMem",
            (d.api.device_total_mem)(&mut total, dev),
        )?;
    }
    let pci = pci_bus_id(d, dev)?;
    Ok(GpuInfo {
        ordinal,
        // SAFETY: the driver NUL-terminates within the buffer.
        name: unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned(),
        compute_capability: compute_capability(d, dev)?,
        sm_count: sm_count(d, dev)?,
        total_memory: total as u64,
        numa_node: pci_numa_node(&pci),
        pci_bus_id: pci,
    })
}

pub(crate) fn raw_device(d: &Driver, ordinal: u32) -> Result<CUdevice> {
    let mut dev = 0;
    // SAFETY: valid out-pointer.
    d.check("cuDeviceGet", unsafe {
        (d.api.device_get)(&mut dev, ordinal as i32)
    })?;
    Ok(dev)
}
