//! The CUDA driver API, loaded at run time with `dlopen`.
//!
//! Nothing links against CUDA, so the crate builds and its non-GPU code runs
//! on machines without a driver; only [`Driver::load`] fails there. The
//! driver API shares each device's primary context with the CUDA runtime, so
//! streams, events and device pointers created by a runtime-based framework
//! such as PyTorch are valid here.

#![allow(non_camel_case_types)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{Error, Result};

pub(crate) type CUresult = c_int;
pub(crate) type CUdevice = c_int;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CUevent = *mut c_void;
pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CUDA_ERROR_NOT_READY: CUresult = 600;
pub(crate) const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CUresult = 704;
pub(crate) const CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: CUresult = 712;
pub(crate) const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub(crate) const CU_EVENT_DEFAULT: c_uint = 0;
pub(crate) const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub(crate) const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 1;
pub(crate) const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 2;
pub(crate) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub(crate) const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: c_int = 2;
pub(crate) const CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: c_int = 9;
pub(crate) const CU_MEMORYTYPE_DEVICE: c_uint = 2;
pub(crate) const CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE: c_int = 10;
pub(crate) const CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES: c_int = 14;
pub(crate) const CU_POINTER_ATTRIBUTE_MAPPING_SIZE: c_int = 18;
pub(crate) const CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR: c_int = 19;
pub(crate) const CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID: c_int = 20;
pub(crate) const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
pub(crate) const CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 1;
pub(crate) const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: c_uint = 1;
pub(crate) const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
pub(crate) const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
pub(crate) const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;
pub(crate) const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;
pub(crate) const CU_MEMCPY_SRC_ACCESS_ORDER_STREAM: c_uint = 1;
pub(crate) const CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE: c_uint = 1;

pub(crate) type CUmemGenericAllocationHandle = u64;

/// `CUipcMemHandle`: an opaque 64-byte handle, passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CUipcMemHandle {
    pub(crate) reserved: [u8; 64],
}

/// `CUmemLocation`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CUmemLocation {
    pub(crate) kind: c_uint,
    pub(crate) id: c_int,
}

/// `CUmemAccessDesc`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CUmemAccessDesc {
    pub(crate) location: CUmemLocation,
    pub(crate) flags: c_uint,
}

/// `CUmemAllocationProp`, with its trailing union and reserved bytes kept
/// as raw words.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CUmemAllocationProp {
    pub(crate) kind: c_uint,
    pub(crate) requested_handle_types: c_uint,
    pub(crate) location: CUmemLocation,
    pub(crate) win32_handle_metadata: usize,
    pub(crate) compression_type: u8,
    pub(crate) gpu_direct_rdma_capable: u8,
    pub(crate) usage: u16,
    pub(crate) reserved: [u8; 4],
}

/// `CUmemcpyAttributes`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CUmemcpyAttributes {
    pub(crate) src_access_order: c_uint,
    pub(crate) src_loc_hint: CUmemLocation,
    pub(crate) dst_loc_hint: CUmemLocation,
    pub(crate) flags: c_uint,
}

const _: () = assert!(std::mem::size_of::<CUmemAllocationProp>() == 32);
const _: () = assert!(std::mem::size_of::<CUmemcpyAttributes>() == 24);
const _: () = assert!(std::mem::size_of::<CUmemAccessDesc>() == 12);

macro_rules! driver_api {
    (
        required { $( $field:ident = $sym:literal : fn($($arg:ty),*) ; )* }
        optional { $( $ofield:ident = $osym:literal : fn($($oarg:ty),*) ; )* }
    ) => {
        /// Driver entry points used by this crate, resolved by name. The
        /// optional ones are newer than the oldest supported driver; their
        /// callers fall back or report the feature as unsupported.
        pub(crate) struct Api {
            $( pub(crate) $field: unsafe extern "C" fn($($arg),*) -> CUresult, )*
            $( pub(crate) $ofield: Option<unsafe extern "C" fn($($oarg),*) -> CUresult>, )*
        }

        impl Api {
            unsafe fn resolve(lib: *mut c_void) -> Result<Api, String> {
                Ok(Api {
                    $( $field: unsafe {
                        let p = libc::dlsym(lib, concat!($sym, "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return Err(format!("the driver library has no symbol {}", $sym));
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CUresult>(p)
                    }, )*
                    $( $ofield: unsafe {
                        let p = libc::dlsym(lib, concat!($osym, "\0").as_ptr() as *const c_char);
                        (!p.is_null()).then(|| {
                            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($oarg),*) -> CUresult>(p)
                        })
                    }, )*
                })
            }

            /// Names of the optional entry points the driver provides.
            fn optional_present(&self) -> Vec<&'static str> {
                let mut v = Vec::new();
                $( if self.$ofield.is_some() { v.push($osym); } )*
                v
            }
        }
    };
}

driver_api! {
    required {
    init = "cuInit": fn(c_uint);
    driver_get_version = "cuDriverGetVersion": fn(*mut c_int);
    device_get_count = "cuDeviceGetCount": fn(*mut c_int);
    device_get = "cuDeviceGet": fn(*mut CUdevice, c_int);
    device_get_name = "cuDeviceGetName": fn(*mut c_char, c_int, CUdevice);
    device_get_attribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CUdevice);
    device_total_mem = "cuDeviceTotalMem_v2": fn(*mut usize, CUdevice);
    device_get_pci_bus_id = "cuDeviceGetPCIBusId": fn(*mut c_char, c_int, CUdevice);
    device_can_access_peer = "cuDeviceCanAccessPeer": fn(*mut c_int, CUdevice, CUdevice);
    primary_ctx_retain = "cuDevicePrimaryCtxRetain": fn(*mut CUcontext, CUdevice);
    primary_ctx_release = "cuDevicePrimaryCtxRelease_v2": fn(CUdevice);
    ctx_push = "cuCtxPushCurrent_v2": fn(CUcontext);
    ctx_pop = "cuCtxPopCurrent_v2": fn(*mut CUcontext);
    ctx_synchronize = "cuCtxSynchronize": fn();
    ctx_stream_priority_range = "cuCtxGetStreamPriorityRange": fn(*mut c_int, *mut c_int);
    ctx_enable_peer_access = "cuCtxEnablePeerAccess": fn(CUcontext, c_uint);
    stream_create_with_priority = "cuStreamCreateWithPriority": fn(*mut CUstream, c_uint, c_int);
    stream_destroy = "cuStreamDestroy_v2": fn(CUstream);
    stream_synchronize = "cuStreamSynchronize": fn(CUstream);
    stream_wait_event = "cuStreamWaitEvent": fn(CUstream, CUevent, c_uint);
    stream_get_ctx = "cuStreamGetCtx": fn(CUstream, *mut CUcontext);
    pointer_get_attribute = "cuPointerGetAttribute": fn(*mut c_void, c_int, CUdeviceptr);
    event_create = "cuEventCreate": fn(*mut CUevent, c_uint);
    event_destroy = "cuEventDestroy_v2": fn(CUevent);
    event_record = "cuEventRecord": fn(CUevent, CUstream);
    event_query = "cuEventQuery": fn(CUevent);
    event_synchronize = "cuEventSynchronize": fn(CUevent);
    event_elapsed_time = "cuEventElapsedTime": fn(*mut f32, CUevent, CUevent);
    mem_get_info = "cuMemGetInfo_v2": fn(*mut usize, *mut usize);
    mem_alloc = "cuMemAlloc_v2": fn(*mut CUdeviceptr, usize);
    mem_free = "cuMemFree_v2": fn(CUdeviceptr);
    mem_host_register = "cuMemHostRegister_v2": fn(*mut c_void, usize, c_uint);
    mem_host_unregister = "cuMemHostUnregister": fn(*mut c_void);
    mem_host_get_device_pointer = "cuMemHostGetDevicePointer_v2": fn(*mut CUdeviceptr, *mut c_void, c_uint);
    memcpy_htod = "cuMemcpyHtoD_v2": fn(CUdeviceptr, *const c_void, usize);
    memcpy_dtoh = "cuMemcpyDtoH_v2": fn(*mut c_void, CUdeviceptr, usize);
    memcpy_htod_async = "cuMemcpyHtoDAsync_v2": fn(CUdeviceptr, *const c_void, usize, CUstream);
    memcpy_dtoh_async = "cuMemcpyDtoHAsync_v2": fn(*mut c_void, CUdeviceptr, usize, CUstream);
    memcpy_dtod_async = "cuMemcpyDtoDAsync_v2": fn(CUdeviceptr, CUdeviceptr, usize, CUstream);
    memcpy_peer_async = "cuMemcpyPeerAsync": fn(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, usize, CUstream);
    memset_d8_async = "cuMemsetD8Async": fn(CUdeviceptr, u8, usize, CUstream);
    module_load_data = "cuModuleLoadData": fn(*mut CUmodule, *const c_void);
    module_unload = "cuModuleUnload": fn(CUmodule);
    module_get_function = "cuModuleGetFunction": fn(*mut CUfunction, CUmodule, *const c_char);
    launch_kernel = "cuLaunchKernel": fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void);
    get_error_name = "cuGetErrorName": fn(CUresult, *mut *const c_char);
    get_error_string = "cuGetErrorString": fn(CUresult, *mut *const c_char);
    stream_query = "cuStreamQuery": fn(CUstream);
    memcpy_async = "cuMemcpyAsync": fn(CUdeviceptr, CUdeviceptr, usize, CUstream);
    mem_get_address_range = "cuMemGetAddressRange_v2": fn(*mut CUdeviceptr, *mut usize, CUdeviceptr);
    }
    optional {
    device_get_uuid = "cuDeviceGetUuid_v2": fn(*mut [u8; 16], CUdevice);
    // CUDA 13 form; the unversioned symbol is the CUDA 12.8 form that also
    // reports the failing index.
    memcpy_batch_async_v2 = "cuMemcpyBatchAsync_v2": fn(*mut CUdeviceptr, *mut CUdeviceptr, *mut usize, usize, *mut CUmemcpyAttributes, *mut usize, usize, CUstream);
    memcpy_batch_async_v1 = "cuMemcpyBatchAsync": fn(*mut CUdeviceptr, *mut CUdeviceptr, *mut usize, usize, *mut CUmemcpyAttributes, *mut usize, usize, *mut usize, CUstream);
    ipc_get_mem_handle = "cuIpcGetMemHandle": fn(*mut CUipcMemHandle, CUdeviceptr);
    ipc_open_mem_handle = "cuIpcOpenMemHandle_v2": fn(*mut CUdeviceptr, CUipcMemHandle, c_uint);
    ipc_close_mem_handle = "cuIpcCloseMemHandle": fn(CUdeviceptr);
    mem_create = "cuMemCreate": fn(*mut CUmemGenericAllocationHandle, usize, *const CUmemAllocationProp, u64);
    mem_release = "cuMemRelease": fn(CUmemGenericAllocationHandle);
    mem_retain_allocation_handle = "cuMemRetainAllocationHandle": fn(*mut CUmemGenericAllocationHandle, *mut c_void);
    mem_get_allocation_granularity = "cuMemGetAllocationGranularity": fn(*mut usize, *const CUmemAllocationProp, c_uint);
    mem_export_to_shareable_handle = "cuMemExportToShareableHandle": fn(*mut c_void, CUmemGenericAllocationHandle, c_uint, u64);
    mem_import_from_shareable_handle = "cuMemImportFromShareableHandle": fn(*mut CUmemGenericAllocationHandle, *mut c_void, c_uint);
    mem_address_reserve = "cuMemAddressReserve": fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64);
    mem_address_free = "cuMemAddressFree": fn(CUdeviceptr, usize);
    mem_map = "cuMemMap": fn(CUdeviceptr, usize, usize, CUmemGenericAllocationHandle, u64);
    mem_unmap = "cuMemUnmap": fn(CUdeviceptr, usize);
    mem_set_access = "cuMemSetAccess": fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize);
    }
}

/// A loaded and initialised CUDA driver.
///
/// The library stays loaded for the life of the process: contexts, modules
/// and registrations made through it may outlive any handle.
pub struct Driver {
    pub(crate) api: Api,
    path: String,
    version: i32,
}

// SAFETY: the table holds plain function pointers into the driver library,
// which is thread-safe and never unloaded.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

/// Library names tried when no path is configured.
pub const DEFAULT_LIBRARIES: &[&str] = &["libcuda.so.1", "libcuda.so"];

impl Driver {
    /// Loads the driver from `path`, or from [`DEFAULT_LIBRARIES`] through
    /// the dynamic linker's search path, and runs `cuInit`.
    ///
    /// Fails with [`Error::DriverUnavailable`] when the library is missing or
    /// broken, lacks a needed symbol, or reports no usable device.
    pub fn load(path: Option<&Path>) -> Result<Arc<Driver>> {
        let names: Vec<PathBuf> = match path {
            Some(p) => vec![p.to_path_buf()],
            None => DEFAULT_LIBRARIES.iter().map(PathBuf::from).collect(),
        };
        let mut tried = Vec::new();
        for name in &names {
            let c = CString::new(name.as_os_str().as_encoded_bytes()).map_err(|_| {
                Error::DriverUnavailable(format!("bad library path {}", name.display()))
            })?;
            // SAFETY: dlopen with a valid C string; the handle is never closed.
            let lib = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if lib.is_null() {
                tried.push(format!("{}: {}", name.display(), dlerror()));
                continue;
            }
            // SAFETY: lib is a live handle to a library claiming the driver API.
            let api = unsafe { Api::resolve(lib) }
                .map_err(|e| Error::DriverUnavailable(format!("{}: {e}", name.display())))?;
            let mut drv = Driver {
                api,
                path: name.display().to_string(),
                version: 0,
            };
            // SAFETY: plain driver calls with valid out-pointers.
            unsafe {
                let r = (drv.api.init)(0);
                if r != CUDA_SUCCESS {
                    return Err(Error::DriverUnavailable(format!(
                        "cuInit: {}",
                        drv.describe(r)
                    )));
                }
                let mut v = 0;
                drv.check("cuDriverGetVersion", (drv.api.driver_get_version)(&mut v))
                    .map_err(|e| Error::DriverUnavailable(e.to_string()))?;
                drv.version = v;
            }
            return Ok(Arc::new(drv));
        }
        Err(Error::DriverUnavailable(format!(
            "cannot load the driver library ({})",
            tried.join("; ")
        )))
    }

    /// Path or name the library was loaded from.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Driver API version, e.g. 13020 for CUDA 13.2.
    pub fn version(&self) -> i32 {
        self.version
    }

    /// The optional entry points this driver provides (batched copies, IPC,
    /// virtual memory management), by symbol name.
    pub fn optional_symbols(&self) -> Vec<&'static str> {
        self.api.optional_present()
    }

    /// `f` if the driver has it, otherwise [`Error::Unsupported`] naming
    /// the symbol.
    pub(crate) fn need<F: Copy>(&self, f: Option<F>, sym: &str) -> Result<F> {
        f.ok_or_else(|| Error::Unsupported(format!("the driver has no {sym}")))
    }

    /// Number of visible devices (after `CUDA_VISIBLE_DEVICES`).
    pub fn device_count(&self) -> Result<u32> {
        let mut n = 0;
        // SAFETY: valid out-pointer.
        self.check("cuDeviceGetCount", unsafe {
            (self.api.device_get_count)(&mut n)
        })?;
        Ok(n as u32)
    }

    /// Stable identity of a visible GPU or MIG instance. No context is created.
    pub fn device_uuid(&self, ordinal: u32) -> Result<[u8; 16]> {
        let mut device = 0;
        let mut uuid = [0; 16];
        let get_uuid = self.need(self.api.device_get_uuid, "cuDeviceGetUuid_v2")?;
        // SAFETY: CUDA writes to valid out-pointers for the device and its UUID.
        unsafe {
            self.check(
                "cuDeviceGet",
                (self.api.device_get)(&mut device, ordinal as c_int),
            )?;
            self.check("cuDeviceGetUuid_v2", get_uuid(&mut uuid, device))?;
        }
        Ok(uuid)
    }

    /// Resolves a 16-byte GPU UUID to its visible device ordinal in the current process.
    /// Returns `Ok(None)` if no visible device has that UUID. No context is created.
    pub fn device_ordinal_by_uuid(&self, target: &[u8; 16]) -> Result<Option<u32>> {
        let count = self.device_count()?;
        for ordinal in 0..count {
            if &self.device_uuid(ordinal)? == target {
                return Ok(Some(ordinal));
            }
        }
        Ok(None)
    }

    /// The context a stream belongs to, as a handle comparable with
    /// [`crate::Device::context_handle`]. For the default streams (0, 1, 2)
    /// this is the calling thread's current context.
    pub fn stream_context(&self, stream: u64) -> Result<u64> {
        let mut ctx: CUcontext = std::ptr::null_mut();
        // SAFETY: valid out-pointer; the driver validates the handle.
        self.check("cuStreamGetCtx", unsafe {
            (self.api.stream_get_ctx)(stream as CUstream, &mut ctx)
        })?;
        Ok(ctx as u64)
    }

    /// Name and description of a driver result code.
    pub(crate) fn describe(&self, code: CUresult) -> String {
        let (name, text) = self.names(code);
        format!("{name} ({code}): {text}")
    }

    fn names(&self, code: CUresult) -> (String, String) {
        let mut name: *const c_char = std::ptr::null();
        let mut text: *const c_char = std::ptr::null();
        // SAFETY: the driver returns static strings or leaves the pointers null.
        unsafe {
            (self.api.get_error_name)(code, &mut name);
            (self.api.get_error_string)(code, &mut text);
            let s = |p: *const c_char| {
                if p.is_null() {
                    "unknown".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            (s(name), s(text))
        }
    }

    /// `Ok` for success, otherwise an [`Error::Cuda`] naming the call.
    pub(crate) fn check(&self, call: &'static str, code: CUresult) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let (name, text) = self.names(code);
        Err(Error::Cuda {
            call,
            code,
            name,
            text,
        })
    }
}

fn dlerror() -> String {
    // SAFETY: dlerror returns a thread-local message or null.
    unsafe {
        let p = libc::dlerror();
        if p.is_null() {
            "unknown error".into()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}
