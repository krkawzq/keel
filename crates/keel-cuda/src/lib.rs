//! CUDA layer of the keel transport.
//!
//! - [`Driver`]: the driver API, loaded with `dlopen` at run time; nothing
//!   links against CUDA, and a machine without a driver gets
//!   [`Error::DriverUnavailable`].
//! - [`Device`]: a GPU through its primary context (shared with PyTorch),
//!   memory ([`DeviceBuffer`], [`PinnedBuffer`], [`HostRegistration`]),
//!   [`Stream`]s and [`Event`]s, async copies, peer access.
//! - Paged scatter/gather kernels, compiled by nvcc at build time into PTX
//!   plus cubins and embedded; [`PagedPlan`] describes the paged side.
//! - [`Stager`]: chunked, overlapped host↔pages and device↔pages transfers.
//! - Stream-ordered primitives for the transport: [`Device::snapshot`]
//!   (pin an event's current record), [`Device::memcpy_batch_async`] (copy
//!   engine batches) and [`Device::ipc_export`] / [`Device::ipc_import`]
//!   (device memory shared with other processes of the node).
//!
//! Every stream argument is a raw `CUstream` as `u64`, so an engine's
//! streams can be passed directly; 0 is the legacy default stream.

mod caps;
mod device;
mod driver;
mod error;
mod ipc;
mod kernels;
mod memory;
mod plan;
mod release;
mod stager;
mod stream;

pub use caps::{CudaCaps, probe};
pub use device::{Device, GpuInfo, pci_numa_node};
pub use driver::{DEFAULT_LIBRARIES, Driver};
pub use error::{Error, Result};
pub use ipc::{IpcDesc, IpcExport, IpcKind, IpcMapping};
pub use kernels::{DeviceDesc, KernelBuild, KernelImage, KernelSource, Kernels, kernel_build};
pub use memory::{
    DeviceBuffer, HostRegistration, PinnedBuffer, PlaneSpan, SegmentedVmmBuffer, vmm_charge,
};
pub use plan::{Paged, PagedPlan};
pub use release::ReleaseProbe;
pub use stager::{Order, Pending, Stager, StagerConfig};
pub use stream::{CAPTURE_STREAMS, Event, Stream, StreamPriority};
