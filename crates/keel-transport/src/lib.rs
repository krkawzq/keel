//! keel-transport moves bytes between registered locations: host memory,
//! GPU memory and files, in this process or on a peer. Callers describe
//! where bytes come from and go to; the fabric chooses the path, cuts it
//! into pipelined chunks, queues each hop at the resource it uses, and
//! reports per-transfer results.
//!
//! The transport does not interpret the bytes. Design: `docs/components/transport.md`.
//!
//! ```no_run
//! use keel_transport::*;
//! let fabric = Fabric::new(FabricConfig::default()).unwrap();
//! let a = fabric.alloc_host(1 << 20, HostOpts::default()).unwrap();
//! let b = fabric.alloc_host(1 << 20, HostOpts::default()).unwrap();
//! let mut batch = Batch::default();
//! let copy = batch.push(Op::moves(vec![Transfer::new(Loc::span(&a, 0, 4096), Loc::pages(&b, 0, 8192, 4096, vec![3]))]));
//! batch.push(Op::moves(vec![Transfer::fill(0, Loc::span(&b, 0, 4096))]).after(&[copy]));
//! let done = fabric.submit(batch, SubmitOpts::default()).wait();
//! assert!(done.is_ok());
//! ```

mod admission;
mod backend;
mod batch;
mod completion;
mod config;
mod control;
mod error;
mod exec;
mod fabric;
pub mod fdpass;
mod host;
mod loc;
mod metrics;
mod numa;
mod qos;
mod queue;
mod region;
mod staging;
mod threads;
mod timer;
mod wire;
mod xfer;

pub use admission::FabricLimits;
pub use batch::{Batch, GpuWait, Op, OpKind, Priority, SubmitOpts};
pub use completion::{Completion, Failure, GpuState, Notifier, Status, Ticket};
pub use config::{
    ControlConfig, CudaConfig, FabricConfig, FanoutPolicy, FileOpts, HostOpts, IoConfig, QosConfig,
    RdmaConfig, StagingConfig, StreamPriority, ThreadConfig,
};
pub use error::{Error, Result};
pub use fabric::{
    Capabilities, CudaCaps, Fabric, GpuCaps, NicCaps, Notification, NumaCaps, RdmaCaps,
};
pub use fabric::{DeviceRegistrationFailure, ImportedVramRegistration};
pub use loc::{INLINE_MAX, Ids, Loc, Piece, Source, Transfer};
pub use metrics::{PathEstimate, PathKind};
pub use region::{
    DeviceShare, Owner, Peer, PeerAddr, Region, RegionDesc, RegionInfo, RegionKind, RegionRef,
    RemoteRegion,
};

/// How long a rail that failed stays out of service for a peer before the
/// next transfer to that peer reconnects it.
pub const RDMA_REPAIR_AFTER: std::time::Duration = backend::rdma::REPAIR_AFTER;
