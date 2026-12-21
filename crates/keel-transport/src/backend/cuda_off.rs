//! The GPU backend of a build without the `cuda` feature: no device regions
//! can be made, so none of its paths is ever reached.

use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::Step;
use super::rdma::GpuPlaces;
use crate::batch::GpuWait;
use crate::completion::GpuState;
use crate::config::CudaConfig;
use crate::fabric::CudaCaps;
use crate::metrics::Metrics;
use crate::region::{DeviceBody, Owner, Region};
use crate::staging::Staging;
use crate::threads::Threads;
use crate::{Error, Result};

pub(crate) fn max_chunk(_unit: u64) -> u64 {
    u64::MAX
}

/// No GPU position exists without CUDA.
pub(crate) struct GpuGate;

impl GpuGate {
    pub fn none() -> Arc<GpuGate> {
        Arc::new(GpuGate)
    }

    pub fn reached(&self) -> Result<bool> {
        Ok(true)
    }
}

#[derive(Default)]
pub(crate) struct HostPin(());

impl HostPin {
    pub fn is_pinned(&self) -> bool {
        false
    }
}

fn unavailable() -> Error {
    Error::Unsupported(
        "CUDA is not available in this process: keel-transport was built without the cuda feature"
            .into(),
    )
}

pub(crate) struct Cuda;

impl Cuda {
    pub fn new(
        _cfg: Option<&CudaConfig>,
        _chunk: u64,
        _device_bytes: u64,
        _staging: &Staging,
        _metrics: Arc<Metrics>,
        _threads: Arc<Threads>,
        _limit: Option<u64>,
    ) -> Cuda {
        Cuda
    }

    pub fn caps(&self) -> Option<CudaCaps> {
        None
    }

    pub fn off_reason(&self) -> Option<&str> {
        Some("keel-transport was built without the cuda feature")
    }

    pub fn places(&self) -> GpuPlaces {
        Vec::new()
    }

    pub fn register_device_segmented(
        &self,
        gpu: u32,
        ptr: u64,
        len: u64,
        _segments: &[(u64, u64)],
    ) -> Result<DeviceBody> {
        self.register_device(gpu, ptr, len)
    }
    pub fn register_device(&self, _gpu: u32, _ptr: u64, _len: u64) -> Result<DeviceBody> {
        Err(unavailable())
    }

    pub fn pin_host_active(&self) -> bool {
        false
    }

    pub fn pin_host_body(&self, _h: &crate::region::HostBody) -> bool {
        false
    }

    pub fn host_created(&self, _r: &Region) {}

    pub fn route(&self, _src: u32, _dst: u32) -> Option<u32> {
        None
    }

    pub fn host_direct(&self, _len: u64, _ranges: u64) -> bool {
        false
    }

    pub fn fanout_relay(
        &self,
        _numa: Option<u16>,
        _gpus: &[(u32, Option<u16>)],
        _pinned_span: Option<u64>,
    ) -> Option<usize> {
        None
    }

    pub fn warm(&self, _gpu: u32) -> Result<()> {
        Err(unavailable())
    }

    pub fn share_device(
        &self,
        _gpu: u32,
        _ptr: u64,
        _len: u64,
    ) -> Result<(Vec<u8>, Option<OwnedFd>)> {
        Err(unavailable())
    }

    pub fn import_device(
        &self,
        _desc: &[u8],
        _fd: Option<&OwnedFd>,
    ) -> Result<(u32, u64, u64, Owner)> {
        Err(unavailable())
    }

    pub fn with_imported_vram_probe<T>(
        &self,
        _gpu: u32,
        _check: impl FnOnce(u64, u64, Owner) -> T,
    ) -> Result<T> {
        Err(unavailable())
    }

    pub fn gate(&self, _w: Option<GpuWait>) -> Arc<GpuGate> {
        GpuGate::none()
    }

    pub fn batch(&self) -> Arc<BatchGpu> {
        Arc::new(BatchGpu::default())
    }

    pub fn submit_many(&self, steps: Vec<Step>) {
        for s in steps {
            s.finish(Err(unavailable()));
        }
    }

    pub fn expire(&self) {}

    pub fn close(&self) {}
}

/// Without CUDA a batch has no GPU work: it is enqueued until it is done.
#[derive(Default)]
pub(crate) struct BatchGpu(AtomicBool);

impl BatchGpu {
    pub fn expect(&self, _op: u32, _n: u64) {}

    pub fn complete(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn settle_outside(&self, _op: u32) {}

    pub fn op_finished(&self, _op: u32) {}

    pub fn state(&self, _scope: Option<&[u32]>) -> GpuState {
        if self.0.load(Ordering::Acquire) {
            GpuState::Done
        } else {
            GpuState::Enqueued
        }
    }

    pub fn try_enqueue_wait(&self, _stream: u64, _scope: Option<&[u32]>) -> Result<bool> {
        Err(unavailable())
    }

    pub fn enqueue_wait(&self, _stream: u64, _scope: Option<&[u32]>) -> Result<()> {
        Err(unavailable())
    }
}
