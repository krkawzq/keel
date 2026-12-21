//! Capability probe for the transport's `Capabilities.cuda`.

use std::sync::Arc;

use crate::device::{GpuInfo, gpu_info, raw_device};
use crate::driver::Driver;
use crate::error::Result;
use crate::kernels::{KernelBuild, kernel_build};

/// What the CUDA layer can do in this process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaCaps {
    /// Library the driver was loaded from.
    pub library: String,
    /// Driver API version, e.g. 13020.
    pub driver_version: i32,
    /// Visible GPUs, by ordinal.
    pub gpus: Vec<GpuInfo>,
    /// `p2p[i][j]`: GPU `i` can access GPU `j`'s memory directly.
    pub p2p: Vec<Vec<bool>>,
    /// Kernel images embedded at build time.
    pub kernels: KernelBuild,
}

/// Lists the visible GPUs without creating contexts.
pub fn probe(driver: &Arc<Driver>) -> Result<CudaCaps> {
    let n = driver.device_count()?;
    let devs = (0..n)
        .map(|i| raw_device(driver, i))
        .collect::<Result<Vec<_>>>()?;
    let gpus = devs
        .iter()
        .enumerate()
        .map(|(i, &d)| gpu_info(driver, i as u32, d))
        .collect::<Result<Vec<_>>>()?;
    let mut p2p = vec![vec![false; n as usize]; n as usize];
    for (i, &a) in devs.iter().enumerate() {
        for (j, &b) in devs.iter().enumerate() {
            if i != j {
                let mut ok = 0;
                // SAFETY: valid out-pointer and device handles.
                driver.check("cuDeviceCanAccessPeer", unsafe {
                    (driver.api.device_can_access_peer)(&mut ok, a, b)
                })?;
                p2p[i][j] = ok != 0;
            }
        }
    }
    Ok(CudaCaps {
        library: driver.path().to_string(),
        driver_version: driver.version(),
        gpus,
        p2p,
        kernels: kernel_build(),
    })
}
