//! The embedded scatter/gather kernels: image selection, module loading and
//! launches.

use std::ffi::c_void;
use std::ops::Range;

use crate::device::Device;
use crate::driver::{CUfunction, CUmodule, Driver};
use crate::error::{Error, Result, invalid};
use crate::plan::PagedPlan;

mod images {
    include!(concat!(env!("OUT_DIR"), "/images.rs"));
}

/// Which embedded image a device loads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KernelSource {
    /// The cubin built for the device's architecture if there is one,
    /// otherwise the PTX.
    #[default]
    Auto,
    /// Always JIT-compile the PTX.
    Ptx,
}

/// The image a device actually loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelImage {
    /// Cubin for `sm_<arch>`.
    Cubin(u32),
    /// PTX for `compute_<arch>`, compiled by the driver.
    Ptx(u32),
}

/// What the build embedded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelBuild {
    /// Virtual architecture of the embedded PTX, if any.
    pub ptx_arch: Option<u32>,
    /// Architectures with an embedded cubin.
    pub cubin_archs: Vec<u32>,
    /// Why the build has no kernels; empty when it has them.
    pub note: String,
}

impl KernelBuild {
    pub fn available(&self) -> bool {
        self.ptx_arch.is_some() || !self.cubin_archs.is_empty()
    }
}

/// The kernel images this crate was built with.
pub fn kernel_build() -> KernelBuild {
    KernelBuild {
        ptx_arch: images::PTX.map(|(a, _)| a),
        cubin_archs: images::CUBINS.iter().map(|(a, _)| *a).collect(),
        note: images::BUILD_NOTE.to_string(),
    }
}

/// The kernels loaded into one device's primary context. Obtained from
/// [`Device::kernels`].
pub struct Kernels {
    module: CUmodule,
    scatter: CUfunction,
    gather: CUfunction,
    copy_pages: CUfunction,
    spin: CUfunction,
    image: KernelImage,
}

// SAFETY: module and function handles are context-wide driver objects.
unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

/// Threads per block: eight warps, each copying one item at a time.
const BLOCK: u32 = 256;
const WARPS_PER_BLOCK: u64 = (BLOCK / 32) as u64;

impl Kernels {
    /// Loads an image for compute capability `cc` (e.g. 90) into the
    /// current context.
    pub(crate) fn load(d: &Driver, cc: u32, source: KernelSource) -> Result<Kernels> {
        let build = kernel_build();
        if !build.available() {
            return Err(Error::KernelsUnavailable(build.note));
        }
        let mut tried = Vec::new();
        if source == KernelSource::Auto
            && let Some((arch, cubin)) = images::CUBINS.iter().find(|(a, _)| *a == cc)
        {
            match Self::from_image(d, cubin, KernelImage::Cubin(*arch)) {
                Ok(k) => return Ok(k),
                Err(e) => tried.push(format!("sm_{arch} cubin: {e}")),
            }
        }
        match images::PTX {
            Some((arch, _)) if arch > cc => {
                tried.push(format!("compute_{arch} PTX does not run on sm_{cc}"))
            }
            Some((arch, ptx)) => match Self::from_image(d, ptx, KernelImage::Ptx(arch)) {
                Ok(k) => return Ok(k),
                Err(e) => tried.push(format!("compute_{arch} PTX: {e}")),
            },
            None => tried.push("no PTX embedded".into()),
        }
        Err(Error::KernelsUnavailable(format!(
            "no usable image for sm_{cc} ({})",
            tried.join("; ")
        )))
    }

    fn from_image(d: &Driver, image: &[u8], kind: KernelImage) -> Result<Kernels> {
        let mut module = std::ptr::null_mut();
        // SAFETY: the image is a complete cubin or NUL-terminated PTX.
        d.check("cuModuleLoadData", unsafe {
            (d.api.module_load_data)(&mut module, image.as_ptr() as *const c_void)
        })?;
        let get = |name: &std::ffi::CStr| {
            let mut f = std::ptr::null_mut();
            // SAFETY: live module, NUL-terminated name.
            d.check("cuModuleGetFunction", unsafe {
                (d.api.module_get_function)(&mut f, module, name.as_ptr())
            })
            .map(|_| f)
        };
        let funcs = (|| {
            Ok::<_, Error>((
                get(c"keel_scatter")?,
                get(c"keel_gather")?,
                get(c"keel_copy_pages")?,
                get(c"keel_spin")?,
            ))
        })();
        match funcs {
            Ok((scatter, gather, copy_pages, spin)) => Ok(Kernels {
                module,
                scatter,
                gather,
                copy_pages,
                spin,
                image: kind,
            }),
            Err(e) => {
                // SAFETY: the module was loaded above and is not referenced.
                unsafe { (d.api.module_unload)(module) };
                Err(e)
            }
        }
    }

    /// The image in use.
    pub fn image(&self) -> KernelImage {
        self.image
    }

    /// Unloads the module; the context must be current.
    pub(crate) unsafe fn unload(self, d: &Driver) {
        // SAFETY: per the caller's contract.
        unsafe { (d.api.module_unload)(self.module) };
    }
}

/// Thread blocks for `items` work items under a cap of `cap` blocks: one
/// warp per item, never more blocks than the items fill, at least one.
pub(crate) fn grid_blocks(items: u64, cap: u32) -> u32 {
    items.div_ceil(WARPS_PER_BLOCK).clamp(1, cap.max(1) as u64) as u32
}

/// Where a launch finds the plan's descriptor on the device.
#[derive(Clone, Copy, Debug)]
pub struct DeviceDesc {
    /// Device address holding [`PagedPlan::write_desc`]'s bytes, 8-byte
    /// aligned.
    pub ptr: u64,
}

impl Device {
    /// Enqueues a scatter of `buf` into the plan's pages for the stream range
    /// `range`: `buf` holds byte `range.start` at offset 0.
    ///
    /// `max_ctas` caps the grid: at most that many thread blocks of 256
    /// threads run the kernel, each warp copying one item at a time and
    /// striding over the rest, so a smaller cap leaves more SMs to
    /// concurrent kernels at the cost of bandwidth. 0 means one block per
    /// SM. The grid is never larger than the number of items needs.
    ///
    /// # Safety
    /// `desc` must hold the plan's descriptor and every address involved must
    /// be device-accessible memory of this context until the kernel has run.
    pub unsafe fn launch_scatter(
        &self,
        stream: u64,
        plan: &PagedPlan,
        desc: DeviceDesc,
        range: Range<u64>,
        buf: u64,
        max_ctas: u32,
    ) -> Result<()> {
        let k = self.kernels()?;
        unsafe { self.launch_paged(k.scatter, stream, plan, desc, range, buf, max_ctas) }
    }

    /// Enqueues a gather of the plan's pages for the stream range `range`
    /// into `buf`, which receives byte `range.start` at offset 0. `max_ctas`
    /// caps the grid as for [`Device::launch_scatter`].
    ///
    /// # Safety
    /// As [`Device::launch_scatter`].
    pub unsafe fn launch_gather(
        &self,
        stream: u64,
        plan: &PagedPlan,
        desc: DeviceDesc,
        range: Range<u64>,
        buf: u64,
        max_ctas: u32,
    ) -> Result<()> {
        let k = self.kernels()?;
        unsafe { self.launch_paged(k.gather, stream, plan, desc, range, buf, max_ctas) }
    }

    /// # Safety
    /// The first half of the descriptor must contain sources and the
    /// second half matching destinations. All addresses must remain live.
    pub(crate) unsafe fn copy_pages(
        &self,
        stream: u64,
        plan: &PagedPlan,
        desc: DeviceDesc,
        max_ctas: u32,
    ) -> Result<()> {
        let f = self.kernels()?.copy_pages;
        unsafe { self.launch_paged(f, stream, plan, desc, 0..plan.len() / 2, 0, max_ctas) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_paged(
        &self,
        f: CUfunction,
        stream: u64,
        plan: &PagedPlan,
        desc: DeviceDesc,
        range: Range<u64>,
        buf: u64,
        max_ctas: u32,
    ) -> Result<()> {
        if range.start >= range.end {
            return Ok(());
        }
        if range.end > plan.len() {
            return invalid(format!("range {range:?} beyond a {}-byte plan", plan.len()));
        }
        if !desc.ptr.is_multiple_of(8) {
            return invalid("descriptor address must be 8-byte aligned");
        }
        let (item_lo, item_hi) = plan.item_range(range.start, range.end);
        let cap = match max_ctas {
            0 => self.sm_count()?,
            n => n,
        };
        let blocks = grid_blocks(item_hi - item_lo, cap);
        let mut tensors = desc.ptr;
        let mut ntensors = plan.tensor_count();
        let mut pages = desc.ptr + plan.pages_offset() as u64;
        let (mut ilo, mut ihi, mut blo, mut bhi, mut b) =
            (item_lo, item_hi, range.start, range.end, buf);
        let mut params: [*mut c_void; 8] = [
            &mut tensors as *mut _ as *mut c_void,
            &mut ntensors as *mut _ as *mut c_void,
            &mut pages as *mut _ as *mut c_void,
            &mut ilo as *mut _ as *mut c_void,
            &mut ihi as *mut _ as *mut c_void,
            &mut blo as *mut _ as *mut c_void,
            &mut bhi as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        self.call("cuLaunchKernel", |a| unsafe {
            (a.launch_kernel)(
                f,
                blocks,
                1,
                1,
                BLOCK,
                1,
                1,
                0,
                stream as _,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }

    /// Enqueues a single-thread kernel that keeps `stream` busy for about
    /// `cycles` SM clock cycles, standing in for engine work in tests and
    /// benchmarks.
    pub fn launch_spin(&self, stream: u64, cycles: u64) -> Result<()> {
        let k = self.kernels()?;
        let mut c = cycles;
        let mut params: [*mut c_void; 1] = [&mut c as *mut _ as *mut c_void];
        self.call("cuLaunchKernel", |a| unsafe {
            (a.launch_kernel)(
                k.spin,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream as _,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::grid_blocks;

    #[test]
    fn grid_is_capped_and_sized_to_the_items() {
        assert_eq!(grid_blocks(1, 132), 1);
        assert_eq!(grid_blocks(8, 132), 1);
        assert_eq!(grid_blocks(9, 132), 2);
        assert_eq!(grid_blocks(1 << 20, 132), 132);
        assert_eq!(grid_blocks(1 << 20, 4), 4);
    }
}
