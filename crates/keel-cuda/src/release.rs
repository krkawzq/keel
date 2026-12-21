//! Observe the driver's final answer without retaining a CUDA allocation.

use std::sync::{Arc, OnceLock};

use crate::{Device, Result};

/// A non-owning receipt shared by all observers of one CUDA allocation or import.
#[derive(Clone, Debug)]
pub struct ReleaseProbe(Arc<OnceLock<Result<()>>>);

impl ReleaseProbe {
    /// Pending until the last owner has performed teardown. A driver error
    /// remains visible to every retry, including after the owner is gone.
    pub fn result(&self) -> Option<&Result<()>> {
        self.0.get()
    }
}

#[derive(Default)]
pub(crate) struct ReleaseSignal(OnceLock<ReleaseProbe>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Release<'a> {
    UnmapSegmented {
        total_va_len: usize,
        mapped_ranges: &'a [(u64, u64)],
    },
    Free,
    CloseIpc,
    Unmap(usize),
    FreeAddress(usize),
}

impl ReleaseSignal {
    pub(crate) fn probe(&self) -> ReleaseProbe {
        self.0
            .get_or_init(|| ReleaseProbe(Arc::new(OnceLock::new())))
            .clone()
    }

    /// The caller owns the whole mapping, including the VMM granularity tail.
    pub(crate) fn retire(&self, dev: &Device, base: u64, op: Release) {
        let d = dev.drv();
        self.run(op, |step| {
            let _guard = dev.guard()?;
            // SAFETY: final teardown runs in the owning context on the base
            // address and physical extent returned by allocation or import.
            unsafe {
                match step {
                    Release::UnmapSegmented {
                        total_va_len,
                        mapped_ranges,
                    } => {
                        let unmap = d.need(d.api.mem_unmap, "cuMemUnmap")?;
                        let free = d.need(d.api.mem_address_free, "cuMemAddressFree")?;
                        let mut result = Ok(());
                        for &(addr, len) in mapped_ranges {
                            result = result.and(d.check("cuMemUnmap", unmap(addr, len as usize)));
                        }
                        result?;
                        d.check("cuMemAddressFree", free(base, total_va_len))
                    }
                    Release::Free => d.check("cuMemFree", (d.api.mem_free)(base)),
                    Release::CloseIpc => {
                        let close = d.need(d.api.ipc_close_mem_handle, "cuIpcCloseMemHandle")?;
                        d.check("cuIpcCloseMemHandle", close(base))
                    }
                    Release::Unmap(size) => {
                        let unmap = d.need(d.api.mem_unmap, "cuMemUnmap")?;
                        d.check("cuMemUnmap", unmap(base, size))
                    }
                    Release::FreeAddress(size) => {
                        let free = d.need(d.api.mem_address_free, "cuMemAddressFree")?;
                        d.check("cuMemAddressFree", free(base, size))
                    }
                }
            }
        });
    }

    fn run<'a>(&self, first: Release<'a>, mut invoke: impl FnMut(Release<'a>) -> Result<()>) {
        // A VMM range must remain reserved if its mapping could still be live.
        let result = invoke(first).and_then(|()| match first {
            Release::Unmap(size) => invoke(Release::FreeAddress(size)),
            _ => Ok(()),
        });
        if let Some(probe) = self.0.get() {
            let _ = probe.0.set(result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    fn teardown_failures_never_publish_success_or_free_a_mapped_address() {
        use Release::*;
        for (first, fail, expected) in [
            (Free, Free, vec![Free]),
            (CloseIpc, CloseIpc, vec![CloseIpc]),
            (Unmap(1024), Unmap(1024), vec![Unmap(1024)]),
            (
                Unmap(1024),
                FreeAddress(1024),
                vec![Unmap(1024), FreeAddress(1024)],
            ),
        ] {
            let signal = ReleaseSignal::default();
            let observer = signal.probe();
            let retry = signal.probe();
            let error = Error::DriverUnavailable("injected teardown failure".into());
            let mut calls = Vec::new();
            signal.run(first, |op| {
                assert!(observer.result().is_none());
                calls.push(op);
                if op == fail {
                    Err(error.clone())
                } else {
                    Ok(())
                }
            });
            drop(signal);
            assert_eq!(calls, expected);
            assert_eq!(observer.result(), Some(&Err(error)));
            assert_eq!(retry.result(), observer.result());
        }
    }

    #[test]
    fn success_is_published_only_after_the_final_driver_call() {
        let signal = ReleaseSignal::default();
        let observer = signal.probe();
        let mut calls = Vec::new();
        signal.run(Release::Unmap(128), |op| {
            assert!(observer.result().is_none());
            calls.push(op);
            Ok(())
        });
        assert_eq!(calls, [Release::Unmap(128), Release::FreeAddress(128)]);
        assert_eq!(observer.result(), Some(&Ok(())));
    }
}
