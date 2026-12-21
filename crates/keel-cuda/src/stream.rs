//! Streams and events. Both are also usable by raw handle (`u64`), so streams
//! owned by an engine (PyTorch's `torch.cuda.Stream.cuda_stream`) mix freely
//! with the ones created here.

use crate::device::Device;
use crate::driver::{self, CUevent, CUstream};
use crate::error::Result;

/// Capture streams per device for [`Device::snapshot`].
pub const CAPTURE_STREAMS: usize = 16;

/// Scheduling priority of a created stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StreamPriority {
    #[default]
    Normal,
    /// The context's greatest priority: its work is scheduled ahead of
    /// normal-priority work, e.g. the model's own kernels.
    High,
}

/// A non-blocking stream of one device, destroyed on drop.
pub struct Stream {
    dev: Device,
    raw: CUstream,
}

// SAFETY: stream handles may be used from any thread.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Device {
    /// Creates a stream that does not synchronise with the legacy default
    /// stream.
    pub fn stream(&self, priority: StreamPriority) -> Result<Stream> {
        let _g = self.guard()?;
        let d = self.drv();
        let (mut least, mut greatest) = (0, 0);
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointers in the current context.
        unsafe {
            d.check(
                "cuCtxGetStreamPriorityRange",
                (d.api.ctx_stream_priority_range)(&mut least, &mut greatest),
            )?;
            let prio = match priority {
                StreamPriority::Normal => least,
                StreamPriority::High => greatest,
            };
            d.check(
                "cuStreamCreateWithPriority",
                (d.api.stream_create_with_priority)(&mut raw, driver::CU_STREAM_NON_BLOCKING, prio),
            )?;
        }
        Ok(Stream {
            dev: self.clone(),
            raw,
        })
    }

    /// Creates an event; `timing` enables [`Event::elapsed_ms`] at some cost
    /// per record.
    pub fn event(&self, timing: bool) -> Result<Event> {
        let flags = if timing {
            driver::CU_EVENT_DEFAULT
        } else {
            driver::CU_EVENT_DISABLE_TIMING
        };
        let mut raw = std::ptr::null_mut();
        self.call("cuEventCreate", |a| unsafe {
            (a.event_create)(&mut raw, flags)
        })?;
        Ok(Event {
            dev: self.clone(),
            raw,
        })
    }

    /// Makes work enqueued on `stream` after this call wait until the work
    /// captured by `event`'s latest record has completed. The host does not
    /// block. `stream` may belong to another device.
    pub fn stream_wait_event(&self, stream: u64, event: &Event) -> Result<()> {
        self.call("cuStreamWaitEvent", |a| unsafe {
            (a.stream_wait_event)(stream as _, event.raw, 0)
        })
    }

    /// Like [`Device::stream_wait_event`] for an event given by raw handle
    /// ([`Event::handle`]), which must be alive during the call.
    pub fn stream_wait_raw_event(&self, stream: u64, event: u64) -> Result<()> {
        self.call("cuStreamWaitEvent", |a| unsafe {
            (a.stream_wait_event)(stream as _, event as _, 0)
        })
    }

    /// Captures the work that `event`'s latest record covers, as a new event
    /// of this device: recording `event` again later does not affect the
    /// result. The host does not block. `event` is a raw `CUevent` of any
    /// device, alive during the call; one never recorded gives an event that
    /// is already complete.
    ///
    /// The capture is a wait on `event` followed by a record, both on one of
    /// a small pool of streams that serve no other purpose. A stream is
    /// reused once its earlier captures have completed, so a snapshot waits
    /// for nothing but `event`'s work. Only when more than
    /// [`CAPTURE_STREAMS`] snapshots are pending at once does a stream carry
    /// two, and then the later one also waits for the earlier. Safe to call
    /// from several threads.
    pub fn snapshot(&self, event: u64) -> Result<Event> {
        let out = self.event(false)?;
        let mut pool = self.inner.capture.lock().unwrap_or_else(|p| p.into_inner());
        let _g = self.guard()?;
        let d = self.drv();
        let mut idle = None;
        for &s in &pool.streams {
            // SAFETY: a live stream of this context.
            match unsafe { (d.api.stream_query)(s) } {
                driver::CUDA_SUCCESS => {
                    idle = Some(s);
                    break;
                }
                driver::CUDA_ERROR_NOT_READY => {}
                r => d.check("cuStreamQuery", r)?,
            }
        }
        let stream = match idle {
            Some(s) => s,
            None if pool.streams.len() < CAPTURE_STREAMS => {
                let mut raw = std::ptr::null_mut();
                // SAFETY: valid out-pointer; the context is current. The
                // stream is destroyed with the device.
                d.check("cuStreamCreateWithPriority", unsafe {
                    (d.api.stream_create_with_priority)(&mut raw, driver::CU_STREAM_NON_BLOCKING, 0)
                })?;
                pool.streams.push(raw);
                raw
            }
            None => {
                let i = pool.next % pool.streams.len();
                pool.next = i + 1;
                pool.streams[i]
            }
        };
        // SAFETY: live handles; the caller keeps `event` alive for the call.
        unsafe {
            d.check(
                "cuStreamWaitEvent",
                (d.api.stream_wait_event)(stream, event as CUevent, 0),
            )?;
            d.check("cuEventRecord", (d.api.event_record)(out.raw, stream))?;
        }
        Ok(out)
    }

    /// Blocks until all work enqueued on `stream` so far has completed.
    pub fn synchronize_stream(&self, stream: u64) -> Result<()> {
        self.call("cuStreamSynchronize", |a| unsafe {
            (a.stream_synchronize)(stream as _)
        })
    }
}

impl Stream {
    /// The raw `CUstream`, accepted wherever a stream handle is taken.
    pub fn handle(&self) -> u64 {
        self.raw as u64
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    pub fn synchronize(&self) -> Result<()> {
        self.dev.synchronize_stream(self.handle())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Destroying a stream with pending work is allowed; the work completes.
        let _ = self.dev.call("cuStreamDestroy", |a| unsafe {
            (a.stream_destroy)(self.raw)
        });
    }
}

/// An event of one device, destroyed on drop.
pub struct Event {
    dev: Device,
    raw: CUevent,
}

// SAFETY: event handles may be used from any thread.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn handle(&self) -> u64 {
        self.raw as u64
    }

    /// Captures the work enqueued on `stream` so far (a stream of this
    /// event's device).
    pub fn record(&self, stream: u64) -> Result<()> {
        self.dev.call("cuEventRecord", |a| unsafe {
            (a.event_record)(self.raw, stream as _)
        })
    }

    /// Whether the captured work has completed. An event never recorded
    /// counts as complete.
    pub fn query(&self) -> Result<bool> {
        let _g = self.dev.guard()?;
        let d = self.dev.drv();
        // SAFETY: live event handle.
        match unsafe { (d.api.event_query)(self.raw) } {
            driver::CUDA_SUCCESS => Ok(true),
            driver::CUDA_ERROR_NOT_READY => Ok(false),
            r => d.check("cuEventQuery", r).map(|_| false),
        }
    }

    /// Blocks until the captured work has completed.
    pub fn synchronize(&self) -> Result<()> {
        self.dev.call("cuEventSynchronize", |a| unsafe {
            (a.event_synchronize)(self.raw)
        })
    }

    /// Milliseconds between `start`'s and this event's records; both must be
    /// timing events and complete.
    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        let mut ms = 0f32;
        self.dev.call("cuEventElapsedTime", |a| unsafe {
            (a.event_elapsed_time)(&mut ms, start.raw, self.raw)
        })?;
        Ok(ms)
    }

    /// Makes `stream` wait for this event's latest record (see
    /// [`Device::stream_wait_event`]).
    pub fn enqueue_wait(&self, stream: u64) -> Result<()> {
        self.dev.stream_wait_event(stream, self)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // Destroying an event that streams still wait on is allowed; the
        // waits complete as recorded.
        let _ = self
            .dev
            .call("cuEventDestroy", |a| unsafe { (a.event_destroy)(self.raw) });
    }
}
