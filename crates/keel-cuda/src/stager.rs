//! Staged transfers between contiguous memory and paged device tensors.
//!
//! Host to pages: the source is cut into chunks; each chunk is copied with
//! one H2D into a GPU staging slot and scattered from there by a kernel. Copy
//! and kernel run on separate streams and the slots form a ring, so the copy
//! engine moves chunk `i + 1` while the SMs scatter chunk `i`. Pages to host
//! is the mirror image: gather into a slot, then one D2H. All ordering is
//! expressed with events on the device; enqueueing never waits for the GPU,
//! except when the descriptor area must reuse space still in use.
//!
//! Each direction has its own streams, staging ring and descriptor area, so
//! inbound and outbound transfers run concurrently. Transfers of one
//! direction execute in submission order.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::device::Device;
use crate::error::{Error, Result, invalid};
use crate::kernels::DeviceDesc;
use crate::memory::{DeviceBuffer, PinnedBuffer};
use crate::plan::{Paged, PagedPlan};
use crate::stream::{Event, Stream, StreamPriority};

/// Sizes and limits of a [`Stager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagerConfig {
    /// Bytes per pipeline chunk (one H2D or D2H each).
    pub chunk_bytes: u64,
    /// GPU staging slots per direction; at least two for overlap.
    pub slots: usize,
    /// Descriptor area per direction, pinned host plus device. Bounds the
    /// page numbers of the transfers in flight in one direction (4 bytes
    /// each, plus 64 bytes per tensor); a larger single transfer is refused.
    pub desc_bytes: u64,
    /// Largest work item of the kernels; bigger pages are split. A multiple
    /// of 16 keeps every piece 16-byte aligned when its page is.
    pub piece_bytes: u64,
    /// Grid cap of every scatter and gather kernel the stager launches (see
    /// [`Device::launch_scatter`]); 0 means one block per SM. Fewer leave
    /// more SMs to concurrent model kernels at the cost of bandwidth.
    pub max_ctas: u32,
    /// Priority of the pipeline's streams.
    pub priority: StreamPriority,
    /// NUMA node of the pinned descriptor area; `None` means the device's.
    pub numa: Option<u16>,
}

impl Default for StagerConfig {
    fn default() -> Self {
        StagerConfig {
            chunk_bytes: 8 << 20,
            slots: 4,
            desc_bytes: 4 << 20,
            piece_bytes: 16 << 10,
            max_ctas: 0,
            priority: StreamPriority::Normal,
            numa: None,
        }
    }
}

/// Ordering against caller streams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Order {
    /// The transfer touches the paged tensors only after the work enqueued
    /// on this stream so far (e.g. the engine's compute stream), so a gather
    /// reads finished data and a scatter does not overwrite pages still being
    /// read. The host does not block.
    pub after: Option<u64>,
    /// Likewise, after the work captured by this event's latest record (a
    /// raw [`Event::handle`], alive during the call). Lets a caller capture
    /// a stream's position once and order later transfers after that point
    /// rather than after whatever the stream holds by then.
    pub after_event: Option<u64>,
}

/// A transfer in flight. Dropping it does not cancel the transfer.
pub struct Pending {
    done: Arc<Event>,
    len: u64,
}

impl Pending {
    /// Bytes moved.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the transfer has completed.
    pub fn is_done(&self) -> Result<bool> {
        self.done.query()
    }

    /// Blocks until the transfer has completed. Faults of the transfer's
    /// kernels or copies surface here.
    pub fn wait(&self) -> Result<()> {
        self.done.synchronize()
    }

    /// Makes `stream` (of any device) wait for the transfer without blocking
    /// the host: work enqueued there afterwards sees the transferred data.
    pub fn enqueue_wait(&self, stream: u64) -> Result<()> {
        self.done.enqueue_wait(stream)
    }

    /// The completion event.
    pub fn event(&self) -> &Event {
        &self.done
    }

    /// The completion event, to keep after the `Pending` is gone.
    pub fn event_arc(&self) -> &Arc<Event> {
        &self.done
    }
}

/// Staged transfer pipelines of one device (see the module documentation).
/// Dropping it waits for the transfers it has enqueued, since they use its
/// staging and descriptor memory.
pub struct Stager {
    dev: Device,
    cfg: StagerConfig,
    max_ctas: u32,
    inbound: Mutex<Lane>,
    outbound: Mutex<Lane>,
}

/// One direction: `first` takes data in (H2D or gather), `second` moves it on
/// (scatter or D2H).
struct Lane {
    first: Stream,
    second: Stream,
    staging: DeviceBuffer,
    /// Slot `s` holds a chunk ready for the second stage.
    ready: Vec<Event>,
    /// Slot `s` may be refilled.
    free: Vec<Event>,
    next: usize,
    descs: DescArea,
    broken: Option<Error>,
}

struct DescArea {
    host: PinnedBuffer,
    dev: DeviceBuffer,
    head: usize,
    /// Regions in use, oldest first, with the event that releases them.
    busy: VecDeque<(usize, usize, Arc<Event>)>,
}

const DESC_ALIGN: usize = 256;

impl DescArea {
    /// Reserves space for `plan`'s descriptor until `done` completes and
    /// writes the host copy. Returns (host address, device address, length).
    fn reserve(&mut self, plan: &PagedPlan, done: &Arc<Event>) -> Result<(*const u8, u64, usize)> {
        let len = plan.desc_len();
        let need = len.next_multiple_of(DESC_ALIGN);
        let cap = self.host.len();
        if need > cap {
            return invalid(format!(
                "transfer needs a {need}-byte descriptor; the descriptor area holds {cap} (raise desc_bytes)"
            ));
        }
        while let Some((_, _, ev)) = self.busy.front() {
            if !ev.query()? {
                break;
            }
            self.busy.pop_front();
        }
        let start = if self.head + need <= cap {
            self.head
        } else {
            0
        };
        let end = start + need;
        while let Some(i) = self.busy.iter().position(|&(s, e, _)| s < end && start < e) {
            self.busy[i].2.synchronize()?;
            self.busy.remove(i);
        }
        // Other slots may still be read by DMA. Borrow only this reservation.
        let ptr = self.host.as_mut_ptr();
        // SAFETY: the reservation is in bounds and every overlapping use completed.
        plan.write_desc(unsafe { std::slice::from_raw_parts_mut(ptr.add(start), len) });
        self.head = end;
        self.busy.push_back((start, end, done.clone()));
        Ok((
            unsafe { self.host.as_ptr().add(start) },
            self.dev.ptr() + start as u64,
            len,
        ))
    }
}

impl Stager {
    /// Creates the pipelines: per direction two streams, `slots` staging
    /// chunks on the device and a descriptor area. Fails with
    /// [`Error::KernelsUnavailable`] when the device has no usable kernels.
    pub fn new(dev: &Device, cfg: StagerConfig) -> Result<Stager> {
        if cfg.chunk_bytes == 0
            || cfg.slots < 1
            || cfg.desc_bytes < DESC_ALIGN as u64
            || cfg.piece_bytes == 0
        {
            return invalid(format!("bad stager config {cfg:?}"));
        }
        dev.kernels()?;
        let max_ctas = match cfg.max_ctas {
            0 => dev.sm_count()?,
            n => n,
        };
        let numa = cfg.numa.or_else(|| dev.numa_node());
        let lane = || -> Result<Lane> {
            let ev = || dev.event(false);
            Ok(Lane {
                first: dev.stream(cfg.priority)?,
                second: dev.stream(cfg.priority)?,
                staging: dev.alloc(
                    cfg.chunk_bytes
                        .checked_mul(cfg.slots as u64)
                        .ok_or_else(|| Error::InvalidArgument("staging size overflows".into()))?,
                )?,
                ready: (0..cfg.slots).map(|_| ev()).collect::<Result<_>>()?,
                free: (0..cfg.slots).map(|_| ev()).collect::<Result<_>>()?,
                next: 0,
                descs: DescArea {
                    host: dev.alloc_pinned(cfg.desc_bytes, numa)?,
                    dev: dev.alloc(cfg.desc_bytes)?,
                    head: 0,
                    busy: VecDeque::new(),
                },
                broken: None,
            })
        };
        Ok(Stager {
            dev: dev.clone(),
            max_ctas,
            inbound: Mutex::new(lane()?),
            outbound: Mutex::new(lane()?),
            cfg,
        })
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    pub fn config(&self) -> &StagerConfig {
        &self.cfg
    }

    /// Copies `len` contiguous host bytes at `src` into the pages of `dst`
    /// (chunked H2D, then scatter).
    ///
    /// # Safety
    /// `src` must stay readable, and the pages writable device memory of
    /// this device, until the transfer completes. `src` should be pinned
    /// (see [`Device::alloc_pinned`], [`Device::register_host`]); pageable
    /// memory works but serialises the copies with the host.
    pub unsafe fn host_to_paged(
        &self,
        src: *const u8,
        len: u64,
        dst: &[Paged<'_>],
        order: Order,
    ) -> Result<Pending> {
        unsafe { self.host_to_paged_v(&[(src, len)], dst, order) }
    }

    /// [`Stager::host_to_paged`] with the contiguous side given as several
    /// host segments `(address, length)`, read back to back. Lets one
    /// transfer (one descriptor, one kernel per chunk) gather many sources.
    ///
    /// # Safety
    /// As [`Stager::host_to_paged`], for every segment.
    pub unsafe fn host_to_paged_v(
        &self,
        srcs: &[(*const u8, u64)],
        dst: &[Paged<'_>],
        order: Order,
    ) -> Result<Pending> {
        let len = segments_len(srcs.iter().map(|s| s.1))?;
        let plan = self.plan(dst, len)?;
        let mut lane = self.lane(&self.inbound)?;
        self.run(&mut lane, &plan, order, true, |me, lane, desc| {
            let (a, b) = (lane.first.handle(), lane.second.handle());
            let mut segments = Segments::new(srcs);
            for (slot, lo, hi, s) in me.chunks(lane, len) {
                me.dev.stream_wait_event(a, &lane.free[s])?;
                for (at, ptr, n) in segments.chunk(hi - lo) {
                    unsafe { me.dev.h2d_async(slot + at, ptr, n, a) }?;
                }
                lane.ready[s].record(a)?;
                me.dev.stream_wait_event(b, &lane.ready[s])?;
                unsafe {
                    me.dev
                        .launch_scatter(b, &plan, desc, lo..hi, slot, me.max_ctas)
                }?;
                lane.free[s].record(b)?;
            }
            Ok(())
        })
    }

    /// Copies the pages of `src` into `len` contiguous host bytes at `dst`
    /// (gather, then chunked D2H).
    ///
    /// # Safety
    /// As [`Stager::host_to_paged`], with `dst` writable.
    pub unsafe fn paged_to_host(
        &self,
        src: &[Paged<'_>],
        dst: *mut u8,
        len: u64,
        order: Order,
    ) -> Result<Pending> {
        unsafe { self.paged_to_host_v(src, &[(dst, len)], order) }
    }

    /// [`Stager::paged_to_host`] with the contiguous side given as several
    /// host segments `(address, length)`, written back to back.
    ///
    /// # Safety
    /// As [`Stager::paged_to_host`], for every segment.
    pub unsafe fn paged_to_host_v(
        &self,
        src: &[Paged<'_>],
        dsts: &[(*mut u8, u64)],
        order: Order,
    ) -> Result<Pending> {
        let len = segments_len(dsts.iter().map(|s| s.1))?;
        let plan = self.plan(src, len)?;
        let mut lane = self.lane(&self.outbound)?;
        self.run(&mut lane, &plan, order, false, |me, lane, desc| {
            let (a, b) = (lane.first.handle(), lane.second.handle());
            let mut segments = Segments::new(dsts);
            for (slot, lo, hi, s) in me.chunks(lane, len) {
                me.dev.stream_wait_event(a, &lane.free[s])?;
                unsafe {
                    me.dev
                        .launch_gather(a, &plan, desc, lo..hi, slot, me.max_ctas)
                }?;
                lane.ready[s].record(a)?;
                me.dev.stream_wait_event(b, &lane.ready[s])?;
                for (at, ptr, n) in segments.chunk(hi - lo) {
                    unsafe { me.dev.d2h_async(ptr, slot + at, n, b) }?;
                }
                lane.free[s].record(b)?;
            }
            Ok(())
        })
    }

    /// Scatters `len` contiguous device bytes at `src` (e.g. a buffer that
    /// RDMA filled) into the pages of `dst` with one kernel, ordered after
    /// earlier inbound transfers.
    ///
    /// # Safety
    /// `src` and the pages must be device memory accessible from this device
    /// until the transfer completes.
    pub unsafe fn device_to_paged(
        &self,
        src: u64,
        len: u64,
        dst: &[Paged<'_>],
        order: Order,
    ) -> Result<Pending> {
        let plan = self.plan(dst, len)?;
        let mut lane = self.lane(&self.inbound)?;
        self.run(&mut lane, &plan, order, true, |me, lane, desc| unsafe {
            me.dev
                .launch_scatter(lane.second.handle(), &plan, desc, 0..len, src, me.max_ctas)
        })
    }

    /// Gathers the pages of `src` into `len` contiguous device bytes at `dst`
    /// with one kernel, ordered after earlier outbound transfers.
    ///
    /// # Safety
    /// As [`Stager::device_to_paged`].
    pub unsafe fn paged_to_device(
        &self,
        src: &[Paged<'_>],
        dst: u64,
        len: u64,
        order: Order,
    ) -> Result<Pending> {
        let plan = self.plan(src, len)?;
        let mut lane = self.lane(&self.outbound)?;
        self.run(&mut lane, &plan, order, false, |me, lane, desc| unsafe {
            me.dev
                .launch_gather(lane.first.handle(), &plan, desc, 0..len, dst, me.max_ctas)
        })
    }

    /// Copies matching page runs directly between device allocations.
    /// Each pair must have the same page count and page length. Strides
    /// and page orders may differ. Uses the inbound stream.
    ///
    /// # Safety
    /// All pages must be accessible from this device until completion.
    /// No destination may alias a source.
    pub unsafe fn paged_to_paged(
        &self,
        src: &[Paged<'_>],
        dst: &[Paged<'_>],
        order: Order,
    ) -> Result<Pending> {
        if src.len() != dst.len()
            || src
                .iter()
                .zip(dst)
                .any(|(a, b)| a.page_len != b.page_len || a.pages.len() != b.pages.len())
        {
            return invalid("page runs must have matching geometry");
        }
        // Empty pairs disappear together. Page lists shared between layers
        // need just one copy in the descriptor.
        let parts: Vec<_> = src.iter().chain(dst).copied().collect();
        let plan = PagedPlan::new(&parts, self.cfg.piece_bytes)?;
        let mut lane = self.lane(&self.inbound)?;
        let mut pending = self.run(&mut lane, &plan, order, true, |me, lane, desc| unsafe {
            me.dev
                .copy_pages(lane.second.handle(), &plan, desc, me.max_ctas)
        })?;
        pending.len /= 2;
        Ok(pending)
    }

    fn plan(&self, parts: &[Paged<'_>], len: u64) -> Result<PagedPlan> {
        let plan = PagedPlan::new(parts, self.cfg.piece_bytes)?;
        if plan.len() != len {
            return invalid(format!(
                "contiguous side has {len} bytes, paged side {}",
                plan.len()
            ));
        }
        Ok(plan)
    }

    fn lane<'a>(&self, m: &'a Mutex<Lane>) -> Result<MutexGuard<'a, Lane>> {
        let lane = m.lock().unwrap_or_else(|p| p.into_inner());
        match &lane.broken {
            Some(e) => Err(Error::Broken(Box::new(e.clone()))),
            None => Ok(lane),
        }
    }

    /// Common frame of a transfer: reserve and write the descriptor, order
    /// after the caller's stream, upload the descriptor on the stream whose
    /// kernels read it, enqueue the body, record completion on the second
    /// stream. An error after the first enqueue on the lane's streams leaves
    /// them in an unknown state, so the lane stops accepting work.
    fn run(
        &self,
        lane: &mut Lane,
        plan: &PagedPlan,
        order: Order,
        inbound: bool,
        body: impl FnOnce(&Stager, &mut Lane, DeviceDesc) -> Result<()>,
    ) -> Result<Pending> {
        let kernel_stream = if inbound {
            lane.second.handle()
        } else {
            lane.first.handle()
        };
        let done = Arc::new(self.dev.event(false)?);
        // A reservation whose transfer is never enqueued is released at once:
        // an event never recorded counts as complete.
        let desc = if plan.is_empty() {
            None
        } else {
            Some(lane.descs.reserve(plan, &done)?)
        };
        let after = match order.after {
            Some(stream) => {
                let ev = self.dev.event(false)?;
                ev.record(stream)?;
                Some(ev)
            }
            None => None,
        };
        let r = (|| {
            if let Some(ev) = &after {
                self.dev.stream_wait_event(kernel_stream, ev)?;
            }
            if let Some(ev) = order.after_event {
                self.dev.stream_wait_raw_event(kernel_stream, ev)?;
            }
            let desc = match desc {
                Some((host, dev, len)) => {
                    unsafe { self.dev.h2d_async(dev, host, len as u64, kernel_stream) }?;
                    DeviceDesc { ptr: dev }
                }
                None => DeviceDesc { ptr: 0 },
            };
            body(self, lane, desc)?;
            if !inbound {
                // Completion is recorded on the second stream, which must
                // also cover work the body enqueued only on the first.
                let ev = self.dev.event(false)?;
                ev.record(lane.first.handle())?;
                self.dev.stream_wait_event(lane.second.handle(), &ev)?;
            }
            done.record(lane.second.handle())
        })();
        match r {
            Ok(()) => Ok(Pending {
                done,
                len: plan.len(),
            }),
            Err(e) => {
                // No Pending will reach the caller. Drain both streams before
                // the caller can release any segment of the failed transfer.
                let _ = lane.first.synchronize();
                let _ = lane.second.synchronize();
                lane.broken = Some(e.clone());
                Err(e)
            }
        }
    }

    /// The chunks of `0..len` as (slot address, lo, hi, slot index),
    /// advancing the lane's slot ring.
    fn chunks(
        &self,
        lane: &mut Lane,
        len: u64,
    ) -> impl Iterator<Item = (u64, u64, u64, usize)> + use<> {
        let c = self.cfg.chunk_bytes;
        let slots = self.cfg.slots;
        let base = lane.staging.ptr();
        let mut slot = lane.next;
        let count = len.div_ceil(c);
        lane.next = (slot + (count % slots as u64) as usize) % slots;
        (0..count).map(move |i| {
            let lo = i * c;
            let s = slot;
            slot = (slot + 1) % slots;
            (base + s as u64 * c, lo, lo + (len - lo).min(c), s)
        })
    }
}

/// Total length of a segment list.
fn segments_len(mut lens: impl Iterator<Item = u64>) -> Result<u64> {
    lens.try_fold(0u64, |acc, n| acc.checked_add(n))
        .ok_or_else(|| Error::InvalidArgument("segment lengths overflow".into()))
}

/// A forward cursor over consecutive chunks. A segment crossing a
/// boundary remains at the front with its consumed prefix skipped.
struct Segments<'a, P> {
    rest: &'a [(P, u64)],
    skip: u64,
}

impl<'a, P: Copy + SegPtr> Segments<'a, P> {
    fn new(rest: &'a [(P, u64)]) -> Self {
        Self { rest, skip: 0 }
    }

    fn chunk(&mut self, len: u64) -> impl Iterator<Item = (u64, P, u64)> + '_ {
        let mut at = 0;
        std::iter::from_fn(move || {
            while at < len {
                let &(ptr, size) = self.rest.first()?;
                let n = (size - self.skip).min(len - at);
                let offset = self.skip;
                self.skip += n;
                if self.skip == size {
                    self.rest = &self.rest[1..];
                    self.skip = 0;
                }
                if n != 0 {
                    at += n;
                    return Some((at - n, ptr.offset(offset), n));
                }
            }
            None
        })
    }
}

/// Host pointers that a segment cursor can advance.
trait SegPtr {
    fn offset(self, by: u64) -> Self;
}

impl SegPtr for *const u8 {
    fn offset(self, by: u64) -> Self {
        self.wrapping_add(by as usize)
    }
}

impl SegPtr for *mut u8 {
    fn offset(self, by: u64) -> Self {
        self.wrapping_add(by as usize)
    }
}

impl Stager {
    /// Waits for both directions, including partially submitted transfers.
    /// Attempts every stream even if an earlier one reports a fault.
    pub fn synchronize(&self) -> Result<()> {
        let mut result = Ok(());
        for lane in [&self.inbound, &self.outbound] {
            let lane = lane.lock().unwrap_or_else(|p| p.into_inner());
            result = result
                .and(lane.first.synchronize())
                .and(lane.second.synchronize());
        }
        result
    }
}

impl Drop for Stager {
    fn drop(&mut self) {
        let _ = self.synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_cover_chunks_across_empty_and_split_ranges() {
        let buf = [0u8; 32];
        let p = buf.as_ptr();
        let inputs = [
            (p, 0),
            (p, 7),
            (p, 0),
            (p.wrapping_add(18), 2),
            (p.wrapping_add(10), 4),
        ];
        for chunk in 1..=14 {
            let mut segments = Segments::new(&inputs);
            let mut got = Vec::new();
            for start in (0..13).step_by(chunk) {
                for (at, ptr, n) in segments.chunk((13 - start).min(chunk) as u64) {
                    assert_eq!(start + at as usize, got.len());
                    got.extend((0..n).map(|i| ptr.wrapping_add(i as usize)));
                }
            }
            let want: Vec<_> = (0..7)
                .chain(18..20)
                .chain(10..14)
                .map(|i| p.wrapping_add(i))
                .collect();
            assert_eq!(got, want);
        }
    }
}
