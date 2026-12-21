//! Node-wide asynchronous KV migration executor with QoS priority isolation.
//!
//! Shared across a Node Master to execute background multi-level LRU eviction moves
//! (`Priority::Background`) and Prefill-to-Host handoff offloads (`Priority::Expedited`)
//! without blocking online prefix loads or inference steps.

use std::io;
use std::os::fd::RawFd;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use keel_runtime::{Cx, FdKey, Flow, Interest, Registrar, Source};
use keel_transport::{Fabric, Notifier as TransportNotifier, Priority, Status};

use crate::{LayoutError, Layouts, LogicalCopy, RegionId, TransferExecutor, TransferTicket};

struct PendingMove {
    ticket: u64,
    transfer: TransferTicket,
    cancelled_at: OnceLock<Instant>,
}

impl PendingMove {
    fn cancel(&self) {
        self.cancelled_at.get_or_init(Instant::now);
        self.transfer.cancel();
    }
}

/// Asynchronous KV copy executor backed by a node's `Fabric` and `Layouts`.
pub struct KvMover {
    fabric: Arc<Fabric>,
    layouts: Arc<Layouts>,
    notify: TransportNotifier,
    in_flight: Vec<PendingMove>,
    last_payload: Option<(u64, u64)>,
}

impl KvMover {
    pub fn new(fabric: Arc<Fabric>, layouts: Arc<Layouts>) -> Result<Self, keel_transport::Error> {
        let notify = TransportNotifier::new()?;
        Ok(Self {
            fabric,
            layouts,
            notify,
            in_flight: Vec::new(),
            last_payload: None,
        })
    }

    /// Payload of the most recent async submission, before the owner registers its ticket.
    pub fn submitted_payload(&self, ticket: u64) -> Option<u64> {
        self.last_payload
            .filter(|(t, _)| *t == ticket)
            .map(|(_, bytes)| bytes)
    }

    /// Submits a batch of logical copies at the given QoS `priority`.
    ///
    /// Returns `Ok(true)` if no bytes needed moving (caller may acknowledge immediately),
    /// or `Ok(false)` if an asynchronous transfer is now in flight.
    pub fn submit(
        &mut self,
        ticket: u64,
        copies: &[LogicalCopy],
        priority: Priority,
    ) -> Result<bool, LayoutError> {
        self.submit_plan(ticket, self.layouts.plan(copies)?, priority)
    }

    pub fn submit_plan(
        &mut self,
        ticket: u64,
        plan: crate::TransferPlan,
        priority: Priority,
    ) -> Result<bool, LayoutError> {
        if self.access_lost() {
            return Err(LayoutError::InvalidPlan("KV access is fenced"));
        }
        if self.in_flight.iter().any(|m| m.ticket == ticket) {
            return Err(LayoutError::InvalidPlan("duplicate in-flight move ticket"));
        }
        if plan.is_empty() {
            return Ok(true);
        }
        self.last_payload = keel_observability::enabled().then(|| (ticket, plan.payload_bytes()));
        let transfer = TransferExecutor::submit(&self.fabric, plan, priority, &self.notify);
        self.in_flight.push(PendingMove {
            ticket,
            transfer,
            cancelled_at: OnceLock::new(),
        });
        Ok(false)
    }

    /// Whether a live ticket depends on peer progress, including RemoteCopy.
    pub fn uses_peer(&self, ticket: u64) -> bool {
        self.in_flight
            .iter()
            .rev()
            .find(|m| m.ticket == ticket)
            .is_some_and(|m| m.transfer.has_remote())
    }

    /// Cancellation alone cannot certify that an imported mapping can be retired.
    pub fn quiescent(&self, regions: &[RegionId]) -> bool {
        !self.in_flight.iter().any(|m| m.transfer.touches(regions))
    }

    /// Best-effort cancellation of all in-flight transfers referencing any region in `dead`.
    ///
    /// Tickets stay tracked until `poll()` observes their completion from all backends so local
    /// destination buffers are never recycled before transport unwinds in-flight work.
    pub fn cancel_regions(&mut self, dead: &[RegionId]) -> usize {
        if dead.is_empty() {
            return 0;
        }
        let mut cancelled = 0usize;
        for m in &self.in_flight {
            if m.transfer.touches(dead) {
                m.cancel();
                cancelled += 1;
            }
        }
        cancelled
    }

    /// Request cancellation of a single batch. Its owner must still wait for
    /// the terminal result from `poll` before returning either reservation.
    pub fn cancel(&self, ticket: u64) {
        if let Some(pending) = self.in_flight.iter().find(|m| m.ticket == ticket) {
            pending.cancel();
        }
    }

    /// Request cancellation without releasing the tickets held for pending DMA.
    pub fn cancel_all(&self) {
        for pending in &self.in_flight {
            pending.cancel();
        }
    }

    /// The oldest cancellation still awaiting collection by `poll`. Keep the
    /// clock with the physical ticket across changes in request ownership.
    /// Poll completions before using this as a watchdog.
    pub fn oldest_cancellation(&self) -> Option<(Instant, u64)> {
        self.in_flight
            .iter()
            .filter_map(|m| Some((*m.cancelled_at.get()?, m.ticket)))
            .min()
    }

    /// The oldest cancelled transfer that writes into a local region and has
    /// not yet completed. Only local-write transfers risk corrupting recycled
    /// local KV slots if DMA completion is unconfirmed.
    pub fn oldest_local_write_cancellation(&self) -> Option<(Instant, u64)> {
        self.in_flight
            .iter()
            .filter(|m| m.transfer.writes_local())
            .filter_map(|m| Some((*m.cancelled_at.get()?, m.ticket)))
            .min()
    }

    /// Pollable eventfd signaled whenever any in-flight move finishes.
    pub fn wait_fd(&self) -> RawFd {
        self.notify.fd()
    }

    /// Number of move batches waiting for terminal completion.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// A fenced owner must invalidate its registrations before returning
    /// reservations. An ordinary completion callback cannot prove that fence.
    pub fn access_lost(&self) -> bool {
        if self.fabric.dma_unconfirmed() {
            self.layouts.mark_access_lost();
        }
        self.layouts.access_lost()
    }

    /// Non-blockingly collects completed move tickets as `(ticket, ok)`.
    /// Withholds all results after access loss. The owner must fence this
    /// session or supply its local directory through `poll_local`.
    pub fn poll(&mut self) -> Vec<(u64, bool)> {
        self.poll_status()
            .into_iter()
            .map(|(ticket, status)| (ticket, status == Status::Ok))
            .collect()
    }

    /// Non-blockingly collects completed move tickets with their transport [`Status`].
    /// Withholds all results after access loss until handled via [`Self::poll_local_status`].
    pub fn poll_status(&mut self) -> Vec<(u64, Status)> {
        self.poll_with_owner(None)
    }

    /// For a standalone directory, retire exposed registrations before
    /// the caller can return the move reservation to its allocator.
    pub fn poll_local(&mut self, cache: &dyn crate::CacheControl) -> Vec<(u64, bool)> {
        self.poll_local_status(cache)
            .into_iter()
            .map(|(ticket, status)| (ticket, status == Status::Ok))
            .collect()
    }

    /// Standalone-directory counterpart of [`Self::poll_status`].
    pub fn poll_local_status(&mut self, cache: &dyn crate::CacheControl) -> Vec<(u64, Status)> {
        self.poll_with_owner(Some(cache))
    }

    fn poll_with_owner(&mut self, cache: Option<&dyn crate::CacheControl>) -> Vec<(u64, Status)> {
        self.notify.clear();
        let mut completed = Vec::new();
        for pending in &self.in_flight {
            if let Some(status) = pending.transfer.try_get() {
                completed.push((pending.ticket, status));
            }
        }
        if self.access_lost() {
            let Some(cache) = cache else {
                return Vec::new();
            };
            let mut regions: Vec<_> = self
                .in_flight
                .iter()
                .flat_map(|m| m.transfer.quarantined_regions())
                .collect();
            regions.sort_unstable();
            regions.dedup();
            if !regions.is_empty() {
                cache.fail_regions(&regions);
            }
        }
        // Completion order follows submission order among the terminal
        // tickets observed in this pass. Keep newly finished work for the next poll.
        let mut done = completed.iter().peekable();
        self.in_flight
            .retain(|m| done.next_if(|(ticket, _)| *ticket == m.ticket).is_none());
        completed
    }
}

/// `keel-runtime::Source` adapter driving a `KvMover` inside a `keel-runtime` event loop.
pub struct KvMoverSource<F> {
    mover: KvMover,
    on_done: F,
    fd_key: Option<FdKey>,
}

impl<F: FnMut(u64, bool) + 'static> KvMoverSource<F> {
    pub fn new(mover: KvMover, on_done: F) -> Self {
        Self {
            mover,
            on_done,
            fd_key: None,
        }
    }

    pub fn mover(&self) -> &KvMover {
        &self.mover
    }

    pub fn mover_mut(&mut self) -> &mut KvMover {
        &mut self.mover
    }
}

impl<F: FnMut(u64, bool) + 'static> Source for KvMoverSource<F> {
    fn name(&self) -> &str {
        "keel-kv-mover"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        let key = reg.register(self.mover.wait_fd(), Interest::READABLE)?;
        self.fd_key = Some(key);
        Ok(())
    }

    fn drive(&mut self, _cx: &mut Cx<'_>) -> Flow {
        for (ticket, ok) in self.mover.poll() {
            (self.on_done)(ticket, ok);
        }
        Flow::Idle
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        if let Some(key) = self.fd_key.take() {
            let _ = reg.deregister(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unconfirmed_registration_withholds_callbacks_until_owned_cleanup() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let mut mover = KvMover::new(fabric.clone(), layouts.clone()).unwrap();
        let transfer = TransferExecutor::submit(
            &fabric,
            crate::TransferPlan::default(),
            Priority::Normal,
            &mover.notify,
        );
        mover.in_flight.push(PendingMove {
            ticket: 42,
            cancelled_at: OnceLock::new(),
            transfer,
        });
        layouts.mark_access_lost();
        assert!(mover.poll().is_empty());
        assert!(mover.access_lost());
        assert_eq!(mover.in_flight(), 1);
        assert!(mover.submit(43, &[], Priority::Normal).is_err());
        let caps = keel_engine_mock::MockConfig::default().capabilities();
        let cache = crate::LocalCache::new(crate::Domain::of(&caps));
        assert_eq!(mover.poll_local(&cache), [(42, true)]);
        assert_eq!(mover.in_flight(), 0);
    }

    #[test]
    fn outbound_only_cancellation_does_not_arm_local_write_fence() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let mut mover = KvMover::new(fabric.clone(), layouts).unwrap();
        // Empty TransferPlan has no local destination writes (`writes_local == false`).
        let outbound = TransferExecutor::submit(
            &fabric,
            crate::TransferPlan::default(),
            Priority::Normal,
            &mover.notify,
        );
        assert!(!outbound.writes_local());
        mover.in_flight.push(PendingMove {
            ticket: 100,
            cancelled_at: OnceLock::new(),
            transfer: outbound,
        });
        mover.cancel(100);
        assert_eq!(mover.oldest_cancellation().map(|(_, t)| t), Some(100));
        assert!(mover.oldest_local_write_cancellation().is_none());

        // Local-to-local copy writes into a local destination region (`writes_local == true`).
        let src = fabric
            .alloc_host(
                64,
                keel_transport::HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let dst = fabric
            .alloc_host(
                64,
                keel_transport::HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .unwrap();
        mover.layouts.insert(
            RegionId(1),
            vec![crate::RankPlace::local(
                0,
                src,
                keel_pages::Geometry::single(0, 8, 8),
            )],
        );
        mover.layouts.insert(
            RegionId(2),
            vec![crate::RankPlace::local(
                0,
                dst,
                keel_pages::Geometry::single(0, 8, 8),
            )],
        );
        let local_plan = mover
            .layouts
            .plan(&[LogicalCopy {
                kind: keel_engine_protocol::KindId(0),
                anchor: crate::LogicalAnchor::Page { index: 0 },
                src: crate::SlotRef {
                    region: RegionId(1),
                    index: 0,
                    span: None,
                },
                dst: crate::SlotRef {
                    region: RegionId(2),
                    index: 0,
                    span: None,
                },
            }])
            .unwrap();
        let inbound =
            TransferExecutor::submit(&fabric, local_plan, Priority::Normal, &mover.notify);
        assert!(inbound.writes_local());
        mover.in_flight.push(PendingMove {
            ticket: 101,
            cancelled_at: OnceLock::new(),
            transfer: inbound,
        });
        mover.cancel(101);
        assert_eq!(
            mover.oldest_local_write_cancellation().map(|(_, t)| t),
            Some(101)
        );
    }

    #[test]
    fn poll_status_preserves_cancelled_status() {
        struct DelayPlanner {
            handles: Arc<parking_lot::Mutex<Vec<crate::CompletionHandle>>>,
        }
        impl crate::TransferPlanner for DelayPlanner {
            fn name(&self) -> &str {
                "delay"
            }
            fn can_transfer(
                &self,
                _: keel_engine_protocol::KindId,
                _: &crate::RegionTopology,
                _: &crate::RegionTopology,
            ) -> bool {
                true
            }
            fn plan(
                &self,
                _: &[&LogicalCopy],
                _: &crate::RegionTopology,
                _: &crate::RegionTopology,
            ) -> Result<crate::TransferStep, LayoutError> {
                Ok(crate::TransferStep::Custom(Box::new(DelayOp(
                    self.handles.clone(),
                ))))
            }
        }
        struct DelayOp(Arc<parking_lot::Mutex<Vec<crate::CompletionHandle>>>);
        impl crate::CustomTransferOp for DelayOp {
            fn submit(
                self: Arc<Self>,
                _fabric: Arc<Fabric>,
                _priority: Priority,
                done: crate::CompletionHandle,
            ) {
                self.0.lock().push(done);
            }
            fn cancel(&self) {
                for h in self.0.lock().drain(..) {
                    h.finish(Status::Cancelled);
                }
            }
        }

        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let handles = Arc::new(parking_lot::Mutex::new(Vec::new()));
        layouts
            .register_planner(Arc::new(DelayPlanner {
                handles: handles.clone(),
            }))
            .unwrap();
        let src = fabric
            .alloc_host(
                64,
                keel_transport::HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let dst = fabric
            .alloc_host(
                64,
                keel_transport::HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .unwrap();
        for (id, layout_name, region) in [(1, "src", src), (2, "dst", dst)] {
            let spec = keel_scheduling::prefix::ShardingSpec {
                layout: layout_name.into(),
                routes: vec![keel_scheduling::prefix::Route {
                    from: "src".into(),
                    to: "dst".into(),
                    planner: "delay".into(),
                }],
                ..Default::default()
            };
            layouts.insert(
                RegionId(id),
                vec![
                    crate::RankPlace::local(0, region, keel_pages::Geometry::single(0, 8, 8))
                        .with_sharding(spec.encode()),
                ],
            );
        }
        let mut mover = KvMover::new(fabric, layouts).unwrap();
        let immediate = mover
            .submit(
                7,
                &[LogicalCopy {
                    kind: keel_engine_protocol::KindId(0),
                    anchor: crate::LogicalAnchor::Page { index: 0 },
                    src: crate::SlotRef {
                        region: RegionId(1),
                        index: 0,
                        span: None,
                    },
                    dst: crate::SlotRef {
                        region: RegionId(2),
                        index: 0,
                        span: None,
                    },
                }],
                Priority::Expedited,
            )
            .unwrap();
        assert!(!immediate);
        mover.cancel(7);
        assert_eq!(mover.poll_status(), vec![(7, Status::Cancelled)]);
    }
}
