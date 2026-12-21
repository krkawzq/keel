//! Admission and local completion barriers for a single registration.
use super::*;
use keel_router::wire::{DrainBarrier, DrainRequestMsg};

#[derive(Default)]
pub(super) struct Drain {
    revision: Option<u64>,
    barrier: Option<DrainBarrier>,
    awaiting_ack: bool,
    terminating: bool,
}

impl Drain {
    pub(super) fn pending(&self) -> bool {
        self.awaiting_ack
    }

    pub(super) fn cache_closed(&self) -> bool {
        self.barrier.is_some_and(|b| b.all)
    }

    pub(super) fn has_barrier(&self) -> bool {
        self.barrier.is_some()
    }
}

impl NodeMaster {
    pub(crate) fn end_stale_session(&mut self) -> bool {
        let peer = self.config.router_addr.peer;
        if peer != Peer::LOCAL
            && !self.kv_access_lost()
            && self.link.session(peer) != self.router_session
        {
            self.mark_router_peer_lost();
            return true;
        }
        false
    }

    pub(super) fn matches_instance(&self, id: NodeId, incarnation: IncarnationId) -> bool {
        self.node_id.or(self.config.node_id) == Some(id) && self.config.incarnation == incarnation
    }

    pub(super) fn matches_workload(
        &self,
        id: NodeId,
        incarnation: IncarnationId,
        generation: u64,
    ) -> bool {
        self.matches_instance(id, incarnation) && self.config.assignment_generation == generation
    }

    /// Request evacuation on the normal control FIFO. The agent keeps driving
    /// engines, transfers and streams until the router commits the stop.
    pub(crate) fn request_shutdown(&mut self, remaining: Duration) {
        let Some(node_id) = self.registered_id() else {
            return;
        };
        if self.drain.terminating {
            return;
        }
        self.drain.terminating = true;
        self.enqueue_ctrl(OutboundCtrl::DrainRequest(DrainRequestMsg {
            node_id,
            incarnation: self.config.incarnation,
            generation: self.config.assignment_generation,
            timeout_ms: remaining.as_millis().clamp(1, u64::MAX as u128) as u64,
        }));
        self.update_admission(true);
    }

    fn update_admission(&mut self, draining: bool) {
        if self.node_draining != draining {
            if let Some(observer) = &self.observer {
                observer.event(if draining {
                    crate::AgentEvent::Draining
                } else {
                    crate::AgentEvent::Resumed
                });
            }
            self.event("node.drain_changed")
                .flag("draining", draining)
                .emit();
        }
        self.node_draining = draining;
        if let Some(close) = &self.preprocess_drain {
            close(draining, self.drain.has_barrier());
        }
        for managed in self.replicas.values_mut() {
            if draining {
                managed.after_expansion = None;
                managed.replica.cancel_kv_expansion();
            }
            managed.draining = draining;
        }
        self.send_heartbeat_now();
    }

    pub(super) fn on_set_node_drain(&mut self, msg: SetNodeDrainMsg) {
        if !self.matches_workload(msg.node_id, msg.incarnation, msg.generation)
            || self.drain.revision.is_some_and(|r| msg.revision <= r)
        {
            return;
        }
        self.drain.revision = Some(msg.revision);
        self.drain.barrier = None;
        self.drain.awaiting_ack = false;
        self.update_admission(msg.draining || self.drain.terminating);
    }

    pub(super) fn on_prepare_stop(&mut self, barrier: DrainBarrier) {
        if !self.node_draining
            || !self.matches_workload(barrier.node_id, barrier.incarnation, barrier.generation)
            || self
                .drain
                .barrier
                .is_some_and(|prev| prev.operation > barrier.operation)
        {
            return;
        }
        self.drain.barrier = Some(barrier);
        self.drain.awaiting_ack = true;
    }

    pub(super) fn drive_barrier(&mut self) -> bool {
        if !self.drain.pending() || !self.is_registered() {
            return false;
        }
        let Some(barrier) = self.drain.barrier else {
            return false;
        };
        if self
            .preprocess_drain
            .as_ref()
            .is_some_and(|close| !close(true, true))
            || !self.quiescent(barrier.all)
            || self.preprocess_load.as_ref().is_some_and(|load| {
                let load = load();
                load.inflight != 0 || load.queued_bytes != 0
            })
        {
            return false;
        }
        self.drain.awaiting_ack = false;
        self.enqueue_ctrl(OutboundCtrl::StopReady(barrier));
        if let Some(observer) = &self.observer {
            observer.event(crate::AgentEvent::Drained);
        }
        self.event("node.barrier_ready")
            .num("operation", barrier.operation)
            .flag("all", barrier.all)
            .emit();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::LinkConfig;
    use keel_multithread::{LaneConfig, PoolConfig};
    use keel_router::wire::{PREPARE_STOP, STOP_READY};
    use keel_transport::FabricConfig;

    struct NoStreams;
    impl StreamOutputFactory for NoStreams {
        fn build_stream(&self, _: &str, _: &[u8], _: Vec<String>) -> Result<StreamInit, String> {
            unreachable!()
        }
    }

    #[test]
    fn paused_agent_releases_gate_only_for_current_workload_and_newer_revision() {
        let link = Link::new(LinkConfig {
            name: "drain-control".into(),
            ..Default::default()
        })
        .unwrap();
        let mut router = link.endpoint("router", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let id = NodeId(4);
        let mut cfg = NodeMasterConfig::new(router.addr(), "loopback:drain-control");
        cfg.incarnation = IncarnationId(6);
        cfg.node_id = Some(id);
        cfg.assignment_generation = 2;
        let mut node = NodeMaster::new(
            cfg,
            link.clone(),
            link.endpoint("node", Default::default()).unwrap(),
            Fabric::new(FabricConfig::default()).unwrap(),
            Arc::new(Layouts::default()),
            &pool,
            pool.lane("stream").unwrap(),
            Arc::new(NoStreams),
            vec![],
            vec![],
        )
        .unwrap();
        node.node_id = Some(id);
        let admission = SetNodeDrainMsg {
            node_id: id,
            incarnation: IncarnationId(6),
            generation: 2,
            revision: 1,
            draining: true,
        };
        let barrier = DrainBarrier {
            node_id: id,
            incarnation: IncarnationId(6),
            generation: 2,
            operation: 8,
            all: true,
        };
        let target = node.endpoint.addr();
        router
            .send(
                target,
                &SET_NODE_DRAIN,
                admission.clone(),
                SendOpts::default(),
            )
            .unwrap();
        router
            .send(
                target,
                &PREPARE_STOP,
                DrainBarrier {
                    generation: 1,
                    ..barrier
                },
                SendOpts::default(),
            )
            .unwrap();
        node.poll();
        assert!(node.is_node_draining());
        assert!(!node.drain.pending());

        let idle = Arc::new(AtomicBool::new(false));
        let release = idle.clone();
        node.preprocess_drain = Some(Box::new(move |closed, media| {
            !closed || !media || release.load(Ordering::Acquire)
        }));
        router
            .send(target, &PREPARE_STOP, barrier, SendOpts::default())
            .unwrap();
        node.poll();
        assert!(node.drain.pending() && node.drain.cache_closed());
        while let Some(ev) = router.poll() {
            assert!(!matches!(ev, Incoming::Message(m) if m.method() == STOP_READY.id()));
        }
        idle.store(true, Ordering::Release);
        node.poll();
        let Some(Incoming::Message(m)) = router.poll() else {
            panic!("missing stop receipt")
        };
        assert_eq!(m.take(&STOP_READY).unwrap(), barrier);
        assert!(node.drain.cache_closed());
        for stale in [
            SetNodeDrainMsg {
                draining: false,
                ..admission.clone()
            },
            SetNodeDrainMsg {
                draining: false,
                revision: 4,
                generation: 1,
                ..admission.clone()
            },
            SetNodeDrainMsg {
                draining: false,
                revision: 4,
                incarnation: IncarnationId(5),
                ..admission.clone()
            },
        ] {
            node.on_set_node_drain(stale);
            assert!(node.drain.cache_closed());
        }
        node.on_set_node_drain(SetNodeDrainMsg {
            revision: 2,
            draining: false,
            ..admission
        });
        node.on_prepare_stop(barrier);
        assert!(!node.is_node_draining());
        assert!(!node.drain.has_barrier());
    }
}
