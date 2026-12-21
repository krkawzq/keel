//! Only the owning node can distinguish selected, received and actually activated work.
use super::*;
use keel_engine_protocol::{RequestOutcome, TransferStatus};
use keel_observability::{self as obs, Event};
use keel_router::wire::{GrowLeaseReply, RuntimeReport};

/// Count every denial, sampling distinct leases so one retry loop cannot
/// hide another stalled request or generate unbounded diagnostics.
#[derive(Default)]
pub(super) struct GrowExhaustion {
    total: u64,
    window: Option<Instant>,
    reported: HashSet<RouterLeaseId>,
}

impl GrowExhaustion {
    const WINDOW: Duration = Duration::from_secs(10);
    const MAX_EVENTS: usize = 64;

    pub(super) fn record(
        &mut self,
        lease: RouterLeaseId,
        reply: Option<&GrowLeaseReply>,
        now: Instant,
    ) -> Option<u64> {
        if !reply?.exhausted {
            return None;
        }
        obs::count("keel_node_grow_lease_exhausted_total", 1);
        self.total = self.total.saturating_add(1);
        if self
            .window
            .is_none_or(|start| now.duration_since(start) >= Self::WINDOW)
        {
            self.window = Some(now);
            self.reported.clear();
        }
        (self.reported.len() < Self::MAX_EVENTS && self.reported.insert(lease))
            .then_some(self.total)
    }
}

#[cfg(test)]
#[test]
fn grow_exhaustion_counts_only_denials_and_bounds_events_per_window() {
    let mut stats = GrowExhaustion::default();
    let now = Instant::now();
    let lease = RouterLeaseId(1);
    let mut reply = GrowLeaseReply {
        granted: Vec::new(),
        exhausted: false,
    };
    assert_eq!(stats.record(lease, None, now), None);
    assert_eq!(stats.record(lease, Some(&reply), now), None);
    reply.exhausted = true;
    assert_eq!(stats.record(lease, Some(&reply), now), Some(1));
    assert_eq!(stats.record(lease, Some(&reply), now), None);
    let cap = GrowExhaustion::MAX_EVENTS as u64;
    for id in 2..=cap {
        assert_eq!(
            stats.record(RouterLeaseId(id), Some(&reply), now),
            Some(id + 1)
        );
    }
    assert_eq!(
        stats.record(RouterLeaseId(cap + 1), Some(&reply), now),
        None
    );
    assert_eq!(
        stats.record(lease, Some(&reply), now + GrowExhaustion::WINDOW),
        Some(cap + 3)
    );
}

/// One inexpensive sample per heartbeat. A metrics scrape must never wait
/// for the owner loop or keep the node alive across reassignment.
#[derive(Default, Clone, Copy)]
pub(super) struct Load {
    prefill: usize,
    decode: usize,
    native: usize,
    preparing: usize,
    pending_moves: usize,
    pending_reports: usize,
    streams: usize,
    unhealthy: usize,
    max_tpot_us: u32,
}

impl Load {
    pub(super) fn register() -> Arc<parking_lot::Mutex<Self>> {
        let load = Arc::new(parking_lot::Mutex::new(Self::default()));
        obs::sources::register(&load, |slot, out| {
            let Some(sample) = slot.try_lock().map(|s| *s) else {
                return false;
            };
            out.gauge("node_active_prefills", sample.prefill as f64);
            out.gauge("node_active_decodes", sample.decode as f64);
            out.gauge("node_native_permits", sample.native as f64);
            out.gauge("node_prepared_decodes", sample.preparing as f64);
            out.gauge("node_pending_moves", sample.pending_moves as f64);
            out.gauge("node_pending_reports", sample.pending_reports as f64);
            out.gauge("node_outbound_streams", sample.streams as f64);
            out.gauge("node_managed_unhealthy_replicas", sample.unhealthy as f64);
            out.peak(
                "node_max_generation_tpot_seconds",
                f64::from(sample.max_tpot_us) * 1e-6,
            );
            true
        });
        load
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MoveOutcome {
    Ok,
    Cancelled,
    Failed,
}

impl NodeMaster {
    pub(super) fn sample_load(&self, replicas: Option<&[ReplicaLoadReport]>) {
        if !obs::enabled() {
            return;
        }
        let Some(mut slot) = self.observed_load.try_lock() else {
            return;
        };
        slot.prefill = self.active_prefills.len();
        slot.decode = self.active_decodes.len();
        slot.native = self.native.permits();
        slot.preparing = self.prepared_decodes.len();
        slot.pending_moves = self.pending_moves.len();
        slot.pending_reports = self.outbound_ctrl.len();
        slot.streams = self.outbound_streams.len();
        if let Some(replicas) = replicas {
            slot.unhealthy = replicas.iter().filter(|r| !r.healthy).count();
            slot.max_tpot_us = replicas.iter().map(|r| r.tpot_us).max().unwrap_or(0);
        }
    }

    pub(super) fn decode_failure(&self, req: ReqId, lease: RouterLeaseId, code: &'static str) {
        self.event("node.decode_rejected")
            .req(req.0)
            .num("lease", lease.0)
            .label("error_stage", "decode_admission")
            .label("error_code", code)
            .warn()
            .emit();
    }

    pub(super) fn observe_move(
        &self,
        kind: &MoveKind,
        local_ticket: u64,
        elapsed: Duration,
        outcome: MoveOutcome,
        bytes: Option<u64>,
    ) {
        if !obs::enabled() {
            return;
        }
        obs::observe("keel_node_kv_move_seconds", elapsed.as_secs_f64());
        let event = self
            .event("node.kv_move")
            .num("local_ticket", local_ticket)
            .duration("duration_us", elapsed);
        let event = if let Some(n) = bytes {
            event.num("bytes", n)
        } else {
            event
        };
        let event = match kind {
            MoveKind::Reclaim { ticket } => event.label("kind", "reclaim").num("ticket", ticket.0),
            MoveKind::Offload { req_id, ticket } => event
                .label("kind", "offload")
                .req(req_id.0)
                .num("transfer", ticket.0),
            MoveKind::PreTransfer { req_id, .. } => {
                event.label("kind", "pre_transfer").req(req_id.0)
            }
            MoveKind::FinalDelta { req_id } => event.label("kind", "final_delta").req(req_id.0),
            MoveKind::DecodeFanoutWave { req_id } => {
                event.label("kind", "decode_fanout_wave").req(req_id.0)
            }
            MoveKind::DecodePrefix {
                req_id,
                ticket,
                fanout,
            } => {
                let label = if *fanout {
                    "decode_fanout"
                } else {
                    "decode_prefix"
                };
                let event = event.label("kind", label).req(req_id.0);
                if let Some(id) = ticket {
                    event.num("ticket", id.0)
                } else {
                    event
                }
            }
            MoveKind::FrontierCapture { req_id, .. } => {
                event.label("kind", "frontier_capture").req(req_id.0)
            }
        };
        match outcome {
            MoveOutcome::Ok => event.label("outcome", "success").emit(),
            MoveOutcome::Cancelled => event.label("outcome", "cancelled").emit(),
            MoveOutcome::Failed => event.label("error_code", "kv_move_failed").error().emit(),
        }
    }

    pub(super) fn event(&self, name: &'static str) -> Event {
        let mut ev = Event::new("node", name);
        if let Some(id) = self.node_id.or(self.config.node_id) {
            ev = ev.num("node", id.0.into());
        }
        ev.num("incarnation", self.config.incarnation.0)
            .num("assignment_generation", self.config.assignment_generation)
    }

    pub(super) fn received(
        &self,
        job: &PreprocessedJob,
        replica: ReplicaId,
        stage: &'static str,
    ) -> Event {
        obs::bind(job.req_id.0, job.trace_id);
        self.event("node.received")
            .req(job.req_id.0)
            .trace(job.trace_id)
            .num("replica", replica.0.into())
            .label("stage", stage)
    }

    pub(super) fn observe_report(&self, replica: ReplicaId, event: &RuntimeReport) {
        if !obs::enabled() {
            return;
        }
        let ev = |name| self.event(name).num("replica", replica.0.into());
        match event {
            RuntimeReport::Terminal {
                req,
                permit,
                outcome,
                usage,
            } => {
                let mut report = ev("node.native_terminal")
                    .req(req.0)
                    .num("permit", *permit)
                    .num("prompt_tokens", usage.prompt_tokens)
                    .num("generated_tokens", usage.generated_tokens)
                    .label(
                        "finish_reason",
                        match outcome {
                            RequestOutcome::Eos => "eos",
                            RequestOutcome::Stop => "stop",
                            RequestOutcome::Length => "length",
                            RequestOutcome::Cancelled => "cancelled",
                            RequestOutcome::Error => "error",
                            RequestOutcome::ProducedCut => "produced_cut",
                        },
                    );
                if let Some(n) = usage.cached_tokens {
                    report = report.num("engine_cached_tokens", n);
                }
                if let Some(n) = usage.replayed_tokens {
                    report = report.num("replayed_tokens", n);
                }
                if *outcome == RequestOutcome::Error {
                    report = report.error().label("error_code", "native_error");
                }
                report.emit();
            }
            RuntimeReport::Retired { req, permit } => ev("node.native_retired")
                .req(req.0)
                .num("permit", *permit)
                .label("stage", "resource_retirement")
                .emit(),
            RuntimeReport::Rejected { req, permit } => ev("node.native_rejected")
                .req(req.0)
                .num("permit", *permit)
                .warn()
                .emit(),
            RuntimeReport::Cut { permit, cut } => ev("node.cut_available")
                .req(cut.attempt.request_id as u64)
                .num("permit", *permit)
                .label("stage", "handoff")
                .emit(),
            RuntimeReport::Transfer(result) => {
                let transfer = ev("node.native_transfer")
                    .num("transfer", result.transfer_id.0)
                    .num("ticket", result.ticket.0)
                    .num("op", result.op.to_wire().into())
                    .num("transfer_bytes", result.bytes_transferred);
                match result.status {
                    TransferStatus::Ok => transfer.label("outcome", "success").detail(),
                    TransferStatus::Declined => transfer.label("outcome", "declined").warn(),
                    TransferStatus::Failed => transfer.label("outcome", "failed").error(),
                    TransferStatus::Quarantined => transfer.label("outcome", "quarantined").error(),
                }
                .emit();
            }
            RuntimeReport::Lost => ev("node.native_lost").error().emit(),
            _ => {}
        }
    }
}

pub(super) fn link_code(err: &keel_link::Error) -> &'static str {
    use keel_link::Error::*;
    match err {
        NoRoute => "no_route",
        NoEndpoint => "no_endpoint",
        PeerLost => "peer_lost",
        Timeout => "timeout",
        Cancelled => "cancelled",
        Full => "full",
        Fenced => "fenced",
        Codec => "codec",
        TooLarge => "too_large",
        Rejected(_) => "rejected",
        Closed => "closed",
        Aborted => "aborted",
        Io(_) => "io",
        Exists => "exists",
        AddrInUse => "addr_in_use",
    }
}

pub(super) fn failure_code(error: &ReplicaError) -> &'static str {
    match error {
        ReplicaError::Draining => "replica_draining",
        ReplicaError::Busy(_) => "replica_busy",
        ReplicaError::Dead(_) => "replica_dead",
        ReplicaError::Invalid(_) => "invalid_request",
        ReplicaError::Duplicate(_) => "duplicate_request_id",
        ReplicaError::OpFault { .. } => "engine_op_fault",
        ReplicaError::StepFault { .. } => "engine_step_fault",
        ReplicaError::Load => "kv_load_failed",
        ReplicaError::Output(_) => "output_error",
        ReplicaError::Cache(_) => "kv_cache_error",
        ReplicaError::Submit(_) => "engine_submit",
        ReplicaError::Layout(_) => "invalid_layout",
        ReplicaError::Wake(_) => "wake_failed",
        ReplicaError::Notify(_) => "notify_failed",
        ReplicaError::Aux(_) => "engine_aux",
    }
}
