//! Capture ownership transitions at their commit point. Queue policy probes and
//! Link retries can repeat while a logical request retains the same identity.
use super::*;
use crate::wire::RequestGrant;
use keel_observability::{self as obs, Event};

fn code(error: &ApiError) -> &str {
    // Policies and remote workers can supply arbitrary error strings.
    match error.code.as_str() {
        c @ ("activation_uncertain"
        | "bind_decode_target_failed"
        | "decode_dispatch_failed"
        | "decode_failed"
        | "decode_prepare_failed"
        | "decode_queue_timeout"
        | "duplicate_request_id"
        | "handoff_failed"
        | "handoff_relay_failed"
        | "kv_commit_failed"
        | "kv_evicted_before_decode"
        | "kv_transfer_failed"
        | "no_healthy_decode_replicas"
        | "no_healthy_prefill_replicas"
        | "node_draining"
        | "node_unavailable"
        | "prefill_admission_failed"
        | "prefill_dispatch_failed"
        | "prefill_failed"
        | "prefill_handoff_failed"
        | "prefill_queue_full"
        | "prefill_queue_memory_full"
        | "prefill_queue_timeout"
        | "request_fenced"
        | "request_rejected"
        | "router_draining"
        | "tier_queue_full"
        | "tier_queue_memory_full"
        | "unknown_model"
        | "unknown_tier"
        | "vision_too_large"
        | "vision_busy"
        | "vision_unreachable") => c,
        _ => error.kind.default_code(),
    }
}

pub(super) fn rejection(id: ReqId, trace: u128, reason: &str, depth: usize) {
    if obs::enabled() {
        obs::count("router_admission_rejections_total", 1);
        Event::new("router", "router.rejected")
            .req(id.0)
            .trace(trace)
            .label("error_stage", "router_admission")
            .text("error_code", reason)
            .num("queue_depth", depth as u64)
            .emit();
    }
}

pub(super) fn failure(id: ReqId, error: &ApiError) {
    if obs::enabled() {
        let reason = code(error);
        let stage = match reason {
            "prefill_queue_timeout" => "prefill_queue",
            "decode_queue_timeout" => "decode_queue",
            "prefill_dispatch_failed" | "decode_dispatch_failed" => "dispatch",
            "vision_too_large" | "vision_busy" | "vision_unreachable" => "vision",
            "decode_failed" => "decode",
            "prefill_failed" | "prefill_admission_failed" => "prefill",
            "kv_commit_failed" | "kv_transfer_failed" | "kv_evicted_before_decode" => "kv_load",
            "handoff_failed"
            | "prefill_handoff_failed"
            | "handoff_relay_failed"
            | "decode_prepare_failed"
            | "bind_decode_target_failed" => "handoff",
            _ => "router",
        };
        Event::new("router", "router.failure")
            .req(id.0)
            .warn()
            .label("error_stage", stage)
            .text("error_code", reason)
            .label("error_kind", error.kind.default_code())
            .emit();
    }
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn observe_admission(&self, trace: u128, tokens: usize, reply: &SubmitJobReply) {
        let id = reply.req_id;
        if !reply.accepted {
            rejection(
                id,
                trace,
                reply.reject_error.as_ref().map_or("router_rejected", code),
                reply.queue_depth as usize,
            );
            return;
        }
        // A duplicate admission must never replace a live association.
        if trace != 0 {
            obs::bind(id.0, trace);
        }
        obs::count("router_admitted_total", 1);
        if !obs::progress(id.0) {
            return;
        }
        let stage = if self.fleet.requests.contains_key(&id) {
            "dispatch"
        } else {
            "prefill_queue"
        };
        Event::new("router", "router.admitted")
            .trace(trace)
            .req(id.0)
            .num("master_epoch", self.master_epoch())
            .num("prompt_tokens", tokens as u64)
            .label("stage", stage)
            .num("queue_depth", reply.queue_depth.into())
            .emit();
        if stage == "prefill_queue" && self.cluster.prefill_replicas().next().is_none() {
            self.prefill_queue.observe_block(id, QueueBlock::NoRoute);
        }
    }

    pub(super) fn observe_dispatch(
        &self,
        node: NodeId,
        cmd: &RunPrefillCmd,
        spent: Duration,
        prior: Duration,
    ) {
        let id = cmd.job.req_id;
        let wait = spent.saturating_sub(prior);
        obs::observe("router_prefill_queue_duration_seconds", wait.as_secs_f64());
        obs::count("router_dispatch_total", 1);
        let mut event = Event::new("router", "router.dispatched")
            .trace(cmd.job.trace_id)
            .req(id.0)
            .label("stage", "prefill")
            .num("prompt_tokens", cmd.job.tokens.len() as u64)
            .label(
                "execution_mode",
                if cmd.local.is_some() {
                    "hybrid"
                } else {
                    "split"
                },
            )
            .num("node", node.0.into())
            .num("prefill_node", node.0.into())
            .num("replica", cmd.replica_id.0.into())
            .num("role_generation", cmd.role_generation)
            .num("lease", cmd.lease.0)
            .num(
                "attempt",
                1 + u64::from(*self.prefill_retries.get(&id).unwrap_or(&0)),
            )
            .duration("prefill_queue_us", wait)
            .duration("cumulative_wait_us", spent)
            .num("matched_pages", cmd.matched_pages.into())
            .num("loads", cmd.loads.len() as u64)
            .num("shared_loads", cmd.shared_tickets.len() as u64);
        event = self
            .accounting
            .prefix_fields(id, event)
            .flag("frontier_capture", cmd.frontier_capture);
        if let Some(plan) = &cmd.restore_plan {
            let r = plan.protected_end;
            let suffix = plan.prompt_len.saturating_sub(r);
            let replay = r.saturating_sub(plan.cursor);
            let anchor = self.cluster.replica(cmd.replica_id).and_then(|rep| {
                let scope = *self.checkpoint_scopes.get(&id)?;
                self.cache
                    .frontier_anchor_status(rep, &cmd.job, cmd.matched_pages, scope)
            });
            if let Some((candidates, evicted)) = anchor {
                event = event
                    .num("frontier_anchor_candidates", candidates as u64)
                    .flag("frontier_anchor_recent_eviction", evicted);
            }
            if cmd.optional_frontier_loads.is_empty() {
                event = event.flag("frontier_hit", false);
            }
            let source = match cmd.optional_frontier_tier {
                Some(keel_pages::FrontierTier::HostLocal) => "host_local",
                Some(keel_pages::FrontierTier::HostPool) => "host_pool",
                None if r == 0 => "no_full_page",
                None if !cmd.frontier_capture => "disabled_or_clamped",
                None if r < self.cache.min_frontier_branch_tokens().into() => "short_prefix",
                None if anchor == Some((0, true)) => "empty_anchor_after_eviction",
                None if anchor == Some((0, false)) => "empty_anchor",
                None if anchor.is_some_and(|(n, _)| n > 0) => "no_usable_snapshot",
                None => "unindexed",
            };
            event = event
                .label("frontier_source", source)
                .flag("frontier_selected", plan.frontier.is_some())
                .num("protected_end", r)
                .num("prompt_tokens", plan.prompt_len)
                .num("p_minus_r", suffix)
                .num("restore_cursor", plan.cursor)
                .num("prefix_replay_tokens", replay)
                .flag(
                    "zero_prefix_replay",
                    r > 0 && plan.frontier.is_none() && replay == 0,
                )
                .num("restored_rows", plan.groups.total_rows())
                .num("restored_group_mask", u64::from(plan.selected_groups_mask));
        }
        event.emit();
    }

    pub(super) fn observe_queues(&mut self, now: Instant) {
        if now.saturating_duration_since(self.last_queue_sample) < Duration::from_secs(1) {
            return;
        }
        self.last_queue_sample = now;
        self.cache.observe_live_counts();
        obs::gauge("router_prefill_queued", self.prefill_queue.len() as f64);
        obs::gauge("router_decode_queued", self.decode_queue.len() as f64);
        obs::gauge("router_pending_leads", self.pending_lead_binds.len() as f64);
        obs::gauge("router_requests_active", self.active_count() as f64);
        obs::gauge("router_vision_pending", self.vision.len() as f64);
        obs::gauge("router_attempts_retiring", self.retiring.len() as f64);
        obs::gauge(
            "router_queue_pinned_pages",
            self.prefill_queue_pinned_pages() as f64,
        );
    }
}

impl RouterAction {
    fn observation_key(&self) -> Option<(ReqId, &'static str)> {
        use RouterAction::*;
        Some(match self {
            RunPrefill { cmd, .. } => (cmd.job.req_id, "prefill"),
            PrepareVision { cmd, .. } => (cmd.req_id, "vision"),
            StartRequest { cmd, .. } => (cmd.job.req_id, "request"),
            PrepareDecode { cmd, .. } => (cmd.job.req_id, "prepare_decode"),
            StartDecode { cmd, .. } => (cmd.job.req_id, "decode"),
            ReleaseDecodeTarget { cmd, .. } => (cmd.req_id, "release_decode_target"),
            BindDecodeTarget { cmd, .. } => (cmd.req_id, "bind_decode"),
            RelayHandoffCommit { msg, .. } => (msg.req_id, "handoff_commit"),
            OffloadHandoff { cmd, .. } => (cmd.req_id, "offload"),
            CancelOnNode { msg, .. } => (msg.req_id, "cancel"),
            JobFailed { msg, .. } => (msg.req_id, "failure"),
            _ => return None,
        })
    }

    pub(super) fn observe_pressure(&self, since: Option<Instant>, accepted: bool) {
        if !obs::enabled() {
            return;
        }
        let (event, elapsed) = match since {
            None => {
                obs::count("router_dispatch_backpressure_total", 1);
                ("router.send_blocked", None)
            }
            Some(start) => {
                let elapsed = start.elapsed();
                obs::observe(
                    "router_dispatch_backpressure_seconds",
                    elapsed.as_secs_f64(),
                );
                ("router.send_unblocked", Some(elapsed))
            }
        };
        if let Some((id, command)) = self.observation_key() {
            let mut ev = Event::new("router", event)
                .req(id.0)
                .label("command", command);
            if elapsed.is_none()
                && matches!(self, Self::RunPrefill { .. } | Self::StartRequest { .. })
            {
                ev = ev
                    .label("stage", "dispatch")
                    .label("blocked_reason", "link_pressure");
            }
            if let Some(d) = elapsed {
                ev = ev.duration("duration_us", d).flag("accepted", accepted);
            }
            ev.emit();
        }
    }

    pub(super) fn observe_delivery(&self) {
        use RouterAction::*;
        if !obs::indexed()
            && self
                .observation_key()
                .is_some_and(|(id, _)| !obs::progress(id.0))
        {
            return;
        }
        let ev = match self {
            PrepareVision { node_id, cmd } => Event::new("router", "router.vision_dispatched")
                .req(cmd.req_id.0)
                .trace(cmd.trace_id)
                .label("stage", "vision")
                .num("node", node_id.0.into())
                .num("replica", cmd.replica_id.0.into()),
            StartRequest { node_id, cmd } => {
                let (mode, stage) = match &cmd.grant {
                    RequestGrant::Private => ("private", "generation"),
                    RequestGrant::Leased(_) => ("leased", "generation"),
                    RequestGrant::Produce(_) => ("produce", "prefill"),
                    RequestGrant::Consume(..) => ("consume", "decode"),
                };
                obs::count("router_request_dispatch_total", 1);
                Event::new("router", "router.request_dispatched")
                    .req(cmd.job.req_id.0)
                    .trace(cmd.job.trace_id)
                    .label("stage", stage)
                    .label("execution_mode", mode)
                    .num("permit", cmd.permit)
                    .num("node", node_id.0.into())
                    .num("replica", cmd.replica.0.into())
            }
            PrepareDecode { cmd, node_id } => {
                Event::new("router", "router.decode_prepare_dispatched")
                    .req(cmd.job.req_id.0)
                    .trace(cmd.job.trace_id)
                    .num("node", node_id.0.into())
                    .num("replica", cmd.replica_id.0.into())
                    .num("lease", cmd.lease.0)
                    .num("prefill_lease", cmd.prefill_lease.0)
                    .num("decode_node", node_id.0.into())
                    .label("handoff_mode", "push")
            }
            StartDecode { node_id, cmd } => Event::new("router", "router.decode_dispatched")
                .req(cmd.job.req_id.0)
                .trace(cmd.job.trace_id)
                .label("stage", "handoff")
                .num("node", node_id.0.into())
                .num("replica", cmd.replica_id.0.into())
                .num("lease", cmd.lease.0)
                .num("prefill_lease", cmd.handoff.prefill_lease.0)
                .num("decode_node", node_id.0.into())
                .label("handoff_mode", "pull"),
            CancelOnNode { node_id, msg } => Event::new("router", "router.cancel_dispatched")
                .req(msg.req_id.0)
                .num("node", node_id.0.into()),
            OffloadHandoff { cmd, .. } => Event::new("router", "router.offload_dispatched")
                .req(cmd.req_id.0)
                .num("transfer", cmd.ticket.0),
            _ => return,
        };
        ev.emit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_error_codes_are_classified_without_exposing_payloads() {
        assert_eq!(
            code(&ApiError::timeout("prefill_queue_timeout", "private")),
            "prefill_queue_timeout"
        );
        assert_eq!(
            code(&ApiError::upstream("sensitive argument", "private")),
            "upstream_error"
        );
    }
}
