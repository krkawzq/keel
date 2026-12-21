//! Owner-thread installation of reversible workload overrides.
use super::*;
use keel_router::wire::TuningRejection;
use keel_router::wire::{NodeTuning, TUNING_ACK, TuneNode, TuningAck};

fn duration(ms: Option<u32>, default: Duration) -> Duration {
    ms.map_or(default, |v| Duration::from_millis(v.into()))
}
impl NodeMaster {
    pub(crate) fn set_preprocess_tuning(&mut self, handler: Option<PreprocessTuning>) {
        self.preprocess_tuning = handler;
    }
    pub(super) fn on_tune_node(&mut self, cmd: TuneNode) {
        let stamp = cmd.stamp;
        if self.node_id != Some(stamp.node_id)
            || self.config.incarnation != stamp.incarnation
            || self.config.assignment_generation != stamp.assignment_generation
            || !self.replicas.contains_key(&stamp.replica)
            || self
                .runtime_ack
                .is_some_and(|a| stamp.revision < a.stamp.revision)
        {
            return;
        }
        let ack = if let Some(previous) = self.runtime_ack.filter(|a| a.stamp == stamp) {
            previous
        } else {
            let rejection = self.apply_tuning(cmd.settings, &cmd.preprocess).err();
            if rejection.is_none() {
                for managed in self.replicas.values_mut() {
                    if let Some(assembly) = cmd.assembly {
                        managed.assembly = Some(assembly);
                        managed.replica.set_prefill_assembly_config(assembly);
                    }
                    if let Some(enabled) = cmd.prefill_share_barrier {
                        managed.prefill_share_barrier = enabled;
                        managed.replica.set_prefill_share_barrier(enabled);
                    }
                }
            }
            let event = self
                .event("node.config_result")
                .num("revision", stamp.revision)
                .num("replica", stamp.replica.0.into());
            if rejection.is_some() {
                event.label("outcome", "rejected").warn().emit();
            } else {
                event.label("outcome", "applied").emit();
            }
            let ack = TuningAck { stamp, rejection };
            self.runtime_ack = Some(ack);
            ack
        };
        // A lost reply causes a duplicate command, never another policy reset.
        let _ = self.endpoint.send_notify(
            self.config.router_addr,
            &TUNING_ACK,
            ack,
            SendOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
            },
        );
    }

    pub(super) fn apply_tuning(
        &mut self,
        t: NodeTuning,
        preprocess: &[u8],
    ) -> Result<(), TuningRejection> {
        t.validate().map_err(|_| TuningRejection::InvalidLimits)?;
        for managed in self.replicas.values() {
            let base = managed.defaults;
            if !base.accepts(t.batch) {
                return Err(TuningRejection::BatchPolicy);
            }
            if duration(t.recovery_initial_ms, base.recovery.initial_backoff)
                > duration(t.recovery_max_ms, base.recovery.max_backoff)
            {
                return Err(TuningRejection::BackoffRange);
            }
            if managed
                .media_defaults
                .is_some_and(|v| t.vision_target_images.is_some_and(|n| n > v.max_images))
            {
                return Err(TuningRejection::VisionTarget);
            }
        }
        if !preprocess.is_empty() {
            let apply = self
                .preprocess_tuning
                .as_mut()
                .ok_or(TuningRejection::PreprocessUnavailable)?;
            apply(preprocess).map_err(|_| TuningRejection::PreprocessSettings)?;
        }
        let d = &self.defaults;
        let cfg = &mut self.config;
        cfg.heartbeat_interval = duration(t.heartbeat_ms, d.heartbeat_interval);
        cfg.rpc_timeout = duration(t.rpc_timeout_ms, d.rpc_timeout);
        cfg.max_outbound_pending_frames = t
            .max_pending_frames
            .unwrap_or(d.max_outbound_pending_frames);
        cfg.max_outbound_pending_bytes =
            t.max_pending_bytes.unwrap_or(d.max_outbound_pending_bytes);
        cfg.stream_config = keel_stream::StreamConfig {
            min_tokens: t.stream_min_tokens.unwrap_or(d.stream_config.min_tokens),
            flush: duration(t.stream_flush_ms, d.stream_config.flush),
            first_token_immediate: t
                .first_token_immediate
                .unwrap_or(d.stream_config.first_token_immediate),
            max_retries: t.stream_max_retries.unwrap_or(d.stream_config.max_retries),
        };
        self.stream_min_tokens_overridden = t.stream_min_tokens.is_some();
        self.stream_flush_overridden = t.stream_flush_ms.is_some();
        for managed in self.replicas.values_mut() {
            managed.tuning = t;
            managed.apply_replica_tuning();
        }
        Ok(())
    }
}

impl ManagedReplica {
    /// A new role can introduce an input provider and its own batch limits.
    pub(super) fn refresh_input_defaults(&mut self) {
        self.media_defaults = self
            .replica
            .port_mut::<dyn keel_engine::MediaPort>()
            .map(|port| port.batch_policy());
    }

    // A replayed control revision only returns the previous acknowledgment.
    pub(super) fn restore_replica_tuning(&mut self) {
        if let Some(assembly) = self.assembly {
            self.replica.set_prefill_assembly_config(assembly);
        }
        self.replica
            .set_prefill_share_barrier(self.prefill_share_barrier);
        self.apply_replica_tuning();
    }

    fn apply_replica_tuning(&mut self) {
        let t = self.tuning;
        let base = self.defaults;
        let rep = &mut self.replica;
        rep.set_load_timeout(duration(t.load_timeout_ms, base.load));
        rep.set_progress_timeouts(keel_engine::ProgressTimeouts {
            prefill: duration(t.prefill_timeout_ms, base.timeouts.prefill),
            decode: duration(t.decode_timeout_ms, base.timeouts.decode),
            auxiliary: duration(t.auxiliary_timeout_ms, base.timeouts.auxiliary),
        });
        let policy = keel_engine::RecoveryPolicy {
            attempts: t.recovery_attempts.unwrap_or(base.recovery.attempts),
            initial_backoff: duration(t.recovery_initial_ms, base.recovery.initial_backoff),
            max_backoff: duration(t.recovery_max_ms, base.recovery.max_backoff),
            cold_rebuild_attempts: t
                .cold_rebuild_attempts
                .unwrap_or(base.recovery.cold_rebuild_attempts),
            circuit_breaker_max_failures: t
                .circuit_breaker_max_failures
                .unwrap_or(base.recovery.circuit_breaker_max_failures),
            circuit_breaker_window: t
                .circuit_breaker_window_secs
                .map(Duration::from_secs)
                .unwrap_or(base.recovery.circuit_breaker_window),
            quarantine_cooldown: match t.quarantine_cooldown_secs {
                Some(0) => None,
                Some(secs) => Some(Duration::from_secs(secs)),
                None => base.recovery.quarantine_cooldown,
            },
        };
        rep.set_recovery_policy(policy);
        self.circuit_breaker.update_policy(policy);
        rep.tune_batch(&base, t.batch);
        if let Some(mut v) = self.media_defaults
            && let Some(media) = rep.port_mut::<dyn keel_engine::MediaPort>()
        {
            v.max_wait_time = duration(t.vision_wait_ms, v.max_wait_time);
            v.max_wait_rounds = t.vision_wait_rounds.unwrap_or(v.max_wait_rounds);
            v.target_images = t
                .vision_target_images
                .unwrap_or(v.target_images)
                .min(v.max_images);
            media.set_batch_policy(v);
        }
    }
}
