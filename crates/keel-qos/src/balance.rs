//! Optional slow-timescale P/D balancing for a single model and decode tier.
//! Managed deployments enable this only without service groups. With groups,
//! the QoS planner owns replica movement across tiers and roles.

use std::time::{Duration, Instant};

use keel_engine_protocol::ExecMode;
use keel_router::policy::ReplicaRolePolicy;
use keel_router::wire::AdminReplicaRoleReq;
use keel_router::{ClusterState, DecodeQueue, PrefillQueue, ReplicaRole, ReplicaState, TierId};
use serde::{Deserialize, Serialize};

use super::cost::CostConfig;
use crate::migration::{Offset, decode, encode};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoleBalanceConfig {
    pub enabled: bool,
    /// Restart the supervised engine process with the target role template on switch.
    pub restart_on_switch: bool,
    /// A missing tier selects the model gateway's default decode tier.
    pub tier: Option<String>,
    pub min_queue: usize,
    /// A large single request may trigger the same check as a burst of short requests.
    pub backlog_us: u64,
    pub switch_cost_us: u64,
    pub sustain_ms: u64,
    pub cooldown_ms: u64,
}

impl Default for RoleBalanceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            restart_on_switch: false,
            tier: None,
            min_queue: 4,
            backlog_us: 100_000,
            switch_cost_us: 1_000,
            sustain_ms: 2_000,
            cooldown_ms: 30_000,
        }
    }
}

impl RoleBalanceConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.enabled
            && (self.min_queue == 0
                || self.sustain_ms == 0
                || self.cooldown_ms == 0
                || self.tier.as_ref().is_some_and(|t| t.trim().is_empty()))
        {
            return Err(
                "router.role_balance requires positive queue, sustain, cooldown and a valid tier"
                    .into(),
            );
        }
        Ok(())
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Backlog {
    pub count: usize,
    pub service_us: u64,
    pub requires_vision: bool,
}

impl Backlog {
    fn add(&mut self, service_us: u64, vision: bool) {
        self.requires_vision = (self.count == 0 || self.requires_vision) && vision;
        self.count += 1;
        self.service_us = self.service_us.saturating_add(service_us);
    }

    fn sustained_load(self, config: &RoleBalanceConfig) -> bool {
        self.count >= config.min_queue
            || (config.backlog_us > 0 && self.service_us >= config.backlog_us)
    }
}

pub struct RoleBalancer {
    cost: CostConfig,
    cost_model: Option<crate::cost::SharedCostModel>,
    model: String,
    tier: TierId,
    config: RoleBalanceConfig,
    media_units: crate::cost::MediaUnits,
    pressure: Option<(AdminReplicaRoleReq, Instant)>,
    last_decision: Option<Instant>,
}

impl RoleBalancer {
    pub fn with_media_units(mut self, work: crate::cost::MediaUnits) -> Self {
        self.media_units = work;
        self
    }

    pub fn new(model: String, default_tier: TierId, config: RoleBalanceConfig) -> Self {
        let tier = config.tier.clone().map(TierId::new).unwrap_or(default_tier);
        Self {
            cost: CostConfig::default(),
            cost_model: None,
            model,
            tier,
            config,
            media_units: crate::cost::media_tokens,
            pressure: None,
            last_decision: None,
        }
    }

    pub fn with_cost_model(mut self, model: crate::cost::SharedCostModel) -> Self {
        self.cost_model = Some(model);
        self
    }

    pub fn with_cost(mut self, cost: CostConfig) -> Self {
        self.cost = cost;
        self
    }

    pub(super) fn choose(
        &self,
        replicas: &[&ReplicaState],
        p: Backlog,
        d: Backlog,
    ) -> Option<AdminReplicaRoleReq> {
        let first = replicas.first()?;
        // A model deployed with multiple cache domains must supply a domain
        // specific policy. Aggregate queue sizes cannot be attributed safely.
        if replicas.iter().any(|r| {
            r.domain != first.domain
                || r.pending_role.is_some()
                || (r.role.can_decode() && r.tier.as_ref() != Some(&self.tier))
        }) {
            return None;
        }
        let pc = replicas.iter().filter(|r| r.role.can_prefill()).count();
        let dc = replicas.iter().filter(|r| r.role.can_decode()).count();
        if pc == 0
            || dc == 0
            || !(p.sustained_load(&self.config) && dc >= 2
                || d.sustained_load(&self.config) && pc >= 2)
        {
            return None;
        }
        // Aggregated pressure only represents a pool in which any producer
        // can serve any decoder. Skip the pair scan for equivalent layouts.
        let interchangeable = replicas.iter().all(|r| first.same_handoff_class(r));
        if !interchangeable
            && replicas.iter().filter(|r| r.role.can_prefill()).any(|p| {
                replicas
                    .iter()
                    .filter(|r| r.role.can_decode())
                    .any(|d| !p.execution_edge(d))
            })
        {
            return None;
        }
        // The queued work is expressed in microseconds on the first worker
        // of each role. Convert it to time on the aggregate service rate.
        // Fixed-point reciprocals keep the homogeneous estimate exact.
        let rate = |r: &ReplicaState, role: ReplicaRole, prefill: bool| {
            let profile = self.cost.resolve(crate::cost::ProfileKey {
                role,
                ..crate::cost::ProfileKey::from(r)
            });
            let cost = if prefill {
                profile.prefill_ns_per_token
            } else {
                profile.decode_step_us
            };
            crate::cost::service_rate(cost)
        };
        let aggregate = |prefill| {
            let mut rates = replicas
                .iter()
                .filter(|r| {
                    if prefill {
                        r.role.can_prefill()
                    } else {
                        r.role.can_decode()
                    }
                })
                .map(|r| rate(r, r.role, prefill));
            let first = rates.next().expect("both stages are present");
            (first, first + rates.sum::<u128>())
        };
        let (p0, pr) = aggregate(true);
        let (d0, dr) = aggregate(false);
        let time = |np: u128, nd: u128| {
            (u128::from(p.service_us) * p0)
                .div_ceil(np)
                .max((u128::from(d.service_us) * d0).div_ceil(nd))
        };
        let base = time(pr, dr);
        let vision_prefills = replicas
            .iter()
            .filter(|r| {
                r.role.can_prefill()
                    && r.capabilities
                        .has_feature(keel_engine_protocol::VISION_BATCH_V1)
            })
            .count();
        let (_, _, _, donor, target) = replicas
            .iter()
            .copied()
            .filter_map(|r| {
                let (target, mode, prefill) = match r.role {
                    ReplicaRole::Decode if dc >= 2 && p.sustained_load(&self.config) => {
                        (ReplicaRole::Prefill, ExecMode::Prefill, true)
                    }
                    ReplicaRole::Prefill if pc >= 2 && d.sustained_load(&self.config) => {
                        (ReplicaRole::Decode, ExecMode::Decode, false)
                    }
                    _ => return None,
                };
                let has_vision = r
                    .capabilities
                    .has_feature(keel_engine_protocol::VISION_BATCH_V1);
                if r.effective_seqs() != 0
                    || r.effective_queued_tokens() != 0
                    || r.effective_kv_tokens() != 0
                    || (!prefill && vision_prefills == 1 && has_vision)
                    || (self.config.restart_on_switch
                        && !r.capabilities.has_feature("supervised_restart_v1"))
                    || (!self.config.restart_on_switch
                        && (!r.capabilities.supports_mode(mode)
                            || (prefill && p.requires_vision && !has_vision)))
                {
                    return None;
                }
                if !interchangeable
                    && replicas.iter().filter(|o| o.id != r.id).any(|o| {
                        if prefill {
                            o.role.can_decode() && !r.execution_edge(o)
                        } else {
                            o.role.can_prefill() && !o.execution_edge(r)
                        }
                    })
                {
                    return None;
                }
                let lost = rate(r, r.role, !prefill);
                let gained = rate(r, target, prefill);
                let projected = if prefill {
                    time(pr + gained, dr - lost)
                } else {
                    time(pr - lost, dr + gained)
                };
                (base.saturating_sub(projected) > u128::from(self.config.switch_cost_us))
                    .then_some((projected, std::cmp::Reverse(gained), r.id, r, target))
            })
            .min_by_key(|(time, gain, id, _, _)| (*time, *gain, *id))?;
        Some(AdminReplicaRoleReq {
            restart: self.config.restart_on_switch,
            replica_id: donor.id,
            expected_generation: donor.role_generation,
            role: target,
            tier: target.can_decode().then(|| self.tier.clone()),
        })
    }

    pub(super) fn observe(
        &mut self,
        now: Instant,
        proposed: Option<AdminReplicaRoleReq>,
    ) -> Option<AdminReplicaRoleReq> {
        if self.last_decision.is_some_and(|at| {
            now.saturating_duration_since(at) < Duration::from_millis(self.config.cooldown_ms)
        }) {
            self.pressure = None;
            return None;
        }
        let Some(proposed) = proposed else {
            self.pressure = None;
            return None;
        };
        if let Some((held, start)) = &self.pressure
            && held == &proposed
        {
            if now.saturating_duration_since(*start)
                >= Duration::from_millis(self.config.sustain_ms)
            {
                self.pressure = None;
                self.last_decision = Some(now);
                return Some(proposed);
            }
        } else {
            self.pressure = Some((proposed, now));
        }
        None
    }
}

#[derive(Serialize, Deserialize)]
struct BalanceState {
    pressure: Option<(AdminReplicaRoleReq, Offset)>,
    last_decision: Option<Offset>,
}

const SCHEMA: &str = "qos-balancer/1";

impl RoleBalancer {
    fn binding(&self) -> Result<impl Serialize + '_, String> {
        if self.cost_model.is_some() {
            return Err("custom balancer cost model lacks a migration adapter".into());
        }
        Ok((&self.cost, &self.model, &self.tier, &self.config))
    }
}

impl ReplicaRolePolicy for RoleBalancer {
    fn migration_export(&self, now: Instant) -> Result<Vec<u8>, String> {
        encode(
            SCHEMA,
            self.binding()?,
            BalanceState {
                pressure: self
                    .pressure
                    .as_ref()
                    .map(|(cmd, t)| (cmd.clone(), Offset::at(*t, now))),
                last_decision: self.last_decision.map(|t| Offset::at(t, now)),
            },
        )
    }

    fn migration_import(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        let state: BalanceState = decode(SCHEMA, self.binding()?, data)?;
        let pressure = match state.pressure {
            Some((cmd, t)) => {
                if cmd.restart != self.config.restart_on_switch
                    || cmd.tier.as_ref() != cmd.role.can_decode().then_some(&self.tier)
                    || cmd.role == ReplicaRole::Hybrid
                {
                    return Err("invalid role balance proposal".into());
                }
                Some((cmd, t.resolve(now)?))
            }
            None => None,
        };
        self.last_decision = state.last_decision.map(|t| t.resolve(now)).transpose()?;
        self.pressure = pressure;
        Ok(())
    }

    fn propose(
        &mut self,
        now: Instant,
        cluster: &ClusterState,
        prefill: &PrefillQueue,
        decode: &DecodeQueue,
    ) -> Option<AdminReplicaRoleReq> {
        if !self.config.enabled || self.config.validate().is_err() {
            return None;
        }
        let replicas: Vec<_> = cluster
            .all_replicas()
            .filter(|r| r.model_id() == self.model && r.healthy && !r.draining && !r.admin_draining)
            .collect();
        let Some(base) = replicas.first() else {
            return self.observe(now, None);
        };
        let mut p = Backlog::default();
        let mut d = Backlog::default();
        let cost = self.cost.estimator(self.cost_model.as_deref());
        let prefill_base = replicas
            .iter()
            .find(|r| r.role.can_prefill())
            .copied()
            .unwrap_or(base);
        let decode_base = replicas
            .iter()
            .find(|r| r.role.can_decode() && r.tier.as_ref() == Some(&self.tier))
            .copied()
            .unwrap_or(base);
        for e in prefill
            .iter_fifo()
            .filter(|e| e.job.compatible(base) && e.job.tier == self.tier)
        {
            let hit = u64::from(e.prefix_hit.usable_pages) * u64::from(base.domain.page_tokens);
            let uncached = (e.job.tokens.len() as u64).saturating_sub(hit).max(1);
            let vision = (self.media_units)((&e.job).into());
            let service = cost.span_us(
                prefill_base,
                e.job.tokens.len() as u32,
                uncached as u32,
                uncached as u32,
                vision,
            );
            p.add(service, vision > 0);
        }
        for e in decode
            .iter_tier(&self.tier)
            .filter(|e| e.job.compatible(base))
        {
            d.add(
                cost.decode_us(decode_base, e.job.tokens.len() as u32, e.job.max_new_tokens),
                false,
            );
        }
        let proposal = self.choose(&replicas, p, d);
        self.observe(now, proposal)
    }
}

#[cfg(test)]
mod tests {
    use super::{Duration, Instant, ReplicaRole, ReplicaState, TierId};
    use keel_router::{CacheDomain, NodeId, PoolId, ReplicaId, wire::ReplicaLoadReport};
    #[test]
    fn migration_rebases_pressure_and_cooldown() {
        use super::{AdminReplicaRoleReq, ReplicaRolePolicy, RoleBalanceConfig, RoleBalancer};
        let make = || {
            RoleBalancer::new(
                "model".into(),
                TierId::new("fast"),
                RoleBalanceConfig {
                    enabled: true,
                    sustain_ms: 100,
                    cooldown_ms: 250,
                    ..Default::default()
                },
            )
        };
        let cmd = AdminReplicaRoleReq {
            restart: false,
            replica_id: ReplicaId(4),
            expected_generation: 1,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
        };
        let mut source = make();
        let start = Instant::now();
        let target_s = start + Duration::from_secs(100);
        assert!(source.observe(start, Some(cmd.clone())).is_none());
        let bytes = source
            .migration_export(start + Duration::from_millis(60))
            .unwrap();
        let mut target = make();
        target.migration_import(&bytes, target_s).unwrap();
        assert_eq!(
            target.observe(target_s + Duration::from_millis(40), Some(cmd.clone())),
            Some(cmd.clone())
        );
        let after = target.migration_export(target_s).unwrap();
        source.migration_import(&after, start).unwrap();
        assert!(
            source
                .observe(start + Duration::from_millis(289), Some(cmd.clone()))
                .is_none()
        );
        assert!(source.pressure.is_none());
        assert!(
            source
                .observe(start + Duration::from_millis(290), Some(cmd))
                .is_none()
        );
        assert!(source.pressure.is_some());
    }

    #[test]
    fn role_balancer_honors_window_cooldown_domain_and_last_tier_replica() {
        use super::{Backlog, RoleBalanceConfig, RoleBalancer};
        let wait = |count| Backlog {
            count,
            service_us: count as u64 * 10_000,
            requires_vision: false,
        };
        let mut policy = RoleBalancer::new(
            "m".into(),
            TierId::new("fast"),
            RoleBalanceConfig {
                enabled: true,
                min_queue: 2,
                sustain_ms: 1_000,
                cooldown_ms: 5_000,
                tier: None,
                ..Default::default()
            },
        );
        let replica = |id, role, tier: Option<&str>| {
            let mut caps = keel_engine_mock::MockConfig {
                max_seqs: 8,
                ..Default::default()
            }
            .capabilities();
            caps.features.clear();
            ReplicaState {
                parallelism: Default::default(),
                registration: None,
                device: None,
                role_generation: 0,
                pending_role: None,
                id: ReplicaId(id),
                node_id: NodeId(id),
                proc_name: format!("node-{id}"),
                ep_name: format!("p-{id}"),
                role,
                tier: tier.map(TierId::new),
                domain: CacheDomain::of(&caps),
                capabilities: caps,
                workspace_pool: PoolId(id),
                workspace_regions: Vec::new(),
                load: ReplicaLoadReport {
                    replica_id: ReplicaId(id),
                    active_seqs: 0,
                    queued_tokens: 0,
                    active_kv_tokens: 0,
                    free_kv_slots: 32,
                    tpot_us: 0,
                    healthy: true,
                    draining: false,
                    sched: Default::default(),
                    ..Default::default()
                },
                reserved_seqs: 0,
                reserved_kv_tokens: 0,
                prefill_work: Default::default(),
                free_handoff_slots: u32::MAX,
                healthy: true,
                draining: false,
                admin_draining: false,
                replica_epoch: 0,
                health_state: Default::default(),
            }
        };
        let p = replica(1, ReplicaRole::Prefill, None);
        let d = replica(2, ReplicaRole::Decode, Some("fast"));
        let slow = replica(3, ReplicaRole::Decode, Some("slow"));
        let mut extra = replica(4, ReplicaRole::Decode, Some("fast"));
        assert!(policy.choose(&[&p, &d, &slow], wait(2), wait(0)).is_none());
        assert!(policy.choose(&[&p, &d, &slow], wait(0), wait(2)).is_none());
        assert!(policy.choose(&[&p, &d, &extra], wait(2), wait(2)).is_none());
        extra.domain.cache_compat += 1;
        assert!(policy.choose(&[&p, &d, &extra], wait(2), wait(0)).is_none());
        extra.domain.cache_compat -= 1;
        let mut different = extra.clone();
        different.capabilities.extensions =
            serde_json::json!({"handoff": "000000000000000000000000feedface"});
        assert!(
            policy
                .choose(&[&p, &d, &different], wait(2), wait(0))
                .is_none()
        );
        let decision = policy.choose(&[&p, &d, &extra], wait(2), wait(0)).unwrap();
        assert_eq!(decision.role, ReplicaRole::Prefill);
        assert_eq!(decision.replica_id, d.id);
        let long = Backlog {
            count: 1,
            service_us: 1_000_000,
            requires_vision: false,
        };
        assert!(policy.choose(&[&p, &d, &extra], wait(1), wait(0)).is_none());
        assert_eq!(
            policy
                .choose(&[&p, &d, &extra], long, wait(0))
                .unwrap()
                .role,
            ReplicaRole::Prefill
        );
        let image = Backlog {
            requires_vision: true,
            ..long
        };
        assert!(policy.choose(&[&p, &d, &extra], image, wait(0)).is_none());
        let now = Instant::now();
        let ms = |n| now + Duration::from_millis(n);
        assert!(policy.observe(now, Some(decision.clone())).is_none());
        assert!(policy.observe(ms(500), None).is_none());
        assert!(policy.observe(ms(1_100), Some(decision.clone())).is_none());
        assert_eq!(
            policy.observe(ms(2_100), Some(decision.clone())),
            Some(decision)
        );
        extra.role = ReplicaRole::Prefill;
        extra.tier = None;
        let reverse = policy.choose(&[&p, &d, &extra], wait(0), wait(2)).unwrap();
        assert_eq!(reverse.role, ReplicaRole::Decode);
        assert_eq!(reverse.tier, Some(TierId::new("fast")));
        assert!(policy.observe(ms(3_200), Some(reverse.clone())).is_none());
        assert!(policy.observe(ms(5_000), Some(reverse.clone())).is_none());
        assert!(policy.observe(ms(7_100), Some(reverse.clone())).is_none());
        assert_eq!(
            policy.observe(ms(8_100), Some(reverse.clone())),
            Some(reverse)
        );
    }

    #[test]
    fn role_balancer_restart_on_switch_selects_asymmetric_donors_and_respects_windows() {
        use super::{Backlog, RoleBalanceConfig, RoleBalancer};
        use keel_engine_protocol::{ExecMode, VISION_BATCH_V1};

        let mut policy = RoleBalancer::new(
            "m".into(),
            TierId::new("fast"),
            RoleBalanceConfig {
                enabled: true,
                restart_on_switch: true,
                min_queue: 2,
                sustain_ms: 1_000,
                cooldown_ms: 5_000,
                tier: None,
                ..Default::default()
            },
        );
        let make_replica =
            |id, role, tier: Option<&str>, modes: Vec<ExecMode>, features: Vec<&str>| {
                let mut caps = keel_engine_mock::MockConfig {
                    max_seqs: if role == ReplicaRole::Prefill { 16 } else { 32 },
                    modes: Some(modes),
                    ..Default::default()
                }
                .capabilities();
                caps.features = features.into_iter().map(str::to_owned).collect();
                ReplicaState {
                    parallelism: Default::default(),
                    registration: None,
                    device: None,
                    role_generation: 0,
                    pending_role: None,
                    id: ReplicaId(id),
                    node_id: NodeId(id),
                    proc_name: format!("node-{id}"),
                    ep_name: format!("r-{id}"),
                    role,
                    tier: tier.map(TierId::new),
                    domain: CacheDomain::of(&caps),
                    capabilities: caps,
                    workspace_pool: PoolId(id),
                    workspace_regions: Vec::new(),
                    load: ReplicaLoadReport {
                        replica_id: ReplicaId(id),
                        active_seqs: 0,
                        queued_tokens: 0,
                        active_kv_tokens: 0,
                        free_kv_slots: 32,
                        tpot_us: 0,
                        healthy: true,
                        draining: false,
                        sched: Default::default(),
                        ..Default::default()
                    },
                    reserved_seqs: 0,
                    reserved_kv_tokens: 0,
                    prefill_work: Default::default(),
                    free_handoff_slots: u32::MAX,
                    healthy: true,
                    draining: false,
                    admin_draining: false,
                    replica_epoch: 0,
                    health_state: Default::default(),
                }
            };

        // Prefill replica supports only Prefill + Vision + supervised_restart_v1.
        let p0 = make_replica(
            1,
            ReplicaRole::Prefill,
            None,
            vec![ExecMode::Prefill, ExecMode::ChunkedPrefill],
            vec![VISION_BATCH_V1, "supervised_restart_v1"],
        );
        // Decode replicas support only Decode (no Prefill mode, no VISION_BATCH_V1).
        let d_unsupervised = make_replica(
            2,
            ReplicaRole::Decode,
            Some("fast"),
            vec![ExecMode::Decode],
            vec![],
        );
        let d_supervised = make_replica(
            3,
            ReplicaRole::Decode,
            Some("fast"),
            vec![ExecMode::Decode],
            vec!["supervised_restart_v1"],
        );
        let vision_backlog = Backlog {
            count: 3,
            service_us: 200_000,
            requires_vision: true,
        };
        let empty = Backlog::default();

        // Donor without supervised_restart_v1 is skipped; supervised Decode donor is chosen
        // even though it currently lacks ExecMode::Prefill and VISION_BATCH_V1.
        let mut other_tier = d_supervised.clone();
        other_tier.tier = Some(TierId::new("standard"));
        assert!(
            policy
                .choose(
                    &[&p0, &d_unsupervised, &d_supervised, &other_tier],
                    vision_backlog,
                    empty,
                )
                .is_none()
        );
        let req = policy
            .choose(
                &[&p0, &d_unsupervised, &d_supervised],
                vision_backlog,
                empty,
            )
            .expect("should select supervised decode donor for vision prefill restart");
        assert!(req.restart);
        assert_eq!(req.replica_id, d_supervised.id);
        assert_eq!(req.role, ReplicaRole::Prefill);
        assert_eq!(req.tier, None);

        // Sustain & cooldown still apply.
        let now = Instant::now();
        let ms = |n| now + Duration::from_millis(n);
        assert!(policy.observe(now, Some(req.clone())).is_none());
        assert!(policy.observe(ms(500), Some(req.clone())).is_none());
        assert_eq!(
            policy.observe(ms(1_000), Some(req.clone())),
            Some(req.clone())
        );
        assert!(policy.observe(ms(3_000), Some(req.clone())).is_none());

        // Switching P -> D still protects the last vision-capable Prefill replica.
        let p_text_only = make_replica(
            4,
            ReplicaRole::Prefill,
            None,
            vec![ExecMode::Prefill],
            vec!["supervised_restart_v1"],
        );
        let decode_backlog = Backlog {
            count: 3,
            service_us: 200_000,
            requires_vision: false,
        };
        let to_decode = policy
            .choose(&[&p0, &p_text_only, &d_supervised], empty, decode_backlog)
            .expect("should move non-vision prefill to decode");
        assert!(to_decode.restart);
        assert_eq!(to_decode.replica_id, p_text_only.id);
        assert_eq!(to_decode.role, ReplicaRole::Decode);
        assert_eq!(to_decode.tier, Some(TierId::new("fast")));

        let p1_vision = make_replica(
            5,
            ReplicaRole::Prefill,
            None,
            vec![ExecMode::Prefill],
            vec![VISION_BATCH_V1, "supervised_restart_v1"],
        );
        let to_decode_v = policy
            .choose(&[&p0, &p1_vision, &d_supervised], empty, decode_backlog)
            .expect("should move one of two vision prefills to decode");
        assert!(to_decode_v.restart);
        assert_eq!(to_decode_v.role, ReplicaRole::Decode);
    }
}
