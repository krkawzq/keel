//! A pool owns its loan ledger across samples and policy replacement.
use super::*;
mod migration;
use keel_router::wire::fleet::{ElasticLoanStatus, ElasticPoolStatus};
pub(super) use migration::ElasticImage;

impl ElasticMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Observe => "observe",
            Self::Enforce => "enforce",
        }
    }
}

impl QosPlanner {
    pub(crate) fn replay_elastic_status(&self) -> Option<&ElasticPoolStatus> {
        let status = &self.clock.elastic.status;
        (!status.members.is_empty()).then_some(status)
    }
}

struct Issued {
    cmd: AdminReplicaRoleReq,
    slot: Option<usize>,
    home_role: ReplicaRole,
    home_tier: Option<TierId>,
}

#[derive(Default)]
pub(crate) struct Pool {
    pub(crate) status: ElasticPoolStatus,
    origin: Option<Instant>,
    issued: Option<Issued>,
    pub(super) replay_ack: Option<Instant>,
    residence: HashMap<ReplicaId, Instant>,
    returned: Option<Instant>,
    high: Option<Instant>,
    low: Option<Instant>,
    below: HashMap<TierId, Instant>,
    pub(super) wakeup: Option<Instant>,
}

fn elapsed(origin: Instant, now: Instant) -> u64 {
    now.saturating_duration_since(origin)
        .as_millis()
        .min(u64::MAX.into()) as u64
}

fn sustained(start: &mut Option<Instant>, now: Instant, condition: bool, ms: u64) -> bool {
    if !condition {
        *start = None;
        return false;
    }
    elapsed(*start.get_or_insert(now), now) >= ms
}

impl Pool {
    pub(crate) fn has_obligations(&self) -> bool {
        self.has_issued() || !self.status.loans.is_empty()
    }

    pub(super) fn has_issued(&self) -> bool {
        self.issued.is_some()
    }

    pub(crate) fn reserved_slot(&self) -> Option<usize> {
        self.issued.as_ref()?.slot
    }

    pub(crate) fn validate_groups(&self, next: &QosConfig) -> Result<(), String> {
        let tiers = self
            .status
            .loans
            .iter()
            .flat_map(|l| [&l.home_tier, &l.tier])
            .chain(self.issued.iter().flat_map(|i| [&i.home_tier, &i.cmd.tier]));
        for tier in tiers.flatten() {
            if next.group(tier.as_str()).is_none() {
                return Err(format!("elastic tier {:?} is in use", tier.as_str()));
            }
        }
        Ok(())
    }

    pub(crate) fn reset_samples(&mut self) {
        self.high = None;
        self.low = None;
        self.below.clear();
        self.wakeup = None;
    }

    pub(super) fn finish(&mut self, id: ReplicaId, generation: u64, at: Option<Instant>) -> bool {
        if self.issued.as_ref().is_some_and(|i| {
            i.cmd.replica_id == id
                && i.cmd
                    .expected_generation
                    .checked_add(u64::from(at.is_some()))
                    == Some(generation)
        }) {
            self.acknowledge(at);
            return true;
        }
        false
    }

    pub(crate) fn returned_home(
        &mut self,
        id: ReplicaId,
        role: ReplicaRole,
        tier: Option<&TierId>,
        at: Instant,
    ) {
        if self
            .status
            .loans
            .iter()
            .any(|l| l.replica == id && l.home_role == role && l.home_tier.as_ref() == tier)
        {
            self.record_return(id, at);
        }
    }

    fn record_return(&mut self, id: ReplicaId, at: Instant) {
        self.residence.remove(&id);
        self.returned = Some(at);
        self.status.loans.retain(|loan| loan.replica != id);
        self.status.occupied_slots.retain(|_, rid| *rid != id);
        self.status.last_return_ms = Some(elapsed(self.origin.expect("loan origin"), at));
    }

    fn acknowledge(&mut self, at: Option<Instant>) {
        let Some(issued) = self.issued.take() else {
            return;
        };
        let status = &mut self.status;
        self.replay_ack = None;
        status.pending = None;
        status.projected_slot = None;
        let Some(at) = at else {
            status.veto_reasons.push("transition_aborted".into());
            return;
        };
        let id = issued.cmd.replica_id;
        if issued.home_role == issued.cmd.role {
            self.record_return(id, at);
        } else {
            let stamp = elapsed(self.origin.expect("issued from a pool sample"), at);
            self.residence.insert(id, at);
            status.last_loan_ack_ms = Some(stamp);
            status.loans.push(ElasticLoanStatus {
                replica: id,
                home_role: issued.home_role,
                home_tier: issued.home_tier,
                tier: issued.cmd.tier,
                lent_at_ms: stamp,
            });
            if let Some(idx) = issued.slot {
                status.occupied_slots.insert(idx, id);
            }
        }
    }

    // The replay API supplies the ACK time separately from the resulting
    // snapshot. Require both before accepting a new generation.
    pub(super) fn replay_outcome(
        &mut self,
        workers: &[Worker],
    ) -> Option<(ReplicaId, u64, Option<Instant>)> {
        let i = self.issued.as_ref()?;
        let id = i.cmd.replica_id;
        let before = i.cmd.expected_generation;
        let Some(w) = workers.iter().find(|w| w.id == id) else {
            return Some((id, before, None));
        };
        let at = self.replay_ack.take()?;
        (before.checked_add(1) == Some(w.generation)
            && w.role == i.cmd.role
            && w.tier == i.cmd.tier
            && w.home_role == i.home_role
            && w.home_tier == i.home_tier)
            .then_some((id, w.generation, Some(at)))
    }

    pub(super) fn replay_pending(&self) -> PendingMoves {
        let pd_replica = self.issued.as_ref().map(|i| i.cmd.replica_id);
        PendingMoves {
            pd: pd_replica.is_some(),
            pd_replica,
            ..Default::default()
        }
    }

    // Rebuild ownership from acknowledged roles. Keep an existing index even
    // when an earlier occurrence of the same tier becomes free.
    pub(crate) fn reconcile(
        &mut self,
        workers: &[Worker],
        unavailable: &[Worker],
        order: &[String],
        pending: Option<ReplicaId>,
        now: Instant,
    ) {
        let origin = *self.origin.get_or_insert(now);
        let now_ms = elapsed(origin, now);
        let inventory = || workers.iter().chain(unavailable);
        let reserved = self.reserved_slot();
        let status = &mut self.status;
        status.pending = pending;
        status.members.clear();
        status.members.extend(inventory().map(|w| w.id));
        status.members.sort_unstable();
        status.loans.retain(|loan| {
            if Some(loan.replica) == pending {
                return true;
            }
            let Some(w) = inventory().find(|w| w.id == loan.replica) else {
                return false;
            };
            if w.home_role != loan.home_role || w.home_tier != loan.home_tier {
                return false;
            }
            if w.role == loan.home_role && w.tier == loan.home_tier {
                return false;
            }
            w.role != loan.home_role && w.tier == loan.tier
        });
        status.occupied_slots.retain(|idx, id| {
            status.loans.iter().any(|loan| {
                loan.replica == *id
                    && loan.tier.as_ref().is_some_and(|tier| {
                        order.get(*idx).is_some_and(|name| name == tier.as_str())
                    })
            })
        });
        self.residence
            .retain(|id, _| status.loans.iter().any(|l| l.replica == *id));
        for w in inventory() {
            if Some(w.id) == pending
                || !matches!(
                    (w.home_role, w.role),
                    (ReplicaRole::Decode, ReplicaRole::Prefill)
                        | (ReplicaRole::Prefill, ReplicaRole::Decode)
                )
                || status.loans.iter().any(|l| l.replica == w.id)
            {
                continue;
            }
            // An external placement is an obligation, never an ACK for our command.
            self.residence.insert(w.id, now);
            status.loans.push(ElasticLoanStatus {
                replica: w.id,
                home_role: w.home_role,
                home_tier: w.home_tier.clone(),
                tier: w.tier.clone(),
                lent_at_ms: now_ms,
            });
        }
        status.loans.sort_by_key(|l| l.replica);
        for loan in &status.loans {
            if let Some(tier) = &loan.tier
                && !status.occupied_slots.values().any(|id| *id == loan.replica)
                && let Some((idx, _)) = order.iter().enumerate().find(|(idx, name)| {
                    Some(*idx) != reserved
                        && name.as_str() == tier.as_str()
                        && !status.occupied_slots.contains_key(idx)
                })
            {
                status.occupied_slots.insert(idx, loan.replica);
            }
        }
    }

    pub(super) fn plan(
        &mut self,
        planner: &QosPlanner,
        now: Instant,
        workers: &[Worker],
        p: &Pressure,
        caps: &HashMap<ReplicaId, Capacity>,
        window: &MoveWindow,
    ) -> Option<Proposal> {
        let cfg = &planner.config.rebalance;
        let e = &cfg.elastic;
        let waiting = p.text || p.vision || p.excess_us > 0;
        let backlog_us = p.prefill_us.saturating_add(p.excess_us);
        let outstanding_us = p.prefill_us.saturating_add(p.inflight_us);
        let high = sustained(
            &mut self.high,
            now,
            waiting && backlog_us / 1000 >= e.min_prefill_backlog_ms,
            cfg.sustain_ms,
        );
        let low = sustained(
            &mut self.low,
            now,
            !waiting && outstanding_us <= e.idle_backlog_ms.saturating_mul(1000),
            e.idle_hold_ms,
        );
        // Sample every tier even while a more preferred donor passes.
        for name in &e.protect_order {
            let tier = TierId::new(name);
            let (n, a) = p
                .tiers
                .get(&tier)
                .map(|l| (l.serving, l.occupied))
                .unwrap_or_default();
            if planner
                .config
                .group(name)
                .and_then(|g| g.decode.pd_lend_below_batch)
                .is_some_and(|limit| n > 0 && a < n * u64::from(limit))
            {
                self.below.entry(tier).or_insert(now);
            } else {
                self.below.remove(&tier);
            }
        }
        self.wakeup = self
            .high
            .into_iter()
            .chain(self.below.values().copied())
            .filter_map(|t| t.checked_add(Duration::from_millis(cfg.sustain_ms)))
            .chain(
                self.low
                    .and_then(|t| t.checked_add(Duration::from_millis(e.idle_hold_ms))),
            )
            .chain(
                self.residence
                    .values()
                    .filter_map(|at| at.checked_add(Duration::from_millis(e.min_loan_ms))),
            )
            .chain(
                self.returned
                    .and_then(|at| at.checked_add(Duration::from_millis(e.return_cooldown_ms))),
            )
            .filter(|t| *t > now)
            .min();
        let mut veto = Vec::new();
        let sample = Sample {
            planner,
            workers,
            p,
            caps,
            window,
            now,
            high,
            low,
        };
        let decision = self.choose(sample, &mut veto);
        let status = &mut self.status;
        let reason = decision.as_ref().map_or("hold", |d| d.reason);
        let candidate = decision.as_ref().map(|d| d.cmd.replica_id);
        let slot = decision
            .as_ref()
            .and_then(|d| d.slot)
            .or_else(|| self.issued.as_ref().and_then(|i| i.slot));
        if keel_observability::enabled()
            && (status.last_elastic_decision != reason
                || status.candidate != candidate
                || status.projected_slot != slot
                || status.veto_reasons != veto)
        {
            let drain = candidate
                .and_then(|id| window.drain.get(&id))
                .copied()
                .unwrap_or_default();
            keel_observability::Event::new("qos", "qos.elastic")
                .label("mode", cfg.elastic_mode().as_str())
                .label("reason", reason)
                .num("replica", candidate.map_or(0, |id| id.0.into()))
                .num("reserved_seqs", drain.reserved.into())
                .num("role_holders", drain.holders.into())
                .num("release_candidates", drain.releasable.into())
                .num("longest_bound_rows", drain.longest_bound_rows.into())
                .num("prefill_us", p.prefill_us)
                .num("inflight_us", p.inflight_us)
                .num("excess_us", p.excess_us)
                .text("veto", &veto.join(","))
                .emit();
        }
        status.veto_reasons = veto;
        reason.clone_into(&mut status.last_elastic_decision);
        status.candidate = candidate;
        status.projected_slot = slot;
        if cfg.elastic_mode() != ElasticMode::Enforce {
            return None;
        }
        let decision = decision?;
        status.pending = candidate;
        let w = workers.iter().find(|w| w.id == decision.cmd.replica_id)?;
        self.issued = Some(Issued {
            cmd: decision.cmd.clone(),
            slot,
            home_role: w.home_role,
            home_tier: w.home_tier.clone(),
        });
        Some(Proposal {
            cmd: decision.cmd,
            reason,
            missing: false,
            delay_ms: 0,
        })
    }

    fn choose(&self, sample: Sample<'_>, veto: &mut Vec<String>) -> Option<Decision> {
        let Sample {
            planner,
            workers,
            p,
            caps,
            window,
            now,
            high,
            low,
        } = sample;
        let cfg = &planner.config.rebalance;
        let e = &cfg.elastic;
        let loans = &self.status.loans;
        let slots = &self.status.occupied_slots;
        let missing_vision = p.vision && p.vision_replicas == 0;
        let recovery = p.prefill_replicas < cfg.min_prefill_replicas || missing_vision;
        let needs_vision = missing_vision
            || (!recovery && (p.vision || p.excess_vision) && !(p.text || p.excess_text));
        let mature = |l: &ElasticLoanStatus| {
            self.residence
                .get(&l.replica)
                .is_some_and(|&at| elapsed(at, now) >= e.min_loan_ms)
        };
        let cooling = self
            .returned
            .is_some_and(|at| elapsed(at, now) < e.return_cooldown_ms);
        let allowed = |w: &Worker, tier: Option<&TierId>| {
            !w.tier_locked && w.allows(tier) && planner.planning.priority(w, tier).is_some()
        };
        let decision = |w: &Worker, target: Option<TierId>, reason, slot| {
            let mut cmd = planner.command(w, target);
            cmd.restart = false;
            Some(Decision { cmd, reason, slot })
        };
        if window.pd == Gate::Pending {
            veto.push("transition_pending".into());
            return None;
        }
        let borrowed = loans
            .iter()
            .filter(|l| l.home_role == ReplicaRole::Decode)
            .count();
        // D pressure can reclaim its own replica even during P pressure,
        // provided the last usable P and Vision routes survive.
        if !recovery && borrowed > 0 {
            let mut returns = Vec::new();
            for loan in loans {
                let Some(home) = &loan.home_tier else {
                    continue;
                };
                let early = p.tiers.get(home).is_some_and(|s| s.deficit() > 0);
                if !(early || low && mature(loan) && window.pd == Gate::Ready) {
                    continue;
                }
                if let Some(w) = workers.iter().find(|w| w.id == loan.replica)
                    && (early || w.prefill_backlog.total_us == 0)
                    && planner.can_spare_p(w, p)
                    && allowed(w, Some(home))
                    && planner
                        .config
                        .group(home.as_str())
                        .is_some_and(|g| planner.capacity(w, g).normal > 0)
                {
                    returns.push(((!early, window.drain_rank(w), w.id), w, home));
                }
            }
            if let Some(((idle, ..), w, home)) = returns.into_iter().min_by_key(|r| r.0) {
                let reason = if idle {
                    "idle_return"
                } else {
                    "donor_pressure"
                };
                return decision(w, Some(home.clone()), reason, None);
            }
        }
        if !recovery && window.pd == Gate::Cooling {
            veto.push("pd_cooldown".into());
            return None;
        }
        if recovery || high {
            // A tier may opt into a zero floor. The pool still needs a live
            // consumer throughout the transition, including during recall.
            if p.tiers.values().map(|s| s.serving).sum::<u64>() <= 1 {
                veto.push("last_serving_decoder".into());
                return None;
            }
            if loans.len() > borrowed {
                let mut recalls = Vec::new();
                for loan in loans.iter().filter(|l| l.home_role == ReplicaRole::Prefill) {
                    if !recovery && !mature(loan) {
                        veto.push("min_loan_ms".into());
                        continue;
                    }
                    let Some(w) = workers.iter().find(|w| w.id == loan.replica) else {
                        veto.push("recall_unavailable".into());
                        continue;
                    };
                    if !w.can_prefill || !allowed(w, None) || (needs_vision && !w.vision) {
                        veto.push("recall_unavailable".into());
                        continue;
                    }
                    let spare = w.tier.as_ref().is_some_and(|tier| {
                        let Some(g) = planner.config.group(tier.as_str()) else {
                            return false;
                        };
                        p.tiers
                            .get(tier)
                            .zip(caps.get(&w.id))
                            .is_some_and(|(load, cap)| load.can_remove(*cap, g))
                    });
                    if !spare {
                        veto.push("recall_decode_floor_or_capacity".into());
                        continue;
                    }
                    let slot = slots.iter().find_map(|(&i, &id)| (id == w.id).then_some(i));
                    recalls.push(((window.drain_rank(w), Reverse(slot), w.id), w));
                }
                if let Some(((_, Reverse(slot), _), w)) = recalls.into_iter().min_by_key(|r| r.0) {
                    let reason = if recovery {
                        "floor_recall"
                    } else {
                        "pressure_recall"
                    };
                    return decision(w, None, reason, slot);
                }
                // An incompatible or unavailable loan cannot restore a lost
                // execution path. Only route recovery may cross loan directions.
                if p.prefill_replicas > 0 && !missing_vision {
                    return None;
                }
            }
            if borrowed >= e.max_decode_to_prefill as usize {
                veto.push("max_decode_to_prefill".into());
                return None;
            }
            if !recovery && cooling {
                veto.push("return_cooldown".into());
                return None;
            }
            for name in e.protect_order.iter().rev() {
                let Some(g) = planner.config.group(name) else {
                    continue;
                };
                let tier = TierId::new(name);
                let Some(source) = p.tiers.get(&tier) else {
                    veto.push(format!("{name}:no_capacity"));
                    continue;
                };
                let n = source.serving;
                let denied = if !g.borrowing.allow_lend || g.decode.pd_lend_below_batch.is_none() {
                    "lending_disabled"
                } else if !self.below.contains_key(&tier) {
                    "mean_threshold"
                } else if elapsed(self.below[&tier], now) < cfg.sustain_ms {
                    "mean_sustain"
                } else if source.replicas <= g.borrowing.min_replicas
                    || n <= u64::from(g.borrowing.min_replicas)
                {
                    "decode_floor"
                } else if source.deficit() > 0 || source.waiting > 0 {
                    "decode_pressure"
                } else {
                    let donor = workers
                        .iter()
                        .filter(|w| {
                            w.role == ReplicaRole::Decode
                                && w.home_role == ReplicaRole::Decode
                                && w.tier.as_ref() == Some(&tier)
                                && w.tier == w.home_tier
                                && w.can_prefill
                                && (!needs_vision || w.vision)
                                && allowed(w, None)
                                && caps
                                    .get(&w.id)
                                    .is_some_and(|cap| cap.normal > 0 && source.can_remove(*cap, g))
                        })
                        .min_by_key(|w| (window.drain_rank(w), w.id));
                    if let Some(w) = donor {
                        let reason = if recovery {
                            "floor_borrow"
                        } else {
                            "pressure_borrow"
                        };
                        return decision(w, None, reason, None);
                    }
                    "no_safe_donor"
                };
                veto.push(format!("{name}:{denied}"));
            }
            if e.protect_order.is_empty() {
                veto.push("no_protected_tiers".into());
            }
        } else if low {
            if borrowed > 0 {
                veto.push("return_residence_or_floor".into());
                return None;
            }
            if cooling || p.prefill_replicas <= cfg.min_prefill_replicas {
                veto.push(
                    if cooling {
                        "return_cooldown"
                    } else {
                        "prefill_floor"
                    }
                    .into(),
                );
                return None;
            }
            for (idx, name) in e.idle_decode_order.iter().enumerate() {
                if slots.contains_key(&idx) {
                    continue;
                }
                let Some(g) = planner.config.group(name) else {
                    continue;
                };
                let tier = TierId::new(name);
                let inbound = p.tiers.get(&tier).map_or(0, |s| s.borrowed);
                if !g.borrowing.accept_idle_prefill
                    || g.borrowing
                        .max_borrowed_replicas
                        .is_some_and(|max| inbound >= max)
                {
                    veto.push(format!("{name}:inbound_disabled_or_full"));
                    continue;
                }
                let nodes = &g.borrowing.overflow_nodes;
                let donor = workers
                    .iter()
                    .filter(|w| {
                        w.role == ReplicaRole::Prefill
                            && w.home_role == ReplicaRole::Prefill
                            && w.prefill_backlog.total_us == 0
                            && planner.can_spare_p(w, p)
                            && allowed(w, Some(&tier))
                            && (nodes.is_empty() || nodes.contains(&w.node))
                            && planner.capacity(w, g).normal > 0
                    })
                    .min_by_key(|w| (window.drain_rank(w), w.id));
                if let Some(w) = donor {
                    return decision(w, Some(tier), "idle_lend", Some(idx));
                }
                veto.push(format!("{name}:no_safe_prefill"));
            }
            if veto.is_empty() {
                veto.push("no_idle_slot".into());
            }
        } else if self.high.is_some() || self.low.is_some() {
            veto.push(
                if self.high.is_some() {
                    "pressure_sustain"
                } else {
                    "idle_hold"
                }
                .into(),
            );
        }
        None
    }
}

struct Sample<'a> {
    planner: &'a QosPlanner,
    workers: &'a [Worker],
    p: &'a Pressure,
    caps: &'a HashMap<ReplicaId, Capacity>,
    window: &'a MoveWindow,
    now: Instant,
    high: bool,
    low: bool,
}

struct Decision {
    cmd: AdminReplicaRoleReq,
    reason: &'static str,
    slot: Option<usize>,
}
