//! Operator loans share the policy and role-generation barrier with automatic moves.
use super::migrate_ops::Offset;
use super::*;
use crate::wire::{AdminReplicaRoleReq, LoanRequest, LoanSpec, ManagementReply};
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Loans {
    entries: BTreeMap<String, Loan>,
    pending: HashMap<ReplicaId, String>,
    recent: VecDeque<String>,
}

struct Loan {
    spec: LoanSpec,
    base: ReplicaRole,
    tier: Option<TierId>,
    incarnation: IncarnationId,
    started: Instant,
    ended: Option<Instant>,
    stage: &'static str,
    incumbents: u32,
}

fn reply(status: u16, body: Value) -> ManagementReply {
    ManagementReply {
        status,
        body: body.to_string(),
    }
}

fn conflict(reason: &str) -> ManagementReply {
    reply(409, json!({"error": reason}))
}

impl<P: RouterPolicy> Router<P> {
    fn loan_status(&self, op: &Loan) -> Value {
        let r = self.cluster.replica(op.spec.replica_id);
        let (moving, parked, importing) = self.movement.counts(op.spec.replica_id);
        let remaining = r.map_or(0, |r| r.load.active_seqs.saturating_add(r.reserved_seqs));
        json!({
            "operation_id": op.spec.operation_id, "request": op.spec,
            "base_role": op.base, "base_tier": op.tier, "stage": op.stage,
            "generation": r.map(|r| r.role_generation), "role": r.map(|r| r.role),
            "incumbents": op.incumbents, "active": remaining,
            "moving": moving, "parked": parked, "importing": importing,
            "blocker": self.role_changes.get(&op.spec.replica_id).map(|c|
                if c.retry_at.is_some() { "role_ack" } else { "lease_fence" }),
            "elapsed_ms": op.ended.unwrap_or_else(Instant::now).duration_since(op.started).as_millis()
        })
    }

    pub(super) fn journal_automatic(&mut self, rid: ReplicaId) {
        let Some(change) = self.role_changes.get(&rid) else {
            return;
        };
        let c = &change.command;
        let Some(r) = self.cluster.replica(rid) else {
            return;
        };
        if let Some((id, op)) = self.loans.entries.iter_mut().find(|(_, op)| {
            op.spec.replica_id == rid
                && op.stage == "active"
                && op.base == c.role
                && op.tier == c.tier
                && op.incarnation == c.incarnation
        }) {
            op.stage = "recalling";
            self.loans.pending.insert(rid, id.clone());
            return;
        }
        if self
            .resources
            .get(&rid)
            .is_some_and(|b| b.base_role == c.role && b.base_tier == c.tier)
        {
            return;
        }
        let id = format!("auto-{}-{}-{}", c.incarnation.0, rid.0, c.generation);
        let spec = LoanSpec {
            operation_id: id.clone(),
            replica_id: rid,
            role: c.role,
            tier: c.tier.clone(),
            expected_generation: r.role_generation,
        };
        self.loans.entries.insert(
            id.clone(),
            Loan {
                spec,
                base: r.role,
                tier: r.tier.clone(),
                incarnation: c.incarnation,
                started: Instant::now(),
                ended: None,
                stage: "evacuating",
                incumbents: r.effective_seqs(),
            },
        );
        self.loans.pending.insert(rid, id);
        obs::count("elastic_automatic_loans_total", 1);
    }

    pub fn handle_loan(&mut self, request: LoanRequest) -> ManagementReply {
        use LoanRequest::*;
        let preview = matches!(&request, Preview(_));
        let spec = match request {
            List => {
                return reply(
                    200,
                    json!({"loans": self.loans.entries.values()
                .map(|op| self.loan_status(op)).collect::<Vec<_>>()}),
                );
            }
            Get(id) => {
                return self
                    .loans
                    .entries
                    .get(&id)
                    .map(|op| reply(200, self.loan_status(op)))
                    .unwrap_or_else(|| reply(404, json!({"error":"unknown loan"})));
            }
            Recall(id) => {
                let Some(op) = self.loans.entries.get(&id) else {
                    return reply(404, json!({"error":"unknown loan"}));
                };
                if matches!(op.stage, "recalling" | "returned") {
                    return reply(200, self.loan_status(op));
                }
                let rid = op.spec.replica_id;
                let Some(r) = self.cluster.replica(rid) else {
                    return conflict("missing donor");
                };
                if op.stage != "active"
                    || Some(r.role_generation) != op.spec.expected_generation.checked_add(1)
                    || r.role != op.spec.role
                    || r.tier != op.spec.tier
                    || self
                        .cluster
                        .node(r.node_id)
                        .is_none_or(|n| n.incarnation != op.incarnation)
                {
                    return conflict("loan is not the current owner");
                }
                let req = AdminReplicaRoleReq {
                    restart: false,
                    replica_id: rid,
                    expected_generation: r.role_generation,
                    role: op.base,
                    tier: op.tier.clone(),
                };
                if let Err(reason) = self.request_role_change(req) {
                    return conflict(&reason);
                }
                self.loans.entries.get_mut(&id).unwrap().stage = "recalling";
                self.loans.pending.insert(rid, id.clone());
                return reply(202, self.loan_status(&self.loans.entries[&id]));
            }
            Submit(spec) | Preview(spec) => spec,
        };
        let id = spec.operation_id.clone();
        if (!preview && id.is_empty())
            || id.len() > 96
            || id == "preview"
            || id.starts_with("auto-")
            || !id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        {
            return reply(400, json!({"error":"invalid operation_id"}));
        }
        if !preview && let Some(op) = self.loans.entries.get(&id) {
            return if op.spec == spec {
                reply(200, self.loan_status(op))
            } else {
                conflict("operation_id already bound")
            };
        }
        let rid = spec.replica_id;
        let Some(r) = self.cluster.replica(rid) else {
            return conflict("unknown replica");
        };
        let req = AdminReplicaRoleReq {
            restart: false,
            replica_id: rid,
            expected_generation: spec.expected_generation,
            role: spec.role,
            tier: spec.tier.clone(),
        };
        let mut vetoes = Vec::new();
        if !matches!(
            (r.role, spec.role),
            (ReplicaRole::Decode, ReplicaRole::Prefill)
                | (ReplicaRole::Prefill, ReplicaRole::Decode)
        ) {
            vetoes.push("loan requires opposite P/D roles".to_owned());
        }
        if self
            .resources
            .get(&rid)
            .is_some_and(|b| b.base_role != r.role || b.base_tier != r.tier)
        {
            vetoes.push("donor is away from its base placement".into());
        }
        if spec.expected_generation.checked_add(2).is_none() {
            vetoes.push("role generation cannot cover recall".into());
        }
        if self
            .loans
            .entries
            .values()
            .any(|op| op.spec.replica_id == rid && op.ended.is_none())
        {
            vetoes.push("outstanding loan".into());
        }
        if let Err(reason) = self.plan_role_change(&req) {
            vetoes.push(reason);
        }
        if let Some(p) = &self.resource_policy
            && let Err(reason) = p.validate_manual_move(&self.resource_view(), &req)
        {
            vetoes.push(reason);
        }
        let floors = self
            .resource_policy
            .as_ref()
            .map_or((0, 0), |p| p.donor_floors(r.tier.as_ref()));
        let incumbents = r.load.active_seqs.saturating_add(r.reserved_seqs);
        let peers = self.cluster.all_replicas().filter(|p| {
            p.id != rid
                && p.healthy
                && !p.is_draining()
                && p.is_transfer_available()
                && self
                    .cluster
                    .node(p.node_id)
                    .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
                && p.role == r.role
                && p.tier == r.tier
                && p.same_handoff_class(r)
        });
        let (load, seats) = peers.fold((u64::from(incumbents), 0u64), |(l, s), p| {
            (
                l + u64::from(p.load.active_seqs) + u64::from(p.reserved_seqs),
                s + u64::from(p.capabilities.max_seqs),
            )
        });
        if seats == 0 {
            vetoes.push("no onward replica".into());
        }
        if preview || !vetoes.is_empty() {
            if !preview {
                obs::count("elastic_loan_veto_total", 1);
            }
            return reply(
                if preview { 200 } else { 409 },
                json!({
                    "donor": rid, "vetoes": vetoes, "target": spec.role,
                    "projected_sequences": load, "remaining_seats": seats,
                    "min_prefill": floors.0, "min_decode": floors.1, "incumbents": incumbents
                }),
            );
        }
        let Some(node) = self.cluster.node(r.node_id) else {
            return conflict("missing donor node");
        };
        let op = Loan {
            spec,
            base: r.role,
            tier: r.tier.clone(),
            incarnation: node.incarnation,
            started: Instant::now(),
            ended: None,
            stage: "evacuating",
            incumbents,
        };
        if let Err(reason) = self.enqueue_role_change(req) {
            return conflict(&reason);
        }
        self.loans.entries.insert(id.clone(), op);
        self.loans.pending.insert(rid, id.clone());
        obs::count("elastic_loan_accepted_total", 1);
        reply(202, self.loan_status(&self.loans.entries[&id]))
    }

    // Reconcile on the matching role ACK, including changes made through
    // the ordinary role API. A missing incarnation cannot owe a future recall.
    pub(super) fn reconcile_loan(&mut self, rid: ReplicaId, removed: bool) {
        let Some(id) = self.loans.pending.remove(&rid).or_else(|| {
            self.loans
                .entries
                .iter()
                .find(|(_, op)| op.spec.replica_id == rid && op.ended.is_none())
                .map(|(id, _)| id.clone())
        }) else {
            return;
        };
        let Some(op) = self.loans.entries.get_mut(&id) else {
            return;
        };
        let current = self.cluster.replica(rid).filter(|r| {
            !removed
                && self
                    .cluster
                    .node(r.node_id)
                    .is_some_and(|n| n.incarnation == op.incarnation)
        });
        op.stage = match current {
            Some(r)
                if op.stage == "active"
                    && self
                        .resources
                        .get(&rid)
                        .is_some_and(|b| b.base_role == r.role && b.base_tier == r.tier)
                    && r.role == op.spec.role
                    && r.tier == op.spec.tier =>
            {
                "adopted"
            }
            Some(r)
                if Some(r.role_generation) == op.spec.expected_generation.checked_add(1)
                    && r.role == op.spec.role
                    && r.tier == op.spec.tier =>
            {
                "active"
            }
            Some(r)
                if Some(r.role_generation) == op.spec.expected_generation.checked_add(2)
                    && r.role == op.base
                    && r.tier == op.tier =>
            {
                "returned"
            }
            _ => "failed",
        };
        if op.stage != "active" {
            op.ended = Some(Instant::now());
            self.loans.recent.push_back(id);
            if self.loans.recent.len() > 128
                && let Some(old) = self.loans.recent.pop_front()
            {
                self.loans.entries.remove(&old);
            }
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct LoanImage {
    spec: LoanSpec,
    base: ReplicaRole,
    tier: Option<TierId>,
    incarnation: IncarnationId,
    started: Offset,
    ended: Option<Offset>,
    stage: String,
    incumbents: u32,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct LoansImage {
    entries: BTreeMap<String, LoanImage>,
    recent: VecDeque<String>,
}

impl Loans {
    pub(super) fn preflight(&self) -> Result<(), String> {
        if !self.pending.is_empty()
            || self.entries.values().any(|loan| match loan.stage {
                "active" => loan.ended.is_some(),
                "returned" | "adopted" | "failed" => loan.ended.is_none(),
                _ => true,
            })
        {
            return Err("unsettled replica loan".into());
        }
        Ok(())
    }

    pub(super) fn migration_image(&self, now: Instant) -> LoansImage {
        let entries = self
            .entries
            .iter()
            .map(|(id, loan)| {
                (
                    id.clone(),
                    LoanImage {
                        spec: loan.spec.clone(),
                        base: loan.base,
                        tier: loan.tier.clone(),
                        incarnation: loan.incarnation,
                        started: Offset::new(loan.started, now),
                        ended: loan.ended.map(|v| Offset::new(v, now)),
                        stage: loan.stage.to_owned(),
                        incumbents: loan.incumbents,
                    },
                )
            })
            .collect();
        LoansImage {
            entries,
            recent: self.recent.clone(),
        }
    }

    pub(super) fn from_image<P: RouterPolicy>(
        image: LoansImage,
        now: Instant,
        router: &Router<P>,
    ) -> Result<Self, String> {
        let mut loans = Self {
            recent: image.recent,
            ..Self::default()
        };
        let mut recent: HashSet<_> = loans.recent.iter().collect();
        let mut active = HashSet::new();
        if recent.len() > 128 || recent.len() != loans.recent.len() {
            return Err("invalid retained loan order".into());
        }
        for (id, row) in image.entries {
            let stage = match row.stage.as_str() {
                "active" => "active",
                "returned" => "returned",
                "adopted" => "adopted",
                "failed" => "failed",
                _ => return Err("invalid loan stage".into()),
            };
            let started = row.started.at(now)?;
            let ended = row.ended.map(|v| v.at(now)).transpose()?;
            if id.is_empty()
                || row.spec.operation_id != id
                || ended.is_some() != recent.remove(&id)
                || ended.is_some_and(|end| end < started)
            {
                return Err("invalid retained loan identity or age".into());
            }
            if stage == "active" {
                let rid = row.spec.replica_id;
                let r = router.cluster.replica(rid).ok_or("missing loan replica")?;
                if !active.insert(rid)
                    || row.spec.expected_generation.checked_add(1) != Some(r.role_generation)
                    || r.role != row.spec.role
                    || r.tier != row.spec.tier
                    || router
                        .cluster
                        .node(r.node_id)
                        .is_none_or(|n| n.incarnation != row.incarnation)
                    || router
                        .resources
                        .get(&rid)
                        .is_none_or(|b| b.base_role != row.base || b.base_tier != row.tier)
                {
                    return Err("loan ownership does not match the current assignment".into());
                }
            }
            loans.entries.insert(
                id,
                Loan {
                    spec: row.spec,
                    base: row.base,
                    tier: row.tier,
                    incarnation: row.incarnation,
                    started,
                    ended,
                    stage,
                    incumbents: row.incumbents,
                },
            );
        }
        if !recent.is_empty() {
            return Err("missing retained loan".into());
        }
        loans.preflight()?;
        Ok(loans)
    }
}
