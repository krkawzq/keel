//! Management state at a stable topology boundary. Restore after membership
//! and live work so replica generations and allocation handles can be checked.
use super::*;
use serde::{Deserialize, Serialize};

const VERSION: u16 = 1;

#[derive(Serialize, Deserialize)]
pub(super) enum Offset {
    Before(Duration),
    After(Duration),
}

impl Offset {
    pub(super) fn new(value: Instant, origin: Instant) -> Self {
        if value <= origin {
            Self::Before(origin - value)
        } else {
            Self::After(value - origin)
        }
    }

    pub(super) fn at(self, origin: Instant) -> Result<Instant, String> {
        match self {
            Self::Before(d) => origin.checked_sub(d),
            Self::After(d) => origin.checked_add(d),
        }
        .ok_or_else(|| "management timestamp out of range".into())
    }
}

#[derive(Serialize, Deserialize)]
struct Image {
    version: u16,
    management: lifecycle::ManagementImage,
    policies: policies::PolicyImage,
    migrations: BTreeMap<NodeId, crate::migration::CompletedMigration>,
    loans: admin::LoansImage,
    fleet: fleet::FleetImage,
    movement: movement::MovementImage,
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn migration_preflight(&self) -> Result<(), String> {
        self.management.preflight()?;
        self.management_policies.migration_image()?;
        self.migrations.migration_preflight()?;
        self.loans.preflight()?;
        self.fleet.preflight()?;
        self.movement.preflight()?;
        if !self.role_changes.is_empty()
            || !self.extent_reservations.is_empty()
            || !self.changed_extents.is_empty()
            || !self.cluster.awaiting_online.is_empty()
            || self.cluster.all_replicas().any(|r| {
                r.pending_role.is_some()
                    || !matches!(
                        r.health_state,
                        crate::wire::ReplicaHealthState::Online { .. }
                    )
            })
            || self.cluster.all_nodes().any(|n| {
                matches!(
                    n.lifecycle,
                    NodeLifecycle::Starting | NodeLifecycle::Draining | NodeLifecycle::Stopping
                )
            })
        {
            return Err("node, replica, role or extent transition pending".into());
        }
        Ok(())
    }

    pub(super) fn export_ops(&self, now: Instant) -> Result<Vec<u8>, String> {
        self.migration_preflight()?;
        let image = Image {
            version: VERSION,
            management: self.management.migration_image(),
            policies: self.management_policies.migration_image()?,
            migrations: self.migrations.completed_image(),
            loans: self.loans.migration_image(now),
            fleet: self.fleet.migration_image(&self.cluster, now)?,
            movement: self.movement.migration_image(),
        };
        postcard::to_stdvec(&image).map_err(|e| format!("management image: {e}"))
    }

    pub(super) fn import_ops(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        self.migration_preflight()?;
        let image: Image =
            postcard::from_bytes(data).map_err(|e| format!("management image: {e}"))?;
        // BTree collections provide canonical order. Compare encoded bytes to
        // reject duplicate keys, trailing data and non-canonical integers.
        if image.version != VERSION
            || postcard::to_stdvec(&image).map_err(|e| e.to_string())? != data
        {
            return Err("incompatible or noncanonical management image".into());
        }
        image
            .management
            .validate(&self.cluster, self.master_epoch())?;
        let migrations = KvMigrationManager::from_completed(image.migrations, now)?;
        let loans = admin::Loans::from_image(image.loans, now, self)?;
        let fleet = fleet::Fleet::from_image(image.fleet, &self.cluster, now)?;
        let movement = movement::Movement::from_image(image.movement, self)?;
        // Do not install any owner until all references and bindings match.
        self.management_policies.restore_image(image.policies)?;
        self.management.restore_image(image.management);
        self.migrations = migrations;
        self.loans = loans;
        self.fleet = fleet;
        self.movement = movement;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
    use crate::router::handoff_tests::{fixtures, register};
    use crate::wire::{LoanRequest, LoanSpec, ManagementReq};

    fn router() -> Router<DefaultRouterPolicy> {
        Router::new(default_policy(), RouterConfig::default())
    }

    #[test]
    fn history_retries_and_successor_cursor_survive_transfer() {
        let mut a = router();
        let mut b = router();
        for r in [&mut a, &mut b] {
            register(r, "worker", ReplicaRole::Hybrid);
        }
        let request = ManagementReq {
            method: "POST".into(),
            path: "/admin/v1/nodes/worker/cordon".into(),
            body: serde_json::json!({"request_id":"op-1", "expected_epoch":a.master_epoch().to_string()}).to_string(),
        };
        let original = a.manage(request.clone());
        assert_eq!(original.status, 202, "{}", original.body);
        let now = Instant::now();
        let data = a.export_ops(now).unwrap();
        let epoch = b.master_epoch();
        b.import_ops(&data, now).unwrap();
        assert_eq!(b.master_epoch(), epoch);
        assert_eq!(b.event_sequence(), 0);
        let events = b.events_since(Some(a.master_epoch()), Some(a.event_sequence()));
        assert!(events.reset && events.events.is_empty());
        let cursor = events.predecessor.unwrap();
        assert_eq!(cursor.epoch, a.master_epoch().to_string());
        assert_eq!(cursor.sequence, a.event_sequence());
        assert_eq!(b.manage(request.clone()).body, original.body);
        assert_eq!(b.event_sequence(), 0);
        let mut changed = request;
        changed.path = "/admin/v1/nodes/worker/resume".into();
        assert_eq!(b.manage(changed).status, 409);
        assert_eq!(b.manage(ManagementReq {
            method: "POST".into(), path: "/admin/v1/nodes/worker/cordon".into(),
            body: serde_json::json!({"request_id":"different","expected_epoch":a.master_epoch().to_string()}).to_string(),
        }).status,409);
        let next = b.submit_command(NodeId(1), NodeCommand::Cordon).unwrap();
        assert_eq!(next, 2);
        assert_eq!(b.operation(next).unwrap().epoch, epoch.to_string());
        assert_eq!(b.operation(1).unwrap().epoch, a.master_epoch().to_string());
    }

    #[test]
    fn stable_loan_can_be_recalled_once_by_its_original_owner() {
        let mut a = router();
        let mut b = router();
        let rid = register(&mut a, "donor", ReplicaRole::Decode);
        register(&mut a, "other", ReplicaRole::Decode);
        let request = LoanRequest::Submit(LoanSpec {
            operation_id: "loan".into(),
            replica_id: rid,
            expected_generation: 0,
            role: ReplicaRole::Prefill,
            tier: None,
        });
        let accepted = a.handle_loan(request.clone());
        assert_eq!(accepted.status, 202, "{}", accepted.body);
        assert!(a.migration_preflight().is_err());
        a.step();
        let ack = a.role_changes[&rid].command.clone();
        a.take_actions();
        a.on_replica_role_applied(&ack);
        let now = Instant::now();
        let data = a.export_ops(now).unwrap();
        std::mem::swap(&mut a.cluster, &mut b.cluster);
        std::mem::swap(&mut a.resources, &mut b.resources);
        std::mem::swap(&mut a.cache, &mut b.cache);
        b.import_ops(&data, now - Duration::from_secs(3)).unwrap();
        let status = b.handle_loan(request);
        assert_eq!(status.status, 200);
        let body: serde_json::Value = serde_json::from_str(&status.body).unwrap();
        assert_eq!(body["stage"], "active");
        assert!(body["elapsed_ms"].as_u64().unwrap() >= 3000);
        let recall = LoanRequest::Recall("loan".into());
        b.migration_frozen = true;
        assert_eq!(b.handle_loan(recall.clone()).status, 409);
        b.migration_frozen = false;
        assert_eq!(b.handle_loan(recall.clone()).status, 202);
        assert_eq!(b.handle_loan(recall.clone()).status, 200);
        b.step();
        let ack = b.role_changes[&rid].command.clone();
        b.take_actions();
        b.on_replica_role_applied(&ack);
        assert_eq!(b.cluster.replica(rid).unwrap().role, ReplicaRole::Decode);
        let result = b.handle_loan(recall);
        assert!(result.body.contains("returned"));
        b.migration_preflight().unwrap();
    }

    #[test]
    fn allocation_ownership_is_checked_before_publishing() {
        let mut a = router();
        let mut b = router();
        let p = register(&mut a, "p", ReplicaRole::Prefill);
        register(&mut a, "d", ReplicaRole::Decode);
        assert!(
            a.submit_job(fixtures::make_job(5, "model", vec![1; 17], vec![17]))
                .accepted
        );
        a.step();
        assert_eq!(a.movement.index[&p].len(), 1);
        let now = Instant::now();
        let data = a.export_ops(now).unwrap();
        std::mem::swap(&mut a.cluster, &mut b.cluster);
        std::mem::swap(&mut a.resources, &mut b.resources);
        std::mem::swap(&mut a.cache, &mut b.cache);
        assert!(b.import_ops(&data, now).is_err());
        assert!(b.movement.index.is_empty());
        std::mem::swap(&mut a.active, &mut b.active);
        let mut invalid = data.clone();
        invalid.push(0);
        assert!(b.import_ops(&invalid, now).is_err());
        assert!(b.movement.index.is_empty());
        b.import_ops(&data, now).unwrap();
        assert_eq!(
            b.movement.index[&p].requests().collect::<Vec<_>>(),
            vec![ReqId(5)]
        );
        b.cancel_job(ReqId(5));
        assert_eq!(b.movement.index[&p].len(), 0);
    }

    #[test]
    fn freeze_and_unsupported_transitions_fail_closed() {
        let mut r = router();
        let id = register(&mut r, "worker", ReplicaRole::Hybrid);
        let node = r.cluster.replica(id).unwrap().node_id;
        r.migration_frozen = true;
        assert!(r.submit_command(node, NodeCommand::Cordon).is_err());
        assert!(
            r.start_kv_migration(node, KvMigrationSpec::default())
                .is_err()
        );
        assert_eq!(r.operations().count(), 0);
        r.migration_frozen = false;
        r.changed_extents.insert(RegionId(1));
        assert!(r.migration_preflight().is_err());
        r.changed_extents.clear();
        r.migration_preflight().unwrap();
        struct Custom;
        impl NodeLifecyclePolicy for Custom {}
        r.set_lifecycle_policy(Custom);
        assert!(r.migration_preflight().is_err());
    }

    #[test]
    fn cancelled_evacuation_keeps_progress_without_restarting() {
        let mut a = router();
        let mut b = router();
        for r in [&mut a, &mut b] {
            register(r, "worker", ReplicaRole::Hybrid);
        }
        let node = NodeId(1);
        let now = Instant::now();
        let started = a.migrations.start_node_migration(
            node,
            KvMigrationSpec::default(),
            &a.cluster,
            &a.cache,
        );
        assert!(started.active);
        assert!(a.export_ops(now).is_err());
        assert!(a.migrations.cancel_node_migration(node));
        let progress = a.kv_migration_progress(node).unwrap();
        b.import_ops(&a.export_ops(now).unwrap(), now).unwrap();
        assert_eq!(b.kv_migration_progress(node).unwrap(), progress);
        assert!(b.migrations.active_node_ids().is_empty());
        assert_eq!(b.migrations.selected(node), a.migrations.selected(node));
    }

    #[test]
    fn policy_bindings_must_match_even_in_an_idle_cluster() {
        use crate::membership::DefaultAdmission;
        let mut a = router();
        let mut b = router();
        a.set_node_admission(DefaultAdmission::new(
            Default::default(),
            ["x".into(), "y".into()],
        ));
        b.set_node_admission(DefaultAdmission::new(Default::default(), ["y".into()]));
        let now = Instant::now();
        let data = a.export_ops(now).unwrap();
        assert!(b.import_ops(&data, now).is_err());
        b.set_node_admission(DefaultAdmission::new(
            Default::default(),
            ["y".into(), "x".into()],
        ));
        b.import_ops(&data, now).unwrap();
    }
}
