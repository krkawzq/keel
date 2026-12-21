use super::*;

impl<P: RouterPolicy> Router<P> {
    pub fn with_cache_migration_policy(
        mut self,
        policy: impl crate::migration::CacheMigrationPolicy + 'static,
    ) -> Self {
        self.migrations.policy = Some(Box::new(policy));
        self
    }

    pub fn validate_migration(
        &self,
        node_id: NodeId,
        spec: &KvMigrationSpec,
    ) -> Result<(), String> {
        self.migrations
            .validate(&self.cluster, &self.cache, node_id, spec)?;
        if self
            .migrations
            .progress(node_id)
            .is_some_and(|p| p.active || p.in_flight_batches != 0)
        {
            return Err("source already has an active migration or pending transfers".into());
        }
        Ok(())
    }

    pub fn preview_migration(
        &self,
        node_id: NodeId,
        spec: &KvMigrationSpec,
    ) -> Result<crate::migration::MigrationPreview, String> {
        self.migrations
            .preview(&self.cluster, &self.cache, node_id, spec)
    }

    /// An independent evacuation holds its source regions read-only while
    /// scanning. A node-wide cordon or drain takes precedence over restoration.
    pub(super) fn set_migration_cordon(&mut self, node_id: NodeId, draining: bool) {
        if !self
            .cluster
            .node(node_id)
            .is_some_and(|n| n.lifecycle == NodeLifecycle::Active)
        {
            return;
        }
        let mut affected = HashSet::new();
        for rid in self.migrations.selected(node_id) {
            if let Some(meta) = self.cluster.region_mut(rid) {
                meta.draining = draining;
            }
            let _ = self.cache.set_region_draining(rid, draining);
            if let Some(domain) = self.cache.region_domain(rid) {
                affected.insert(domain.clone());
            }
        }
        for domain in affected {
            self.rechain_domain(&domain);
        }
    }

    /// Start an independent prefix migration from the selected source regions.
    pub fn start_kv_migration(
        &mut self,
        node_id: NodeId,
        spec: KvMigrationSpec,
    ) -> Result<KvMigrationProgress, String> {
        let id = self.submit_command(node_id, NodeCommand::Migrate(spec))?;
        self.operation(id)
            .and_then(|op| op.kv_migration.clone())
            .ok_or_else(|| "missing migration progress".into())
    }

    pub(super) fn begin_migration(
        &mut self,
        node_id: NodeId,
        spec: KvMigrationSpec,
    ) -> Result<KvMigrationProgress, String> {
        let Some(node) = self.cluster.node(node_id) else {
            return Err(format!("unknown node {node_id:?}"));
        };
        if self.cluster.frozen.contains(&node_id)
            || !matches!(
                node.lifecycle,
                NodeLifecycle::Active | NodeLifecycle::Paused | NodeLifecycle::Cordoned
            )
        {
            return Err(format!(
                "cannot migrate KV on node {node_id:?} in lifecycle {:?}",
                node.lifecycle
            ));
        }
        self.validate_migration(node_id, &spec)?;
        self.migrations
            .start_node_migration(node_id, spec, &self.cluster, &self.cache);
        self.set_migration_cordon(node_id, true);
        self.drive_migrations();
        Ok(self.migrations.progress(node_id).unwrap_or_default())
    }

    /// Stop scheduling and release the standalone evacuation cordon.
    pub fn cancel_kv_migration(&mut self, node_id: NodeId) -> bool {
        self.standalone_migration(node_id)
            .is_some_and(|id| self.cancel_operation(id).is_ok())
    }

    pub(super) fn stop_migration(&mut self, node_id: NodeId) -> bool {
        let cancelled = self.migrations.cancel_node_migration(node_id);
        if cancelled {
            self.set_migration_cordon(node_id, false);
        }
        cancelled
    }

    pub fn kv_migration_progress(&self, node_id: NodeId) -> Option<KvMigrationProgress> {
        self.migrations.progress(node_id)
    }

    pub(super) fn drive_migrations(&mut self) {
        let node_ids = self.migrations.active_node_ids();
        for node_id in node_ids {
            for _attempt in 0..4 {
                let has_active = self.node_has_active_requests(node_id);
                let out =
                    self.migrations
                        .step_node(node_id, has_active, &self.cluster, &mut self.cache);
                for batch in out.batches {
                    let (region_exports, peer_addrs) =
                        self.collect_missing_exports(batch.exec_node, &batch.copies);
                    self.actions.push(RouterAction::ReclaimMove {
                        node_id: batch.exec_node,
                        cmd: ReclaimMoveCmd {
                            ticket: batch.ticket,
                            copies: batch.copies,
                            region_exports,
                            peer_addrs,
                        },
                    });
                }
                if out.blocked_reclaim.is_empty() {
                    break;
                }
                let mut freed_sync = false;
                for (plan, bytes) in out.blocked_reclaim {
                    let reclaim_out =
                        self.drive_reclaim_chain_inner(plan, 0, &mut HashSet::new(), bytes);
                    if reclaim_out.freed > 0 {
                        freed_sync = true;
                    }
                }
                if !freed_sync {
                    break;
                }
            }
            if self.migrations.is_completed_or_absent(node_id) {
                self.set_migration_cordon(node_id, false);
            }
        }
    }
}
