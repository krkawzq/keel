use super::*;

impl<P: RouterPolicy> Router<P> {
    // Startup and temporary loss of a cache controller do not remove a managed
    // worker's obligation to report its frozen inventory before a planned stop.
    pub(super) fn expects_chunks(&self, node: &NodeState) -> bool {
        self.chunks.contains(&node.proc_name)
            || node
                .assignment
                .as_ref()
                .and_then(|a| a.preprocess.as_ref())
                .is_some_and(|p| p.chunk_cache_bytes != 0)
    }

    /// Cordons `node_id` from all new Preprocess, Prefill, Decode, and KV cache allocations while
    /// preserving existing cached reads and in-flight requests.
    pub(super) fn apply_cordon(&mut self, node_id: NodeId) -> Result<(), String> {
        let Some(node) = self.cluster.node(node_id) else {
            return Err(format!("unknown node {node_id:?}"));
        };
        match node.lifecycle {
            NodeLifecycle::Active | NodeLifecycle::Cordoned | NodeLifecycle::Draining => {}
            other => {
                return Err(format!(
                    "cannot cordon node {node_id:?} in lifecycle {other:?}"
                ));
            }
        }
        let next_lifecycle = if node.lifecycle == NodeLifecycle::Draining {
            NodeLifecycle::Draining
        } else {
            NodeLifecycle::Cordoned
        };
        self.apply_node_cordon_flags(node_id, next_lifecycle);
        Ok(())
    }

    pub(super) fn apply_node_cordon_flags(&mut self, node_id: NodeId, lifecycle: NodeLifecycle) {
        let mode = if lifecycle == NodeLifecycle::Draining {
            ChunkMode::Draining
        } else {
            ChunkMode::Cordoned
        };
        self.update_admission(node_id, lifecycle, mode);
    }

    pub(super) fn update_admission(
        &mut self,
        node_id: NodeId,
        lifecycle: NodeLifecycle,
        mode: ChunkMode,
    ) {
        self.heartbeat_check = None;
        let Some(node) = self.cluster.node_mut(node_id) else {
            return;
        };
        node.lifecycle = lifecycle;
        self.chunks.mode(&node.proc_name, mode);
        let replicas = node.replica_ids.clone();
        let regions = node.region_ids.clone();
        let closed = lifecycle != NodeLifecycle::Active;
        for rid in replicas {
            if let Some(rep) = self.cluster.replica_mut(rid) {
                rep.admin_draining = closed;
            }
        }
        if let Some(worker) = self.cluster.preprocess_worker_mut(node_id) {
            worker.draining = closed;
        }
        let mut domains = HashSet::new();
        for id in regions {
            if let Some(region) = self.cluster.region_mut(id) {
                region.draining = closed;
            }
            if closed {
                self.cache.cordon_region(id);
            } else {
                let _ = self.cache.set_region_draining(id, false);
            }
            if let Some(domain) = self.cache.region_domain(id) {
                domains.insert(domain.clone());
            }
        }
        for domain in domains {
            self.rechain_domain(&domain);
        }
        self.refresh_execution_groups(node_id);
        let msg = self.drain_message(node_id, closed);
        self.actions
            .push(RouterAction::SetNodeDrain { node_id, msg });
    }

    /// Re-admits a `Cordoned` (or not-yet-stopped `Draining`) node to serve new requests and KV
    /// cache allocations, respecting independent migration holds.
    pub(super) fn apply_resume(&mut self, node_id: NodeId) -> Result<(), String> {
        self.heartbeat_check = None;
        let Some(node) = self.cluster.node(node_id) else {
            return Err(format!("unknown node {node_id:?}"));
        };
        if !matches!(
            node.lifecycle,
            NodeLifecycle::Paused | NodeLifecycle::Cordoned | NodeLifecycle::Draining
        ) {
            return Err(format!(
                "cannot uncordon node {node_id:?} in lifecycle {:?}",
                node.lifecycle
            ));
        }
        self.cluster.frozen.remove(&node_id);
        self.update_admission(node_id, NodeLifecycle::Active, ChunkMode::Active);
        if self.migrations.progress(node_id).is_some_and(|p| p.active) {
            self.set_migration_cordon(node_id, true);
        }
        Ok(())
    }
}
