//! Translate templates and inventory into one complete node assignment.
use super::*;
use keel_router::{
    AssignedPreprocessSpec, AssignedReplicaSpec, AssignedStorageSpec, ClusterState, NodeAssigner,
    NodeAssignment, NodeLifecycle, NodeState, ReplicaRole, TierId,
};
// ---------------------------------------------------------------------------
// Assignment Wire JSON Payloads (shared between TemplateAssigner<D> & WorkloadFactory)
// ---------------------------------------------------------------------------

/// Model-level configuration carried inside `NodeAssignment::model_config_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "")]
pub struct AssignedModelConfig<D: Profile> {
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    pub page_tokens: u32,
    #[serde(flatten)]
    pub backend: D::ModelOptions,
    pub startup_timeout_secs: u64,
    #[serde(default, deserialize_with = "deserialize_idle_gpu_utilization")]
    pub idle_gpu_utilization: Option<f64>,
    pub dry_run: bool,
    pub mock: bool,
    pub media_buffer_bytes: usize,
    pub media_fetch_timeout_ms: u64,
    pub media_url_text_fallback: bool,
    pub media_max_images: Option<usize>,
    pub media_max_bytes: Option<usize>,
    pub chunk_fetch_timeout_ms: u64,
}

impl<D: Profile> Default for AssignedModelConfig<D> {
    fn default() -> Self {
        Self {
            model_id: D::MODEL_ID.into(),
            model_path: None,
            page_tokens: D::PAGE_TOKENS,
            backend: Default::default(),
            startup_timeout_secs: 600,
            idle_gpu_utilization: None,
            dry_run: false,
            mock: false,
            media_buffer_bytes: 16 << 20,
            media_fetch_timeout_ms: 15_000,
            media_url_text_fallback: false,
            media_max_images: None,
            media_max_bytes: None,
            chunk_fetch_timeout_ms: 50,
        }
    }
}

/// Per-replica configuration carried inside `AssignedReplicaSpec::extra_config_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "")]
pub struct AssignedReplicaExtra<D: Profile> {
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub available_kv_bytes: Option<u64>,
    pub prefill_available_kv_bytes: Option<u64>,
    pub decode_available_kv_bytes: Option<u64>,
    pub kv_backing: String,
    pub gpu_direct_rdma: bool,
    #[serde(default, deserialize_with = "deserialize_idle_gpu_utilization")]
    pub idle_gpu_utilization: Option<f64>,
    pub no_draft: bool,
    pub spec_width: u16,
    /// Sorted inclusive batch-size bounds and speculative widths. Larger batches use Decode.
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    #[serde(flatten)]
    pub backend: D::ReplicaOptions,
    pub prefill_chunk: u32,
    pub prefill_coalesce_ms: u32,
    pub max_prefill_late_rows: u32,
    pub lookahead: bool,
    pub enable_vision: bool,
    pub vision_batch: VisionBatchConfig,
    pub handoff_slots: u32,
}

impl<D: Profile> Default for AssignedReplicaExtra<D> {
    fn default() -> Self {
        Self::from(&RoleTemplateConfig::<D>::default())
    }
}

impl<D: Profile> From<&RoleTemplateConfig<D>> for AssignedReplicaExtra<D> {
    fn from(tpl: &RoleTemplateConfig<D>) -> Self {
        Self {
            max_seqs: tpl.max_seqs,
            max_batch_tokens: tpl.max_batch_tokens,
            available_kv_bytes: tpl.available_kv_bytes.map(ByteSize::as_u64),
            prefill_available_kv_bytes: tpl.prefill_available_kv_bytes.map(ByteSize::as_u64),
            decode_available_kv_bytes: tpl.decode_available_kv_bytes.map(ByteSize::as_u64),
            kv_backing: tpl.kv_backing.clone(),
            gpu_direct_rdma: tpl.gpu_direct_rdma,
            idle_gpu_utilization: tpl.idle_gpu_utilization,
            no_draft: tpl.no_draft,
            spec_width: tpl.spec_width,
            adaptive_spec_widths: tpl.adaptive_spec_widths.clone(),
            backend: tpl.backend.clone(),
            prefill_chunk: tpl.prefill_chunk,
            prefill_coalesce_ms: tpl.prefill_coalesce_ms,
            max_prefill_late_rows: tpl.max_prefill_late_rows,
            lookahead: tpl.lookahead,
            enable_vision: tpl.enable_vision,
            vision_batch: tpl.vision_batch,
            handoff_slots: tpl.handoff_slots,
        }
    }
}

/// Optional preprocessing settings carried inside `AssignedPreprocessSpec::extra_config_json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssignedPreprocessExtra {
    /// Command arguments stay on the node even when the pool is required.
    pub requires_pool: bool,
    pub admission: keel_gateway::AdmissionConfig,
    pub chunk_cache: ChunkCacheConfig,
    pub chunk_fetch_timeout_ms: u64,
    pub media_fetch_timeout_ms: u64,
    pub media_url_text_fallback: bool,
    pub media_max_images: Option<usize>,
    pub media_max_bytes: Option<usize>,
}

impl From<&MasterGatewayConfig> for AssignedPreprocessExtra {
    fn from(g: &MasterGatewayConfig) -> Self {
        Self {
            requires_pool: false,
            admission: g.admission.clone(),
            chunk_cache: g.chunk_cache,
            chunk_fetch_timeout_ms: g.chunk_fetch_timeout_ms,
            media_fetch_timeout_ms: g.media_fetch_timeout_ms,
            media_url_text_fallback: g.media_url_text_fallback,
            media_max_images: g.media_max_images,
            media_max_bytes: g.media_max_bytes,
        }
    }
}

impl Default for AssignedPreprocessExtra {
    fn default() -> Self {
        Self {
            requires_pool: false,
            admission: Default::default(),
            chunk_cache: Default::default(),
            chunk_fetch_timeout_ms: 50,
            media_fetch_timeout_ms: 15_000,
            media_url_text_fallback: false,
            media_max_images: None,
            media_max_bytes: None,
        }
    }
}

// ---------------------------------------------------------------------------
// TemplateAssigner<D>
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SelectedRoleKind {
    Hybrid,
    Prefill,
    Decode,
    Both,
}

pub(super) fn parse_role_hint_kind(raw: &str) -> Option<SelectedRoleKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "prefill" | "p" => Some(SelectedRoleKind::Prefill),
        "decode" | "d" => Some(SelectedRoleKind::Decode),
        "both" | "pd" => Some(SelectedRoleKind::Both),
        "hybrid" => Some(SelectedRoleKind::Hybrid),
        _ => None,
    }
}

/// Router [`NodeAssigner`] implementation driven by `master.toml` `[model]`, `[gateway]`,
/// and `[roles]` templates.
#[derive(Debug, Clone)]
pub struct TemplateAssigner<D: Profile> {
    pub(super) model: ModelConfig<D>,
    pub(super) gateway: MasterGatewayConfig,
    pub(super) roles: RolesConfig<D>,
    pub(super) components: Vec<groups::Component>,
    prepare_idle_decode: bool,
    requires_pool: bool,
}

type SelectedTemplates<'a, D> = (
    SelectedRoleKind,
    &'a RoleTemplateConfig<D>,
    Option<&'a RoleTemplateConfig<D>>,
);

impl<D: Profile> RolesConfig<D> {
    pub(super) fn kv_budgets(&self, tpl: &RoleTemplateConfig<D>) -> (Option<u64>, Option<u64>) {
        let prefill = self.prefill.as_ref().and_then(|r| r.available_kv_bytes);
        let decode = self.decode.as_ref().and_then(|r| r.available_kv_bytes);
        let base = tpl
            .prefill_available_kv_bytes
            .or(prefill)
            .or(tpl.available_kv_bytes)
            .or(decode);
        let total = tpl
            .decode_available_kv_bytes
            .or(decode)
            .or(tpl.available_kv_bytes)
            .or(prefill);
        (
            base.or(total).map(ByteSize::as_u64),
            total.or(base).map(ByteSize::as_u64),
        )
    }
}

impl<D: Profile> TemplateAssigner<D> {
    pub fn new(model: ModelConfig<D>, gateway: MasterGatewayConfig, roles: RolesConfig<D>) -> Self {
        Self {
            model,
            gateway,
            components: roles.components(),
            prepare_idle_decode: false,
            requires_pool: false,
            roles,
        }
    }

    pub fn from_master_config(cfg: &MasterConfig<D>) -> Self {
        let mut assigner = Self::new(cfg.model.clone(), cfg.gateway.clone(), cfg.roles.clone());
        assigner.requires_pool = cfg.requires_compiled_constraints();
        let rb = &cfg.router.qos.scheduling.rebalance;
        assigner.prepare_idle_decode = rb.elastic_mode() != keel_qos::ElasticMode::Off
            && !rb.elastic.idle_decode_order.is_empty();
        assigner
    }

    // The engine negotiates speculative modes and captures graphs at bind time.
    // A hot transition keeps that same session and its advertised schedule.
    pub(crate) fn assignment_extra(
        &self,
        role: ReplicaRole,
        tpl: &RoleTemplateConfig<D>,
    ) -> AssignedReplicaExtra<D> {
        let mut extra = AssignedReplicaExtra::from(tpl);
        let (base, total) = self.roles.kv_budgets(tpl);
        // Equal limits use the ordinary fixed pool, which reads the common cap.
        if base == total
            && (tpl.prefill_available_kv_bytes.is_some() || tpl.decode_available_kv_bytes.is_some())
        {
            extra.available_kv_bytes = base;
        }
        extra.prefill_available_kv_bytes = base;
        extra.decode_available_kv_bytes = total;
        if self.prepare_idle_decode
            && role == ReplicaRole::Prefill
            && !extra.no_draft
            && extra.spec_width == 0
            && extra.adaptive_spec_widths.is_empty()
            && let Some(decode) = self.roles.decode.as_ref().filter(|d| !d.no_draft)
        {
            let limit = extra
                .max_batch_tokens
                .saturating_sub(1)
                .min(u16::MAX.into()) as u16;
            extra.spec_width = decode.spec_width.min(limit);
            for &(bound, width) in &decode.adaptive_spec_widths {
                let bound = bound.min(extra.max_seqs as usize);
                extra.adaptive_spec_widths.push((bound, width.min(limit)));
                if bound == extra.max_seqs as usize {
                    break;
                }
            }
        }
        extra
    }

    fn count_cluster_replicas(
        &self,
        exclude_node: keel_router::NodeId,
        cluster: &ClusterState,
    ) -> (usize, usize) {
        let mut prefill = 0usize;
        let mut decode = 0usize;
        for node in cluster.all_nodes() {
            if node.id == exclude_node {
                continue;
            }
            if matches!(
                node.lifecycle,
                NodeLifecycle::Failed | NodeLifecycle::Stopped | NodeLifecycle::Deregistered
            ) {
                continue;
            }
            if !node.replica_ids.is_empty() {
                for &rid in &node.replica_ids {
                    if let Some(rep) = cluster.replica(rid)
                        && rep.healthy
                        && !rep.is_draining()
                    {
                        prefill += usize::from(rep.role.can_prefill());
                        decode += usize::from(rep.role.can_decode());
                    }
                }
            } else if node.lifecycle == NodeLifecycle::Starting
                && let Some(ref assign) = node.assignment
            {
                // Account for nodes still loading weights so simultaneous NODE_HELLO arrivals
                // auto-balance cleanly across Prefill and Decode.
                for rep in assign
                    .replicas
                    .iter()
                    .filter(|r| r.execution.is_coordinator())
                {
                    prefill += usize::from(rep.role.can_prefill());
                    decode += usize::from(rep.role.can_decode());
                }
            }
        }
        (prefill, decode)
    }

    fn choose_auto_role(
        &self,
        node: &NodeState,
        cluster: &ClusterState,
    ) -> Option<SelectedRoleKind> {
        if self.roles.prefill.is_none() && self.roles.decode.is_none() {
            return self.roles.hybrid.as_ref().map(|_| SelectedRoleKind::Hybrid);
        }
        let (prefill_count, decode_count) = self.count_cluster_replicas(node.id, cluster);
        let gpu_count = node.inventory.as_ref().map_or(0, |inv| inv.gpus.len());
        let requires_gpu =
            !self.model.mock && !self.model.dry_run && D::uses_cuda(&self.model.backend);
        let mut choices = [
            (SelectedRoleKind::Decode, self.roles.decode.as_ref()),
            (SelectedRoleKind::Prefill, self.roles.prefill.as_ref()),
        ];
        if prefill_count < decode_count {
            choices.reverse();
        }
        choices.into_iter().find_map(|(role, template)| {
            let tpl = template?;
            let width = local_width(&tpl.parallelism, tpl.replicas_per_node).ok()?;
            (!requires_gpu || width as usize * tpl.replicas_per_node as usize <= gpu_count)
                .then_some(role)
        })
    }

    fn resolve_templates(
        &self,
        node: &NodeState,
        cluster: &ClusterState,
    ) -> Option<SelectedTemplates<'_, D>> {
        // 1. Exact node-name override takes highest priority.
        if let Some(override_tpl) = self.roles.nodes.get(&node.name) {
            let kind = override_tpl
                .role
                .as_deref()
                .and_then(parse_role_hint_kind)
                .or_else(|| node.role_hint.as_deref().and_then(parse_role_hint_kind))
                .or_else(|| {
                    node.labels
                        .get("role")
                        .and_then(|v| parse_role_hint_kind(v))
                })
                .or_else(|| self.choose_auto_role(node, cluster))
                .unwrap_or(SelectedRoleKind::Prefill);
            return Some((kind, override_tpl, None));
        }

        // 2. Explicit role_hint -> 3. labels["role"] -> 4. auto-balance.
        let kind = node
            .role_hint
            .as_deref()
            .and_then(parse_role_hint_kind)
            .or_else(|| {
                node.labels
                    .get("role")
                    .and_then(|v| parse_role_hint_kind(v))
            })
            .or_else(|| self.choose_auto_role(node, cluster))?;

        match kind {
            SelectedRoleKind::Hybrid => self.roles.hybrid.as_ref().map(|t| (kind, t, None)),
            SelectedRoleKind::Prefill => self
                .roles
                .prefill
                .as_ref()
                .map(|t| (SelectedRoleKind::Prefill, t, None)),
            SelectedRoleKind::Decode => self
                .roles
                .decode
                .as_ref()
                .map(|t| (SelectedRoleKind::Decode, t, None)),
            SelectedRoleKind::Both => {
                match (self.roles.prefill.as_ref(), self.roles.decode.as_ref()) {
                    (Some(p), Some(d)) => Some((SelectedRoleKind::Both, p, Some(d))),
                    (Some(p), None) => Some((SelectedRoleKind::Prefill, p, None)),
                    (None, Some(d)) => Some((SelectedRoleKind::Decode, d, None)),
                    (None, None) => None,
                }
            }
        }
    }
}

impl<D: Profile> NodeAssigner for TemplateAssigner<D> {
    fn role_extra_config(&self, node: &NodeState, role: ReplicaRole) -> Option<String> {
        let (expected_kind, default_tpl) = match role {
            ReplicaRole::Prefill => (SelectedRoleKind::Prefill, self.roles.prefill.as_ref()),
            ReplicaRole::Decode => (SelectedRoleKind::Decode, self.roles.decode.as_ref()),
            ReplicaRole::Hybrid => (SelectedRoleKind::Hybrid, self.roles.hybrid.as_ref()),
        };
        let tpl = self
            .roles
            .nodes
            .get(&node.name)
            .filter(|override_tpl| {
                match override_tpl.role.as_deref().and_then(parse_role_hint_kind) {
                    Some(SelectedRoleKind::Both) => role != ReplicaRole::Hybrid,
                    Some(kind) => kind == expected_kind,
                    // An unlabelled override follows the role(s) resolved at assignment,
                    // including auto placement before the cluster balance changed.
                    None => node.assignment.as_ref().map_or_else(
                        || {
                            let hint = node
                                .role_hint
                                .as_deref()
                                .and_then(parse_role_hint_kind)
                                .or_else(|| {
                                    node.labels
                                        .get("role")
                                        .and_then(|h| parse_role_hint_kind(h))
                                });
                            hint == Some(expected_kind)
                                || (hint == Some(SelectedRoleKind::Both)
                                    && role != ReplicaRole::Hybrid)
                        },
                        |a| a.replicas.iter().any(|rep| rep.role == role),
                    ),
                }
            })
            .or(default_tpl)?;
        // Role switches carry only the target extra. Resolve inheritance
        // against this revision, including a cleared model default, before
        // the node applies its hardware override.
        let mut extra = self.assignment_extra(role, tpl);
        extra.idle_gpu_utilization = Some(
            tpl.idle_gpu_utilization
                .or(self.model.idle_gpu_utilization)
                .unwrap_or(0.0),
        );
        serde_json::to_string(&extra).ok()
    }

    fn plan_assignments(
        &mut self,
        node: &NodeState,
        cluster: &ClusterState,
        eligible: &dyn Fn(&NodeState) -> bool,
    ) -> Result<Vec<(keel_router::NodeId, NodeAssignment)>, String> {
        if let Some(batch) = self.match_groups(node, cluster, eligible)? {
            return Ok(batch);
        }
        Ok(self
            .single(node, cluster)
            .map(|a| (node.id, a))
            .into_iter()
            .collect())
    }

    fn plan_node_assignment(
        &mut self,
        node: &NodeState,
        cluster: &ClusterState,
    ) -> Option<NodeAssignment> {
        let mut assignments = self
            .plan_assignments(node, cluster, &NodeState::can_change_assignment)
            .ok()?;
        if assignments.len() != 1 {
            return None;
        }
        assignments.pop().map(|(_, a)| a)
    }
}

impl<D: Profile> TemplateAssigner<D> {
    fn single(&mut self, node: &NodeState, cluster: &ClusterState) -> Option<NodeAssignment> {
        let (kind, primary, secondary) = self.resolve_templates(node, cluster)?;
        let gpu_ids: Vec<String> = node
            .inventory
            .as_ref()
            .map(|inv| inv.gpus.iter().map(|g| g.device_id.clone()).collect())
            .unwrap_or_default();
        let ignore_gpus =
            self.model.mock || self.model.dry_run || !D::uses_cuda(&self.model.backend);
        if !ignore_gpus
            && keel_node::devices::validate_gpu_groups(&gpu_ids, std::iter::empty()).is_err()
        {
            return None;
        }
        let mut devices = gpu_ids.as_slice();
        let mut replicas = Vec::new();
        let mut append = |role: ReplicaRole, tpl: &RoleTemplateConfig<D>| -> Option<()> {
            let capture = [tpl.host_local_frontier_bytes, tpl.host_pool_frontier_bytes]
                .into_iter()
                .flatten()
                .any(|b| b.as_u64() > 0);
            if role.reserves_handoff_per_sequence(capture) && tpl.handoff_slots < tpl.max_seqs {
                return None;
            }
            let tier = role.can_decode().then(|| {
                TierId::new(if tpl.tier.is_empty() {
                    self.gateway.default_tier.clone()
                } else {
                    tpl.tier.clone()
                })
            });
            let prefix = match role {
                ReplicaRole::Prefill => "p",
                ReplicaRole::Decode => "d",
                ReplicaRole::Hybrid => "h",
            };
            let extra = serde_json::to_string(&self.assignment_extra(role, tpl)).ok()?;
            let width = local_width(&tpl.parallelism, tpl.replicas_per_node).ok()?;
            if tpl.parallelism.validate().is_err() {
                return None;
            }
            for index in 0..tpl.replicas_per_node {
                let cuda_devices = if ignore_gpus {
                    Vec::new()
                } else {
                    let (group, rest) = devices.split_at_checked(width as usize)?;
                    devices = rest;
                    group.to_vec()
                };
                let ep_name = format!("{prefix}{index}");
                let mut execution = keel_router::MemberAssignment::local(width, cuda_devices);
                let group = &mut execution.group;
                group.name = format!("{}/{}", node.name, ep_name);
                group.epoch = node.assignment_generation.checked_add(1)?;
                group.parallelism = tpl.parallelism.clone();
                group.members[0].node = node.id;
                group.members[0].incarnation = node.incarnation;
                group.validate().ok()?;
                replicas.push(AssignedReplicaSpec {
                    role,
                    tier: tier.as_ref().map(|fallback| {
                        tpl.replica_tiers
                            .get(index as usize)
                            .map(TierId::new)
                            .unwrap_or_else(|| fallback.clone())
                    }),
                    execution,
                    ep_name,
                    extra_config_json: extra.clone(),
                });
            }
            Some(())
        };
        match kind {
            SelectedRoleKind::Prefill => append(ReplicaRole::Prefill, primary)?,
            SelectedRoleKind::Decode => append(ReplicaRole::Decode, primary)?,
            SelectedRoleKind::Hybrid => append(ReplicaRole::Hybrid, primary)?,
            SelectedRoleKind::Both => {
                append(ReplicaRole::Prefill, primary)?;
                append(ReplicaRole::Decode, secondary.unwrap_or(primary))?;
            }
        }

        let mut templates = vec![primary];
        templates.extend(secondary);
        self.assemble(node, replicas, &templates)
    }

    pub(super) fn assemble(
        &self,
        node: &NodeState,
        replicas: Vec<AssignedReplicaSpec>,
        templates: &[&RoleTemplateConfig<D>],
    ) -> Option<NodeAssignment> {
        let primary = *templates.first()?;
        let attach_storages = templates.iter().any(|s| s.attach_storages);
        let storages: Vec<AssignedStorageSpec> = if attach_storages {
            node.inventory
                .as_ref()
                .map(|inv| {
                    inv.storage_volumes
                        .iter()
                        .map(|v| AssignedStorageSpec {
                            path: v.path.clone(),
                            priority: v.priority,
                            scope: v.scope,
                            max_bytes: v.max_bytes,
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let host_local_slots = templates.iter().map(|s| s.host_local_slots).max()?;
        let host_local_bytes = templates
            .iter()
            .filter_map(|s| s.host_local_bytes)
            .max()
            .unwrap_or_default()
            .as_u64();
        let host_pool_slots = templates.iter().map(|s| s.host_pool_slots).max()?;
        let host_pool_bytes = templates
            .iter()
            .filter_map(|s| s.host_pool_bytes)
            .max()
            .unwrap_or_default()
            .as_u64();
        if (host_local_slots > 0 && host_local_bytes > 0)
            || (host_pool_slots > 0 && host_pool_bytes > 0)
        {
            return None;
        }
        let merged_frontier = templates
            .iter()
            .map(|s| {
                keel_node::FrontierBudgetConfig::new(
                    s.host_local_frontier_bytes.map_or(0, ByteSize::as_u64),
                    s.host_pool_frontier_bytes.map_or(0, ByteSize::as_u64),
                )
            })
            .reduce(|a, b| a.merge_colocated(b))?;
        let handoff_staging_slots = templates.iter().map(|s| s.handoff_staging_slots).max()?;
        let preprocess = if let Some(pp_tpl) = templates.iter().find(|s| s.with_preprocess)
            && node
                .inventory
                .as_ref()
                .is_none_or(|inv| inv.has_preprocess_cap)
        {
            let pp_extra = AssignedPreprocessExtra {
                requires_pool: self.requires_pool,
                ..AssignedPreprocessExtra::from(&self.gateway)
            };
            Some(AssignedPreprocessSpec {
                ep_name: self.gateway.preprocess_ep.clone(),
                chunk_cache_bytes: pp_tpl.chunk_cache_bytes.as_u64(),
                stash_bytes: pp_tpl.stash_bytes.as_u64(),
                extra_config_json: serde_json::to_string(&pp_extra).ok()?,
            })
        } else {
            None
        };

        let model_cfg = AssignedModelConfig::<D> {
            model_id: self.model.model_id.clone(),
            model_path: self.model.model_path.clone(),
            page_tokens: self.model.page_tokens,
            backend: self.model.backend.clone(),
            startup_timeout_secs: self.model.startup_timeout_secs,
            idle_gpu_utilization: self.model.idle_gpu_utilization,
            dry_run: self.model.dry_run,
            mock: self.model.mock,
            media_buffer_bytes: self
                .gateway
                .media_buffer_bytes
                .as_usize()
                .unwrap_or(16 << 20),
            media_fetch_timeout_ms: self.gateway.media_fetch_timeout_ms,
            media_url_text_fallback: self.gateway.media_url_text_fallback,
            media_max_images: self.gateway.media_max_images,
            media_max_bytes: self.gateway.media_max_bytes,
            chunk_fetch_timeout_ms: self.gateway.chunk_fetch_timeout_ms,
        };

        Some(NodeAssignment {
            max_outbound_pending_frames: Some(primary.max_outbound_pending_frames),
            max_outbound_pending_bytes: Some(primary.max_outbound_pending_bytes.as_usize().ok()?),
            generation: node.assignment_generation.checked_add(1)?,
            replicas,
            host_local_slots,
            host_local_bytes,
            host_pool_slots,
            host_pool_bytes,
            host_local_frontier_bytes: merged_frontier.host_local_frontier_bytes,
            host_pool_frontier_bytes: merged_frontier.host_pool_frontier_bytes,
            handoff_staging_slots,
            storages,
            preprocess,
            model_config_json: serde_json::to_string(&model_cfg).ok()?,
        })
    }
}

pub(super) fn local_width(
    parallelism: &keel_router::Parallelism,
    count: u32,
) -> Result<u32, String> {
    let width = parallelism
        .tp
        .checked_mul(parallelism.pp)
        .ok_or("TP x PP overflow")?;
    if !matches!(width.checked_mul(count), Some(1..=65536)) || parallelism.dcp > width {
        return Err("invalid rank count for local parallelism".into());
    }
    Ok(width)
}
