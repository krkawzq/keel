//! Bind declared execution groups against the inventory available at join.
//! Groups that share a host must enter the same assignment transaction since
//! a node installs one workload at a time.
use super::*;
use keel_router::{
    AssignedReplicaSpec, ClusterState, ExecutionGroup, IncarnationId, MemberAssignment, MemberPlan,
    NodeAssignment, NodeId, NodeLifecycle, NodeState, ReplicaRole, TierId,
};
use std::collections::{HashSet, VecDeque};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound = "")]
pub struct GroupConfig<D: Profile> {
    pub name: String,
    pub members: Vec<MemberConfig>,
    pub template: RoleTemplateConfig<D>,
    pub rendezvous: Option<String>,
    #[serde(default)]
    pub collectives: BTreeMap<String, Vec<u32>>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemberConfig {
    pub node: Option<String>,
    pub labels: BTreeMap<String, String>,
    pub min_cpu_cores: u32,
    pub min_host_memory: ByteSize,
    pub require_rdma: bool,
    pub devices: Vec<String>,
    pub gpus: Option<u32>,
    pub ranks: Vec<u32>,
}

type Batch = Vec<(NodeId, NodeAssignment)>;

impl MemberConfig {
    fn width(&self) -> Result<usize, String> {
        match (self.gpus, self.devices.len()) {
            (Some(n @ 1..=65536), 0) => Ok(n as usize),
            (None, n @ 1..=65536) => Ok(n),
            (None, 0) if !self.ranks.is_empty() => Ok(self.ranks.len()),
            _ => Err("specify one positive gpus count, device list or rank list per member".into()),
        }
    }
    fn matches(&self, node: &NodeState, gpu: bool) -> bool {
        node.inventory.as_ref().is_some_and(|i| {
            i.cpu_cores >= self.min_cpu_cores
                && i.host_mem_bytes >= self.min_host_memory.as_u64()
                && (!self.require_rdma || !i.rdma_nics.is_empty())
                && self
                    .labels
                    .iter()
                    .all(|(k, v)| node.labels.get(k) == Some(v))
                && (!gpu
                    || (self.width().is_ok_and(|w| w <= i.gpus.len())
                        && self
                            .devices
                            .iter()
                            .all(|d| i.gpus.iter().any(|g| &g.device_id == d))))
        })
    }
}

impl<D: Profile> GroupConfig<D> {
    fn role(&self) -> Result<ReplicaRole, String> {
        match self.template.role.as_deref().and_then(parse_role_hint_kind) {
            Some(SelectedRoleKind::Prefill) => Ok(ReplicaRole::Prefill),
            Some(SelectedRoleKind::Decode) => Ok(ReplicaRole::Decode),
            Some(SelectedRoleKind::Hybrid) => Ok(ReplicaRole::Hybrid),
            _ => Err(format!(
                "group {} requires one prefill, decode or hybrid role",
                self.name
            )),
        }
    }

    /// Validate the global rank space even if none of the members has joined.
    fn topology(&self) -> Result<ExecutionGroup, String> {
        let mut next = 0;
        let mut members = Vec::new();
        for (index, spec) in self.members.iter().enumerate() {
            let count = if spec.ranks.is_empty() {
                spec.width()?
            } else {
                spec.ranks.len()
            };
            let end = next + count;
            if end > 65536 {
                return Err("execution group exceeds 65536 ranks".into());
            }
            let ranks = if spec.ranks.is_empty() {
                (next as u32..end as u32).collect()
            } else {
                spec.ranks.clone()
            };
            next = end;
            members.push(MemberPlan {
                node: NodeId(index as u32),
                incarnation: IncarnationId(0),
                devices: spec.devices.clone(),
                ranks,
            });
        }
        let group = ExecutionGroup {
            name: self.name.clone(),
            epoch: 1,
            parallelism: self.template.parallelism.clone(),
            members,
            rendezvous: self.rendezvous.clone(),
            collectives: self.collectives.clone(),
        };
        group.validate()?;
        Ok(group)
    }
}

impl<D: Profile> RolesConfig<D> {
    pub(crate) fn configured_nodes(&self) -> HashSet<&str> {
        self.nodes
            .keys()
            .map(String::as_str)
            .chain(
                self.groups
                    .iter()
                    .flat_map(|g| &g.members)
                    .filter_map(|m| m.node.as_deref()),
            )
            .collect()
    }
    pub(super) fn validate_groups(&self, dynamic: bool) -> Result<(), String> {
        for t in self
            .prefill
            .iter()
            .chain(&self.decode)
            .chain(&self.hybrid)
            .chain(self.nodes.values())
        {
            assignment::local_width(&t.parallelism, t.replicas_per_node)?;
        }
        let mut names = HashSet::new();
        let mut addresses = HashSet::new();
        let mut devices = HashSet::new();
        for g in &self.groups {
            if g.name.trim().is_empty()
                || g.name.trim() != g.name
                || g.name.starts_with("roles.")
                || g.name.contains('/')
                || !names.insert(&g.name)
            {
                return Err(format!(
                    "invalid or duplicate execution group name {:?}",
                    g.name
                ));
            }
            if g.template.replicas_per_node != 1 || !g.template.replica_tiers.is_empty() {
                return Err(format!(
                    "group {} represents a single replica, use tier",
                    g.name
                ));
            }
            if let Some(addr) = &g.rendezvous
                && (addr.trim().is_empty() || addr.trim() != addr || !addresses.insert(addr))
            {
                return Err(format!("invalid or duplicate rendezvous for {}", g.name));
            }
            g.role()?;
            let mut nodes = HashSet::new();
            for m in &g.members {
                m.width()?;
                if m.labels.keys().any(|k| k.trim().is_empty()) {
                    return Err(format!("empty member label for {}", g.name));
                }
                keel_node::devices::validate_gpu_groups(&m.devices, std::iter::empty())?;
                if let Some(n) = &m.node {
                    if n.trim().is_empty()
                        || n.trim() != n
                        || !nodes.insert(n)
                        || self.nodes.contains_key(n)
                    {
                        return Err(format!(
                            "invalid, duplicate or overridden node {n:?} in {}",
                            g.name
                        ));
                    }
                    if m.devices.iter().any(|d| !devices.insert((n, d))) {
                        return Err(format!(
                            "group {} overlaps another allocation on node {n}",
                            g.name
                        ));
                    }
                } else if !dynamic {
                    return Err(format!(
                        "group {} must name all nodes when dynamic joins are disabled",
                        g.name
                    ));
                }
            }
            g.topology().map_err(|e| format!("group {}: {e}", g.name))?;
        }
        Ok(())
    }

    /// A named host can belong to multiple groups. Every unnamed member
    /// requires a distinct free host, outside the explicitly assigned set.
    pub(super) fn components(&self) -> Vec<Component> {
        let mut incidence: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, g) in self.groups.iter().enumerate() {
            for m in &g.members {
                if let Some(n) = m.node.as_deref() {
                    incidence.entry(n).or_default().push(i);
                }
            }
        }
        let mut visited = vec![false; self.groups.len()];
        let mut result = Vec::new();
        for i in 0..self.groups.len() {
            if std::mem::replace(&mut visited[i], true) {
                continue;
            }
            let mut stack = vec![i];
            let mut component = Vec::new();
            while let Some(idx) = stack.pop() {
                component.push(idx);
                for m in &self.groups[idx].members {
                    if let Some(neighbors) =
                        m.node.as_deref().and_then(|name| incidence.remove(name))
                    {
                        for j in neighbors {
                            if !std::mem::replace(&mut visited[j], true) {
                                stack.push(j);
                            }
                        }
                    }
                }
            }
            component.sort_unstable();
            result.push(Component::new(component, self));
        }
        result
    }
}

/// Precompute placement components and member-to-host indices once per
/// configuration. Only inventory and availability change between joins.
#[derive(Debug, Clone)]
pub(super) struct Component {
    groups: Vec<usize>,
    indices: Vec<Vec<usize>>,
    slots: usize,
}
impl Component {
    fn new<D: Profile>(groups: Vec<usize>, roles: &RolesConfig<D>) -> Self {
        let mut named = HashMap::new();
        let mut slots = 0;
        let mut indices = Vec::new();
        for &i in &groups {
            let mut index = Vec::new();
            for member in &roles.groups[i].members {
                let next = member
                    .node
                    .as_deref()
                    .map_or(slots, |n| *named.entry(n).or_insert(slots));
                if next == slots {
                    slots += 1;
                }
                index.push(next);
            }
            indices.push(index);
        }
        Self {
            groups,
            indices,
            slots,
        }
    }

    fn requests<'a, D: Profile>(&self, roles: &'a RolesConfig<D>) -> Vec<Vec<&'a MemberConfig>> {
        let mut slots = vec![Vec::new(); self.slots];
        for (&group, index) in self.groups.iter().zip(&self.indices) {
            for (&slot, member) in index.iter().zip(&roles.groups[group].members) {
                slots[slot].push(member);
            }
        }
        slots
    }
}

/// Augment a matching instead of consuming a scarce constrained host for
/// the first unconstrained member. Use a queue to bound call stack depth.
fn matching(candidates: &[Vec<usize>], nodes: usize) -> Option<Vec<usize>> {
    let mut occupied: Vec<Option<usize>> = vec![None; nodes];
    let mut selected = vec![usize::MAX; candidates.len()];
    for start in 0..candidates.len() {
        let mut queue = VecDeque::from([start]);
        let mut via = vec![None; nodes];
        let mut free = 'search: loop {
            let member = queue.pop_front()?;
            for &i in &candidates[member] {
                if via[i].is_some() {
                    continue;
                }
                via[i] = Some(member);
                match occupied[i] {
                    Some(prev) => queue.push_back(prev),
                    None => break 'search i,
                }
            }
        };
        loop {
            let member = via[free]?;
            occupied[free] = Some(member);
            free = std::mem::replace(&mut selected[member], free);
            if member == start {
                break;
            }
        }
    }
    Some(selected)
}

impl<D: Profile> TemplateAssigner<D> {
    /// Some(empty) lets a matching agent wait for its peers.
    /// None allows this join to use an ordinary per-node template.
    pub(super) fn match_groups(
        &self,
        joined: &NodeState,
        cluster: &ClusterState,
        eligible: &dyn Fn(&NodeState) -> bool,
    ) -> Result<Option<Batch>, String> {
        if self.roles.groups.is_empty() || self.roles.nodes.contains_key(&joined.name) {
            return Ok(None);
        }
        let gpu = !(self.model.mock || self.model.dry_run || !D::uses_cuda(&self.model.backend));
        let reserved = self.roles.configured_nodes();
        let mut claimed = reserved.contains(joined.name.as_str());
        let mut nodes: Vec<_> = cluster
            .all_nodes()
            .filter(|n| n.can_change_assignment() && eligible(n))
            .filter(|n| {
                !gpu || n.inventory.as_ref().is_some_and(|inv| {
                    let ids: Vec<_> = inv.gpus.iter().map(|g| g.device_id.clone()).collect();
                    keel_node::devices::validate_gpu_groups(&ids, std::iter::empty()).is_ok()
                })
            })
            .collect();
        // The first slot accepting the trigger node takes it if free.
        // Augmenting an occupied path cannot leave any matched host free.
        nodes.sort_unstable_by_key(|n| (n.id != joined.id, n.id));
        let active: HashSet<_> = cluster
            .all_nodes()
            .filter(|n| {
                !matches!(
                    n.lifecycle,
                    NodeLifecycle::Stopped | NodeLifecycle::Failed | NodeLifecycle::Deregistered
                )
            })
            .filter_map(|n| n.assignment.as_ref())
            .flat_map(|a| &a.replicas)
            .map(|r| r.execution.group.name.as_str())
            .collect();
        for component in &self.components {
            if component
                .groups
                .iter()
                .any(|&i| active.contains(self.roles.groups[i].name.as_str()))
            {
                continue;
            }
            let slots = component.requests(&self.roles);
            let fits = |requests: &[&MemberConfig], n: &NodeState| -> bool {
                requests[0]
                    .node
                    .as_ref()
                    .map_or_else(|| !reserved.contains(n.name.as_str()), |s| s == &n.name)
                    && requests.iter().all(|m| m.matches(n, gpu))
                    && (!gpu
                        || n.inventory.as_ref().is_some_and(|inv| {
                            requests
                                .iter()
                                .try_fold(0usize, |n, member| n.checked_add(member.width().ok()?))
                                .is_some_and(|width| inv.gpus.len() >= width)
                        }))
            };
            if !slots.iter().any(|s| fits(s, joined)) {
                continue;
            }
            claimed = true;
            if slots.len() > nodes.len() || !joined.can_change_assignment() {
                continue;
            }
            let candidates: Vec<Vec<_>> = slots
                .iter()
                .map(|s| {
                    nodes
                        .iter()
                        .enumerate()
                        .filter(|(_, n)| fits(s, n))
                        .map(|(i, _)| i)
                        .collect()
                })
                .collect();
            let Some(bound) = matching(&candidates, nodes.len()) else {
                continue;
            };
            let hosts: Vec<_> = bound.iter().map(|&i| nodes[i]).collect();
            if hosts.iter().any(|n| n.id == joined.id) {
                return self.bind(component, slots, hosts, gpu).map(Some);
            }
        }
        Ok(claimed.then(Vec::new))
    }

    fn bind(
        &self,
        component: &Component,
        slots: Vec<Vec<&MemberConfig>>,
        hosts: Vec<&NodeState>,
        gpu: bool,
    ) -> Result<Batch, String> {
        let mut devices = Vec::new();
        for (n, requests) in hosts.iter().zip(&slots) {
            let inv = n.inventory.as_ref().ok_or("missing device inventory")?;
            let ids: Vec<_> = inv.gpus.iter().map(|g| g.device_id.clone()).collect();
            let fixed: HashSet<_> = requests.iter().flat_map(|m| &m.devices).cloned().collect();
            devices.push(ids.into_iter().filter(move |id| !fixed.contains(id)));
        }
        let epoch = hosts
            .iter()
            .map(|n| n.assignment_generation)
            .max()
            .ok_or("empty group")?
            .checked_add(1)
            .ok_or("group epoch overflow")?;
        let mut replicas = vec![Vec::new(); hosts.len()];
        let mut templates = vec![Vec::new(); hosts.len()];
        for (&idx, member_slots) in component.groups.iter().zip(&component.indices) {
            let g = &self.roles.groups[idx];
            let mut group = g.topology()?;
            group.epoch = epoch;
            for ((member, rule), &slot) in
                group.members.iter_mut().zip(&g.members).zip(member_slots)
            {
                member.node = hosts[slot].id;
                member.incarnation = hosts[slot].incarnation;
                if !gpu {
                    member.devices.clear();
                } else if member.devices.is_empty() {
                    member.devices = devices[slot].by_ref().take(rule.width()?).collect();
                    if member.devices.len() != rule.width()? {
                        return Err("insufficient devices".into());
                    }
                }
            }
            group.validate()?;
            let role = g.role()?;
            let tpl = &g.template;
            let tier = role.can_decode().then(|| {
                TierId::new(if tpl.tier.is_empty() {
                    &self.gateway.default_tier
                } else {
                    &tpl.tier
                })
            });
            let extra = serde_json::to_string(&self.assignment_extra(role, tpl))
                .map_err(|e| e.to_string())?;
            for (member, slot) in member_slots.iter().copied().enumerate() {
                replicas[slot].push(AssignedReplicaSpec {
                    role,
                    tier: tier.clone(),
                    execution: MemberAssignment {
                        group: group.clone(),
                        member: member as u32,
                    },
                    ep_name: g.name.clone(),
                    extra_config_json: extra.clone(),
                });
                templates[slot].push(tpl);
            }
        }
        hosts
            .into_iter()
            .zip(replicas)
            .zip(templates)
            .map(|((n, reps), tpls)| {
                self.assemble(n, reps, &tpls)
                    .map(|a| (n.id, a))
                    .ok_or_else(|| format!("incompatible node budgets or settings on {}", n.name))
            })
            .collect::<Result<Batch, String>>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_router::{GpuInfo, NodeAssigner};

    #[derive(Default, Debug, Clone, PartialEq)]
    struct Test;

    impl Profile for Test {
        const MODEL_ID: &'static str = "layout";
        type ModelOptions = Empty;
        type Hardware = Empty;
        type ReplicaOptions = Empty;
    }

    fn join(cluster: &mut ClusterState, name: &str, gpus: u32) -> NodeId {
        let id = cluster.alloc_node_id();
        cluster.insert_node(NodeState {
            id,
            name: name.into(),
            proc_name: name.into(),
            control_addr: None,
            peer: None,
            control_ep: "ctrl".into(),
            link_addr: None,
            transport_peer_addr: String::new(),
            host_mem_bytes: 0,
            last_heartbeat: std::time::Instant::now(),
            replica_ids: Vec::new(),
            host_pool_ids: Vec::new(),
            region_ids: Vec::new(),
            healthy: false,
            incarnation: IncarnationId(u64::from(id.0) + 100),
            lifecycle: NodeLifecycle::Stopped,
            labels: BTreeMap::new(),
            role_hint: None,
            inventory: Some(HardwareInventory {
                gpus: (0..gpus)
                    .map(|ordinal| GpuInfo {
                        ordinal,
                        device_id: ordinal.to_string(),
                        name: "GPU".into(),
                        vram_bytes: 0,
                    })
                    .collect(),
                cpu_cores: 16,
                host_mem_bytes: 128 << 30,
                ..Default::default()
            }),
            assignment: None,
            assignment_generation: u64::from(id.0),
        });
        id
    }

    #[test]
    fn preprocessing_assignment_carries_only_the_compilation_requirement() {
        let mut cluster = ClusterState::new();
        let id = join(&mut cluster, "worker", 1);
        cluster
            .node_mut(id)
            .unwrap()
            .inventory
            .as_mut()
            .unwrap()
            .has_preprocess_cap = true;
        for (config, expected) in [
            ("", false),
            (
                "[constraint_pool]\ncommand=['/opt/private/compiler','--ready']",
                true,
            ),
            (
                "[gateway]\nwith_preprocess=false\n[cluster]\nrequire_compiled_constraints=true",
                true,
            ),
        ] {
            let cfg = MasterConfig::<Test>::from_toml_str(&format!(
                "{config}\n[roles.nodes.worker]\nrole='prefill'\nwith_preprocess=true"
            ))
            .unwrap();
            let assignment = TemplateAssigner::from_master_config(&cfg)
                .plan_node_assignment(cluster.node(id).unwrap(), &cluster)
                .unwrap();
            assert!(
                !serde_json::to_string(&assignment)
                    .unwrap()
                    .contains("/opt/private/compiler")
            );
            let pp = assignment.preprocess.unwrap();
            let extra: AssignedPreprocessExtra =
                serde_json::from_str(&pp.extra_config_json).unwrap();
            assert_eq!(extra.requires_pool, expected);
        }
    }

    fn anonymous_router() -> keel_router::Router<keel_router::defaults::DefaultRouterPolicy> {
        let cfg = MasterConfig::<Test>::from_toml_str(
            r#"
            [[roles.groups]]
            name="pair"
            members=[{gpus=1},{gpus=1}]
            [roles.groups.template]
            role="hybrid"
            parallelism={tp=2}
        "#,
        )
        .unwrap();
        keel_router::Router::new(keel_router::defaults::default_policy(), Default::default())
            .with_node_assigner(TemplateAssigner::from_master_config(&cfg))
    }

    fn hello(name: &str, await_controller: bool) -> keel_router::wire::NodeHelloReq {
        let mut cluster = ClusterState::new();
        let id = join(&mut cluster, name, 1);
        let node = cluster.remove_node(id).unwrap();
        keel_router::wire::NodeHelloReq {
            node_name: node.name,
            proc_name: node.proc_name,
            control_ep: node.control_ep,
            inventory: node.inventory.unwrap(),
            labels: node.labels,
            incarnation: node.incarnation,
            role_hint: None,
            link_addr: None,
            transport_peer_addr: node.transport_peer_addr,
            await_controller,
        }
    }

    #[test]
    fn automatic_matching_excludes_standby_and_stopped_generations_before_binding() {
        for standby in [true, false] {
            let mut router = anonymous_router();
            let a = router
                .on_node_hello(hello("a", standby), None, None)
                .unwrap()
                .node_id;
            if !standby {
                router
                    .cluster_mut()
                    .node_mut(a)
                    .unwrap()
                    .assignment_generation = 1;
            }
            let b = router.on_node_hello(hello("b", false), None, None).unwrap();
            assert!(b.assignment.is_none());
            let c = router.on_node_hello(hello("c", false), None, None).unwrap();
            let placement = &c.assignment.unwrap().replicas[0].execution.group;
            assert_eq!(
                placement.members.iter().map(|m| m.node).collect::<Vec<_>>(),
                [c.node_id, b.node_id]
            );
            assert!(router.cluster().node(a).unwrap().can_change_assignment());
        }
    }

    #[test]
    fn invalid_inventory_does_not_displace_a_viable_peer() {
        let mut router = anonymous_router();
        let mut malformed = hello("a", false);
        malformed.inventory.gpus[0].device_id = "0,1".into();
        let a = router.on_node_hello(malformed, None, None).unwrap();
        let b = router.on_node_hello(hello("b", false), None, None).unwrap();
        assert!(b.assignment.is_none());
        let c = router.on_node_hello(hello("c", false), None, None).unwrap();
        assert!(c.assignment.is_some());
        assert!(
            router
                .cluster()
                .node(a.node_id)
                .unwrap()
                .can_change_assignment()
        );
    }

    #[test]
    fn explicit_start_can_select_a_parked_member() {
        let mut router = anonymous_router();
        let a = router
            .on_node_hello(hello("a", true), None, None)
            .unwrap()
            .node_id;
        let b = router
            .on_node_hello(hello("b", false), None, None)
            .unwrap()
            .node_id;
        assert!(
            router
                .cluster()
                .all_nodes()
                .all(NodeState::can_change_assignment)
        );
        router
            .submit_command(b, keel_router::NodeCommand::Start(None))
            .unwrap();
        for id in [a, b] {
            assert_eq!(
                router.cluster().node(id).unwrap().lifecycle,
                NodeLifecycle::Starting
            );
        }
    }

    #[test]
    fn augmenting_paths_find_every_feasible_small_matching_and_keep_the_trigger() {
        fn possible(slots: &[Vec<usize>], used: u32) -> bool {
            let Some((first, rest)) = slots.split_first() else {
                return true;
            };
            first
                .iter()
                .any(|&i| used & (1 << i) == 0 && possible(rest, used | (1 << i)))
        }
        // Host zero is the arriving node. Every slot lists it first when eligible.
        for slots in 1..=4 {
            for hosts in slots..=4 {
                for edges in 0u32..(1 << (slots * hosts)) {
                    let candidates: Vec<Vec<_>> = (0..slots)
                        .map(|s| {
                            (0..hosts)
                                .filter(|&h| edges & (1 << (s * hosts + h)) != 0)
                                .collect()
                        })
                        .collect();
                    let assignment = matching(&candidates, hosts);
                    assert_eq!(
                        possible(&candidates, 0),
                        assignment.is_some(),
                        "{candidates:?}"
                    );
                    if let Some(chosen) = assignment {
                        assert_eq!(chosen.len(), slots);
                        assert_eq!(chosen.iter().collect::<HashSet<_>>().len(), slots);
                        assert!(
                            chosen
                                .iter()
                                .enumerate()
                                .all(|(s, h)| candidates[s].contains(h))
                        );
                        assert_eq!(
                            chosen.contains(&0),
                            candidates.iter().any(|row| row.contains(&0))
                        );
                    }
                }
            }
        }
    }

    const DIST: &str = r#"
        [[roles.groups]]
        name = "pair"
        members = [{node="west", gpus=2}, {node="east", devices=["2","0"]}]
        rendezvous = "west:2384"
        collectives = { pipeline = [0,2], context = [0,1] }
        [roles.groups.template]
        role = "hybrid"
        parallelism = {tp=2,pp=2,dcp=2}
        host_pool_slots = 8
    "#;
    const COLOCATED: &str = r#"
        [[roles.groups]]
        name="fast"
        members=[{ node = "west", devices=["0"] }]
        [roles.groups.template]
        role="decode"
        tier="fast"
        host_pool_slots=16
    "#;

    #[test]
    fn connected_groups_bind_once_and_leave_unrelated_hosts_free() {
        let cfg =
            MasterConfig::<Test>::from_toml_str(&format!("[roles.decode]\n{DIST}\n{COLOCATED}"))
                .unwrap();
        let mut plan = TemplateAssigner::from_master_config(&cfg);
        let mut cluster = ClusterState::new();
        let west = join(&mut cluster, "west", 4);
        assert!(
            plan.plan_assignments(
                cluster.node(west).unwrap(),
                &cluster,
                &NodeState::can_change_assignment
            )
            .unwrap()
            .is_empty()
        );
        let other = join(&mut cluster, "other", 1);
        let single = plan
            .plan_assignments(
                cluster.node(other).unwrap(),
                &cluster,
                &NodeState::can_change_assignment,
            )
            .unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].1.replicas[0].ep_name, "d0");
        let east = join(&mut cluster, "east", 4);
        let batch = plan
            .plan_assignments(
                cluster.node(east).unwrap(),
                &cluster,
                &NodeState::can_change_assignment,
            )
            .unwrap();
        assert_eq!(batch.len(), 2);
        let (w, e) = (&batch[0].1, &batch[1].1);
        assert_eq!(w.host_pool_slots, 16);
        assert_eq!(e.host_pool_slots, 8);
        assert_eq!(w.replicas.len(), 2);
        assert_eq!(e.replicas.len(), 1);
        let first = &w.replicas[0].execution;
        let second = &e.replicas[0].execution;
        assert_eq!(first.group, second.group);
        assert_eq!(first.group.epoch, 4);
        assert!(first.is_coordinator());
        assert!(!second.is_coordinator());
        assert_eq!(first.local_plan().unwrap().node, west);
        assert_eq!(second.local_plan().unwrap().node, east);
        assert_eq!(first.local_plan().unwrap().devices, ["1", "2"]);
        assert_eq!(second.local_plan().unwrap().devices, ["2", "0"]);
        assert_eq!(second.local_plan().unwrap().ranks, [2, 3]);
        assert_eq!(first.group.parallelism.dcp, 2);
        assert_eq!(first.group.collectives["pipeline"], [0, 2]);
        assert_eq!(w.replicas[1].tier.as_ref().unwrap().as_str(), "fast");
        let west = cluster.node_mut(west).unwrap();
        west.lifecycle = NodeLifecycle::Starting;
        west.assignment = Some(w.clone());
        assert!(
            plan.plan_assignments(
                cluster.node(east).unwrap(),
                &cluster,
                &NodeState::can_change_assignment
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn anonymous_members_require_a_complete_matching_and_allow_custom_rank_maps() {
        let cfg = MasterConfig::<Test>::from_toml_str(
            r#"
            [[roles.groups]]
            name="uneven"
            members=[
              {gpus=1,ranks=[2],min_host_memory="96GiB"},
              {gpus=2,ranks=[1,0],labels={rack="red"},require_rdma=true}
            ]
            [roles.groups.template]
            role="hybrid"
            parallelism={tp=3,axes={experts=3}}
        "#,
        )
        .unwrap();
        let mut plan = TemplateAssigner::from_master_config(&cfg);
        let mut cluster = ClusterState::new();
        let a = join(&mut cluster, "a", 2);
        let b = join(&mut cluster, "b", 2);
        cluster
            .node_mut(b)
            .unwrap()
            .labels
            .insert("rack".into(), "red".into());
        assert!(
            plan.plan_assignments(
                cluster.node(b).unwrap(),
                &cluster,
                &NodeState::can_change_assignment
            )
            .unwrap()
            .is_empty()
        );
        cluster
            .node_mut(b)
            .unwrap()
            .inventory
            .as_mut()
            .unwrap()
            .rdma_nics
            .push("nic".into());
        let batch = plan
            .plan_assignments(
                cluster.node(b).unwrap(),
                &cluster,
                &NodeState::can_change_assignment,
            )
            .unwrap();
        assert_eq!(batch.len(), 2);
        let group = &batch[0].1.replicas[0].execution.group;
        assert_eq!(group.members[0].node, a);
        assert_eq!(group.members[1].node, b);
        assert_eq!(group.members[0].ranks, [2]);
        assert_eq!(group.members[1].ranks, [1, 0]);
        assert_eq!(group.parallelism.axes["experts"], 3);
    }

    #[test]
    fn ordinary_templates_allocate_physical_ranks_once_for_overlapping_axes() {
        let cfg = MasterConfig::<Test>::from_toml_str(
            r#"
            [roles.hybrid]
            parallelism = {tp=2, pp=2, dcp=2}
            replicas_per_node = 2
        "#,
        )
        .unwrap();
        let mut plan = TemplateAssigner::from_master_config(&cfg);
        let mut cluster = ClusterState::new();
        let host = join(&mut cluster, "ranked", 8);
        let batch = plan
            .plan_assignments(
                cluster.node(host).unwrap(),
                &cluster,
                &NodeState::can_change_assignment,
            )
            .unwrap();
        assert_eq!(batch.len(), 1);
        let replicas = &batch[0].1.replicas;
        assert_eq!(replicas.len(), 2);
        let a = &replicas[0].execution;
        let b = &replicas[1].execution;
        assert_eq!(a.group.world_size(), 4);
        assert_eq!(a.group.parallelism.dcp, 2);
        assert_eq!(a.local_plan().unwrap().devices, ["0", "1", "2", "3"]);
        assert_eq!(b.local_plan().unwrap().devices, ["4", "5", "6", "7"]);
        let short = join(&mut cluster, "short", 7);
        assert!(
            plan.plan_assignments(
                cluster.node(short).unwrap(),
                &cluster,
                &NodeState::can_change_assignment
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn reject_overlaps_ambiguous_roles_and_invalid_rank_spaces() {
        for bad in [
            format!("{DIST}{COLOCATED}{COLOCATED}"),
            format!("{DIST}{COLOCATED}").replace("west\", gpus=2", "west\", devices=[\"0\",\"1\"]"),
            DIST.replace("east", "west"),
            DIST.replace("gpus=2", "gpus=0"),
            DIST.replace("gpus=2", "gpus=2, ranks=[0,2]"),
            DIST.replace("hybrid", "both"),
            DIST.replace("[0,2]", "[0,7]"),
            DIST.replace("tp=2", "tp=0"),
            DIST.replace("dcp=2", "dpc=2"),
            DIST.replace("dcp=2", "dcp=5"),
            DIST.replace("gpus=2", "devices=[\"0\",\"0\"]"),
            format!("[roles.nodes.west]\n{DIST}"),
            format!(
                "[management.membership]\nallow_dynamic_join=false\n{}",
                DIST.replace("node=\"east\",", "")
            ),
        ] {
            assert!(MasterConfig::<Test>::from_toml_str(&bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn automatic_placement_skips_a_role_that_cannot_fit() {
        let cfg = MasterConfig::<Test>::from_toml_str(
            "[roles.prefill]\nparallelism.tp=1\n[roles.decode]\nparallelism.tp=2",
        )
        .unwrap();
        let mut router =
            keel_router::Router::new(keel_router::defaults::default_policy(), Default::default())
                .with_node_assigner(TemplateAssigner::from_master_config(&cfg));
        let a = router
            .on_node_hello(hello("single", false), None, None)
            .unwrap();
        assert_eq!(a.assignment.unwrap().replicas[0].role, ReplicaRole::Prefill);
    }

    #[test]
    fn colocated_output_limits_are_local_to_each_node() {
        let cfg = MasterConfig::<Test>::from_toml_str(
            r#"
            [model]
            mock = true
            [[roles.groups]]
            name="solo"
            members=[{node="a",gpus=1}]
            [roles.groups.template]
            role="hybrid"
            max_outbound_pending_frames=7
            [[roles.groups]]
            name="pair"
            members=[{node="a",gpus=1},{node="b",gpus=1}]
            [roles.groups.template]
            role="hybrid"
            parallelism.tp=2
            max_outbound_pending_frames=16
        "#,
        )
        .unwrap();
        let mut router =
            keel_router::Router::new(keel_router::defaults::default_policy(), Default::default())
                .with_node_assigner(TemplateAssigner::from_master_config(&cfg));
        let a = router.on_node_hello(hello("a", false), None, None).unwrap();
        assert!(a.assignment.is_none());
        let b = router.on_node_hello(hello("b", false), None, None).unwrap();
        assert!(b.assignment.is_some());
        assert_eq!(
            router
                .cluster()
                .node(a.node_id)
                .unwrap()
                .assignment
                .as_ref()
                .unwrap()
                .replicas
                .len(),
            2
        );
    }
}
