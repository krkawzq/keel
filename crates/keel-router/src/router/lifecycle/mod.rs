//! Node management has one writer. A command binds to one workload before
//! any effects are emitted, including commands submitted by policies.
use super::*;
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

mod api;
mod drain;
mod group;
mod health;
mod journal;
pub use health::*;
pub use journal::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NodeInstance {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadIdentity {
    pub instance: NodeInstance,
    pub generation: u64,
}

impl NodeState {
    pub fn identity(&self) -> WorkloadIdentity {
        WorkloadIdentity {
            instance: NodeInstance {
                node_id: self.id,
                incarnation: self.incarnation,
            },
            generation: self.assignment_generation,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TimeoutAction {
    KeepWaiting,
    Abort,
    Force,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RequestDisposition {
    Finish,
    Cancel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DrainTarget {
    Paused,
    WorkloadStopped,
    NodeShutdown,
    Deregistered,
    Restart,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CacheDisposition {
    Retain,
    Evacuate,
    Discard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PauseScope {
    Compute,
    All,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrainSpec {
    pub target: DrainTarget,
    pub cache: CacheDisposition,
    pub requests: RequestDisposition,
    pub timeout_ms: Option<u64>,
    pub on_timeout: TimeoutAction,
    pub migration: Option<KvMigrationSpec>,
}

impl DrainSpec {
    pub fn validate(&self) -> Result<(), String> {
        match (self.target, self.cache) {
            (DrainTarget::Paused, CacheDisposition::Discard) => {
                return Err("cannot discard cache while retaining the workload".into());
            }
            (DrainTarget::Paused, CacheDisposition::Retain) => {}
            (_, CacheDisposition::Retain) => {
                return Err("retaining cache requires a paused workload".into());
            }
            _ => {}
        }
        if let Some(selection) = &self.migration
            && (self.cache != CacheDisposition::Evacuate
                || selection.mode != crate::MigrationMode::Evacuate)
        {
            return Err("a drain migration requires evacuation mode".into());
        }
        Ok(())
    }
}

impl Default for DrainSpec {
    fn default() -> Self {
        Self {
            target: DrainTarget::WorkloadStopped,
            cache: CacheDisposition::Evacuate,
            requests: RequestDisposition::Finish,
            timeout_ms: None,
            on_timeout: TimeoutAction::KeepWaiting,
            migration: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeCommand {
    Cordon,
    Resume,
    Pause(PauseScope, DrainSpec),
    Drain(DrainSpec),
    Migrate(KvMigrationSpec),
    Start(Option<NodeAssignment>),
}

impl NodeCommand {
    fn kind(&self) -> &'static str {
        match self {
            Self::Cordon => "Cordon",
            Self::Resume => "Resume",
            Self::Pause(..) => "Pause",
            Self::Drain(spec) => match spec.target {
                DrainTarget::Restart => "RestartWorkload",
                DrainTarget::NodeShutdown => "Shutdown",
                DrainTarget::Deregistered => "Deregister",
                DrainTarget::Paused => "Pause",
                DrainTarget::WorkloadStopped => "Drain",
            },
            Self::Migrate(_) => "MigrateCache",
            Self::Start(_) => "StartWorkload",
        }
    }

    fn drain(&self) -> Option<&DrainSpec> {
        match self {
            Self::Pause(_, s) | Self::Drain(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperationOrigin {
    Admin,
    NodeAgent,
    ClusterPolicy,
    Embedded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperationState {
    Pending,
    Running,
    Blocked,
    Cancelling,
    Succeeded,
    Failed,
    Cancelled,
    TimedOut,
}

impl OperationState {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::TimedOut
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperationPhase {
    Accepted,
    Draining,
    Migrating,
    WaitingForIo,
    PreparingStop,
    Stopping,
    Starting,
    Completed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeOperation {
    pub id: u64,
    pub epoch: String,
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub origin: OperationOrigin,
    #[serde(deserialize_with = "operation_kind")]
    pub kind: OperationKind,
    pub state: OperationState,
    pub phase: OperationPhase,
    pub detail: String,
    pub created_ms: u64,
    pub deadline_ms: Option<u64>,
    pub active_requests: u32,
    pub kv_migration: Option<KvMigrationProgress>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AgentExit {
    Local,
    Peer,
}

struct Pending {
    command: NodeCommand,
    deadline: Option<Instant>,
    retry: Option<Instant>,
    wait_chunks: bool,
    previous: NodeLifecycle,
    was_frozen: bool,
    cohort: Option<std::sync::Arc<[NodeId]>>,
    stopped: bool,
    agent_exit: Option<AgentExit>,
    confirmed: bool,
    forced: bool,
}

#[derive(Default)]
pub(super) struct Management {
    pub(super) reattached: HashMap<ReplicaId, Box<crate::wire::ReplicaReattachedReq>>,
    journal: Journal,
    defaults: DrainSpec,
    operations: BTreeMap<u64, NodeOperation>,
    completed: VecDeque<u64>,
    requests: HashMap<String, (String, u64)>,
    current: BTreeMap<NodeId, u64>,
    pending: HashMap<u64, Pending>,
    next: u64,
    sweep: VecDeque<(NodeId, u64)>,
    revision: u64,
    loading: HashMap<NodeId, Instant>,
    suspect: HashMap<NodeId, (Instant, NodeLifecycle)>,
}

impl Management {
    pub(super) fn busy(&self, id: NodeId) -> bool {
        self.current.contains_key(&id)
    }
}

fn millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

impl<P: RouterPolicy> Router<P> {
    pub fn set_drain_defaults(&mut self, spec: DrainSpec) {
        self.management.defaults = spec;
    }

    pub fn operation(&self, id: u64) -> Option<&NodeOperation> {
        self.management.operations.get(&id)
    }
    pub(super) fn finishing_requests(&self, node: NodeId) -> bool {
        self.current_operation(node)
            .and_then(|id| self.management.pending.get(&id))
            .is_some_and(|op| {
                !op.forced
                    && op
                        .command
                        .drain()
                        .is_some_and(|spec| spec.requests == RequestDisposition::Finish)
            })
    }

    pub fn current_operation(&self, node: NodeId) -> Option<u64> {
        self.management.current.get(&node).copied()
    }
    pub fn operations(&self) -> impl DoubleEndedIterator<Item = &NodeOperation> {
        self.management.operations.values()
    }

    pub fn submit_for(
        &mut self,
        epoch: u64,
        workload: WorkloadIdentity,
        command: NodeCommand,
    ) -> Result<u64, String> {
        if self.master_epoch() != epoch
            || self
                .cluster
                .node(workload.instance.node_id)
                .is_none_or(|n| n.identity() != workload)
        {
            return Err("obsolete management target".into());
        }
        self.submit_command(workload.instance.node_id, command)
    }

    pub(super) fn standalone_migration(&self, node: NodeId) -> Option<u64> {
        self.current_operation(node).filter(|id| {
            self.management
                .pending
                .get(id)
                .is_some_and(|p| matches!(p.command, NodeCommand::Migrate(_)))
        })
    }

    pub fn submit_command(&mut self, node: NodeId, command: NodeCommand) -> Result<u64, String> {
        self.submit_operation(node, command, OperationOrigin::Embedded)
    }

    pub(super) fn submit_policy_command(
        &mut self,
        node: NodeId,
        command: NodeCommand,
    ) -> Result<u64, String> {
        self.submit_operation(node, command, OperationOrigin::ClusterPolicy)
    }

    fn submit_operation(
        &mut self,
        node: NodeId,
        command: NodeCommand,
        origin: OperationOrigin,
    ) -> Result<u64, String> {
        if self.migration_frozen() && origin != OperationOrigin::NodeAgent {
            return Err("master migration holds administrative changes".into());
        }
        if let Some(s) = command.drain() {
            s.validate()?
        }
        if self.distributed_assignment(node).is_some()
            && self.current_operation(node).is_none()
            && let NodeCommand::Drain(spec) = &command
            && spec.target != DrainTarget::Paused
            && self
                .cluster
                .node(node)
                .is_some_and(|n| n.lifecycle != NodeLifecycle::Stopped)
        {
            return self.submit_group_drain(node, spec, origin);
        }
        self.submit_one(node, command, origin, None)
    }

    fn submit_one(
        &mut self,
        node: NodeId,
        command: NodeCommand,
        origin: OperationOrigin,
        cohort: Option<std::sync::Arc<[NodeId]>>,
    ) -> Result<u64, String> {
        if self.management.suspect.contains_key(&node) {
            return Err("node suspected lost".into());
        }
        if let Some(id) = self.current_operation(node) {
            let op = self
                .management
                .operations
                .get(&id)
                .ok_or("missing operation")?;
            let pending = self
                .management
                .pending
                .get(&id)
                .ok_or("inactive operation")?;
            if op.state != OperationState::Cancelling && pending.command == command {
                return Ok(id);
            }
            if matches!(command, NodeCommand::Resume) && pending.command.drain().is_some() {
                self.cancel_operation(id)?;
                if self.current_operation(node).is_some() {
                    return Err("waiting for transfer receipts".into());
                }
            } else if self.distributed_assignment(node).is_none()
                && op.phase == OperationPhase::Starting
                && command.drain().is_some_and(|s| {
                    matches!(
                        s.target,
                        DrainTarget::NodeShutdown
                            | DrainTarget::WorkloadStopped
                            | DrainTarget::Deregistered
                    )
                })
            {
                self.finish_operation(
                    node,
                    OperationState::Cancelled,
                    "startup superseded by stop",
                );
            } else {
                return Err(format!("operation {id} is in progress"));
            }
        }
        let n = self.cluster.node(node).ok_or("unknown node")?;
        if let NodeCommand::Pause(_, ref spec) = command
            && spec.target != DrainTarget::Paused
        {
            return Err("invalid pause target".into());
        }
        let previous = n.lifecycle;
        let wait_chunks = self.expects_chunks(n);
        let generation = n.assignment_generation;
        let incarnation = n.incarnation;
        let timeout = command.drain().map(|spec| {
            spec.timeout_ms
                .map(Duration::from_millis)
                .unwrap_or(self.config.default_drain_timeout)
        });
        let deadline = timeout
            .map(|t| Instant::now().checked_add(t).ok_or("timeout out of range"))
            .transpose()?;
        let created_ms = millis();
        let next = self
            .management
            .next
            .checked_add(1)
            .ok_or("operation ID exhausted")?;
        let op = NodeOperation {
            id: next,
            epoch: self.master_epoch().to_string(),
            node_id: node,
            incarnation,
            generation,
            origin,
            kind: command.kind(),
            state: OperationState::Pending,
            phase: OperationPhase::Accepted,
            detail: String::new(),
            created_ms,
            deadline_ms: timeout.map(|d| created_ms.saturating_add(d.as_millis() as u64)),
            active_requests: 0,
            kv_migration: None,
        };
        self.management.next = next;
        self.management.current.insert(node, next);
        self.management.operations.insert(next, op);
        self.management.pending.insert(
            next,
            Pending {
                command: command.clone(),
                deadline,
                retry: None,
                wait_chunks,
                previous,
                was_frozen: self.cluster.frozen.contains(&node),
                cohort,
                stopped: false,
                agent_exit: (origin == OperationOrigin::NodeAgent).then(|| {
                    if command
                        .drain()
                        .is_some_and(|s| s.target == DrainTarget::NodeShutdown)
                    {
                        AgentExit::Local
                    } else {
                        AgentExit::Peer
                    }
                }),
                confirmed: false,
                forced: false,
            },
        );
        self.node_event(node, ClusterEventKind::OperationSubmitted, command.kind());
        let phase = match self.begin_operation(node, command) {
            Ok(phase) => phase,
            Err(err) => {
                self.node_event(node, ClusterEventKind::OperationRejected, &err);
                self.management.operations.remove(&next);
                self.management.current.remove(&node);
                self.management.pending.remove(&next);
                return Err(err);
            }
        };
        if !self.management.pending.contains_key(&next) {
            return Ok(next);
        }
        if phase == OperationPhase::Completed {
            self.finish_operation(node, OperationState::Succeeded, "");
        } else {
            self.progress(node, OperationState::Running, phase, "");
            if self
                .management
                .pending
                .get(&next)
                .is_some_and(|p| p.cohort.is_none())
            {
                self.drive_one(node, Instant::now());
            }
        }
        Ok(next)
    }

    fn progress(
        &mut self,
        node: NodeId,
        state: OperationState,
        phase: OperationPhase,
        detail: &str,
    ) {
        let Some(id) = self.current_operation(node) else {
            return;
        };
        let active = self.count_active_requests_on_node(node);
        let migration = self.migrations.progress(node);
        let generation = self.cluster.node(node).map(|n| n.assignment_generation);
        let Some(op) = self.management.operations.get_mut(&id) else {
            return;
        };
        op.active_requests = active;
        if phase == OperationPhase::Starting
            && let Some(generation) = generation
        {
            op.generation = generation;
        }
        let Some(pending) = self.management.pending.get(&id) else {
            return;
        };
        let command = &pending.command;
        if (matches!(command, NodeCommand::Migrate(_))
            || command
                .drain()
                .is_some_and(|s| s.cache == CacheDisposition::Evacuate))
            && migration.is_some()
        {
            op.kv_migration = migration;
        }
        if (op.state, op.phase, op.detail.as_str()) == (state, phase, detail) {
            return;
        }
        op.state = state;
        op.phase = phase;
        op.detail = detail.into();
        let event = match state {
            OperationState::Succeeded => ClusterEventKind::OperationCompleted,
            OperationState::Failed => ClusterEventKind::OperationFailed,
            OperationState::Blocked => ClusterEventKind::OperationBlocked,
            OperationState::Cancelled => ClusterEventKind::OperationCancelled,
            OperationState::TimedOut => ClusterEventKind::OperationTimedOut,
            _ => ClusterEventKind::OperationProgress,
        };
        self.node_event(node, event, &format!("{phase:?} {detail}"));
    }

    fn finish_operation(&mut self, node: NodeId, state: OperationState, detail: &str) {
        self.progress(node, state, OperationPhase::Completed, detail);
        let m = &mut self.management;
        if let Some(id) = m.current.remove(&node) {
            m.pending.remove(&id);
            m.completed.push_back(id);
            if m.completed.len() > 1024
                && let Some(old) = m.completed.pop_front()
            {
                m.operations.remove(&old);
                m.requests.retain(|_, (_, v)| *v != old);
            }
        }
    }

    pub(super) fn management_deadline(&self) -> Option<Instant> {
        self.management
            .pending
            .values()
            .flat_map(|p| [p.deadline, p.retry])
            .flatten()
            .chain(self.management.loading.values().copied())
            .chain(self.management.suspect.values().map(|v| v.0))
            .min()
    }
}

type OperationKind = &'static str;

fn operation_kind<'de, D: serde::Deserializer<'de>>(d: D) -> Result<&'static str, D::Error> {
    let name = String::deserialize(d)?;
    [
        "Cordon",
        "Resume",
        "Pause",
        "RestartWorkload",
        "Shutdown",
        "Deregister",
        "Drain",
        "MigrateCache",
        "StartWorkload",
    ]
    .into_iter()
    .find(|kind| *kind == name)
    .ok_or_else(|| serde::de::Error::custom("unknown operation kind"))
}

#[derive(Serialize, Deserialize)]
pub(super) struct ManagementImage {
    cursor: EventCursor,
    capacity: usize,
    defaults: DrainSpec,
    operations: BTreeMap<u64, NodeOperation>,
    completed: VecDeque<u64>,
    requests: BTreeMap<String, (String, u64)>,
    next: u64,
    revision: u64,
    reattached: BTreeMap<ReplicaId, Box<crate::wire::ReplicaReattachedReq>>,
}

impl Management {
    pub(super) fn preflight(&self) -> Result<(), String> {
        if !self.current.is_empty()
            || !self.pending.is_empty()
            || !self.loading.is_empty()
            || !self.suspect.is_empty()
        {
            return Err("unsettled node operation, startup or liveness transition".into());
        }
        Ok(())
    }

    pub(super) fn migration_image(&self) -> ManagementImage {
        ManagementImage {
            cursor: self.journal.cursor(),
            capacity: self.journal.capacity(),
            defaults: self.defaults.clone(),
            operations: self.operations.clone(),
            completed: self.completed.clone(),
            requests: self
                .requests
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            next: self.next,
            revision: self.revision,
            reattached: self
                .reattached
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
        }
    }

    pub(super) fn restore_image(&mut self, image: ManagementImage) {
        self.journal
            .install_predecessor(image.cursor, image.capacity);
        self.defaults = image.defaults;
        self.operations = image.operations;
        self.completed = image.completed;
        self.requests = image.requests.into_iter().collect();
        self.next = image.next;
        self.revision = image.revision;
        self.reattached = image.reattached.into_iter().collect();
        // There is no pending operation. A partial sweep can only refer to
        // operations that have already completed.
        self.sweep.clear();
    }
}

impl ManagementImage {
    pub(super) fn validate(&self, cluster: &ClusterState, target_epoch: u64) -> Result<(), String> {
        self.defaults.validate()?;
        let valid_epoch = |s: &str| s.parse::<u64>().is_ok_and(|e| e != 0 && e != target_epoch);
        if !valid_epoch(&self.cursor.epoch)
            || self.capacity == 0
            || self.operations.len() > 1024
            || self.requests.len() > 4096
            || self.completed.len() != self.operations.len()
            || self
                .completed
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .ne(self.operations.keys().copied())
            || self.operations.iter().any(|(&key, op)| {
                key == 0
                    || key > self.next
                    || key != op.id
                    || !valid_epoch(&op.epoch)
                    || !op.state.terminal()
                    || op.phase != OperationPhase::Completed
            })
            || self.requests.iter().any(|(key, (fingerprint, id))| {
                key.is_empty()
                    || key.len() > 128
                    || fingerprint.is_empty()
                    || !self.operations.contains_key(id)
            })
        {
            return Err("invalid management history or predecessor".into());
        }
        for (&id, receipt) in &self.reattached {
            if receipt.replica_id != id
                || cluster.replica(id).is_none_or(|r| {
                    r.node_id != receipt.node_id || r.replica_epoch != receipt.replica_epoch
                })
                || cluster.node(receipt.node_id).is_none_or(|n| {
                    n.incarnation != receipt.incarnation
                        || n.assignment_generation != receipt.assignment_generation
                })
            {
                return Err("orphaned replica reattachment receipt".into());
            }
        }
        Ok(())
    }
}
