use super::*;
use std::hash::{BuildHasher, RandomState};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
    mpsc,
};

macro_rules! event_kinds {
    ($($kind:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum ClusterEventKind { $($kind),+ }

        impl ClusterEventKind {
            pub fn event_name(self) -> &'static str {
                match self { $(Self::$kind => concat!("cluster.", $name)),+ }
            }

            pub fn from_event_name(name: &str) -> Option<Self> {
                match name { $(concat!("cluster.", $name) => Some(Self::$kind),)+ _ => None }
            }
        }
    };
}

event_kinds! {
    CapacityChanged => "capacity_changed",
    CapacityRequested => "capacity_requested",
    Cordoned => "cordoned",
    Deregistered => "deregistered",
    DrainCompleted => "drain_completed",
    DrainStarted => "drain_started",
    DrainTimedOut => "drain_timed_out",
    IoFencePending => "io_fence_pending",
    IoFenced => "io_fenced",
    MigrationCompleted => "migration_completed",
    MigrationFailed => "migration_failed",
    MigrationStarted => "migration_started",
    NodeJoined => "node_joined",
    NodeLost => "node_lost",
    NodeRecovered => "node_recovered",
    NodeRetired => "node_retired",
    NodeSuspected => "node_suspected",
    OperationBlocked => "operation_blocked",
    OperationCancelled => "operation_cancelled",
    OperationCompleted => "operation_completed",
    OperationFailed => "operation_failed",
    OperationProgress => "operation_progress",
    OperationRejected => "operation_rejected",
    OperationSubmitted => "operation_submitted",
    OperationTimedOut => "operation_timed_out",
    Paused => "paused",
    Ready => "ready",
    Resumed => "resumed",
    ShutdownRejected => "shutdown_rejected",
    ShutdownRequested => "shutdown_requested",
    WorkloadFailed => "workload_failed",
    WorkloadStarting => "workload_starting",
    WorkloadStopped => "workload_stopped",
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterEvent {
    pub epoch: String,
    pub sequence: u64,
    pub timestamp_ms: u64,
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub operation: Option<u64>,
    pub kind: ClusterEventKind,
    pub detail: String,
}

#[derive(Debug, Serialize)]
pub struct EventPage<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predecessor: Option<&'a EventCursor>,
    pub epoch: String,
    pub sequence: u64,
    pub reset: bool,
    pub events: Vec<&'a ClusterEvent>,
}

/// Assignment at event time. Runtime borrowing does not change the assigned tier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventReplica {
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub tp: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventNode {
    pub name: String,
    pub labels: BTreeMap<String, String>,
    pub assignment: Option<Vec<EventReplica>>,
}

/// Owned snapshot for asynchronous observers. A node may already have retired.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventNotification {
    pub event: ClusterEvent,
    pub node: Option<EventNode>,
}

/// Counts events accepted and lost to backpressure for one subscription.
#[derive(Default)]
pub struct EventCounters {
    accepted: AtomicU64,
    dropped: AtomicU64,
}

impl EventCounters {
    pub fn accepted(&self) -> u64 {
        self.accepted.load(Ordering::Relaxed)
    }
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

struct Observer {
    kind: ClusterEventKind,
    labels: Vec<String>,
    sender: mpsc::SyncSender<EventNotification>,
    counts: Arc<EventCounters>,
}

impl Observer {
    fn publish(&self, event: &ClusterEvent, node: Option<&NodeState>) -> bool {
        if event.kind != self.kind {
            return true;
        }
        let node = node.map(|n| EventNode {
            name: n.name.clone(),
            labels: self
                .labels
                .iter()
                .filter_map(|key| n.labels.get(key).map(|v| (key.clone(), v.clone())))
                .collect(),
            assignment: n.assignment.as_ref().map(|a| {
                a.replicas
                    .iter()
                    .map(|r| EventReplica {
                        role: r.role,
                        tier: r.tier.clone(),
                        tp: r.execution.group.parallelism.tp,
                    })
                    .collect()
            }),
        });
        match self.sender.try_send(EventNotification {
            event: event.clone(),
            node,
        }) {
            Ok(()) => {
                self.counts.accepted.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(mpsc::TrySendError::Full(_)) => {
                self.counts.dropped.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(mpsc::TrySendError::Disconnected(_)) => false,
        }
    }
}

pub(super) struct Journal {
    predecessor: Option<EventCursor>,
    observers: Vec<Observer>,
    epoch: u64,
    sequence: u64,
    capacity: usize,
    events: VecDeque<ClusterEvent>,
}

impl Default for Journal {
    fn default() -> Self {
        Self {
            observers: Vec::new(),
            predecessor: None,
            epoch: RandomState::new()
                .hash_one((std::process::id(), Instant::now()))
                .max(1),
            sequence: 0,
            capacity: 65536,
            events: VecDeque::new(),
        }
    }
}

impl<P: RouterPolicy> Router<P> {
    /// Forward future events without waiting for the consumer. A full queue
    /// drops the new event and increments the subscription drop count.
    pub fn subscribe_events(
        &mut self,
        kind: ClusterEventKind,
        labels: Vec<String>,
        sender: mpsc::SyncSender<EventNotification>,
    ) -> Arc<EventCounters> {
        let counts = Arc::new(EventCounters::default());
        self.management.journal.observers.push(Observer {
            kind,
            labels,
            sender,
            counts: counts.clone(),
        });
        counts
    }

    pub fn master_epoch(&self) -> u64 {
        self.management.journal.epoch
    }
    pub fn event_sequence(&self) -> u64 {
        self.management.journal.sequence
    }
    pub fn configure_history(&mut self, capacity: usize) {
        let j = &mut self.management.journal;
        j.capacity = capacity.max(1);
        j.events.drain(..j.events.len().saturating_sub(j.capacity));
    }

    pub(in crate::router) fn node_event(
        &mut self,
        node: NodeId,
        kind: ClusterEventKind,
        detail: &str,
    ) {
        let operation = self.current_operation(node);
        let (incarnation, generation) = self
            .cluster
            .node(node)
            .map(|n| (n.incarnation, n.assignment_generation))
            .or_else(|| {
                self.fence_target(node)
                    .map(|t| (t.incarnation, t.generation))
            })
            .or_else(|| {
                operation
                    .and_then(|id| self.operation(id).map(|op| (op.incarnation, op.generation)))
            })
            .expect("an event belongs to a live node, operation or retired workload");
        let j = &mut self.management.journal;
        j.sequence += 1;
        if j.events.len() == j.capacity {
            j.events.pop_front();
        }
        if obs::enabled() {
            // Free-form controller and node descriptions may contain secrets.
            let mut event = obs::Event::new("router", kind.event_name())
                .audit()
                .num("master_epoch", j.epoch)
                .num("journal_sequence", j.sequence)
                .num("node", node.0.into())
                .num("incarnation", incarnation.0)
                .num("assignment_generation", generation);
            if let Some(id) = operation {
                event = event.num("operation", id);
                if let Some(op) = self.management.operations.get(&id) {
                    let origin = match op.origin {
                        OperationOrigin::Admin => "admin",
                        OperationOrigin::NodeAgent => "node_agent",
                        OperationOrigin::ClusterPolicy => "cluster_policy",
                        OperationOrigin::Embedded => "embedded",
                    };
                    event = event
                        .label("operation_kind", op.kind)
                        .label("origin", origin);
                }
            }
            use ClusterEventKind::*;
            match kind {
                NodeLost | OperationFailed | MigrationFailed | WorkloadFailed => event.error(),
                DrainTimedOut | IoFencePending | NodeSuspected | OperationTimedOut
                | OperationRejected | ShutdownRejected => event.warn(),
                _ => event,
            }
            .emit();
        }
        j.events.push_back(ClusterEvent {
            epoch: j.epoch.to_string(),
            sequence: j.sequence,
            timestamp_ms: millis(),
            node_id: node,
            incarnation,
            generation,
            operation,
            kind,
            detail: detail.to_owned(),
        });
        if !j.observers.is_empty() {
            let event = j.events.back().unwrap();
            let state = self.cluster.node(node);
            j.observers
                .retain(|observer| observer.publish(event, state));
        }
    }

    pub(in crate::router) fn request_capacity(&mut self, node: NodeId, reason: &str) {
        self.node_event(node, ClusterEventKind::CapacityRequested, reason);
    }

    /// An expired cursor requires a snapshot with a fresh epoch and sequence.
    pub fn events_since(&self, epoch: Option<u64>, after: Option<u64>) -> EventPage<'_> {
        const PAGE: usize = 128;
        let j = &self.management.journal;
        let oldest = j.sequence - j.events.len() as u64;
        let reset = epoch.is_some_and(|e| e != j.epoch)
            || after.is_some_and(|s| s < oldest || s > j.sequence);
        let start = if reset {
            j.events.len()
        } else {
            after.map_or(j.events.len().saturating_sub(PAGE), |s| {
                (s - oldest) as usize
            })
        };
        let end = (start + PAGE).min(j.events.len());
        EventPage {
            predecessor: j.predecessor.as_ref(),
            epoch: j.epoch.to_string(),
            sequence: oldest + end as u64,
            reset,
            events: j.events.range(start..end).collect(),
        }
    }
}

/// Last event committed on the preceding master, scoped to its own stream.
#[derive(Debug, Serialize, Deserialize)]
pub struct EventCursor {
    pub epoch: String,
    pub sequence: u64,
}

impl Journal {
    pub(super) fn cursor(&self) -> EventCursor {
        EventCursor {
            epoch: self.epoch.to_string(),
            sequence: self.sequence,
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn install_predecessor(&mut self, cursor: EventCursor, capacity: usize) {
        // Observers and the new process identity belong to this host. Replaying
        // the predecessor's events would publish their hook side effects twice.
        self.predecessor = Some(cursor);
        self.sequence = 0;
        self.events.clear();
        self.capacity = capacity;
    }
}
