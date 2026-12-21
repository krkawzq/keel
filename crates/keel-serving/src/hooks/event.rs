use super::*;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookMode {
    #[default]
    Async,
    Wait,
    Gate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceRole {
    Master,
    Node,
    Gateway,
    Router,
    StandaloneNode,
    AllInOne,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    Sigterm,
    Sigint,
    HostShutdown,
    AdminShutdown,
    Disconnect,
    Fenced,
    StartupFailure,
    RuntimeFailure,
    WorkloadStop,
    Reassign,
    DrainTimeout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Graceful,
    Forced,
    Timeout,
    Failed,
    Interrupted,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HookFilter {
    pub role: Vec<ServiceRole>,
    pub reason: Vec<Reason>,
    pub outcome: Vec<Outcome>,
}

impl HookFilter {
    pub(super) fn matches(&self, role: ServiceRole, data: &LifecycleData) -> bool {
        (self.role.is_empty() || self.role.contains(&role))
            && (self.reason.is_empty() || data.reason.is_some_and(|v| self.reason.contains(&v)))
            && (self.outcome.is_empty() || data.outcome.is_some_and(|v| self.outcome.contains(&v)))
    }
}

macro_rules! events {
    ($($kind:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
        pub enum LifecycleEvent { $(#[serde(rename=$name)] $kind),+ }
        impl LifecycleEvent {
            pub fn parse(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$kind),)+ _ => None }
            }
            pub fn name(self) -> &'static str {
                match self { $(Self::$kind => $name),+ }
            }
        }
    };
}
events! {
    ServiceStarting => "service.starting", ServiceBound => "service.bound",
    ServiceReady => "service.ready", ServiceStopping => "service.stopping",
    ServiceStopped => "service.stopped", ServiceFailed => "service.failed",
    Connected => "node.connected", Registered => "node.registered",
    Disconnected => "node.disconnected", Rejoining => "node.rejoining",
    Fenced => "node.fenced", Standby => "node.standby",
    ShutdownRequested => "node.shutdown_requested",
    WorkloadStarting => "workload.starting", Built => "workload.built",
    Ready => "workload.ready", Draining => "workload.draining",
    Drained => "workload.drained", Stopping => "workload.stopping",
    Stopped => "workload.stopped", Failed => "workload.failed",
    StorageOpened => "storage.opened", StorageReleased => "storage.released",
    StorageFailed => "storage.failed",
}

impl LifecycleEvent {
    pub fn supports(self, role: ServiceRole, mode: HookMode) -> bool {
        use LifecycleEvent::*;
        let role_ok = match self {
            ServiceStarting | ServiceBound | ServiceReady | ServiceStopping | ServiceStopped
            | ServiceFailed => true,
            StorageOpened | StorageReleased | StorageFailed => matches!(
                role,
                ServiceRole::Node | ServiceRole::StandaloneNode | ServiceRole::AllInOne
            ),
            _ => role == ServiceRole::Node,
        };
        role_ok
            && match mode {
                HookMode::Async => true,
                HookMode::Gate => matches!(self, ServiceStarting | WorkloadStarting),
                HookMode::Wait => matches!(
                    self,
                    ServiceStarting
                        | ServiceStopping
                        | ServiceStopped
                        | WorkloadStarting
                        | Stopping
                        | Stopped
                        | StorageReleased
                ),
            }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct StorageData {
    pub path: std::path::PathBuf,
    pub priority: u16,
    pub scope: &'static str,
    pub file_lifetime: crate::config::FileLifetime,
    /// Exclusive inode ownership never implies ownership of the parent directory.
    pub owned: bool,
    pub released: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LifecycleData {
    pub reason: Option<Reason>,
    pub outcome: Option<Outcome>,
    pub node_name: Option<String>,
    pub node_id: Option<keel_router::NodeId>,
    pub incarnation: Option<u64>,
    pub generation: Option<u64>,
    pub drain_completed: bool,
    pub quarantined: bool,
    pub storage: Vec<StorageData>,
    pub endpoints: std::collections::BTreeMap<&'static str, String>,
}

#[derive(Debug, Serialize)]
pub struct LifecycleRequest<'a> {
    pub hook: &'a str,
    pub event: LifecycleEvent,
    pub delivery_id: &'a str,
    pub attempt: u32,
    pub role: ServiceRole,
    pub service_id: &'a str,
    pub timestamp_ms: u64,
    pub remaining_ms: u64,
    pub payload: &'a LifecycleData,
}

pub trait LifecycleHook: Send + 'static {
    fn handle(&mut self, request: &LifecycleRequest<'_>, context: &HookContext<'_>) -> HookOutcome;
}
impl<F> LifecycleHook for F
where
    F: FnMut(&LifecycleRequest<'_>, &HookContext<'_>) -> HookOutcome + Send + 'static,
{
    fn handle(&mut self, request: &LifecycleRequest<'_>, context: &HookContext<'_>) -> HookOutcome {
        self(request, context)
    }
}
