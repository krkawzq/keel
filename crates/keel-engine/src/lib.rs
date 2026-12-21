//! Poll-driven Master-side inference replica, KV cache control, and batch scheduling.

mod journal;
mod memory;
pub mod planning;
pub use memory::MemoryPolicy;
pub mod cache;
pub mod catalog;
pub mod component;
mod components;
mod host;
mod kv_pool;
mod layout;
mod packing;
pub use packing::{KvPacking, PackingBacking, PlanarTailFormat};
pub mod mover;
mod output;
mod replica;
mod session;
pub use journal::{StepFeedback, StepResultDecoder};
pub use session::{EngineSession, RestartMode, SessionDriver, select_plan};
pub mod runtime;
pub mod sched;
mod suffix;
pub mod transfer;
pub use transfer::*;

pub use cache::*;
pub use catalog::{CatalogError, RegionCatalog, RemoteRegionSpec};
pub use component::{
    AuxBuffer, AuxBufferHandle, CompletionCx, CompletionHost, ComponentError, ComponentHost,
    ComponentPorts, ComponentRegistration, ComponentSet, ExtSink, Gate, IdleCx, IoCx, MemberView,
    OpCx, OpSchedule, PlanCheck, ReplicaComponent, RoleBinding, RoleBuffers, SeqEnd, SeqFacts,
    StepCx, StepFill, SubmittedStep,
};
pub use components::media::{MediaComponent, MediaPort, VisionBatchPolicy};
pub use host::{
    FrontierGroupGeometry, FrontierGroupSlots, FrontierKindSizing, FrontierTierCapacity,
    HostFrontierArena, HostFrontierConfig, HostPool, HostPoolConfig, HostPoolError,
    PersistentCapacity, persistent_geometry,
};
pub use kv_pool::{KvBacking, KvPool, KvPoolError, KvPoolSpec, LeasedRegions, RetiredWorkspace};
pub use layout::{
    LayoutError, Layouts, RankPlace, RegionTopology, TopologyRegistry, packed_geometry,
    packed_geometry_with_placements, planar_geometry,
};
pub use mover::{KvMover, KvMoverSource};
pub use output::Output;
pub use replica::{
    ChunkedRestoreConfig, ChunkedRestoreStats, DetachedEngineClient, ExternalAdmit, Handoff,
    MAX_SEAL_RANGE_PAGES, Notice, PrefillSeqProgress, ProfileSettings, ProgressTimeouts,
    RecoveryPolicy, RecoveryStatus, Replica, ReplicaBuilder, ReplicaConfig, ReplicaDefaults,
    ReplicaError, ReplicaSchedMetrics, Request, RetryStats, RoleRestartPlan, SpeculationOptions,
    compatible_for_role_switch, is_hardware_fault, retry_seed,
};
mod coordinator;
mod request;
pub use coordinator::*;
pub use runtime::*;
pub use sched::{
    Advance, AuxDemand, BatchPolicy, DefaultPolicy, ExecutionRound, MemberPlan, Phase,
    PrefillAssemblyConfig, PrefillRequestDirective, PrefixHit, RestorePlan, SchedView, SeqView,
    SpecAcceptanceTracker, StepPlan, VerifyObservation,
};

pub use keel_scheduling::prefix::MediaInput;

/// Preprocessed RGB8 image payload staged by Master for Prefill Engine Vision encoding.
#[derive(Debug, Clone)]
pub struct MediaPixels {
    pub media_id: [u8; 16],
    pub width: u32,
    pub height: u32,
    pub grid_h: u16,
    pub grid_w: u16,
    pub rgb8: Vec<u8>,
}

/// The model supplies numerical boundaries and model-specific records. The
/// journal owns cursor validation, write protection and slot generations.
pub trait ReplayAdapter: Send + Sync {
    /// Evaluated at bind and replacement. Every planner uses the resulting
    /// capability projection, including the router on a different host.
    fn requirements(
        &self,
        caps: &keel_engine_protocol::Capabilities,
    ) -> keel_engine_protocol::ReplayRequirements;
    /// Minimum number of consecutive positions read by a draft, including
    /// its anchor. Zero means the logical verification width is sufficient.
    fn draft_block_rows(&self) -> u32 {
        0
    }
    /// Read a completed host snapshot while its transfer lease is still held.
    fn saved_frontier(
        &self,
        _bytes: &[u8],
        _position: u64,
    ) -> Option<(keel_pages::GroupIntervals, keel_pages::ResidualValidity)> {
        None
    }
    fn prefill(
        &self,
        registry: &keel_engine_protocol::ExtensionRegistry,
        prompt: u64,
        start: u64,
        end: u64,
        protected: u64,
        plan: Option<&keel_scheduling::kv::RestorePlan>,
    ) -> Result<Option<(u16, Vec<u8>)>, String>;
    /// Whether the negotiated engine can reconstruct the consumed input at this cut.
    fn supports_retry(
        &self,
        _registry: &keel_engine_protocol::ExtensionRegistry,
        _media: &[MediaInput],
        _end: u64,
    ) -> bool {
        true
    }
    /// Additional model-specific state for an in-place output retry.
    fn retry_restore(
        &self,
        _registry: &keel_engine_protocol::ExtensionRegistry,
        _request: &Request,
        _history: &[u32],
        _end: u64,
    ) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        registry: &keel_engine_protocol::ExtensionRegistry,
        prompt: &[u32],
        history: &[u32],
        end: u64,
        plan: Option<&keel_scheduling::kv::RestorePlan>,
    ) -> Result<Vec<u8>, String>;
}

/// Engines whose native operations already implement the selected policy do
/// not require any adapter-specific extension payloads.
impl ReplayAdapter for keel_engine_protocol::ReplayRequirements {
    fn requirements(&self, _: &keel_engine_protocol::Capabilities) -> Self {
        self.clone()
    }

    fn prefill(
        &self,
        _: &keel_engine_protocol::ExtensionRegistry,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: Option<&keel_scheduling::kv::RestorePlan>,
    ) -> Result<Option<(u16, Vec<u8>)>, String> {
        Ok(None)
    }

    fn restore(
        &self,
        _: &keel_engine_protocol::ExtensionRegistry,
        _: &[u32],
        _: &[u32],
        _: u64,
        _: Option<&keel_scheduling::kv::RestorePlan>,
    ) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
}
