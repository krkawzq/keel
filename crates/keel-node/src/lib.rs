//! Model-agnostic Node Master runtime orchestrating Replicas, KvMover, RegionCatalog,
//! StreamTable, and `keel-link`.

mod agent;
mod config;
pub mod connect;
mod control;
pub use control::NodeControl;
pub mod devices;
pub mod execution;
mod group;
mod handoff;
pub mod launch;
pub use group::{CachePartitions, ReplicaGroup, RequestReplicaSpec};
mod master;
mod output;
mod pools;
pub use output::RenderOutputFactory;
mod runtime;
pub mod stream_bridge;

pub use agent::{
    AgentEvent, AgentObserver, BuiltNodeWorkload, DisconnectPolicy, NodeAgent, NodeAgentConfig,
    WorkloadContext, WorkloadFactory, WorkloadOptions,
};
pub use config::{
    FrontierBudgetConfig, FrontierPoolAttachment, HostPoolAttachment, ManagedReplicaSpec,
    NodeMasterConfig, ReplicaColdRebuilder, RoleRestartRebuilder, StoragePoolAttachment,
    validate_frontier_tier,
};
pub use master::{NodeError, NodeLifecycleSignal, NodeMaster};
pub use pools::{FrontierTierPlan, HostTierPlan, PendingPools, PoolBuilder};
pub use runtime::NodeMasterSource;
pub use stream_bridge::ChunkQueue;

/// Model-supplied factory building a [`keel_stream::StreamInit`] (output parser, detokenizer,
/// and stop strings) for one Decode request from opaque `output_init` metadata.
pub trait StreamOutputFactory: Send + Sync {
    fn build_stream(
        &self,
        model_id: &str,
        output_init: &[u8],
        stop_strings: Vec<String>,
    ) -> Result<keel_stream::StreamInit, String>;

    /// Models may defer tool publication until validation if the producer can retry.
    fn build_stream_for_generation(
        &self,
        model_id: &str,
        output_init: &[u8],
        stop_strings: Vec<String>,
        _retryable: bool,
    ) -> Result<keel_stream::StreamInit, String> {
        self.build_stream(model_id, output_init, stop_strings)
    }

    /// Choose publication boundaries for a buffered response or a live stream.
    fn build_stream_for_delivery(
        &self,
        model_id: &str,
        output_init: &[u8],
        stop_strings: Vec<String>,
        retryable: bool,
        _streaming: bool,
    ) -> Result<keel_stream::StreamInit, String> {
        self.build_stream_for_generation(model_id, output_init, stop_strings, retryable)
    }
}
