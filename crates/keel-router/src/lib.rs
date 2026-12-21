//! Cluster-wide scheduling framework for PD disaggregation, pooled multi-tier KV cache,
//! and pooled Host preprocessing (`docs/components/router.md`).
//!
//! `keel-router` provides the mechanism layer (global `keel-pages` directory, multi-level
//! Host KV pooling, post-preprocessing queues, PD lifecycle state machine, and `keel-link`
//! control-plane protocol). Install a [`RouterPolicy`] from `keel-qos` or an application.

pub mod cache;
pub mod chunk_dir;
mod chunk_service;
mod chunk_wire;
pub mod cluster;
pub mod ids;
pub mod membership;
pub mod migration;
mod packed;
pub mod policy;
mod query_pool;
pub mod queue;
pub mod resource;
pub mod router;
pub mod runtime;
mod runtime_tuning;
pub mod tier;
pub mod topology;
pub use topology::{ExecutionGroup, MemberAssignment, MemberPlan, Parallelism};
pub mod usage;
pub use usage::{DispatchFacts, UsageEncoder, UsageObservation, UsagePolicy};
pub mod vision;
pub mod wire;

pub use cache::{
    AdmitParams, AdmitResult, ClusterCache, ClusterCacheError, EvacuateOutcome, EvictionFactory,
    MigrationBatch, PoolOccupancy, PrefixQueryResult, ReclaimOutcome, ReclaimPlan, ReclaimProgress,
    SlotLocation,
};
pub use cluster::{
    ClusterState, HeartbeatOutcome, HostPoolState, NodeState, PreprocessWorkerState, RegionMeta,
    ReplicaState, StagingGrant,
};
pub use ids::{
    AssignedPreprocessSpec, AssignedReplicaSpec, AssignedStorageSpec, BillSalt, BillingIdentity,
    BoundaryGrant, CacheDomain, CacheTier, EncodedChunk, EngineExtra, GpuInfo, HandoffDesc,
    HardwareInventory, IncarnationId, IngressReturn, KeyHints, KvMigrationProgress,
    KvMigrationSpec, LeaseId, MediaBlobRef, MediaSpanInput, MigrationMode, MigrationTargetPolicy,
    NodeAssignment, NodeId, NodeLifecycle, PageKey, PartWire, PhysicalNamespace, PinId, PoolId,
    PrefillAssemblyConfig, PrefillRequestDirective, PreprocessedJob, PromptUsage, RegionExport,
    RegionId, ReplicaId, ReplicaRole, ReqId, ResponseHead, SlotCopy, SlotRef, StorageScope,
    StorageVolumeSpec, TicketId, TierId, UsageContinuation,
};
pub use migration::{
    CacheMigrationPolicy, KvMigrationManager, MigrationPreview, MigrationStepOutput,
    MigrationTargetView,
};
pub use policy::{
    CachePolicy, CachePoolView, CompositePolicy, DecodeDecision, DecodeJobView, DecodePlacement,
    DecodePolicy, DecodeSchedView, DecodeSelectAction, DecodeTierPressure, DecodeTierView,
    HandoffLeadPolicy, NodeAssigner, PreTransferAction, PrefillDispatch, PrefillPolicy,
    PrefillProgressView, PrefillSchedView, PreprocessClusterView, PreprocessDecision,
    PreprocessHint, PreprocessPolicy, QueuedDecodeView, QueuedPrefillView, RouterPolicy, defaults,
    defaults::LeadStepHandoffPolicy,
};
pub use queue::{
    DecodeQueue, DecodeQueueEntry, HandoffLocation, PrefillQueue, PrefillQueueEntry,
    PrefillQueueError,
};
pub use router::*;
pub use runtime::RouterSource;
pub use wire::{ReplicaHealthState, ReplicaRecoveryMode};
