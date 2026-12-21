//! Optional model policy for response accounting. Logical observations
//! belong to requests, while physical matches belong to attempts.
use crate::{
    PageKey, PreprocessedJob, ReqId,
    wire::{HistoryStats, TrimSaltReply, TrimSaltReq},
};
use serde::{Deserialize, Serialize};

/// Snapshot taken before dispatch, in tokens. The scheduler supplies the
/// best eligible candidate independently of the actual lease.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct DispatchFacts {
    pub prompt_tokens: u32,
    pub physical_tokens: u32,
    pub best_candidate_tokens: u32,
}

/// Saved across transparent retries, including retries from the decode queue.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct UsageObservation {
    /// None means no authoritative observation. Some(0) is a known miss.
    pub history_tokens: Option<u32>,
    /// Request chained keys for complete output pages on successful finish.
    pub continuation: Option<crate::UsageContinuation>,
}

/// Router-lifetime counters. Token totals count one successful terminal
/// per logical request and reflect the final dispatched attempt.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheUsageGroup {
    pub model: String,
    pub tier: String,
    pub domain: Option<String>,
    pub overflow: bool,
    pub admitted: u64,
    pub inflight: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub retries: u64,
    pub dispatch_failures: u64,
    pub observations: u64,
    pub commits: u64,
    pub finishes: u64,
    pub stage_ns: u64,
    pub stage_max_ns: u64,
    pub observe_ns: u64,
    pub observe_max_ns: u64,
    pub commit_ns: u64,
    pub commit_max_ns: u64,
    pub finish_ns: u64,
    pub finish_max_ns: u64,
    pub stage_p50_ns: u64,
    pub stage_p99_ns: u64,
    pub observe_p50_ns: u64,
    pub observe_p99_ns: u64,
    pub commit_p50_ns: u64,
    pub commit_p99_ns: u64,
    pub finish_p50_ns: u64,
    pub finish_p99_ns: u64,
    pub prompt_tokens: u64,
    pub physical_tokens: u64,
    pub best_candidate_tokens: u64,
    pub gap_tokens: u64,
    pub history_requests: u64,
    pub history_tokens: u64,
    pub cached_tokens: u64,
    pub dropped_extensions: u64,
}

/// Encoding work detached at the usage cut, owned by the migration controller.
pub type UsageEncoder = Box<dyn FnOnce() -> Result<Vec<u8>, String> + Send>;

/// Request hooks run on the router owner thread and must not block on I/O.
pub trait UsagePolicy: Send + std::any::Any {
    /// Copy a bounded slice before the cut. Return true once ready to freeze.
    fn migration_precopy(&mut self) -> Result<bool, String> {
        Ok(true)
    }
    /// Pin the base and start recording before returning the encoder.
    fn migration_freeze(&mut self, origin: std::time::Instant) -> Result<UsageEncoder, String> {
        let bytes = self.migration_begin(origin)?;
        Ok(Box::new(move || Ok(bytes)))
    }
    /// Pin immutable state on the first capture. Policies without a large
    /// base can keep exporting a self-contained image at each cut.
    fn migration_begin(&mut self, _origin: std::time::Instant) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    /// Build a private base before the pause. The final import supplies
    /// the calibrated local time for the original source cut.
    fn migration_stage(&mut self, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            Ok(())
        } else {
            Err("unexpected usage policy base".into())
        }
    }
    /// Release any capture or staging buffers after abort or retirement.
    fn migration_release(&mut self) {}
    /// Capture the complete policy state (relative to the pinned base) at a router ownership boundary.
    /// The reference is the source monotonic instant at the base cut.
    fn migration_export(&self, _now: std::time::Instant) -> Result<Vec<u8>, String> {
        Err("usage policy does not support migration".into())
    }
    /// Install a complete image on a passive policy using the local instant
    /// corresponding to that same cut. Rejection must leave the policy intact.
    fn migration_import(&mut self, _data: &[u8], _now: std::time::Instant) -> Result<(), String> {
        Err("usage policy does not support migration".into())
    }
    /// Opaque policy input for preprocessing workers.
    fn preprocess_hint(&self) -> Vec<u8> {
        Vec::new()
    }
    /// Stable aggregate label. Never use the request's partition or salt.
    fn domain<'a>(&'a self, _job: &PreprocessedJob) -> Option<&'a str> {
        None
    }
    fn history_stats(&self) -> Vec<HistoryStats> {
        Vec::new()
    }
    /// Observe an immutable job on first lease acquisition. Optional prepared
    /// keys are moved separately so accounting cannot mutate execution inputs.
    /// After staging, the router clears the identity and key hints.
    fn stage(&mut self, _job: &PreprocessedJob, _keys: Vec<PageKey>) {}
    /// Read the prior coverage without publishing the prompt. A blocked
    /// transport can require a fresh observation before the next send.
    fn observe(&mut self, job: &PreprocessedJob) -> UsageObservation;
    /// Publish the staged prompt once, immediately after transport acceptance.
    fn commit(&mut self, _id: ReqId) {}
    /// Called per send using the first committed observation on retries.
    fn cached_tokens(
        &self,
        job: &PreprocessedJob,
        facts: DispatchFacts,
        observation: UsageObservation,
    ) -> u32;
    /// Release any staged state. None includes failures before commit.
    fn finish(&mut self, _id: ReqId, _extension: Option<&[PageKey]>) {}
    fn maintain(&mut self) {}

    /// Called by the shutdown owner after the policy leaves the router
    /// loop. Blocking storage operations are allowed here.
    fn save_snapshot(self: Box<Self>) -> std::io::Result<()> {
        Ok(())
    }
    /// Apply administrative limits to a partition across its domains.
    fn trim(&mut self, _req: &TrimSaltReq) -> TrimSaltReply {
        TrimSaltReply::default()
    }
}
