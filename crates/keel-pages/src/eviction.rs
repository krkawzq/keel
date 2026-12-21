//! Retention decisions on the pressure path. The directory owns all mutation.

use crate::PoolId;
use std::time::Duration;

/// A nonterminal LRU candidate. Pool IDs are local to the directory.
/// A segment can span multiple kinds and have copies in several pools.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct EvictionCandidate {
    pub pool: PoolId,
    pub next_pool: PoolId,
    /// Logical pages across the entire segment.
    pub pages: u32,
    pub is_leaf: bool,
    /// Time since ordinary lease release, bounded by policy enablement.
    pub idle: Duration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvictionAction {
    /// Use the configured pool chain.
    FollowChain,
    /// Skip downstream allocation if the directory can safely discard here.
    TryDiscard,
}

/// Runs synchronously on the directory owner, possibly under a cache lock.
/// Decisions must be bounded, nonblocking and safe to repeat on retries.
pub trait EvictionPolicy: Send {
    fn decide(&self, candidate: &EvictionCandidate) -> EvictionAction;
}

/// Soft idle limit evaluated only when pressure selects a segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleExpiration(Duration);

impl IdleExpiration {
    /// Zero disables expiration.
    pub fn new(max_idle: Duration) -> Option<Self> {
        (!max_idle.is_zero()).then_some(Self(max_idle))
    }
}

impl EvictionPolicy for IdleExpiration {
    fn decide(&self, candidate: &EvictionCandidate) -> EvictionAction {
        if candidate.idle >= self.0 {
            EvictionAction::TryDiscard
        } else {
            EvictionAction::FollowChain
        }
    }
}

/// Cumulative decisions at a source pool, including synchronous allocation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EvictionStats {
    pub policy_evaluations: u64,
    pub discard_requests: u64,
    pub discard_redundant: u64,
    pub discard_leaves: u64,
    pub discard_pages: u64,
    pub discard_fallbacks: u64,
}
