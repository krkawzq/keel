//! Cache history shares the deployment's stable hash and snapshot namespace.
use super::Deployment;
use keel_serving::Profile;
pub const NAMESPACE: &str = Deployment::NAMESPACE;
pub use crate::custom::billing::{
    BillingBasis, BillingConfig, DomainConfig, PendingPressure, SnapshotConfig, Unsalted,
};
use keel_router::{PageKey, PreprocessedJob};
pub type Billing = keel_serving::billing::Billing;

pub(crate) fn identity(req: &keel_protocol::Request) -> keel_router::BillingIdentity {
    crate::custom::billing::identity(NAMESPACE, req)
}
pub fn prepare_keys(job: &PreprocessedJob, hint: &[u8]) -> Option<(PageKey, Vec<PageKey>)> {
    crate::custom::billing::prepare_keys(NAMESPACE, job, hint)
}
