//! Configurable admission and recovery policies for managed workers.
use crate::router::{
    JoinDecision, NodeAdmissionPolicy, NodeJoinView, NodeLifecyclePolicy, NodeLossReason,
    RecoveryPlan,
};
use crate::{NodeState, RouterConfig};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    time::Duration,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct MembershipConfig {
    pub allow_dynamic_join: bool,
    pub allow_rejoin: bool,
    pub allow_live_replacement: bool,
    pub required_labels: BTreeMap<String, String>,
    pub standby: bool,
}

impl Default for MembershipConfig {
    fn default() -> Self {
        Self {
            allow_dynamic_join: true,
            allow_rejoin: true,
            allow_live_replacement: false,
            required_labels: Default::default(),
            standby: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct RecoveryConfig {
    pub request_replacement: bool,
    pub rebalance_on_loss: bool,
    pub max_prefill_retries: u8,
    pub max_replica_crash_retries: u8,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        let router = RouterConfig::default();
        Self {
            request_replacement: false,
            rebalance_on_loss: false,
            max_prefill_retries: router.max_prefill_retries,
            max_replica_crash_retries: router.max_replica_crash_retries,
        }
    }
}

pub struct DefaultAdmission {
    membership: MembershipConfig,
    names: HashSet<String>,
}

impl DefaultAdmission {
    pub fn new(membership: MembershipConfig, names: impl IntoIterator<Item = String>) -> Self {
        Self {
            membership,
            names: names.into_iter().collect(),
        }
    }
}

impl NodeAdmissionPolicy for DefaultAdmission {
    fn migration_binding(&self) -> Option<Vec<u8>> {
        let names: std::collections::BTreeSet<_> = self.names.iter().collect();
        postcard::to_stdvec(&("default-admission/v1", &self.membership, names)).ok()
    }

    fn admit(&mut self, view: &NodeJoinView<'_>) -> JoinDecision {
        let cfg = &self.membership;
        if (!cfg.allow_dynamic_join && !self.names.contains(view.name))
            || cfg
                .required_labels
                .iter()
                .any(|(key, value)| view.hello.labels.get(key) != Some(value))
        {
            return JoinDecision::Reject;
        }
        if view.live_owner.is_some() && !cfg.allow_live_replacement {
            return JoinDecision::RetryLater;
        }
        if cfg.standby {
            JoinDecision::Standby
        } else {
            JoinDecision::Accept
        }
    }
}

pub struct DefaultLifecycle {
    suspect_grace: Duration,
    recovery: RecoveryConfig,
    allow_rejoin: bool,
}

impl DefaultLifecycle {
    pub fn new(suspect_grace: Duration, recovery: RecoveryConfig, allow_rejoin: bool) -> Self {
        Self {
            suspect_grace,
            recovery,
            allow_rejoin,
        }
    }
}

impl NodeLifecyclePolicy for DefaultLifecycle {
    fn migration_binding(&self) -> Option<Vec<u8>> {
        postcard::to_stdvec(&(
            "default-lifecycle/v1",
            self.suspect_grace,
            self.recovery,
            self.allow_rejoin,
        ))
        .ok()
    }

    fn on_suspect(&self, _node: &NodeState) -> Duration {
        self.suspect_grace
    }

    fn on_lost(&mut self, _node: &NodeState, reason: NodeLossReason) -> RecoveryPlan {
        // A takeover already has a successor. A capacity request here would
        // allocate twice for the same logical worker.
        if matches!(reason, NodeLossReason::Superseded) {
            return RecoveryPlan::default();
        }
        RecoveryPlan {
            block_rejoin: !self.allow_rejoin,
            request_capacity: self.recovery.request_replacement,
            rebalance: self.recovery.rebalance_on_loss,
        }
    }

    fn on_workload_failure(&mut self, _node: &NodeState) -> bool {
        self.recovery.request_replacement
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn static_membership_checks_names_and_labels_before_standby() {
        let mut policy = DefaultAdmission {
            membership: MembershipConfig {
                allow_dynamic_join: false,
                required_labels: BTreeMap::from([("rack".into(), "east".into())]),
                standby: true,
                ..Default::default()
            },
            names: HashSet::from(["worker".into()]),
        };
        let mut hello = crate::wire::NodeHelloReq {
            await_controller: false,
            node_name: "worker".into(),
            proc_name: "agent".into(),
            control_ep: "node".into(),
            link_addr: None,
            transport_peer_addr: "local".into(),
            incarnation: crate::IncarnationId(1),
            labels: Default::default(),
            role_hint: None,
            inventory: Default::default(),
        };
        let cluster = crate::ClusterState::new();
        let mut decide = |hello: &crate::wire::NodeHelloReq| {
            policy.admit(&NodeJoinView {
                name: &hello.node_name,
                hello,
                cluster: &cluster,
                live_owner: None,
            })
        };
        assert_eq!(decide(&hello), JoinDecision::Reject);
        hello.labels.insert("rack".into(), "east".into());
        assert_eq!(decide(&hello), JoinDecision::Standby);
        hello.node_name = "other".into();
        assert_eq!(decide(&hello), JoinDecision::Reject);
    }
}
