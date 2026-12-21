//! Managed deployments can choose membership, recovery and evacuation
//! defaults separately from request placement and role balancing.
use super::config::{KvMigrationToml, MasterConfig};
use super::serving::Deployment;
use keel_qos::QosPolicy;
pub use keel_router::membership::{
    DefaultAdmission, DefaultLifecycle, MembershipConfig, RecoveryConfig,
};
use keel_router::router::{CacheDisposition, DrainSpec, RequestDisposition, TimeoutAction};
use keel_router::{Router, RouterConfig};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ManagementConfig {
    pub heartbeat_timeout_secs: u64,
    pub startup_timeout_secs: u64,
    pub suspect_grace_secs: u64,
    pub membership: MembershipConfig,
    pub recovery: RecoveryConfig,
    pub migration: KvMigrationToml,
    pub drain: DrainConfig,
    pub events: EventConfig,
}

impl Default for ManagementConfig {
    fn default() -> Self {
        Self {
            heartbeat_timeout_secs: RouterConfig::default()
                .heartbeat_timeout
                .unwrap_or_default()
                .as_secs(),
            startup_timeout_secs: 1800,
            suspect_grace_secs: 0,
            membership: Default::default(),
            recovery: Default::default(),
            migration: Default::default(),
            drain: Default::default(),
            events: Default::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct DrainConfig {
    pub timeout_secs: u64,
    pub request_policy: RequestDisposition,
    pub cache_policy: CacheDisposition,
    pub on_timeout: TimeoutAction,
}

impl Default for DrainConfig {
    fn default() -> Self {
        let spec = DrainSpec::default();
        Self {
            timeout_secs: RouterConfig::default().default_drain_timeout.as_secs(),
            request_policy: spec.requests,
            cache_policy: spec.cache,
            on_timeout: spec.on_timeout,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct EventConfig {
    pub capacity: usize,
}

impl Default for EventConfig {
    fn default() -> Self {
        Self { capacity: 65536 }
    }
}

impl ManagementConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.startup_timeout_secs == 0 {
            return Err("management.startup_timeout_secs must be positive".into());
        }
        let now = Instant::now();
        for secs in [
            self.startup_timeout_secs,
            self.heartbeat_timeout_secs,
            self.suspect_grace_secs,
            self.drain.timeout_secs,
        ] {
            if now.checked_add(Duration::from_secs(secs)).is_none()
                || secs.checked_mul(1000).is_none()
            {
                return Err("management timeout out of range".into());
            }
        }
        if self.drain.cache_policy == CacheDisposition::Retain {
            return Err(
                "management.drain.cache_policy requires evacuate or discard to stop a workload"
                    .into(),
            );
        }
        if self.events.capacity == 0 {
            return Err("management.events.capacity must be positive".into());
        }
        if self
            .membership
            .required_labels
            .keys()
            .any(|name| name.trim().is_empty())
        {
            return Err("management.membership.required_labels keys must be nonempty".into());
        }
        let m = &self.migration;
        if m.max_in_flight_batches == 0
            || m.max_slots_per_batch == 0
            || [
                m.max_in_flight_bytes,
                m.max_batch_bytes,
                m.bandwidth_bytes_per_sec,
            ]
            .contains(&Some(0))
        {
            return Err("management.migration budgets must be positive".into());
        }
        Ok(())
    }
}

pub(super) fn install<D: Deployment>(cfg: &MasterConfig<D>, router: &mut Router<QosPolicy>) {
    let settings = &cfg.management;
    router.configure_history(settings.events.capacity);
    router.set_startup_timeout(Duration::from_secs(settings.startup_timeout_secs));
    router.set_drain_defaults(DrainSpec {
        requests: settings.drain.request_policy,
        cache: settings.drain.cache_policy,
        on_timeout: settings.drain.on_timeout,
        ..Default::default()
    });
    if settings.membership.allow_rejoin {
        router.clear_rejoin_blocks();
    }
    router.set_node_admission(DefaultAdmission::new(
        settings.membership.clone(),
        cfg.roles.configured_nodes().into_iter().map(str::to_owned),
    ));
    router.set_lifecycle_policy(DefaultLifecycle::new(
        Duration::from_secs(settings.suspect_grace_secs),
        settings.recovery,
        settings.membership.allow_rejoin,
    ));
    D::management(cfg, router);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MasterRouterConfig;

    #[test]
    fn management_limits_translate_to_router_config() {
        let cfg: ManagementConfig = toml::from_str(
            r#"
            heartbeat_timeout_secs = 0
            startup_timeout_secs = 1200
            suspect_grace_secs = 8

            [membership]
            required_labels = { rack = "east" }
            standby = true

            [recovery]
            max_prefill_retries = 3

            [drain]
            timeout_secs = 77
            on_timeout = "abort"

            [migration]
            bandwidth_bytes_per_sec = 1024
            max_batch_bytes = 512
        "#,
        )
        .unwrap();
        cfg.validate().unwrap();
        let router = MasterRouterConfig::default().to_router_config(&cfg);
        assert_eq!(router.default_drain_timeout, Duration::from_secs(77));
        assert_eq!(router.heartbeat_timeout, None);
        assert_eq!(router.max_prefill_retries, 3);
        assert_eq!(
            router.default_kv_migration.bandwidth_bytes_per_sec,
            Some(1024)
        );
        assert_eq!(router.default_kv_migration.max_batch_bytes, Some(512));
        assert_eq!(
            toml::from_str::<ManagementConfig>(&toml::to_string(&cfg).unwrap()).unwrap(),
            cfg
        );
    }

    #[test]
    fn management_rejects_unusable_budgets_and_deadlines() {
        for text in [
            "[events]\ncapacity=0",
            "[drain]\ncache_policy='retain'",
            "[migration]\nmax_slots_per_batch=0",
            "[migration]\nmax_in_flight_bytes=0",
            "startup_timeout_secs=0",
            "heartbeat_timeout_secs=9223372036854775807",
        ] {
            assert!(
                toml::from_str::<ManagementConfig>(text)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
    }
}
