//! Service configuration joins independent policies at the serving boundary.
use super::billing::BillingConfig;
use keel_qos::QosConfig;
use keel_router::PhysicalNamespace;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ServiceFile")]
pub struct ServiceConfig {
    pub physical: PhysicalNamespace,
    pub billing: BillingConfig,
    #[serde(flatten)]
    pub scheduling: QosConfig,
}

// Parse the remaining keys as a strict object to catch misspelled options.
#[derive(Deserialize, Default)]
#[serde(default)]
struct ServiceFile {
    physical: PhysicalNamespace,
    billing: BillingConfig,
    #[serde(flatten)]
    scheduling: serde_json::Map<String, serde_json::Value>,
}

impl TryFrom<ServiceFile> for ServiceConfig {
    type Error = String;
    fn try_from(raw: ServiceFile) -> Result<Self, String> {
        Ok(Self {
            physical: raw.physical,
            billing: raw.billing,
            scheduling: serde_json::from_value(serde_json::Value::Object(raw.scheduling))
                .map_err(|e| e.to_string())?,
        })
    }
}

impl ServiceConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.scheduling.validate()?;
        self.billing.validate()?;
        if !self.scheduling.groups.is_empty()
            && let Some(unknown) = self
                .billing
                .tier_domains
                .keys()
                .find(|tier| self.scheduling.group(tier).is_none())
        {
            return Err(format!("unknown billing tier {unknown:?}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn config_cross_checks_tiers_and_rejects_unknown_keys() {
        assert!(toml::from_str::<ServiceConfig>("prefil_share = 1").is_err());
        let bad: ServiceConfig =
            toml::from_str("[[groups]]\ntier = 'fast'\n[billing.tier_domains]\nfats = 'shared'")
                .unwrap();
        assert!(bad.validate().is_err());
        let cfg = ServiceConfig::default();
        assert_eq!(
            toml::from_str::<ServiceConfig>(&toml::to_string(&cfg).unwrap()).unwrap(),
            cfg
        );
    }
}
