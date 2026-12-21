use super::*;
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BillingBasis {
    Physical,
    History,
    #[default]
    PhysicalAndHistory,
    BestAndHistory,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PendingPressure {
    /// Preserve the hit seen at staging, without adding any history.
    #[default]
    ReadOnly,
    /// Report zero cached tokens for this request.
    Miss,
    /// Report the final lease's physical prefix.
    Physical,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unsalted {
    #[default]
    Physical,
    Partition,
    Miss,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BillingConfig {
    pub snapshot: SnapshotConfig,
    /// Overrides keyed by a configured billing domain, never by salt.
    pub domains: BTreeMap<String, DomainConfig>,
    #[serde(flatten)]
    pub limits: HistoryLimits,
    pub max_pending_bytes: usize,
    pub basis: BillingBasis,
    pub pending_pressure: PendingPressure,
    pub accept_body_salt: bool,
    pub unsalted: Unsalted,
    pub tier_domains: BTreeMap<String, String>,
    pub block_tokens: u32,
    pub extend_output: bool,
}

impl Default for BillingConfig {
    fn default() -> Self {
        Self {
            snapshot: Default::default(),
            domains: Default::default(),
            limits: HistoryLimits::default(),
            max_pending_bytes: 128 << 20,
            basis: Default::default(),
            pending_pressure: Default::default(),
            unsalted: Default::default(),
            accept_body_salt: false,
            tier_domains: BTreeMap::new(),
            block_tokens: 64,
            extend_output: true,
        }
    }
}

impl BillingConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.storage("", "", PhysicalNamespace::Request)?.validate()
    }

    pub(super) fn storage(
        &self,
        namespace: &str,
        model: &str,
        physical: PhysicalNamespace,
    ) -> Result<HistoryConfig, String> {
        if self.block_tokens == 0 || self.max_pending_bytes == 0 {
            return Err("billing block_tokens and max_pending_bytes must be positive".into());
        }
        if self
            .tier_domains
            .keys()
            .any(|t| t.is_empty() || t.trim() != t)
        {
            return Err("invalid billing tier".into());
        }
        let mut domains = BTreeMap::new();
        for name in self.tier_domains.values() {
            let limits = self
                .domains
                .get(name)
                .map(|d| d.limits.clone())
                .unwrap_or_default();
            domains.insert(name.clone(), limits);
        }
        if domains.len() > 64 || domains.keys().any(|n| n.len() > 128) {
            return Err("billing supports at most 64 named domains of up to 128 bytes".into());
        }
        if let Some(name) = self.domains.keys().find(|n| !domains.contains_key(*n)) {
            return Err(format!("unknown billing domain {name:?}"));
        }
        self.snapshot.validate(&domains)?;
        let ns = match physical {
            PhysicalNamespace::Request => "request",
            PhysicalNamespace::Shared => "shared",
        };
        Ok(HistoryConfig {
            key_namespace: format!("{namespace}/{ns}/{}/{model}", self.block_tokens),
            limits: self.limits.clone(),
            domains,
        })
    }
}

#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DomainConfig {
    pub basis: Option<BillingBasis>,
    pub unsalted: Option<Unsalted>,
    pub extend_output: Option<bool>,
    #[serde(flatten)]
    pub limits: DomainLimits,
}

#[derive(Clone, Copy)]
pub(super) struct Policy {
    pub basis: BillingBasis,
    pub unsalted: Unsalted,
    pub extend_output: bool,
}

impl BillingConfig {
    pub(super) fn resolve(&self, name: Option<&str>) -> Policy {
        let d = name.and_then(|n| self.domains.get(n));
        Policy {
            basis: d.and_then(|d| d.basis).unwrap_or(self.basis),
            unsalted: d.and_then(|d| d.unsalted).unwrap_or(self.unsalted),
            extend_output: d
                .and_then(|d| d.extend_output)
                .unwrap_or(self.extend_output),
        }
    }
}
