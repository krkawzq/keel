use super::*;

/// A namespace identifies application key semantics, units and partition codec.
/// Named domains are independent of request metadata and scheduling policies.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct HistoryConfig {
    pub key_namespace: String,
    pub domains: BTreeMap<String, DomainLimits>,
    pub limits: HistoryLimits,
}

/// Capacity and retention shared by all domains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HistoryLimits {
    pub max_bytes: Option<usize>,
    pub reclaim_budget: u32,
    pub ttl_seconds: u64,
    pub retention_seconds: u64,
    pub max_pages: u64,
    pub max_records: u32,
    pub max_scope_pages: u64,
    pub max_scope_records: u32,
}

impl Default for HistoryLimits {
    fn default() -> Self {
        Self {
            max_bytes: None,
            reclaim_budget: 64,
            ttl_seconds: 259200,
            retention_seconds: 604800,
            max_pages: 16_777_216,
            max_records: 1_000_000,
            max_scope_pages: i64::MAX as u64,
            max_scope_records: u32::MAX,
        }
    }
}

impl HistoryConfig {
    pub fn validate(&self) -> Result<(), String> {
        let base = self.limits.resolve(None);
        if self.limits.reclaim_budget == 0 || !base.valid() {
            return Err(
                "history needs positive limits, reclaim budget and 0 < TTL <= retention".into(),
            );
        }
        for (name, overrides) in &self.domains {
            if name.is_empty() || name.trim() != name {
                return Err(
                    "history domain names must be nonempty without surrounding whitespace".into(),
                );
            }
            if !self.limits.resolve(Some(overrides)).valid() {
                return Err(format!(
                    "invalid capacity or retention for history domain {name:?}"
                ));
            }
        }
        Ok(())
    }
}
#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DomainLimits {
    pub ttl_seconds: Option<u64>,
    pub retention_seconds: Option<u64>,
    pub max_pages: Option<u64>,
    pub max_records: Option<u32>,
    pub max_bytes: Option<usize>,
    pub max_scope_pages: Option<u64>,
    pub max_scope_records: Option<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct Policy {
    pub ttl_ms: u64,
    pub retention_ms: u64,
    pub limit: IndexSize,
    pub scope_limit: IndexSize,
    pub bytes: usize,
}

impl HistoryLimits {
    pub(super) fn resolve(&self, overrides: Option<&DomainLimits>) -> Policy {
        let d = overrides.cloned().unwrap_or_default();
        Policy {
            ttl_ms: d
                .ttl_seconds
                .unwrap_or(self.ttl_seconds)
                .saturating_mul(1000),
            retention_ms: d
                .retention_seconds
                .unwrap_or(self.retention_seconds)
                .saturating_mul(1000),
            limit: IndexSize {
                records: d
                    .max_records
                    .unwrap_or(self.max_records)
                    .min(self.max_records),
                pages: d.max_pages.unwrap_or(self.max_pages).min(self.max_pages),
            },
            scope_limit: IndexSize {
                records: d.max_scope_records.unwrap_or(self.max_scope_records),
                pages: d.max_scope_pages.unwrap_or(self.max_scope_pages),
            },
            bytes: d
                .max_bytes
                .unwrap_or(usize::MAX)
                .min(self.max_bytes.unwrap_or(usize::MAX)),
        }
    }
}

impl Policy {
    fn valid(self) -> bool {
        self.ttl_ms > 0
            && self.retention_ms >= self.ttl_ms
            && self.limit.records > 0
            && self.limit.pages > 0
            && self.bytes > 0
            && self.scope_limit.records > 0
            && self.scope_limit.pages > 0
    }
}
