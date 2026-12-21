use crate::{CacheTier, MigrationTargetPolicy};
/// Parses a human-readable cache tier name (`"none"`, `"gpu"`, `"host_local"`, `"host_pool"`,
/// `"storage"`, `"storage:0"`, `"storage:1"`, ...).
pub fn parse_cache_tier(raw: &str) -> Result<Option<CacheTier>, String> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "none" => Ok(None),
        "gpu" | "gpu_workspace" | "gpuworkspace" => Ok(Some(CacheTier::GpuWorkspace)),
        "host_local" | "hostlocal" => Ok(Some(CacheTier::HostLocal)),
        "host_pool" | "hostpool" => Ok(Some(CacheTier::HostPool)),
        "storage" => Ok(Some(CacheTier::Storage { priority: 0 })),
        _ => {
            if let Some(rest) = lower.strip_prefix("storage:") {
                let priority = rest
                    .parse::<u16>()
                    .map_err(|_| format!("invalid storage priority in cache tier '{raw}'"))?;
                Ok(Some(CacheTier::Storage { priority }))
            } else {
                Err(format!(
                    "unknown cache tier '{raw}' (expected none, gpu, host_local, host_pool, or storage:<priority>)"
                ))
            }
        }
    }
}

/// Parses a non-`none` cache tier name.
pub fn parse_required_cache_tier(raw: &str) -> Result<CacheTier, String> {
    parse_cache_tier(raw)?
        .ok_or_else(|| "cache tier 'none' is not allowed in this position".to_string())
}

/// Formats an optional [`CacheTier`] into its canonical human-readable config string.
pub fn format_cache_tier(tier: Option<CacheTier>) -> String {
    match tier {
        None => "none".into(),
        Some(CacheTier::GpuWorkspace) => "gpu".into(),
        Some(CacheTier::HostLocal) => "host_local".into(),
        Some(CacheTier::HostPool) => "host_pool".into(),
        Some(CacheTier::Storage { priority }) => format!("storage:{priority}"),
    }
}

/// Parses a human-readable migration target policy (`"auto_fallback"`, `"explicit:<tier>"`,
/// or `"explicit_tier:<tier>"`).
pub fn parse_migration_target_policy(raw: &str) -> Result<MigrationTargetPolicy, String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower == "auto_fallback" || lower == "autofallback" {
        return Ok(MigrationTargetPolicy::AutoFallback);
    }
    if let Some(rest) = lower
        .strip_prefix("explicit:")
        .or_else(|| lower.strip_prefix("explicit_tier:"))
    {
        let tier = parse_required_cache_tier(rest)?;
        return Ok(MigrationTargetPolicy::ExplicitTier(tier));
    }
    Err(format!(
        "unknown migration target policy '{raw}' (expected auto_fallback or explicit:<tier>)"
    ))
}

/// Formats a [`MigrationTargetPolicy`] into its canonical string form.
pub fn format_migration_target_policy(policy: MigrationTargetPolicy) -> String {
    match policy {
        MigrationTargetPolicy::AutoFallback => "auto_fallback".into(),
        MigrationTargetPolicy::ExplicitTier(tier) => {
            format!("explicit:{}", format_cache_tier(Some(tier)))
        }
    }
}
