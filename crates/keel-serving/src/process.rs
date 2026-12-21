//! Optional process placement shared by supervised engines.
use keel_engine_protocol::SpawnConfig;

/// Build CPU affinity requests for groups of ranks in deployment order.
/// Each entry in a group identifies one GPU's NUMA node, if available.
pub fn replica_affinity<'a>(
    groups: impl IntoIterator<Item = &'a [Option<u16>]>,
) -> Vec<keel_runtime::affinity::ReplicaAffinityRequest> {
    groups
        .into_iter()
        .filter(|group| !group.is_empty())
        .enumerate()
        .map(
            |(index, group)| keel_runtime::affinity::ReplicaAffinityRequest {
                name: format!("r{index}"),
                tp: group.len(),
                gpu_numa_nodes: group.to_vec(),
            },
        )
        .collect()
}

/// Apply OS placement and the Keel rank affinity convention. Device visibility
/// is optional so CPU backends can use the same placement rules.
pub fn apply_placement(
    spawn_cfg: &mut SpawnConfig,
    cpu_affinity: Option<&[usize]>,
    rank_cpusets: &[String],
    cuda_visible_devices: Option<&str>,
) {
    let mut set_env = |key: &str, value: String| {
        spawn_cfg.env.retain(|(k, _)| k != key);
        spawn_cfg.env.push((key.to_owned(), value));
    };
    if let Some(cpus) = cpu_affinity
        && !cpus.is_empty()
    {
        spawn_cfg.cpu_affinity = Some(cpus.to_vec());
        let set = keel_runtime::affinity::CpuSet::new(cpus.iter().copied());
        set_env("KEEL_REPLICA_CPUSET", set.to_cpulist_string());
    }
    if !rank_cpusets.is_empty() {
        set_env("KEEL_RANK_CPUSETS", rank_cpusets.join(";"));
    }
    if let Some(cuda_devices) = cuda_visible_devices
        && !cuda_devices.is_empty()
    {
        set_env("CUDA_VISIBLE_DEVICES", cuda_devices.to_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updated_placement_matches_the_effective_child_environment() {
        let mut cfg = SpawnConfig::new("fixture");
        cfg.env.push(("OTHER".into(), "keep".into()));
        apply_placement(&mut cfg, Some(&[1]), &["1".into()], Some("0"));
        apply_placement(&mut cfg, Some(&[2]), &["2".into()], Some("3"));
        assert_eq!(cfg.cpu_affinity, Some(vec![2]));
        assert_eq!(cfg.env.len(), 4);
        for (key, value) in [
            ("OTHER", "keep"),
            ("KEEL_REPLICA_CPUSET", "2"),
            ("KEEL_RANK_CPUSETS", "2"),
            ("CUDA_VISIBLE_DEVICES", "3"),
        ] {
            assert!(cfg.env.contains(&(key.into(), value.into())));
        }
    }
}
