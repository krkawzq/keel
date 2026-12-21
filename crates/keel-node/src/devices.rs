//! Validation of disjoint tensor-parallel device groups before starting any process.
use std::collections::HashSet;

fn inventory(devices: &[String]) -> Result<HashSet<&str>, String> {
    let mut available = HashSet::with_capacity(devices.len());
    for name in devices {
        let id = name.as_str();
        // Every identifier must occupy exactly one CUDA_VISIBLE_DEVICES entry.
        if id.is_empty()
            || id.trim() != id
            || id.contains(',')
            || id.starts_with('-')
            || id.parse::<u32>().is_ok_and(|n| n.to_string() != id)
        {
            return Err(format!("invalid CUDA device identifier {id:?}"));
        }
        if !available.insert(id) {
            return Err(format!("duplicate CUDA device {id}"));
        }
    }
    Ok(available)
}

/// Check manually assigned or heterogeneous TP groups against the node inventory.
pub fn validate_gpu_groups<'a>(
    devices: &[String],
    groups: impl IntoIterator<Item = (u32, &'a [String])>,
) -> Result<(), String> {
    let mut available = inventory(devices)?;
    for (replica, (tp, ids)) in groups.into_iter().enumerate() {
        if tp == 0 || ids.len() != tp as usize {
            return Err(format!(
                "replica {replica} has {} devices for TP={tp}",
                ids.len()
            ));
        }
        for id in ids {
            if !available.remove(id.as_str()) {
                return Err(format!(
                    "replica {replica} requests unlisted or already assigned GPU {id}"
                ));
            }
        }
    }
    Ok(())
}

/// Select equal, disjoint TP groups in inventory order. Extra devices stay idle.
pub fn partition_gpus(
    devices: &[String],
    replicas: usize,
    tp: u32,
) -> Result<Vec<&[String]>, String> {
    inventory(devices)?;
    let width = tp as usize;
    if width == 0 || replicas > devices.len() / width {
        return Err(format!(
            "{} CUDA devices cannot host {replicas} replicas at TP={tp}",
            devices.len()
        ));
    }
    Ok(devices.chunks_exact(width).take(replicas).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_groups_require_enough_devices_without_aliases() {
        let ids = ["0", "1", "2", "3", "4"].map(str::to_string);
        let groups = partition_gpus(&ids, 2, 2).unwrap();
        assert_eq!(groups, [&ids[..2], &ids[2..4]]);
        assert!(partition_gpus(&ids, 3, 2).is_err());
        assert!(partition_gpus(&["0".into(), "0".into()], 2, 1).is_err());
        assert!(partition_gpus(&["0".into(), "00".into()], 2, 1).is_err());
        assert!(partition_gpus(&["0,1".into()], 1, 1).is_err());
        validate_gpu_groups(&ids, [(1, &ids[..1]), (4, &ids[1..])]).unwrap();
        assert!(validate_gpu_groups(&ids, [(2, &ids[..2]), (4, &ids[1..])]).is_err());
        assert!(validate_gpu_groups(&ids, [(2, &ids[..1])]).is_err());
        assert!(validate_gpu_groups(&ids[..2], [(1, &ids[2..3])]).is_err());
    }
}
