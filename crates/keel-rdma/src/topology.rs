//! RDMA NIC discovery, NIC↔GPU PCIe affinity and the GPUDirect RDMA probe.

use std::path::{Path, PathBuf};

pub fn simulated(nic: &str) -> bool {
    nic == "mock" || nic.starts_with("mock:")
}

pub fn gid_index(nic: &str) -> Option<u8> {
    let port = Path::new("/sys/class/infiniband").join(nic).join("ports/1");
    let mut candidates = Vec::new();
    for item in std::fs::read_dir(port.join("gids")).ok()?.flatten() {
        let name = item.file_name();
        let Some(index) = name.to_str().and_then(|s| s.parse::<u8>().ok()) else {
            continue;
        };
        let Some(ip) = std::fs::read_to_string(item.path())
            .ok()
            .and_then(|s| s.trim().parse::<std::net::Ipv6Addr>().ok())
        else {
            continue;
        };
        if ip.is_unspecified() {
            continue;
        }
        let ty =
            std::fs::read_to_string(port.join("gid_attrs/types").join(&name)).unwrap_or_default();
        candidates.push((!ty.contains("v2"), ip.to_ipv4_mapped().is_none(), index));
    }
    candidates.into_iter().min().map(|(_, _, index)| index)
}
/// Configuration entry expanding to the fastest usable RDMA NICs.
pub const ALL_FAST: &str = "auto";

/// An RDMA device as sysfs describes it (port 1).
#[derive(Clone, Debug)]
pub struct Nic {
    pub name: String,
    pub gbps: f64,
    pub link_layer: String,
    pub numa: Option<u16>,
    /// Canonical sysfs path of the PCI function.
    pub pci_path: Option<PathBuf>,
    pub active: bool,
    /// A virtual function (SR-IOV).
    pub vf: bool,
    /// At least one GID is configured (RoCE needs one; containers without
    /// the NIC's network device see none).
    pub has_gid: bool,
}

/// RDMA devices of this host, by name.
pub fn nics() -> Vec<Nic> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/class/infiniband") else {
        return out;
    };
    for e in dir.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let base = e.path();
        let port = base.join("ports/1");
        let read = |p: &Path| {
            std::fs::read_to_string(p)
                .map(|s| s.trim().to_string())
                .unwrap_or_default()
        };
        let state = read(&port.join("state"));
        let rate = read(&port.join("rate"));
        let gbps = rate
            .split_whitespace()
            .next()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0);
        let numa = read(&base.join("device/numa_node"))
            .parse::<i32>()
            .ok()
            .filter(|&n| n >= 0)
            .map(|n| n as u16);
        let pci_path = std::fs::canonicalize(base.join("device")).ok();
        let has_gid = std::fs::read_dir(port.join("gids"))
            .map(|d| {
                d.flatten().any(|g| {
                    let v = read(&g.path());
                    !v.is_empty() && v.chars().any(|c| c != '0' && c != ':')
                })
            })
            .unwrap_or(false);
        out.push(Nic {
            name,
            gbps,
            link_layer: read(&port.join("link_layer")),
            numa,
            pci_path,
            active: state.split_whitespace().next_back() == Some("ACTIVE"),
            vf: base.join("device/physfn").exists(),
            has_gid,
        });
    }
    out.sort_by_key(|n| natural_key(&n.name));
    out
}

/// `mlx5_10` after `mlx5_9`.
fn natural_key(s: &str) -> (String, u64) {
    let digits = s.len() - s.chars().rev().take_while(char::is_ascii_digit).count();
    (s[..digits].to_string(), s[digits..].parse().unwrap_or(0))
}

/// Usable for RDMA from this process: active, and addressable (InfiniBand,
/// or RoCE with a GID).
pub fn usable(n: &Nic) -> bool {
    n.active && (n.link_layer == "InfiniBand" || n.has_gid)
}

/// Expand automatic selection and remove duplicates.
pub fn rails(cfg: &[String], nics: &[Nic]) -> Vec<String> {
    if cfg.is_empty() {
        return rails(&[ALL_FAST.into()], nics);
    }
    let mut out = Vec::new();
    for entry in cfg {
        if entry == ALL_FAST {
            let fast: Vec<&Nic> = nics.iter().filter(|n| usable(n) && !n.vf).collect();
            let top = fast.iter().map(|n| n.gbps).fold(0.0, f64::max);
            out.extend(
                fast.into_iter()
                    .filter(|n| n.gbps >= top)
                    .map(|n| n.name.clone()),
            );
        } else if simulated(entry) {
            out.push(entry.clone());
        } else {
            out.push(entry.strip_suffix(":1").unwrap_or(entry).to_string());
        }
    }
    // Explicit device names can also appear in the automatic selection.
    let mut seen = std::collections::HashSet::new();
    out.retain(|name| !name.is_empty() && seen.insert(name.clone()));
    out
}

/// Canonical sysfs path of a PCI function, from a bus id such as
/// `0000:19:00.0` (any case).
pub fn pci_path(bus_id: &str) -> Option<PathBuf> {
    std::fs::canonicalize(Path::new("/sys/bus/pci/devices").join(bus_id.to_ascii_lowercase())).ok()
}

/// How close two PCI functions are: the number of sysfs path components
/// they share. Functions under one PCIe switch share the switch's ports;
/// functions of one root complex share only the host bridge.
pub fn closeness(a: &Path, b: &Path) -> usize {
    a.components()
        .zip(b.components())
        .take_while(|(x, y)| x == y)
        .count()
}

/// For each GPU (by PCI path), the indices of the rails closest to it. Rails
/// without a PCI path (`mock`) are never preferred; a GPU without a path, or
/// one no rail is closer to than the host bridge, prefers rails of its NUMA
/// node, if any.
pub fn gpu_rails(gpus: &[(Option<PathBuf>, Option<u16>)], rails: &[Option<&Nic>]) -> Vec<Vec<u32>> {
    gpus.iter()
        .map(|(path, numa)| {
            let scores: Vec<usize> = rails
                .iter()
                .map(|r| match (path, r.and_then(|n| n.pci_path.as_ref())) {
                    (Some(g), Some(n)) => closeness(g, n),
                    _ => 0,
                })
                .collect();
            let best = scores.iter().copied().max().unwrap_or(0);
            // Sharing `/`, `sys`, `devices` and the host bridge is no affinity.
            if best > 4 {
                return (0..rails.len() as u32)
                    .filter(|&i| scores[i as usize] == best)
                    .collect();
            }
            (0..rails.len() as u32)
                .filter(|&i| numa.is_some() && rails[i as usize].and_then(|n| n.numa) == *numa)
                .collect()
        })
        .collect()
}

/// The kernel mechanism that lets NICs reach GPU memory, if one is present:
/// a peer-memory module, or DMA-BUF (kernel 5.12 and later; whether the GPU
/// driver exports DMA-BUFs is only known when registration is tried).
pub fn gpudirect() -> Option<String> {
    for m in ["nvidia_peermem", "nv_peer_mem"] {
        if Path::new("/sys/module").join(m).exists() {
            return Some(m.to_string());
        }
    }
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let mut v = release
        .trim()
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|p| p.parse::<u32>().ok());
    let (major, minor) = (v.next().unwrap_or(0), v.next().unwrap_or(0));
    ((major, minor) >= (5, 12)).then(|| "dmabuf".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nic(name: &str, path: &str, numa: u16) -> Nic {
        Nic {
            name: name.into(),
            gbps: 400.0,
            link_layer: "Ethernet".into(),
            numa: Some(numa),
            pci_path: Some(PathBuf::from(path)),
            active: true,
            vf: false,
            has_gid: true,
        }
    }

    #[test]
    fn gpus_prefer_nics_under_their_switch() {
        let a = nic(
            "mlx5_0",
            "/sys/devices/pci0000:16/0000:16:01.0/0000:17:00.0/0000:18:00.0/0000:1a:00.0",
            0,
        );
        let b = nic(
            "mlx5_1",
            "/sys/devices/pci0000:38/0000:38:01.0/0000:39:00.0/0000:3a:00.0/0000:3c:00.0",
            0,
        );
        let c = nic(
            "mlx5_4",
            "/sys/devices/pci0000:97/0000:97:01.0/0000:98:00.0/0000:99:00.0/0000:9c:00.0",
            1,
        );
        let rails = [Some(&a), Some(&b), Some(&c), None];
        let gpus = [
            (
                Some(PathBuf::from(
                    "/sys/devices/pci0000:16/0000:16:01.0/0000:17:00.0/0000:18:04.0/0000:19:00.0",
                )),
                Some(0),
            ),
            (
                Some(PathBuf::from(
                    "/sys/devices/pci0000:97/0000:97:01.0/0000:98:00.0/0000:99:04.0/0000:9b:00.0",
                )),
                Some(1),
            ),
            // Another root complex: falls back to its NUMA node.
            (
                Some(PathBuf::from(
                    "/sys/devices/pci0000:c0/0000:c0:01.0/0000:c1:00.0",
                )),
                Some(0),
            ),
            (None, None),
        ];
        assert_eq!(
            gpu_rails(&gpus, &rails),
            vec![vec![0], vec![2], vec![0, 1], vec![]]
        );
    }

    #[test]
    fn rail_lists_expand() {
        let mut slow = nic("mlx5_bond_0", "/x", 0);
        slow.gbps = 25.0;
        let mut vf = nic("mlx5_20", "/y", 0);
        vf.vf = true;
        let mut dark = nic("mlx5_3", "/z", 0);
        dark.has_gid = false;
        let nics = [
            nic("mlx5_0", "/a", 0),
            nic("mlx5_1", "/b", 0),
            slow,
            vf,
            dark,
        ];
        assert_eq!(rails(&[], &nics), vec!["mlx5_0", "mlx5_1"]);
        assert_eq!(rails(&["auto".into()], &nics), vec!["mlx5_0", "mlx5_1"]);
        assert_eq!(
            rails(&["mlx5_7:1".into(), "mock".into(), "mock:b".into()], &nics),
            vec!["mlx5_7", "mock", "mock:b"]
        );
        assert_eq!(
            rails(&["auto".into(), "mlx5_0:1".into()], &nics),
            vec!["mlx5_0", "mlx5_1"]
        );
        assert!(simulated("mock:b") && !simulated("mockx"));
        assert!(natural_key("mlx5_10") > natural_key("mlx5_9"));
    }
}
