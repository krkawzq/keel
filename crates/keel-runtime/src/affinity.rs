//! Pod-robust, topology-aware CPU affinity (`cpuset`) & NUMA binding.
//!
//! Containerized pods on multi-socket servers receive arbitrary, non-contiguous
//! cgroup CPU subsets (for example `7-42,48-83,103-138,144-179` or
//! `3,7-13,19-46,48-83,99,103-109,115-142,144-179`). Hardcoding raw OS CPU IDs
//! breaks across pods.
//!
//! This module discovers the process's actual allowed CPUs by intersecting
//! `sched_getaffinity(0)` with cgroup v2/v1 effective cpusets, groups them by
//! NUMA node and physical core SMT sibling pairs, maps GPUs to their local PCI
//! NUMA nodes, and partitions the allowed CPUs deterministically across OS
//! reserve, GPU replicas (with per-rank sub-slices), Node, Master, an auxiliary host,
//! and Preprocess pools. Oversubscribed pods scale down proportionally without
//! failing startup or emitting invalid CPU IDs.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

/// Ordered, deduplicated set of OS logical CPU IDs.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CpuSet {
    cpus: Vec<usize>,
}

impl CpuSet {
    /// Creates a sorted, deduplicated [`CpuSet`].
    pub fn new(cpus: impl IntoIterator<Item = usize>) -> Self {
        let mut cpus: Vec<usize> = cpus.into_iter().collect();
        cpus.sort_unstable();
        cpus.dedup();
        Self { cpus }
    }

    pub fn empty() -> Self {
        Self { cpus: Vec::new() }
    }

    /// Parses a Linux cpulist string such as `"7-14,103-110"` or `"3,7-13,19-46"`.
    pub fn parse_cpulist(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("CPU list must not be empty".into());
        }
        Self::parse_cpulist_allow_empty(trimmed)
    }

    /// Parses a Linux cpulist string, allowing an empty/whitespace input to yield an empty set.
    pub fn parse_cpulist_allow_empty(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Ok(Self::empty());
        }
        let mut cpus = Vec::new();
        for entry in trimmed.split(',') {
            let entry = entry.trim();
            if entry.is_empty() {
                return Err(format!("invalid empty entry in CPU list: {spec:?}"));
            }
            if let Some((start_s, end_s)) = entry.split_once('-') {
                let start: usize = start_s
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid CPU range start in {spec:?}"))?;
                let end: usize = end_s
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid CPU range end in {spec:?}"))?;
                if start > end {
                    return Err(format!("descending CPU range {start}-{end} in {spec:?}"));
                }
                // Guard against absurd ranges in malformed config input.
                if end - start > 65_536 {
                    return Err(format!("CPU range {start}-{end} is too large"));
                }
                cpus.extend(start..=end);
            } else {
                let id: usize = entry
                    .parse()
                    .map_err(|_| format!("invalid CPU ID {entry:?} in {spec:?}"))?;
                cpus.push(id);
            }
        }
        Ok(Self::new(cpus))
    }

    /// Formats the set in canonical Linux cpulist syntax (e.g. `"7-14,103-110"`).
    pub fn to_cpulist_string(&self) -> String {
        if self.cpus.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        let mut start = self.cpus[0];
        let mut prev = start;
        for &cpu in &self.cpus[1..] {
            if cpu == prev + 1 {
                prev = cpu;
            } else {
                append_range(&mut out, start, prev);
                start = cpu;
                prev = cpu;
            }
        }
        append_range(&mut out, start, prev);
        out
    }

    pub fn is_empty(&self) -> bool {
        self.cpus.is_empty()
    }

    pub fn len(&self) -> usize {
        self.cpus.len()
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.cpus
    }

    pub fn to_vec(&self) -> Vec<usize> {
        self.cpus.clone()
    }

    pub fn contains(&self, cpu: usize) -> bool {
        self.cpus.binary_search(&cpu).is_ok()
    }

    pub fn iter(&self) -> std::iter::Copied<std::slice::Iter<'_, usize>> {
        self.cpus.iter().copied()
    }

    pub fn intersect(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.cpus.len() && j < other.cpus.len() {
            match self.cpus[i].cmp(&other.cpus[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    out.push(self.cpus[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        Self { cpus: out }
    }

    pub fn union(&self, other: &Self) -> Self {
        Self::new(self.cpus.iter().copied().chain(other.cpus.iter().copied()))
    }

    pub fn difference(&self, other: &Self) -> Self {
        Self {
            cpus: self
                .cpus
                .iter()
                .copied()
                .filter(|c| !other.contains(*c))
                .collect(),
        }
    }

    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.cpus.iter().all(|c| other.contains(*c))
    }
}

fn append_range(out: &mut String, start: usize, end: usize) {
    if !out.is_empty() {
        out.push(',');
    }
    if start == end {
        out.push_str(&start.to_string());
    } else {
        out.push_str(&format!("{start}-{end}"));
    }
}

impl fmt::Display for CpuSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_cpulist_string())
    }
}

impl IntoIterator for CpuSet {
    type Item = usize;
    type IntoIter = std::vec::IntoIter<usize>;

    fn into_iter(self) -> Self::IntoIter {
        self.cpus.into_iter()
    }
}

/// Discovered CPU topology for the current process / pod.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    allowed: CpuSet,
    numa_nodes: Vec<u16>,
    cpu_to_numa: BTreeMap<usize, u16>,
    siblings: BTreeMap<usize, Vec<usize>>,
    cores_by_numa: BTreeMap<u16, Vec<Vec<usize>>>,
}

impl CpuTopology {
    /// Discovers live allowed CPUs, NUMA membership, and physical-core SMT sibling pairs
    /// from `sched_getaffinity(0)`, cgroup effective cpusets, and `/sys/devices/system`.
    ///
    /// Note: intentionally does NOT intersect with `/sys/devices/system/cpu/online`, because
    /// container runtimes with lxcfs virtualize `cpu/online` as `0..(N-1)` even when the
    /// kernel affinity mask and cgroup cpuset use higher non-contiguous hardware CPU IDs.
    pub fn from_sysfs() -> io::Result<Self> {
        let sched = CpuSet::new(crate::cpu::thread_affinity()?);
        let allowed = match read_cgroup_effective_cpus() {
            Some(cgroup) if !cgroup.is_empty() => {
                let inter = sched.intersect(&cgroup);
                if inter.is_empty() { sched } else { inter }
            }
            _ => sched,
        };

        let cpu_to_numa = read_sysfs_numa_map();
        let sibling_groups = read_sysfs_sibling_groups(&allowed);
        Ok(Self::from_parts(allowed, cpu_to_numa, sibling_groups))
    }

    /// Pure-Rust constructor for deterministic testing of arbitrary multi-NUMA, single-NUMA,
    /// sparse, or pod-sliced layouts without accessing host sysfs.
    pub fn from_parts(
        allowed: CpuSet,
        cpu_to_numa_raw: BTreeMap<usize, u16>,
        sibling_groups_raw: Vec<Vec<usize>>,
    ) -> Self {
        let mut cpu_to_numa = BTreeMap::new();
        for cpu in allowed.iter() {
            let node = cpu_to_numa_raw.get(&cpu).copied().unwrap_or(0);
            cpu_to_numa.insert(cpu, node);
        }

        // Canonicalize sibling groups filtered to `allowed` and disjoint by lowest CPU ID.
        let mut seen = BTreeSet::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for group in sibling_groups_raw {
            let mut filtered: Vec<usize> = group
                .into_iter()
                .filter(|c| allowed.contains(*c) && !seen.contains(c))
                .collect();
            filtered.sort_unstable();
            filtered.dedup();
            if !filtered.is_empty() {
                for &c in &filtered {
                    seen.insert(c);
                }
                groups.push(filtered);
            }
        }
        for cpu in allowed.iter() {
            if !seen.contains(&cpu) {
                seen.insert(cpu);
                groups.push(vec![cpu]);
            }
        }
        groups.sort_unstable_by_key(|g| g[0]);

        let mut siblings = BTreeMap::new();
        let mut cores_by_numa: BTreeMap<u16, Vec<Vec<usize>>> = BTreeMap::new();
        for group in groups {
            // If a weird topology ever mixes NUMA nodes inside one sibling group, split by NUMA.
            let mut per_numa: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
            for cpu in group {
                let node = cpu_to_numa.get(&cpu).copied().unwrap_or(0);
                per_numa.entry(node).or_default().push(cpu);
            }
            for (node, mut sub) in per_numa {
                sub.sort_unstable();
                for &cpu in &sub {
                    siblings.insert(cpu, sub.clone());
                }
                cores_by_numa.entry(node).or_default().push(sub);
            }
        }
        for cores in cores_by_numa.values_mut() {
            cores.sort_unstable_by_key(|g| g[0]);
        }
        let numa_nodes: Vec<u16> = cores_by_numa.keys().copied().collect();

        Self {
            allowed,
            numa_nodes,
            cpu_to_numa,
            siblings,
            cores_by_numa,
        }
    }

    /// Convenience constructor from cpulist strings and SMT sibling pairs (ideal for tests).
    pub fn from_cpulists(
        allowed_spec: &str,
        numa_cpulists: &[(u16, &str)],
        sibling_pairs: &[(usize, usize)],
    ) -> Result<Self, String> {
        let allowed = CpuSet::parse_cpulist(allowed_spec)?;
        let mut cpu_to_numa = BTreeMap::new();
        for &(node, spec) in numa_cpulists {
            let set = CpuSet::parse_cpulist_allow_empty(spec)?;
            for cpu in set.iter() {
                cpu_to_numa.insert(cpu, node);
            }
        }
        let sibling_groups: Vec<Vec<usize>> =
            sibling_pairs.iter().map(|&(a, b)| vec![a, b]).collect();
        Ok(Self::from_parts(allowed, cpu_to_numa, sibling_groups))
    }

    pub fn allowed(&self) -> &CpuSet {
        &self.allowed
    }

    pub fn total_cpus(&self) -> usize {
        self.allowed.len()
    }

    pub fn numa_nodes(&self) -> &[u16] {
        &self.numa_nodes
    }

    pub fn numa_cpus(&self, node: u16) -> CpuSet {
        let Some(cores) = self.cores_by_numa.get(&node) else {
            return CpuSet::empty();
        };
        CpuSet::new(cores.iter().flat_map(|g| g.iter().copied()))
    }

    pub fn cores_on_numa(&self, node: u16) -> &[Vec<usize>] {
        self.cores_by_numa
            .get(&node)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn numa_of(&self, cpu: usize) -> Option<u16> {
        self.cpu_to_numa.get(&cpu).copied()
    }

    pub fn siblings_of(&self, cpu: usize) -> &[usize] {
        self.siblings.get(&cpu).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Human-readable topology summary for startup logs.
    pub fn summary(&self) -> String {
        let per_numa: Vec<String> = self
            .numa_nodes
            .iter()
            .map(|&n| {
                let cpus = self.numa_cpus(n);
                let cores = self.cores_on_numa(n).len();
                format!("node{n}={}vcpu/{cores}cores({})", cpus.len(), cpus)
            })
            .collect();
        format!("total={}vcpu [{}]", self.total_cpus(), per_numa.join(", "))
    }
}

fn read_cgroup_effective_cpus() -> Option<CpuSet> {
    // 1. Direct container-namespaced paths (standard in Kubernetes / containerd).
    for path in [
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
    ] {
        if let Some(set) = try_read_cpulist_file(Path::new(path)) {
            return Some(set);
        }
    }
    // 2. Non-namespaced cgroup paths resolved from `/proc/self/cgroup`.
    let raw = fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in raw.lines() {
        let mut parts = line.splitn(3, ':');
        let _hier = parts.next()?;
        let controllers = parts.next()?;
        let rel = parts.next()?.trim().trim_start_matches('/');
        if controllers.is_empty() {
            // cgroup v2 unified hierarchy
            let p = Path::new("/sys/fs/cgroup")
                .join(rel)
                .join("cpuset.cpus.effective");
            if let Some(set) = try_read_cpulist_file(&p) {
                return Some(set);
            }
        } else if controllers.split(',').any(|c| c == "cpuset") {
            let p = Path::new("/sys/fs/cgroup/cpuset")
                .join(rel)
                .join("cpuset.effective_cpus");
            if let Some(set) = try_read_cpulist_file(&p) {
                return Some(set);
            }
        }
    }
    None
}

fn try_read_cpulist_file(path: &Path) -> Option<CpuSet> {
    let text = fs::read_to_string(path).ok()?;
    let set = CpuSet::parse_cpulist_allow_empty(&text).ok()?;
    (!set.is_empty()).then_some(set)
}

fn read_sysfs_numa_map() -> BTreeMap<usize, u16> {
    let mut map = BTreeMap::new();
    let Ok(entries) = fs::read_dir("/sys/devices/system/node") else {
        return map;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(node) = name
            .to_str()
            .and_then(|s| s.strip_prefix("node"))
            .and_then(|id| id.parse::<u16>().ok())
        else {
            continue;
        };
        if let Ok(raw) = fs::read_to_string(entry.path().join("cpulist"))
            && let Ok(set) = CpuSet::parse_cpulist_allow_empty(&raw)
        {
            for cpu in set.iter() {
                map.insert(cpu, node);
            }
        }
    }
    map
}

fn read_sysfs_sibling_groups(allowed: &CpuSet) -> Vec<Vec<usize>> {
    let mut visited = BTreeSet::new();
    let mut groups = Vec::new();
    let mut by_pkg_core: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();

    for cpu in allowed.iter() {
        if visited.contains(&cpu) {
            continue;
        }
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        if let Ok(raw) = fs::read_to_string(&sib_path)
            && let Ok(set) = CpuSet::parse_cpulist_allow_empty(&raw)
        {
            let inter = set.intersect(allowed);
            if !inter.is_empty() {
                for c in inter.iter() {
                    visited.insert(c);
                }
                groups.push(inter.to_vec());
                continue;
            }
        }
        // Fallback: group by (physical_package_id, core_id) if readable.
        let topo_dir = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let pkg = fs::read_to_string(format!("{topo_dir}/physical_package_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        let core = fs::read_to_string(format!("{topo_dir}/core_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        if let (Some(p), Some(c)) = (pkg, core) {
            by_pkg_core.entry((p, c)).or_default().push(cpu);
        } else {
            visited.insert(cpu);
            groups.push(vec![cpu]);
        }
    }
    for (_, cpus) in by_pkg_core {
        groups.push(cpus);
    }
    groups
}

// ---------------------------------------------------------------------------
// GPU PCI NUMA Discovery
// ---------------------------------------------------------------------------

/// Parsed GPU identity and PCI BDF from `nvidia-smi` or sysfs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuPciInfo {
    pub index: String,
    pub pci_bus_id: String,
    pub uuid: String,
}

/// Normalizes a PCI bus ID (such as `00000000:3B:00.0` from `nvidia-smi`) into the
/// canonical lowercase sysfs form (`0000:3b:00.0`).
pub fn normalize_pci_bus_id(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some((domain, rest)) = lower.split_once(':')
        && domain.len() == 8
        && let Some(short) = domain.strip_prefix("0000")
    {
        return format!("{short}:{rest}");
    }
    lower
}

/// Parses `nvidia-smi --query-gpu=index,pci.bus_id,uuid --format=csv,noheader` output.
pub fn parse_nvidia_smi_csv(output: &str) -> Vec<GpuPciInfo> {
    let mut out = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if parts.len() >= 3 {
            out.push(GpuPciInfo {
                index: parts[0].to_owned(),
                pci_bus_id: normalize_pci_bus_id(parts[1]),
                uuid: parts[2].to_owned(),
            });
        }
    }
    out
}

/// Reads `/sys/bus/pci/devices/<bdf>/numa_node`, returning `None` if unavailable or `-1`.
pub fn read_pci_numa_node(pci_bus_id: &str) -> Option<u16> {
    let bdf = normalize_pci_bus_id(pci_bus_id);
    let path = format!("/sys/bus/pci/devices/{bdf}/numa_node");
    let raw = fs::read_to_string(path).ok()?;
    let val: i32 = raw.trim().parse().ok()?;
    (val >= 0).then_some(val as u16)
}

fn query_nvidia_smi_gpus() -> Vec<GpuPciInfo> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=index,pci.bus_id,uuid", "--format=csv,noheader"])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout))
        }
        _ => Vec::new(),
    }
}

fn scan_sysfs_nvidia_gpus() -> Vec<GpuPciInfo> {
    let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") else {
        return Vec::new();
    };
    let mut bdfs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let vendor = fs::read_to_string(path.join("vendor")).ok();
        let class = fs::read_to_string(path.join("class")).ok();
        let is_nvidia = vendor
            .as_deref()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("0x10de"));
        let is_gpu_class = class.as_deref().is_some_and(|c| {
            let c = c.trim().to_ascii_lowercase();
            c.starts_with("0x0300") || c.starts_with("0x0302")
        });
        if is_nvidia
            && is_gpu_class
            && let Some(name) = entry.file_name().to_str()
        {
            bdfs.push(normalize_pci_bus_id(name));
        }
    }
    bdfs.sort();
    bdfs.into_iter()
        .enumerate()
        .map(|(idx, pci_bus_id)| GpuPciInfo {
            index: idx.to_string(),
            pci_bus_id,
            uuid: String::new(),
        })
        .collect()
}

fn discover_gpu_table() -> Vec<(GpuPciInfo, Option<u16>)> {
    let gpus = {
        let smi = query_nvidia_smi_gpus();
        if !smi.is_empty() {
            smi
        } else {
            scan_sysfs_nvidia_gpus()
        }
    };
    gpus.into_iter()
        .map(|info| {
            let numa = read_pci_numa_node(&info.pci_bus_id);
            (info, numa)
        })
        .collect()
}

/// Resolves each GPU in `cuda_devices` (ordinal `"0"`, UUID `"GPU-..."`, or PCI BDF
/// `"0000:19:00.0"`) to its real NUMA node. Returns `None` entries cleanly when GPU
/// topology cannot be probed (e.g. CPU-only tests).
pub fn discover_gpu_numa_nodes(cuda_devices: &[String]) -> Vec<Option<u16>> {
    if cuda_devices.is_empty() {
        return Vec::new();
    }
    let table = discover_gpu_table();
    resolve_gpu_numa_nodes_from_table(cuda_devices, &table)
}

/// Pure-Rust resolver matching device strings against a probed `(GpuPciInfo, Option<u16>)` table.
pub fn resolve_gpu_numa_nodes_from_table(
    cuda_devices: &[String],
    table: &[(GpuPciInfo, Option<u16>)],
) -> Vec<Option<u16>> {
    cuda_devices
        .iter()
        .map(|dev| {
            let trimmed = dev.trim();
            if trimmed.is_empty() {
                return None;
            }
            let norm_bdf = normalize_pci_bus_id(trimmed);
            if let Some((_, numa)) = table.iter().find(|(info, _)| {
                info.index == trimmed
                    || (!info.uuid.is_empty() && info.uuid.eq_ignore_ascii_case(trimmed))
                    || info.pci_bus_id == norm_bdf
            }) {
                return *numa;
            }
            // Direct PCI BDF fallback if not listed in `table`.
            if trimmed.contains(':') {
                return read_pci_numa_node(trimmed);
            }
            None
        })
        .collect()
}

/// Discovers the NUMA node of every local GPU visible on the pod (ordered by GPU index).
pub fn discover_all_local_gpu_numa_nodes() -> Vec<Option<u16>> {
    discover_gpu_table().into_iter().map(|(_, n)| n).collect()
}

// ---------------------------------------------------------------------------
// Configuration Schema (`[affinity]`)
// ---------------------------------------------------------------------------

/// Native CPU affinity enforcement mode (`[affinity].mode`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityMode {
    /// Discover live pod topology and partition allowed CPUs automatically.
    #[default]
    Auto,
    /// Disable native affinity planning and pinning.
    Off,
}

/// Optional explicit CPU set overrides per role.
///
/// Each value accepts either an absolute Linux cpulist (e.g. `"7-14,103-110"`) or a
/// pod-relative slot list prefixed with `"rel:"` (e.g. `"rel:0-7"`), where slot indices
/// refer to sorted positions in the pod's allowed CPU list.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CpuAffinityOverrides {
    pub os_reserve: Option<String>,
    pub node: Option<String>,
    pub master: Option<String>,
    pub auxiliary: Option<String>,
    pub preprocess: Option<String>,
    /// Per-replica overrides keyed by replica endpoint name (e.g. `"p0"`, `"d0"`) or index `"0"`.
    pub replicas: BTreeMap<String, String>,
}

/// Topology-aware CPU affinity and NUMA binding configuration (`[affinity]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CpuAffinityConfig {
    pub mode: AffinityMode,
    /// Worker CPUs allocated per GPU rank (e.g., TP=4 -> `4 * 4 = 16` CPUs on the GPU's NUMA node).
    pub replica_cpus_per_rank: usize,
    /// CPUs reserved for the local Node daemon (`keel-node-link`, `keel-node-agent`, transport).
    pub node_cpus: usize,
    /// CPUs reserved for the Master process (`master-cluster`, `master-http`, router).
    pub master_cpus: usize,
    /// CPUs reserved for an optional deployment-specific host process.
    pub auxiliary_cpus: usize,
    /// CPUs reserved for the local preprocessing / tokenization / media pool.
    pub preprocess_cpus: usize,
    /// CPUs kept free across NUMA nodes for OS / IRQ / GPFS / network stack.
    pub os_reserve_cpus: usize,
    /// Pin each GPU replica's worker CPUs strictly to its GPUs' local NUMA node(s).
    pub pin_gpu_numa: bool,
    /// Keep physical core SMT sibling pairs together when partitioning CPUs.
    pub smt_pair_aware: bool,
    /// Reserve master CPUs when planning a node on the same machine.
    pub colocated_master: bool,
    /// Include the node, replicas and optional auxiliary process in the master plan.
    pub colocated_node: bool,
    /// Optional GPU count hint when `colocated_node = true` (0 auto-detects local GPUs).
    pub colocated_gpus: usize,
    /// Optional explicit absolute or relative (`rel:`) CPU overrides per role.
    pub overrides: CpuAffinityOverrides,
}

impl Default for CpuAffinityConfig {
    fn default() -> Self {
        Self {
            mode: AffinityMode::Auto,
            replica_cpus_per_rank: 4,
            node_cpus: 16,
            master_cpus: 48,
            auxiliary_cpus: 16,
            preprocess_cpus: 64,
            os_reserve_cpus: 16,
            pin_gpu_numa: true,
            smt_pair_aware: true,
            colocated_master: false,
            colocated_node: false,
            colocated_gpus: 0,
            overrides: CpuAffinityOverrides::default(),
        }
    }
}

impl CpuAffinityConfig {
    /// Validates explicit override syntax in configuration files.
    pub fn validate(&self) -> Result<(), String> {
        let check = |field: &str, raw: &Option<String>| -> Result<(), String> {
            if let Some(spec) = raw {
                validate_override_spec(spec)
                    .map_err(|e| format!("affinity.overrides.{field}: {e}"))?;
            }
            Ok(())
        };
        check("os_reserve", &self.overrides.os_reserve)?;
        check("node", &self.overrides.node)?;
        check("master", &self.overrides.master)?;
        check("auxiliary", &self.overrides.auxiliary)?;
        check("preprocess", &self.overrides.preprocess)?;
        for (k, spec) in &self.overrides.replicas {
            validate_override_spec(spec)
                .map_err(|e| format!("affinity.overrides.replicas.{k}: {e}"))?;
        }
        Ok(())
    }
}

fn validate_override_spec(spec: &str) -> Result<(), String> {
    let trimmed = spec.trim();
    if let Some(rel) = trimmed
        .strip_prefix("rel:")
        .or_else(|| trimmed.strip_prefix("REL:"))
    {
        CpuSet::parse_cpulist(rel).map(|_| ())
    } else {
        CpuSet::parse_cpulist(trimmed).map(|_| ())
    }
}

/// Resolves an absolute (`"7-14"`) or pod-relative (`"rel:0-7"`) cpulist specification
/// against `topology.allowed()`.
pub fn resolve_cpuset_spec(spec: &str, topology: &CpuTopology) -> Result<CpuSet, String> {
    let trimmed = spec.trim();
    if let Some(rel) = trimmed
        .strip_prefix("rel:")
        .or_else(|| trimmed.strip_prefix("REL:"))
    {
        let indices = CpuSet::parse_cpulist(rel)?;
        let allowed = topology.allowed().as_slice();
        let mut out = Vec::new();
        for idx in indices.iter() {
            if idx < allowed.len() {
                out.push(allowed[idx]);
            }
        }
        Ok(CpuSet::new(out))
    } else {
        let parsed = CpuSet::parse_cpulist(trimmed)?;
        Ok(parsed.intersect(topology.allowed()))
    }
}

// ---------------------------------------------------------------------------
// Relative Partitioner (`CpuPlan`)
// ---------------------------------------------------------------------------

/// One GPU replica's topology inputs for [`CpuPlan::plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaAffinityRequest {
    pub name: String,
    pub tp: usize,
    /// Per-rank GPU NUMA nodes (length `tp`, or empty when unknown / CPU-only).
    pub gpu_numa_nodes: Vec<Option<u16>>,
}

/// Active workload roles present on the pod for [`CpuPlan::plan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuPlanRequest {
    pub replicas: Vec<ReplicaAffinityRequest>,
    pub include_node: bool,
    pub include_master: bool,
    pub include_auxiliary: bool,
    pub include_preprocess: bool,
}

/// Planned CPU allocation for one GPU replica and its tensor-parallel ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaCpuPlan {
    pub name: String,
    /// Union of all ranks' CPUs for this replica.
    pub cpus: CpuSet,
    /// Per-rank disjoint sub-slices (length == `tp`, or shared cleanly on tiny pods).
    pub rank_cpus: Vec<CpuSet>,
    /// Resolved NUMA node(s) targeted by this replica.
    pub numa_nodes: Vec<u16>,
}

/// Resolved pod-wide CPU partition across all active roles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuPlan {
    pub os_reserve: CpuSet,
    pub replicas: Vec<ReplicaCpuPlan>,
    pub node: CpuSet,
    pub master: CpuSet,
    pub auxiliary: CpuSet,
    pub preprocess: CpuSet,
    pub scaled_down: bool,
}

impl CpuPlan {
    /// Computes a deterministic, topology-aware CPU partition for the pod.
    ///
    /// Never fails startup or emits an out-of-bounds CPU ID: when the pod exposes fewer
    /// CPUs than the sum of requested budgets, non-critical pools scale down proportionally
    /// while ensuring every active component receives at least one valid allowed CPU.
    pub fn plan(
        topology: &CpuTopology,
        config: &CpuAffinityConfig,
        request: &CpuPlanRequest,
    ) -> Self {
        if topology.total_cpus() == 0 {
            return Self::default();
        }

        // 1. Resolve any explicit overrides first and remove them from the free pool.
        let mut claimed = BTreeSet::new();
        let mut take_override = |spec: Option<&str>| -> Option<CpuSet> {
            let spec = spec?;
            let set = resolve_cpuset_spec(spec, topology).ok()?;
            if set.is_empty() {
                return None;
            }
            for c in set.iter() {
                claimed.insert(c);
            }
            Some(set)
        };

        let ov_os = take_override(config.overrides.os_reserve.as_deref());
        let ov_replicas: Vec<Option<CpuSet>> = request
            .replicas
            .iter()
            .enumerate()
            .map(|(idx, r)| {
                let spec = config
                    .overrides
                    .replicas
                    .get(&r.name)
                    .or_else(|| config.overrides.replicas.get(&idx.to_string()))
                    .map(String::as_str);
                take_override(spec)
            })
            .collect();
        let ov_node = if request.include_node {
            take_override(config.overrides.node.as_deref())
        } else {
            None
        };
        let ov_master = if request.include_master {
            take_override(config.overrides.master.as_deref())
        } else {
            None
        };
        let ov_auxiliary = if request.include_auxiliary {
            take_override(config.overrides.auxiliary.as_deref())
        } else {
            None
        };
        let ov_preprocess = if request.include_preprocess {
            take_override(config.overrides.preprocess.as_deref())
        } else {
            None
        };

        let mut pool = FreePool::new(topology, &claimed);
        let avail = pool.remaining_count();

        // 2. Compute requested budgets for non-overridden active roles.
        let os_req = if ov_os.is_some() {
            0
        } else {
            config.os_reserve_cpus
        };
        let rep_reqs: Vec<usize> = request
            .replicas
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if ov_replicas[i].is_some() {
                    0
                } else {
                    r.tp.max(1)
                        .saturating_mul(config.replica_cpus_per_rank.max(1))
                }
            })
            .collect();
        let node_req = if request.include_node && ov_node.is_none() {
            config.node_cpus
        } else {
            0
        };
        let master_req = if request.include_master && ov_master.is_none() {
            config.master_cpus
        } else {
            0
        };
        let auxiliary_req = if request.include_auxiliary && ov_auxiliary.is_none() {
            config.auxiliary_cpus
        } else {
            0
        };
        let preprocess_req = if request.include_preprocess && ov_preprocess.is_none() {
            config.preprocess_cpus
        } else {
            0
        };

        // Order of component budgets for scaling: replicas..., node, master, auxiliary, preprocess.
        let mut comp_reqs = Vec::with_capacity(rep_reqs.len() + 4);
        comp_reqs.extend_from_slice(&rep_reqs);
        let idx_node = comp_reqs.len();
        comp_reqs.push(node_req);
        let idx_master = comp_reqs.len();
        comp_reqs.push(master_req);
        let idx_auxiliary = comp_reqs.len();
        comp_reqs.push(auxiliary_req);
        let idx_preprocess = comp_reqs.len();
        comp_reqs.push(preprocess_req);

        let (os_target, comp_targets, scaled_down) = scale_budgets(os_req, &comp_reqs, avail);

        let all_numas = topology.numa_nodes();
        let smt = config.smt_pair_aware;

        // 3. Priority 1: Reserve OS CPUs evenly across NUMA nodes.
        let os_reserve = ov_os.unwrap_or_else(|| {
            if os_target == 0 {
                CpuSet::empty()
            } else {
                CpuSet::new(pool.take_balanced(all_numas, os_target, smt))
            }
        });

        // 4. Priority 2: Allocate GPU replicas strictly on their local GPU NUMA node(s).
        let mut replicas = Vec::with_capacity(request.replicas.len());
        let mut fallback_cursor = 0usize;
        for (i, rep) in request.replicas.iter().enumerate() {
            let tp = rep.tp.max(1);
            let rank_target_numas =
                resolve_rank_numas(tp, &rep.gpu_numa_nodes, all_numas, config.pin_gpu_numa, i);
            let mut numa_set = BTreeSet::new();
            for &n in &rank_target_numas {
                numa_set.insert(n);
            }
            let numa_nodes: Vec<u16> = numa_set.into_iter().collect();

            if let Some(ov_set) = ov_replicas[i].clone() {
                let rank_cpus = slice_ranks_from_set(&ov_set, tp);
                replicas.push(ReplicaCpuPlan {
                    name: rep.name.clone(),
                    cpus: ov_set,
                    rank_cpus,
                    numa_nodes,
                });
                continue;
            }

            let target_total = comp_targets[i];
            let rank_budgets = split_even(target_total, tp);
            let mut rank_cpus = Vec::with_capacity(tp);
            let mut replica_union = Vec::new();

            if target_total >= tp {
                for (r_idx, &r_budget) in rank_budgets.iter().enumerate() {
                    let preferred_numa = rank_target_numas[r_idx];
                    let mut picked =
                        pool.take_from_numa_with_spill(preferred_numa, all_numas, r_budget, smt);
                    if picked.is_empty() {
                        picked.push(fallback_cpu(
                            topology,
                            Some(preferred_numa),
                            &mut fallback_cursor,
                        ));
                    }
                    replica_union.extend_from_slice(&picked);
                    rank_cpus.push(CpuSet::new(picked));
                }
            } else {
                // Fewer CPUs than TP ranks on a tiny pod: allocate `target_total.max(1)` CPUs
                // on the replica's NUMA node(s) and share them round-robin across ranks.
                let mut rep_picked = pool.take_balanced(&numa_nodes, target_total.max(1), smt);
                if rep_picked.is_empty() {
                    rep_picked.push(fallback_cpu(
                        topology,
                        numa_nodes.first().copied(),
                        &mut fallback_cursor,
                    ));
                }
                let rep_set = CpuSet::new(rep_picked);
                rank_cpus = slice_ranks_from_set(&rep_set, tp);
                replica_union.extend(rep_set.iter());
            }

            replicas.push(ReplicaCpuPlan {
                name: rep.name.clone(),
                cpus: CpuSet::new(replica_union),
                rank_cpus,
                numa_nodes,
            });
        }

        // 5. Priority 3: Allocate node, master, auxiliary, preprocess evenly across remaining NUMA nodes.
        let mut alloc_role =
            |include: bool, override_set: Option<CpuSet>, target: usize| -> CpuSet {
                if let Some(ov) = override_set {
                    return ov;
                }
                if !include || target == 0 {
                    return CpuSet::empty();
                }
                let mut picked = pool.take_balanced(all_numas, target, smt);
                if picked.is_empty() {
                    picked.push(fallback_cpu(topology, None, &mut fallback_cursor));
                }
                CpuSet::new(picked)
            };

        let node = alloc_role(request.include_node, ov_node, comp_targets[idx_node]);
        let master = alloc_role(request.include_master, ov_master, comp_targets[idx_master]);
        let auxiliary = alloc_role(
            request.include_auxiliary,
            ov_auxiliary,
            comp_targets[idx_auxiliary],
        );
        let preprocess = alloc_role(
            request.include_preprocess,
            ov_preprocess,
            comp_targets[idx_preprocess],
        );

        Self {
            os_reserve,
            replicas,
            node,
            master,
            auxiliary,
            preprocess,
            scaled_down,
        }
    }

    /// Formats a compact, human-readable summary for startup logs.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if !self.os_reserve.is_empty() {
            parts.push(format!(
                "os_reserve({}):{}",
                self.os_reserve.len(),
                self.os_reserve
            ));
        }
        for r in &self.replicas {
            let ranks: Vec<String> = r.rank_cpus.iter().map(CpuSet::to_cpulist_string).collect();
            parts.push(format!(
                "replica[{}]({},numa={:?}):{} [ranks={}]",
                r.name,
                r.cpus.len(),
                r.numa_nodes,
                r.cpus,
                ranks.join(";")
            ));
        }
        if !self.node.is_empty() {
            parts.push(format!("node({}):{}", self.node.len(), self.node));
        }
        if !self.master.is_empty() {
            parts.push(format!("master({}):{}", self.master.len(), self.master));
        }
        if !self.auxiliary.is_empty() {
            parts.push(format!(
                "auxiliary({}):{}",
                self.auxiliary.len(),
                self.auxiliary
            ));
        }
        if !self.preprocess.is_empty() {
            parts.push(format!(
                "preprocess({}):{}",
                self.preprocess.len(),
                self.preprocess
            ));
        }
        if self.scaled_down {
            parts.push("scaled_down=true".into());
        }
        parts.join(" | ")
    }
}

fn resolve_rank_numas(
    tp: usize,
    gpu_numa_nodes: &[Option<u16>],
    all_numas: &[u16],
    pin_gpu_numa: bool,
    replica_index: usize,
) -> Vec<u16> {
    if all_numas.is_empty() {
        return vec![0; tp];
    }
    (0..tp)
        .map(|rank| {
            if pin_gpu_numa
                && let Some(Some(n)) = gpu_numa_nodes.get(rank)
                && all_numas.contains(n)
            {
                return *n;
            }
            // Deterministic fallback when GPU NUMA is unknown or pin_gpu_numa is disabled:
            // keep all ranks of a replica together on one NUMA node when tp fits, else balance.
            if tp <= 4 {
                all_numas[replica_index % all_numas.len()]
            } else {
                let ranks_per_node = tp / all_numas.len();
                let slot = rank
                    .checked_div(ranks_per_node)
                    .map_or_else(|| rank % all_numas.len(), |i| i.min(all_numas.len() - 1));
                all_numas[slot]
            }
        })
        .collect()
}

fn split_even(total: usize, parts: usize) -> Vec<usize> {
    if parts == 0 {
        return Vec::new();
    }
    let base = total / parts;
    let rem = total % parts;
    (0..parts).map(|i| base + usize::from(i < rem)).collect()
}

fn slice_ranks_from_set(set: &CpuSet, tp: usize) -> Vec<CpuSet> {
    let tp = tp.max(1);
    let cpus = set.as_slice();
    if cpus.is_empty() {
        return vec![CpuSet::empty(); tp];
    }
    if cpus.len() < tp {
        return (0..tp)
            .map(|r| CpuSet::new([cpus[r % cpus.len()]]))
            .collect();
    }
    let sizes = split_even(cpus.len(), tp);
    let mut out = Vec::with_capacity(tp);
    let mut offset = 0;
    for sz in sizes {
        out.push(CpuSet::new(cpus[offset..offset + sz].iter().copied()));
        offset += sz;
    }
    out
}

fn fallback_cpu(topology: &CpuTopology, preferred_numa: Option<u16>, cursor: &mut usize) -> usize {
    if let Some(n) = preferred_numa {
        let nc = topology.numa_cpus(n);
        if !nc.is_empty() {
            let cpu = nc.as_slice()[*cursor % nc.len()];
            *cursor += 1;
            return cpu;
        }
    }
    let allowed = topology.allowed().as_slice();
    let cpu = allowed[*cursor % allowed.len()];
    *cursor += 1;
    cpu
}

/// Scales `os_req` and `comp_reqs` proportionally to fit inside `avail`.
/// Guarantees every active component (`req > 0`) receives target >= 1.
fn scale_budgets(os_req: usize, comp_reqs: &[usize], avail: usize) -> (usize, Vec<usize>, bool) {
    // Budgets come from deployment settings and can exceed the machine size.
    let comp_sum: u128 = comp_reqs.iter().map(|&v| v as u128).sum();
    let total_req = os_req as u128 + comp_sum;
    if total_req <= avail as u128 {
        return (os_req, comp_reqs.to_vec(), false);
    }

    let active_indices: Vec<usize> = comp_reqs
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r > 0).then_some(i))
        .collect();
    let num_active = active_indices.len();
    if num_active == 0 {
        return (os_req.min(avail), vec![0; comp_reqs.len()], true);
    }

    if avail <= num_active {
        let mut out = vec![0; comp_reqs.len()];
        for idx in active_indices {
            out[idx] = 1;
        }
        return (0, out, true);
    }

    // Softly scale OS reserve, guaranteeing at least 1 CPU for every active component.
    let os_scaled = ((os_req as u128 * avail as u128 / total_req) as usize).min(avail - num_active);
    let comp_avail = avail - os_scaled;

    // Give each active component a floor of 1, then apportion remaining CPUs proportionally
    // using largest-remainder (Hamilton) method so sum == comp_avail exactly.
    let mut out = vec![0usize; comp_reqs.len()];
    for &idx in &active_indices {
        out[idx] = 1;
    }
    let extra = comp_avail - num_active;
    let weight_sum = comp_sum - num_active as u128;

    if extra > 0 && weight_sum > 0 {
        let mut remainders: Vec<(usize, u128)> = Vec::with_capacity(num_active);
        let mut distributed = 0usize;
        for &idx in &active_indices {
            let w = comp_reqs[idx].saturating_sub(1);
            let numer = w as u128 * extra as u128;
            let q = (numer / weight_sum) as usize;
            let r = numer % weight_sum;
            let cap = comp_reqs[idx] - out[idx];
            let add = q.min(cap);
            out[idx] += add;
            distributed += add;
            if out[idx] < comp_reqs[idx] {
                remainders.push((idx, r));
            }
        }
        // Higher remainder wins; ties go to earlier index (replicas first, then node/master/etc.).
        remainders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut left = extra.saturating_sub(distributed);
        for (idx, _) in remainders {
            if left == 0 {
                break;
            }
            if out[idx] < comp_reqs[idx] {
                out[idx] += 1;
                left -= 1;
            }
        }
    }

    (os_scaled, out, true)
}

/// Physical-core / SMT-pair-aware free CPU pool partitioned by NUMA node.
struct FreePool {
    nodes: BTreeMap<u16, NumaPool>,
}

struct NumaPool {
    whole_cores: VecDeque<Vec<usize>>,
    partial_cpus: VecDeque<usize>,
}

impl NumaPool {
    fn remaining(&self) -> usize {
        self.whole_cores.iter().map(Vec::len).sum::<usize>() + self.partial_cpus.len()
    }

    fn take(&mut self, mut need: usize, smt_pair_aware: bool) -> Vec<usize> {
        let mut out = Vec::with_capacity(need);
        if need == 0 {
            return out;
        }
        if smt_pair_aware {
            // Take untouched whole physical cores (full SMT sibling pairs) whenever they fit.
            while need > 0 {
                let Some(pos) = self.whole_cores.iter().position(|core| core.len() <= need) else {
                    break;
                };
                let core = self.whole_cores.remove(pos).unwrap();
                need -= core.len();
                out.extend(core);
            }
            // Use leftover partial CPUs before splitting a fresh physical core.
            while need > 0 {
                let Some(cpu) = self.partial_cpus.pop_front() else {
                    break;
                };
                out.push(cpu);
                need -= 1;
            }
            // Only split a whole core if `need` is smaller than the remaining whole core size.
            while need > 0 {
                let Some(mut core) = self.whole_cores.pop_front() else {
                    break;
                };
                let take_n = need.min(core.len());
                out.extend(core.drain(..take_n));
                need -= take_n;
                for leftover in core {
                    self.partial_cpus.push_back(leftover);
                }
            }
        } else {
            // Non-SMT-pair-aware: take primary logical threads first, then siblings.
            while need > 0 {
                if let Some(cpu) = self.partial_cpus.pop_front() {
                    out.push(cpu);
                    need -= 1;
                } else if let Some(mut core) = self.whole_cores.pop_front() {
                    if !core.is_empty() {
                        out.push(core.remove(0));
                        need -= 1;
                        for rest in core {
                            self.partial_cpus.push_back(rest);
                        }
                    }
                } else {
                    break;
                }
            }
        }
        out
    }
}

impl FreePool {
    fn new(topology: &CpuTopology, claimed: &BTreeSet<usize>) -> Self {
        let mut nodes = BTreeMap::new();
        for &node in topology.numa_nodes() {
            let mut whole_cores = VecDeque::new();
            let mut partial_cpus = VecDeque::new();
            for core in topology.cores_on_numa(node) {
                let free: Vec<usize> = core
                    .iter()
                    .copied()
                    .filter(|c| !claimed.contains(c))
                    .collect();
                if free.is_empty() {
                    continue;
                }
                if free.len() == core.len() {
                    whole_cores.push_back(free);
                } else {
                    for c in free {
                        partial_cpus.push_back(c);
                    }
                }
            }
            nodes.insert(
                node,
                NumaPool {
                    whole_cores,
                    partial_cpus,
                },
            );
        }
        Self { nodes }
    }

    fn remaining_count(&self) -> usize {
        self.nodes.values().map(NumaPool::remaining).sum()
    }

    fn take_from_numa(&mut self, node: u16, count: usize, smt: bool) -> Vec<usize> {
        self.nodes
            .get_mut(&node)
            .map(|p| p.take(count, smt))
            .unwrap_or_default()
    }

    fn take_from_numa_with_spill(
        &mut self,
        preferred: u16,
        all_numas: &[u16],
        count: usize,
        smt: bool,
    ) -> Vec<usize> {
        let mut out = self.take_from_numa(preferred, count, smt);
        let mut remaining = count.saturating_sub(out.len());
        if remaining > 0 {
            for &other in all_numas {
                if other == preferred || remaining == 0 {
                    continue;
                }
                let extra = self.take_from_numa(other, remaining, smt);
                remaining = remaining.saturating_sub(extra.len());
                out.extend(extra);
            }
        }
        out
    }

    fn take_balanced(&mut self, nodes: &[u16], count: usize, smt: bool) -> Vec<usize> {
        if nodes.is_empty() || count == 0 {
            return Vec::new();
        }
        let shares = split_even(count, nodes.len());
        let mut out = Vec::with_capacity(count);
        for (&node, &share) in nodes.iter().zip(&shares) {
            out.extend(self.take_from_numa(node, share, smt));
        }
        // Spill any unmet share to other NUMA nodes that still have capacity.
        let mut deficit = count.saturating_sub(out.len());
        if deficit > 0 {
            let all_keys: Vec<u16> = self.nodes.keys().copied().collect();
            for node in all_keys {
                if deficit == 0 {
                    break;
                }
                let extra = self.take_from_numa(node, deficit, smt);
                deficit = deficit.saturating_sub(extra.len());
                out.extend(extra);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// OS Affinity & NUMA Interleave Enforcement Helpers
// ---------------------------------------------------------------------------

/// Builds a `libc::cpu_set_t` from `cpus` (call before `fork()` for async-signal-safe `pre_exec`).
pub fn make_cpu_set_t(cpus: &[usize]) -> io::Result<libc::cpu_set_t> {
    if cpus.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty CPU set"));
    }
    // SAFETY: an all-zero cpu_set_t is a valid empty mask.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &cpu in cpus {
        if cpu >= libc::CPU_SETSIZE as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("CPU {cpu} exceeds CPU_SETSIZE ({})", libc::CPU_SETSIZE),
            ));
        }
        // SAFETY: `cpu < CPU_SETSIZE`.
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    Ok(set)
}

fn sched_setaffinity_tid(tid: libc::pid_t, set: &CpuSet) -> io::Result<()> {
    if set.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty CPU set"));
    }
    let max_cpu = *set.as_slice().last().unwrap();
    if max_cpu < libc::CPU_SETSIZE as usize {
        let mask = make_cpu_set_t(set.as_slice())?;
        // SAFETY: valid cpu_set_t passed to Linux sched_setaffinity.
        let rc =
            unsafe { libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mask) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    } else {
        // Dynamic bitmask for systems with > 1024 logical CPUs.
        let bits_per_word = usize::BITS as usize;
        let words = (max_cpu / bits_per_word) + 1;
        let mut mask = vec![0usize; words];
        for &cpu in set.as_slice() {
            mask[cpu / bits_per_word] |= 1usize << (cpu % bits_per_word);
        }
        let byte_len = words * std::mem::size_of::<usize>();
        // SAFETY: valid dynamically sized CPU bitmask aligned to `usize`.
        let rc = unsafe {
            libc::sched_setaffinity(tid, byte_len, mask.as_ptr().cast::<libc::cpu_set_t>())
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

/// Applies `set` to the calling thread via `sched_setaffinity(0, ...)`.
pub fn apply_current_thread_affinity(set: &CpuSet) -> io::Result<()> {
    sched_setaffinity_tid(0, set)
}

/// Applies `set` to the calling process (the calling thread and every existing thread in
/// `/proc/self/task/*`) via `sched_setaffinity`.
pub fn apply_current_process_affinity(set: &CpuSet) -> io::Result<()> {
    apply_current_thread_affinity(set)?;
    if let Ok(entries) = fs::read_dir("/proc/self/task") {
        for entry in entries.flatten() {
            if let Some(tid) = entry
                .file_name()
                .to_str()
                .and_then(|s| s.parse::<libc::pid_t>().ok())
            {
                // Ignore ESRCH if a short-lived thread exited concurrently.
                if let Err(err) = sched_setaffinity_tid(tid, set)
                    && err.raw_os_error() != Some(libc::ESRCH)
                {
                    return Err(err);
                }
            }
        }
    }
    Ok(())
}

/// Reads the process's `Mems_allowed_list` from `/proc/self/status`.
pub fn read_mems_allowed() -> Option<Vec<u16>> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Mems_allowed_list:") {
            let parsed = CpuSet::parse_cpulist_allow_empty(rest).ok()?;
            let nodes: Vec<u16> = parsed
                .iter()
                .filter_map(|n| u16::try_from(n).ok())
                .collect();
            return (!nodes.is_empty()).then_some(nodes);
        }
    }
    None
}

/// Sets Linux `MPOL_INTERLEAVE` memory policy on the calling thread/process across `nodes`
/// (or across all allowed NUMA memory nodes when `nodes` is empty).
///
/// Call this before allocating large host tables (such as resident model tables)
/// so physical pages interleave evenly across NUMA 0 and NUMA 1.
pub fn apply_numa_interleave_self(nodes: &[u16]) -> io::Result<Vec<u16>> {
    const MPOL_INTERLEAVE: libc::c_int = 3;

    let allowed_mems = read_mems_allowed();
    let mut target: Vec<u16> = if nodes.is_empty() {
        allowed_mems.clone().unwrap_or_else(|| vec![0])
    } else if let Some(ref allowed) = allowed_mems {
        let filtered: Vec<u16> = nodes
            .iter()
            .copied()
            .filter(|n| allowed.contains(n))
            .collect();
        if filtered.is_empty() {
            allowed.clone()
        } else {
            filtered
        }
    } else {
        nodes.to_vec()
    };
    target.sort_unstable();
    target.dedup();
    if target.is_empty() {
        return Ok(Vec::new());
    }

    let max_id = *target.last().unwrap() as usize;
    let bits_per_word = libc::c_ulong::BITS as usize;
    let words = (max_id / bits_per_word) + 1;
    let mut nodemask = vec![0 as libc::c_ulong; words];
    for &n in &target {
        let idx = (n as usize) / bits_per_word;
        let bit = (n as usize) % bits_per_word;
        nodemask[idx] |= (1 as libc::c_ulong) << bit;
    }
    // Linux `set_mempolicy` examines node bits `0..(maxnode - 1)`.
    let maxnode = (max_id + 2) as libc::c_ulong;

    // SAFETY: valid `MPOL_INTERLEAVE` nodemask buffer with `words * bits_per_word >= maxnode - 1`.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_set_mempolicy,
            MPOL_INTERLEAVE,
            nodemask.as_ptr(),
            maxnode,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_socket_144_vcpu_topology() -> CpuTopology {
        // Two-socket pod slice: 7-42,48-83,103-138,144-179 = 72 NUMA0 + 72 NUMA1 = 144 vCPUs.
        // SMT pairs: (c, c + 96) for c in 7..=42 (NUMA0) and c in 48..=83 (NUMA1).
        let mut pairs = Vec::new();
        for c in 7..=42 {
            pairs.push((c, c + 96));
        }
        for c in 48..=83 {
            pairs.push((c, c + 96));
        }
        CpuTopology::from_cpulists(
            "7-42,48-83,103-138,144-179",
            &[(0, "0-47,96-143"), (1, "48-95,144-191")],
            &pairs,
        )
        .unwrap()
    }

    fn sparse_two_socket_144_vcpu_topology() -> CpuTopology {
        // Two-socket pod slice: 3,7-13,19-46,48-83,99,103-109,115-142,144-179 = 144 vCPUs.
        let mut pairs = vec![(3, 99)];
        for c in 7..=13 {
            pairs.push((c, c + 96));
        }
        for c in 19..=46 {
            pairs.push((c, c + 96));
        }
        for c in 48..=83 {
            pairs.push((c, c + 96));
        }
        CpuTopology::from_cpulists(
            "3,7-13,19-46,48-83,99,103-109,115-142,144-179",
            &[(0, "0-47,96-143"), (1, "48-95,144-191")],
            &pairs,
        )
        .unwrap()
    }

    fn assert_smt_pairs_intact(topo: &CpuTopology, set: &CpuSet) {
        for cpu in set.iter() {
            for &sib in topo.siblings_of(cpu) {
                assert!(
                    set.contains(sib),
                    "SMT pair split: cpu {cpu} in {set} without sibling {sib}"
                );
            }
        }
    }

    fn assert_all_disjoint(sets: &[&CpuSet]) {
        let mut seen = BTreeSet::new();
        for set in sets {
            for cpu in set.iter() {
                assert!(
                    seen.insert(cpu),
                    "duplicate CPU {cpu} across disjoint pools"
                );
            }
        }
    }

    #[test]
    fn cpulist_parse_and_format_roundtrip() {
        let raw = "3,7-13,19-46,48-83,99,103-109,115-142,144-179";
        let set = CpuSet::parse_cpulist(raw).unwrap();
        assert_eq!(set.len(), 144);
        assert_eq!(set.to_cpulist_string(), raw);

        let contiguous_144 = CpuSet::parse_cpulist("7-42,48-83,103-138,144-179").unwrap();
        assert_eq!(contiguous_144.len(), 144);
        assert_eq!(
            contiguous_144.to_cpulist_string(),
            "7-42,48-83,103-138,144-179"
        );

        assert!(CpuSet::parse_cpulist("").is_err());
        assert!(CpuSet::parse_cpulist("10-5").is_err());
        assert!(CpuSet::parse_cpulist("1,,2").is_err());
        assert!(CpuSet::parse_cpulist("abc").is_err());
    }

    #[test]
    fn two_socket_dedicated_gpu_node_exact_144_partition() {
        let topo = two_socket_144_vcpu_topology();
        assert_eq!(topo.total_cpus(), 144);
        assert_eq!(topo.numa_nodes(), &[0, 1]);
        assert_eq!(topo.numa_cpus(0).len(), 72);
        assert_eq!(topo.numa_cpus(1).len(), 72);

        let cfg = CpuAffinityConfig::default();
        let req = CpuPlanRequest {
            replicas: vec![
                ReplicaAffinityRequest {
                    name: "p0".into(),
                    tp: 4,
                    gpu_numa_nodes: vec![Some(0), Some(0), Some(0), Some(0)],
                },
                ReplicaAffinityRequest {
                    name: "p1".into(),
                    tp: 4,
                    gpu_numa_nodes: vec![Some(1), Some(1), Some(1), Some(1)],
                },
            ],
            include_node: true,
            include_master: false,
            include_auxiliary: true,
            include_preprocess: true,
        };

        let plan = CpuPlan::plan(&topo, &cfg, &req);
        assert!(!plan.scaled_down);
        assert_eq!(plan.os_reserve.len(), 16);
        assert_eq!(plan.replicas.len(), 2);
        assert_eq!(plan.replicas[0].cpus.len(), 16);
        assert_eq!(plan.replicas[1].cpus.len(), 16);
        assert_eq!(plan.node.len(), 16);
        assert_eq!(plan.master.len(), 0);
        assert_eq!(plan.auxiliary.len(), 16);
        assert_eq!(plan.preprocess.len(), 64);

        // Replica 0 strictly on NUMA 0; Replica 1 strictly on NUMA 1.
        assert!(plan.replicas[0].cpus.is_subset_of(&topo.numa_cpus(0)));
        assert!(plan.replicas[1].cpus.is_subset_of(&topo.numa_cpus(1)));
        // Per-rank disjoint 4-CPU slices (2 SMT pairs per rank).
        for rep in &plan.replicas {
            assert_eq!(rep.rank_cpus.len(), 4);
            let rank_refs: Vec<&CpuSet> = rep.rank_cpus.iter().collect();
            assert_all_disjoint(&rank_refs);
            for rc in &rep.rank_cpus {
                assert_eq!(rc.len(), 4);
                assert_smt_pairs_intact(&topo, rc);
            }
        }

        // All pools mutually disjoint, cover all 144 allowed CPUs, and keep SMT pairs intact.
        let all_sets = [
            &plan.os_reserve,
            &plan.replicas[0].cpus,
            &plan.replicas[1].cpus,
            &plan.node,
            &plan.auxiliary,
            &plan.preprocess,
        ];
        assert_all_disjoint(&all_sets);
        let mut union = CpuSet::empty();
        for s in all_sets {
            assert!(s.is_subset_of(topo.allowed()));
            assert_smt_pairs_intact(&topo, s);
            union = union.union(s);
        }
        assert_eq!(union, *topo.allowed());

        // Balanced across NUMA 0 and NUMA 1 for shared roles.
        for role in [
            &plan.os_reserve,
            &plan.node,
            &plan.auxiliary,
            &plan.preprocess,
        ] {
            let n0 = role.intersect(&topo.numa_cpus(0)).len();
            let n1 = role.intersect(&topo.numa_cpus(1)).len();
            assert_eq!(n0, n1, "unbalanced NUMA split for {role}");
        }
    }

    #[test]
    fn sparse_two_socket_colocated_master_gpu_node_exact_144_partition() {
        let topo = sparse_two_socket_144_vcpu_topology();
        assert_eq!(topo.total_cpus(), 144);
        assert_eq!(topo.numa_cpus(0).len(), 72);
        assert_eq!(topo.numa_cpus(1).len(), 72);

        let cfg = CpuAffinityConfig {
            preprocess_cpus: 16,
            colocated_master: true,
            ..CpuAffinityConfig::default()
        };
        let req = CpuPlanRequest {
            replicas: vec![
                ReplicaAffinityRequest {
                    name: "d0".into(),
                    tp: 4,
                    gpu_numa_nodes: vec![Some(0); 4],
                },
                ReplicaAffinityRequest {
                    name: "d1".into(),
                    tp: 4,
                    gpu_numa_nodes: vec![Some(1); 4],
                },
            ],
            include_node: true,
            include_master: true,
            include_auxiliary: true,
            include_preprocess: true,
        };

        let plan = CpuPlan::plan(&topo, &cfg, &req);
        assert!(!plan.scaled_down);
        assert_eq!(plan.os_reserve.len(), 16);
        assert_eq!(plan.replicas[0].cpus.len(), 16);
        assert_eq!(plan.replicas[1].cpus.len(), 16);
        assert_eq!(plan.node.len(), 16);
        assert_eq!(plan.master.len(), 48);
        assert_eq!(plan.auxiliary.len(), 16);
        assert_eq!(plan.preprocess.len(), 16);
        assert!(plan.replicas[0].cpus.is_subset_of(&topo.numa_cpus(0)));
        assert!(plan.replicas[1].cpus.is_subset_of(&topo.numa_cpus(1)));

        let all_sets = [
            &plan.os_reserve,
            &plan.replicas[0].cpus,
            &plan.replicas[1].cpus,
            &plan.node,
            &plan.master,
            &plan.auxiliary,
            &plan.preprocess,
        ];
        assert_all_disjoint(&all_sets);
        for s in all_sets {
            assert_smt_pairs_intact(&topo, s);
        }
    }

    #[test]
    fn tp8_replica_spanning_two_numa_nodes_splits_evenly_by_gpu_numa() {
        let topo = two_socket_144_vcpu_topology();
        let cfg = CpuAffinityConfig::default();
        let req = CpuPlanRequest {
            replicas: vec![ReplicaAffinityRequest {
                name: "d0".into(),
                tp: 8,
                gpu_numa_nodes: vec![
                    Some(0),
                    Some(0),
                    Some(0),
                    Some(0),
                    Some(1),
                    Some(1),
                    Some(1),
                    Some(1),
                ],
            }],
            include_node: true,
            include_master: false,
            include_auxiliary: true,
            include_preprocess: true,
        };

        let plan = CpuPlan::plan(&topo, &cfg, &req);
        assert!(!plan.scaled_down);
        let rep = &plan.replicas[0];
        assert_eq!(rep.cpus.len(), 32);
        assert_eq!(rep.rank_cpus.len(), 8);
        for r in 0..4 {
            assert!(rep.rank_cpus[r].is_subset_of(&topo.numa_cpus(0)));
            assert_eq!(rep.rank_cpus[r].len(), 4);
        }
        for r in 4..8 {
            assert!(rep.rank_cpus[r].is_subset_of(&topo.numa_cpus(1)));
            assert_eq!(rep.rank_cpus[r].len(), 4);
        }
    }

    #[test]
    fn oversubscribed_small_and_tiny_pods_scale_proportionally_without_failure() {
        // 32-vCPU single-NUMA pod (16 SMT pairs)
        let pairs_32: Vec<(usize, usize)> = (0..16).map(|c| (c, c + 16)).collect();
        let topo_32 = CpuTopology::from_cpulists("0-31", &[(0, "0-31")], &pairs_32).unwrap();
        let cfg = CpuAffinityConfig::default();
        let req = CpuPlanRequest {
            replicas: vec![
                ReplicaAffinityRequest {
                    name: "p0".into(),
                    tp: 4,
                    gpu_numa_nodes: vec![Some(0); 4],
                },
                ReplicaAffinityRequest {
                    name: "p1".into(),
                    tp: 4,
                    gpu_numa_nodes: vec![Some(0); 4],
                },
            ],
            include_node: true,
            include_master: true,
            include_auxiliary: true,
            include_preprocess: true,
        };

        let plan32 = CpuPlan::plan(&topo_32, &cfg, &req);
        assert!(plan32.scaled_down);
        for s in [
            &plan32.replicas[0].cpus,
            &plan32.replicas[1].cpus,
            &plan32.node,
            &plan32.master,
            &plan32.auxiliary,
            &plan32.preprocess,
        ] {
            assert!(!s.is_empty());
            assert!(s.is_subset_of(topo_32.allowed()));
        }
        assert_all_disjoint(&[
            &plan32.os_reserve,
            &plan32.replicas[0].cpus,
            &plan32.replicas[1].cpus,
            &plan32.node,
            &plan32.master,
            &plan32.auxiliary,
            &plan32.preprocess,
        ]);

        // Tiny 2-vCPU CI container with 6 components: shares cleanly, zero failure, valid IDs only.
        let topo_2 = CpuTopology::from_cpulists("10,22", &[(0, "10,22")], &[]).unwrap();
        let plan2 = CpuPlan::plan(&topo_2, &cfg, &req);
        assert!(plan2.scaled_down);
        assert!(plan2.os_reserve.is_empty());
        for s in [
            &plan2.replicas[0].cpus,
            &plan2.replicas[1].cpus,
            &plan2.node,
            &plan2.master,
            &plan2.auxiliary,
            &plan2.preprocess,
        ] {
            assert!(!s.is_empty());
            assert!(s.is_subset_of(topo_2.allowed()));
        }
        for rep in &plan2.replicas {
            assert_eq!(rep.rank_cpus.len(), 4);
            for rc in &rep.rank_cpus {
                assert!(!rc.is_empty());
                assert!(rc.is_subset_of(topo_2.allowed()));
            }
        }
    }

    #[test]
    fn oversized_cpu_budgets_scale_without_wrapping() {
        let (os, roles, scaled) = scale_budgets(usize::MAX, &[usize::MAX, usize::MAX, 0], 24);
        assert!(scaled);
        assert_eq!(os, 8);
        assert_eq!(roles, [8, 8, 0]);
    }

    #[test]
    fn disabled_roles_do_not_claim_cpus_through_overrides() {
        let topo = two_socket_144_vcpu_topology();
        let mut cfg = CpuAffinityConfig::default();
        let req = CpuPlanRequest {
            replicas: vec![],
            include_node: true,
            include_master: false,
            include_auxiliary: false,
            include_preprocess: true,
        };
        let baseline = CpuPlan::plan(&topo, &cfg, &req);
        cfg.overrides.auxiliary = Some("rel:0-7".into());
        cfg.overrides.master = Some("rel:8-15".into());
        let plan = CpuPlan::plan(&topo, &cfg, &req);
        assert!(plan.auxiliary.is_empty());
        assert!(plan.master.is_empty());
        assert_eq!(plan.node, baseline.node);
        assert_eq!(plan.preprocess, baseline.preprocess);
        assert_eq!(plan.os_reserve, baseline.os_reserve);
    }

    #[test]
    fn explicit_relative_and_absolute_overrides_work_and_stay_disjoint() {
        let topo = two_socket_144_vcpu_topology();
        let mut cfg = CpuAffinityConfig::default();
        cfg.overrides.auxiliary = Some("rel:0-7".into());
        cfg.overrides.node = Some("48-55".into());
        cfg.validate().unwrap();

        let req = CpuPlanRequest {
            replicas: vec![],
            include_node: true,
            include_master: false,
            include_auxiliary: true,
            include_preprocess: true,
        };
        let plan = CpuPlan::plan(&topo, &cfg, &req);
        assert_eq!(plan.auxiliary, CpuSet::parse_cpulist("7-14").unwrap());
        assert_eq!(plan.node, CpuSet::parse_cpulist("48-55").unwrap());
        assert_all_disjoint(&[
            &plan.os_reserve,
            &plan.node,
            &plan.auxiliary,
            &plan.preprocess,
        ]);
    }

    #[test]
    fn pci_bus_id_normalization_and_nvidia_smi_resolution() {
        assert_eq!(normalize_pci_bus_id("00000000:3B:00.0"), "0000:3b:00.0");
        assert_eq!(normalize_pci_bus_id("0000:DB:00.0"), "0000:db:00.0");

        let smi = "\
0, 00000000:19:00.0, GPU-aaaa
1, 00000000:3B:00.0, GPU-bbbb
4, 00000000:9B:00.0, GPU-cccc
";
        let parsed = parse_nvidia_smi_csv(smi);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[1].pci_bus_id, "0000:3b:00.0");

        let table: Vec<(GpuPciInfo, Option<u16>)> = vec![
            (parsed[0].clone(), Some(0)),
            (parsed[1].clone(), Some(0)),
            (parsed[2].clone(), Some(1)),
        ];
        let resolved = resolve_gpu_numa_nodes_from_table(
            &[
                "0".into(),
                "GPU-bbbb".into(),
                "00000000:9B:00.0".into(),
                "99".into(),
            ],
            &table,
        );
        assert_eq!(resolved, vec![Some(0), Some(0), Some(1), None]);
    }
}
