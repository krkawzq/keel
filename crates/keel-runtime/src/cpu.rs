//! CPU topology and the per-role CPU plan (see `docs/components/runtime.md`),
//! plus thread affinity helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::{fmt, fs, io};

/// One logical CPU and the physical core it belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuInfo {
    pub id: usize,
    pub node: u16,
    pub package: u32,
    /// Physical core ID within the package.
    pub core: u32,
}

impl CpuInfo {
    fn core_key(&self) -> (u32, u32) {
        (self.package, self.core)
    }
}

/// Logical CPUs usable by the caller, ordered by CPU ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    cpus: Vec<CpuInfo>,
    nodes: Vec<u16>,
}

impl Topology {
    /// Reads the topology of the CPUs in the caller's affinity mask.
    pub fn detect() -> io::Result<Self> {
        // sched_getaffinity reports active CPUs in kernel numbering. Containers
        // can virtualize /sys/devices/system/cpu/online with different IDs.
        let allowed = thread_affinity()?;
        let nodes = numa_nodes();
        let mut cpus = Vec::new();
        let mut missing_cores = Vec::new();
        let mut packages = BTreeSet::new();
        for id in allowed {
            let node = nodes.get(&id).copied().unwrap_or(0);
            if let Some((package, core)) = physical_core(id) {
                packages.insert(package);
                cpus.push(CpuInfo {
                    id,
                    node,
                    package,
                    core,
                });
            } else {
                missing_cores.push((id, node));
            }
        }
        if !missing_cores.is_empty() {
            // Keep fallback cores distinct from every reported physical core.
            let package = (0..=u32::MAX)
                .rev()
                .find(|id| !packages.contains(id))
                .unwrap();
            cpus.extend(missing_cores.into_iter().map(|(id, node)| CpuInfo {
                id,
                node,
                package,
                core: id as u32,
            }));
        }
        Ok(Self::from_cpus(cpus))
    }

    /// Builds a topology from logical CPU records.
    pub fn from_cpus(mut cpus: Vec<CpuInfo>) -> Self {
        cpus.sort_unstable_by_key(|cpu| (cpu.id, cpu.node, cpu.package, cpu.core));
        cpus.dedup_by_key(|cpu| cpu.id);
        let nodes = cpus.iter().map(|cpu| cpu.node).collect::<BTreeSet<_>>();
        Self {
            cpus,
            nodes: nodes.into_iter().collect(),
        }
    }

    pub fn cpus(&self) -> &[CpuInfo] {
        &self.cpus
    }

    /// NUMA nodes with at least one usable CPU, ordered by node ID.
    pub fn nodes(&self) -> Vec<u16> {
        self.nodes.clone()
    }

    pub fn node_cpus(&self, node: u16) -> Vec<usize> {
        self.cpus
            .iter()
            .filter(|cpu| cpu.node == node)
            .map(|cpu| cpu.id)
            .collect()
    }

    /// Other usable logical CPUs on the same physical core.
    pub fn siblings(&self, cpu: usize) -> Vec<usize> {
        let Ok(index) = self.cpus.binary_search_by_key(&cpu, |info| info.id) else {
            return Vec::new();
        };
        let core = self.cpus[index].core_key();
        self.cpus
            .iter()
            .filter(|info| info.id != cpu && info.core_key() == core)
            .map(|info| info.id)
            .collect()
    }
}

fn parse_cpu_list(list: &str) -> io::Result<Vec<usize>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid CPU list: {list:?}"),
        )
    };
    let mut cpus = Vec::new();
    for entry in list.trim().split(',').filter(|entry| !entry.is_empty()) {
        if let Some((start, end)) = entry.split_once('-') {
            let start = start.parse::<usize>().map_err(|_| invalid())?;
            let end = end.parse::<usize>().map_err(|_| invalid())?;
            if start > end {
                return Err(invalid());
            }
            cpus.extend(start..=end);
        } else {
            cpus.push(entry.parse().map_err(|_| invalid())?);
        }
    }
    Ok(cpus)
}

fn numa_nodes() -> BTreeMap<usize, u16> {
    let mut nodes = BTreeMap::new();
    if let Ok(entries) = fs::read_dir("/sys/devices/system/node") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(node) = name
                .to_str()
                .and_then(|name| name.strip_prefix("node"))
                .and_then(|id| id.parse::<u16>().ok())
            else {
                continue;
            };
            if let Ok(list) = fs::read_to_string(entry.path().join("cpulist"))
                && let Ok(cpus) = parse_cpu_list(&list)
            {
                nodes.extend(cpus.into_iter().map(|cpu| (cpu, node)));
            }
        }
    }
    nodes
}

fn physical_core(cpu: usize) -> Option<(u32, u32)> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
    let read = |name| {
        fs::read_to_string(format!("{path}/{name}"))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    Some((read("physical_package_id")?, read("core_id")?))
}

/// CPU requirements, in allocation order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanSpec {
    pub loops: Vec<LoopSpec>,
    pub engine_host: Vec<EngineHostSpec>,
    pub transport: TransportSpec,
    pub compute: ComputeSpec,
    pub blocking: BlockingSpec,
    pub smt: SmtPolicy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopSpec {
    pub name: String,
    pub numa: Option<u16>,
}

impl LoopSpec {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            numa: None,
        }
    }

    pub fn numa(mut self, node: u16) -> Self {
        self.numa = Some(node);
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineHostSpec {
    pub name: String,
    pub cpus: usize,
    pub numa: Option<u16>,
}

impl EngineHostSpec {
    pub fn new(name: impl Into<String>, cpus: usize) -> Self {
        Self {
            name: name.into(),
            cpus,
            numa: None,
        }
    }

    pub fn numa(mut self, node: u16) -> Self {
        self.numa = Some(node);
        self
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransportSpec {
    pub cpus: usize,
    /// Eligible NUMA nodes in round-robin order. An empty list allows all nodes.
    pub numa: Vec<u16>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComputeSpec {
    pub workers: usize,
    pub numa: Option<u16>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockingSpec {
    /// The spare CPUs, or the last `min` compute CPUs if there are too few spares.
    Spare { min: usize },
    /// An explicit CPU set drawn from CPUs available to blocking work.
    Shared(Vec<usize>),
}

impl Default for BlockingSpec {
    fn default() -> Self {
        Self::Spare { min: 1 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmtPolicy {
    /// Reserve every sibling of each loop CPU and prefer unused cores for other roles.
    #[default]
    ExclusiveCore,
    /// Allow the siblings of a loop CPU to be allocated independently.
    SharedCore,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    NotEnough {
        role: String,
        needed: usize,
        available: usize,
    },
    UnknownNode(u16),
    Invalid(String),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotEnough {
                role,
                needed,
                available,
            } => {
                write!(
                    f,
                    "{role} needs {needed} CPUs, but only {available} are available"
                )
            }
            Self::UnknownNode(node) => write!(f, "NUMA node {node} has no usable CPUs"),
            Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for PlanError {}

/// CPU sets per role. The runtime only hands out sets; each module creates
/// its own threads on them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuPlan {
    /// One set (a single CPU) per loop, in `PlanSpec::loops` order.
    pub loops: Vec<Vec<usize>>,
    /// One set (a single CPU) per compute worker.
    pub compute: Vec<Vec<usize>>,
    /// The Fabric's `ThreadConfig.cpus`.
    pub transport: Vec<usize>,
    /// One set per engine host, in `PlanSpec::engine_host` order.
    pub engine_host: Vec<Vec<usize>>,
    /// The blocking thread group.
    pub blocking: Vec<usize>,
}

impl CpuPlan {
    pub fn new(topo: &Topology, spec: &PlanSpec) -> Result<Self, PlanError> {
        let requested_nodes = spec
            .loops
            .iter()
            .filter_map(|request| request.numa)
            .chain(spec.engine_host.iter().filter_map(|request| request.numa))
            .chain(spec.transport.numa.iter().copied())
            .chain(spec.compute.numa);
        for node in requested_nodes {
            if topo.nodes.binary_search(&node).is_err() {
                return Err(PlanError::UnknownNode(node));
            }
        }

        let mut allocator = Allocator {
            remaining: topo.cpus.iter().collect(),
            used_cores: BTreeSet::new(),
            smt: spec.smt,
        };
        let mut loops = Vec::new();
        let mut engine_host = Vec::new();
        for request in &spec.loops {
            let role = format!("loop {}", request.name);
            loops.push(allocator.allocate(&role, 1, request.numa.as_slice(), true)?);
        }
        for request in &spec.engine_host {
            let role = format!("engine-host {}", request.name);
            engine_host.push(allocator.allocate(
                &role,
                request.cpus,
                request.numa.as_slice(),
                false,
            )?);
        }
        let transport = allocator.allocate(
            "transport",
            spec.transport.cpus,
            &spec.transport.numa,
            false,
        )?;
        let compute_nodes = match spec.compute.numa {
            Some(ref node) => std::slice::from_ref(node),
            None => &topo.nodes,
        };
        let workers = allocator.allocate("compute", spec.compute.workers, compute_nodes, false)?;
        let blocking = allocator.blocking(&spec.blocking, &workers)?;
        let compute = workers.into_iter().map(|cpu| vec![cpu]).collect();
        Ok(Self {
            loops,
            engine_host,
            transport,
            compute,
            blocking,
        })
    }
}

struct Allocator<'a> {
    remaining: Vec<&'a CpuInfo>,
    used_cores: BTreeSet<(u32, u32)>,
    smt: SmtPolicy,
}

impl Allocator<'_> {
    fn allocate(
        &mut self,
        role: &str,
        needed: usize,
        nodes: &[u16],
        is_loop: bool,
    ) -> Result<Vec<usize>, PlanError> {
        let mut cpus = Vec::new();
        let mut next_node = 0;
        let exclusive = self.smt == SmtPolicy::ExclusiveCore;
        for _ in 0..needed {
            let preferred = if exclusive {
                self.pick(nodes, next_node, true)
            } else {
                None
            };
            let Some((index, next)) = preferred.or_else(|| self.pick(nodes, next_node, false))
            else {
                return Err(PlanError::NotEnough {
                    role: role.into(),
                    needed,
                    available: cpus.len(),
                });
            };
            let cpu = self.remaining.remove(index);
            cpus.push(cpu.id);
            next_node = next;
            if exclusive {
                self.used_cores.insert(cpu.core_key());
                if is_loop {
                    self.remaining
                        .retain(|other| other.core_key() != cpu.core_key());
                }
            }
        }
        Ok(cpus)
    }

    fn pick(&self, nodes: &[u16], start: usize, fresh_core: bool) -> Option<(usize, usize)> {
        let position = |node: Option<u16>| {
            self.remaining.iter().position(|cpu| {
                node.is_none_or(|node| cpu.node == node)
                    && (!fresh_core || !self.used_cores.contains(&cpu.core_key()))
            })
        };
        if nodes.is_empty() {
            return position(None).map(|index| (index, 0));
        }
        for offset in 0..nodes.len() {
            let slot = (start + offset) % nodes.len();
            if let Some(index) = position(Some(nodes[slot])) {
                return Some((index, (slot + 1) % nodes.len()));
            }
        }
        None
    }

    fn blocking(&self, spec: &BlockingSpec, compute: &[usize]) -> Result<Vec<usize>, PlanError> {
        match spec {
            BlockingSpec::Spare { min } if self.remaining.len() >= *min => {
                Ok(self.remaining.iter().map(|cpu| cpu.id).collect())
            }
            BlockingSpec::Spare { min } => compute
                .len()
                .checked_sub(*min)
                .map(|start| compute[start..].to_vec())
                .ok_or_else(|| PlanError::NotEnough {
                    role: "blocking".into(),
                    needed: *min,
                    available: self.remaining.len().max(compute.len()),
                }),
            BlockingSpec::Shared(cpus) => {
                for cpu in cpus {
                    if self
                        .remaining
                        .binary_search_by_key(cpu, |info| info.id)
                        .is_err()
                    {
                        return Err(PlanError::Invalid(format!(
                            "CPU {cpu} is unavailable for blocking work"
                        )));
                    }
                }
                let mut cpus = cpus.clone();
                cpus.sort_unstable();
                cpus.dedup();
                Ok(cpus)
            }
        }
    }
}

/// Confines the calling thread to `cpus`.
pub fn set_thread_affinity(cpus: &[usize]) -> io::Result<()> {
    if cpus.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty CPU set"));
    }
    // SAFETY: an all-zero cpu_set_t is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &cpu in cpus {
        if cpu >= libc::CPU_SETSIZE as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("CPU {cpu} is beyond CPU_SETSIZE"),
            ));
        }
        // SAFETY: cpu is within the set.
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    // SAFETY: valid set for the calling thread (pid 0).
    let rc = unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// The CPUs the calling thread may run on, ascending.
pub fn thread_affinity() -> io::Result<Vec<usize>> {
    // SAFETY: an all-zero cpu_set_t is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: valid set for the calling thread (pid 0).
    let rc =
        unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: indices are within the set.
    Ok((0..libc::CPU_SETSIZE as usize)
        .filter(|&c| unsafe { libc::CPU_ISSET(c, &set) })
        .collect())
}
