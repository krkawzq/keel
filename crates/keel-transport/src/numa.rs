//! Host topology: NUMA nodes, the CPUs of each a fabric may use, and memory
//! policy.

/// A NUMA node and the CPUs of it in this process's affinity mask.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub id: u16,
    pub cpus: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct Topology {
    /// Nodes with at least one usable CPU, by id. Without NUMA information
    /// there is one node 0 holding every usable CPU.
    pub nodes: Vec<Node>,
    /// Whether node ids are real (memory can be bound to them).
    pub numa: bool,
}

impl Topology {
    /// Nodes of the CPUs the calling thread may run on.
    pub fn detect() -> Topology {
        let allowed = crate::threads::affinity().unwrap_or_else(|_| {
            let n = std::thread::available_parallelism().map_or(1, |n| n.get());
            (0..n).collect()
        });
        Topology::of(&allowed)
    }

    /// Nodes of `cpus`.
    pub fn of(cpus: &[usize]) -> Topology {
        let mut nodes = Vec::new();
        if let Ok(dir) = std::fs::read_dir("/sys/devices/system/node") {
            for entry in dir.flatten() {
                let name = entry.file_name();
                let Some(id) = name
                    .to_str()
                    .and_then(|n| n.strip_prefix("node"))
                    .and_then(|n| n.parse::<u16>().ok())
                else {
                    continue;
                };
                let Ok(list) = std::fs::read_to_string(entry.path().join("cpulist")) else {
                    continue;
                };
                let mine: Vec<usize> = parse_cpu_list(list.trim())
                    .into_iter()
                    .filter(|c| cpus.contains(c))
                    .collect();
                if !mine.is_empty() {
                    nodes.push(Node { id, cpus: mine });
                }
            }
        }
        nodes.sort_by_key(|n| n.id);
        if nodes.is_empty() {
            return Topology {
                nodes: vec![Node {
                    id: 0,
                    cpus: cpus.to_vec(),
                }],
                numa: false,
            };
        }
        Topology { nodes, numa: true }
    }
}

/// Parses a sysfs CPU list such as `0-3,8,10-11`.
pub(crate) fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    out.extend(a..=b);
                }
            }
            None => out.extend(part.parse::<usize>().ok()),
        }
    }
    out
}

const MPOL_BIND: libc::c_int = 2;

/// Binds the pages of `[addr, addr + len)` to `node`. Must run before the
/// pages are touched; for shmem it sets the file's shared policy, so pages
/// faulted through any mapping land on the node.
pub(crate) fn bind_memory(addr: *mut u8, len: usize, node: u16) -> std::io::Result<()> {
    let bits = std::mem::size_of::<libc::c_ulong>() * 8;
    let mut mask = vec![0 as libc::c_ulong; node as usize / bits + 1];
    mask[node as usize / bits] |= 1 << (node as usize % bits);
    // SAFETY: mbind reads `mask` (maxnode bits) and only changes the policy.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_mbind,
            addr as libc::c_ulong,
            len as libc::c_ulong,
            MPOL_BIND,
            mask.as_ptr(),
            (mask.len() * bits) as libc::c_ulong,
            0 as libc::c_uint,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// NUMA node holding the page at `addr`, which must be mapped.
pub(crate) fn page_node(addr: *const u8) -> Option<u16> {
    const MPOL_F_NODE: libc::c_ulong = 1;
    const MPOL_F_ADDR: libc::c_ulong = 2;
    let mut node: libc::c_int = -1;
    // SAFETY: get_mempolicy writes one int.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_get_mempolicy,
            &mut node as *mut libc::c_int,
            std::ptr::null_mut::<libc::c_ulong>(),
            0 as libc::c_ulong,
            addr as libc::c_ulong,
            MPOL_F_NODE | MPOL_F_ADDR,
        )
    };
    (rc == 0 && node >= 0).then_some(node as u16)
}

/// NUMA node of the block device `dev` (a `st_dev`), when sysfs says.
pub(crate) fn block_device_node(dev: u64) -> Option<u16> {
    // glibc's encoding of dev_t.
    let major = ((dev >> 32) & 0xffff_f000) | ((dev >> 8) & 0xfff);
    let minor = ((dev >> 12) & 0xffff_ff00) | (dev & 0xff);
    let base = format!("/sys/dev/block/{major}:{minor}");
    // A partition's device link lives on its parent disk.
    for path in [
        format!("{base}/device/numa_node"),
        format!("{base}/../device/numa_node"),
    ] {
        if let Some(n) = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
        {
            return (n >= 0).then_some(n as u16);
        }
    }
    None
}
