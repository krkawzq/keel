use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::FileTypeExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant};

use keel_link::{AdaptiveSpin, Spin as LinkSpin};

use super::{Result, TIMEOUT, fail};

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static THREAD_ALLOCATIONS: Cell<Option<u64>> = const { Cell::new(None) };
}

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn record(ptr: *mut u8) -> *mut u8 {
    if !ptr.is_null() {
        if COUNTING.load(Relaxed) {
            ALLOCATIONS.fetch_add(1, Relaxed);
        } else {
            let _ = THREAD_ALLOCATIONS.try_with(|count| {
                if let Some(n) = count.get() {
                    count.set(Some(n + 1));
                }
            });
        }
    }
    ptr
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(unsafe { System.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(unsafe { System.alloc_zeroed(layout) })
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(unsafe { System.realloc(ptr, layout, size) })
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

pub fn start_counting() {
    ALLOCATIONS.store(0, Relaxed);
    COUNTING.store(true, Relaxed);
}

pub fn finish_counting() -> u64 {
    COUNTING.store(false, Relaxed);
    ALLOCATIONS.load(Relaxed)
}

pub fn start_thread_counting() {
    THREAD_ALLOCATIONS.set(Some(0));
}

pub fn finish_thread_counting() -> u64 {
    THREAD_ALLOCATIONS.replace(None).unwrap_or_default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    Local,
    Handoff,
    LocalRate,
    Rpc,
    Oneway,
    Stream,
    RawBlock,
    RawEpoll,
}

impl Mode {
    fn is_local(self) -> bool {
        matches!(self, Self::Local | Self::Handoff | Self::LocalRate)
    }

    pub fn is_raw(self) -> bool {
        matches!(self, Self::RawBlock | Self::RawEpoll)
    }
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum Transport {
    Unix,
    Tcp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ValueKind {
    Array,
    Bytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum)]
pub enum SocketMimic {
    None,
    #[value(name = "iov")]
    Vectored,
    #[value(name = "fds")]
    EventFds,
    #[value(name = "timeout")]
    Infinite,
    #[value(name = "read16k")]
    Read16K,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spin {
    Default,
    Off,
    Adaptive,
    Fixed(u64),
}

impl Spin {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "default" => Ok(Self::Default),
            "off" | "0" => Ok(Self::Off),
            "adaptive" => Ok(Self::Adaptive),
            value => Ok(Self::Fixed(value.parse()?)),
        }
    }

    pub fn resolve(self, default: LinkSpin) -> LinkSpin {
        match self {
            Self::Default => default,
            Self::Off => LinkSpin::Off,
            Self::Adaptive => LinkSpin::Adaptive(AdaptiveSpin::default()),
            Self::Fixed(us) => LinkSpin::Fixed(Duration::from_micros(us)),
        }
    }
}

pub enum DriverMode {
    Runtime,
    Cpu {
        period: Duration,
        duration: Duration,
    },
}

/// Local mailbox, Link messaging and raw socket comparisons.
#[derive(Debug, clap::Parser)]
#[command(
    after_help = "CPU order: receiver then producers for handoff/local-rate, client then server driver and optional consumer per socket pair. Shared RPC adds caller cores."
)]
pub struct Config {
    #[arg(value_enum)]
    pub mode: Mode,
    #[arg(long, value_enum, default_value = "unix")]
    pub transport: Transport,
    /// Encoded bytes (64, 1024, 65536, 262144 or 1048576).
    #[arg(long, default_value_t = 64)]
    pub body: usize,
    #[arg(long, value_enum, default_value = "array")]
    pub value: ValueKind,
    #[arg(long, default_value_t = 20_000)]
    pub samples: usize,
    #[arg(long, default_value_t = 2000)]
    pub warmup: usize,
    /// Outstanding calls, producer backlog or send batch.
    #[arg(
        long,
        default_value = "1",
        default_value_if("mode", "local-rate", "32"),
        default_value_if("mode", "oneway", "32"),
        default_value_if("mode", "stream", "32")
    )]
    pub window: usize,
    #[arg(long, default_value_t = 1)]
    pub producers: usize,
    #[arg(long, default_value_t = 1)]
    pub pairs: usize,
    /// Concurrent callers sharing one Link and connection.
    #[arg(long, alias = "clients")]
    pub client_threads: Option<usize>,
    #[arg(long)]
    pub caller_cores: Option<usize>,
    #[arg(long="ep-spin", alias="spin-us", value_parser=Spin::parse, value_name="off|adaptive|US", default_value="default")]
    pub spin: Spin,
    #[arg(long, alias="link-spin-us", value_parser=Spin::parse, value_name="off|adaptive|US", default_value="default")]
    pub link_spin: Spin,
    /// Drive both Links and inline endpoints with keel-runtime.
    #[arg(long)]
    pub runtime: bool,
    /// Measure driver CPU while issuing periodic RPCs (0 for idle).
    #[arg(long)]
    pub period_us: Option<u64>,
    #[arg(long="duration-sec", default_value="3", value_parser=|v:&str| v.parse().map(Duration::from_secs))]
    pub duration: Duration,
    #[arg(long="spacing-us", default_value="10", value_parser=|v:&str| v.parse().map(Duration::from_micros))]
    pub spacing: Duration,
    /// Independent endpoint consumer on the server.
    #[arg(long)]
    pub threaded: bool,
    #[arg(long)]
    pub wait_set: bool,
    #[arg(long)]
    pub force_encode: bool,
    /// Exclude the frame header from the raw baseline.
    #[arg(long="body-only", action=clap::ArgAction::SetFalse)]
    pub frame_header: bool,
    /// Time work after blocking in serial RPC or raw-epoll.
    #[arg(long)]
    pub segments: bool,
    /// Directory of client and server perf control FIFOs.
    #[arg(long)]
    pub perf_control: Option<PathBuf>,
    #[arg(long)]
    pub cpu_snapshot: bool,
    #[arg(long)]
    pub busy: bool,
    /// Add cumulative Link-like operations to raw-epoll.
    #[arg(long = "mimic", value_enum, default_value = "none")]
    pub socket_mimic: SocketMimic,
    #[arg(long)]
    pub long_heartbeat: bool,
    #[arg(long="receive-spin-ns", default_value="0", value_parser=|v:&str| v.parse().map(Duration::from_nanos))]
    pub receive_spin: Duration,
    /// Comma-separated CPU indices or ranges, e.g. 4,7,8-10.
    #[arg(long)]
    pub cpus: Option<String>,
    /// Maximum busy percentage on each logical CPU.
    #[arg(long, default_value_t = 5.0)]
    pub max_busy: f64,
    #[arg(long, hide = true, value_delimiter = ',')]
    pub child_cpus: Option<Vec<usize>>,
    #[arg(long, hide = true)]
    pub socket_path: Option<PathBuf>,
}

fn cpu_list(list: &str) -> Result<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in list.trim().split(',') {
        if let Some((start, end)) = part.split_once('-') {
            let (start, end) = (start.parse::<usize>()?, end.parse::<usize>()?);
            if start > end || end >= libc::CPU_SETSIZE as usize {
                return Err(fail(format!("invalid CPU range {part}")));
            }
            cpus.extend(start..=end);
        } else {
            cpus.push(part.parse()?);
        }
    }
    Ok(cpus)
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        let mode = self.mode;
        if !matches!(self.body, 64 | 1024 | 65536 | 262144 | 1048576)
            || self.samples == 0
            || self.warmup == 0
            || self.window == 0
            || self.window > 64
            || self.producers == 0
            || self.producers >= libc::CPU_SETSIZE as usize
            || self.pairs == 0
            || self.pairs > 16
            || !(0.0..=100.0).contains(&self.max_busy)
        {
            return Err(fail(
                "invalid body, sample count, warmup, concurrency, or busy threshold",
            ));
        }
        if ((self.threaded || self.pairs != 1) && mode != Mode::Rpc)
            || (self.producers != 1 && mode != Mode::LocalRate)
            || (self.force_encode && !mode.is_local())
            || (self.wait_set && (mode.is_local() || mode.is_raw()))
            || (!self.frame_header && !mode.is_raw())
            || (self.window != 1 && (matches!(mode, Mode::Local | Mode::Handoff) || mode.is_raw()))
            || (matches!(self.spin, Spin::Fixed(_))
                && !matches!(mode, Mode::Handoff | Mode::LocalRate)
                && !self.threaded
                && self.client_threads.is_none()
                && self.period_us.is_none())
        {
            return Err(fail("option does not apply to the selected mode"));
        }
        if self.samples < self.producers || self.warmup < self.producers {
            return Err(fail(
                "each producer needs at least one warmup and measured message",
            ));
        }
        if let Some(clients) = self.client_threads
            && (!(1..=16).contains(&clients)
                || self.pairs != 1
                || self.window != 1
                || !(1..=clients).contains(&self.caller_core_count())
                || self.samples.checked_mul(clients).is_none()
                || self.warmup.checked_mul(clients).is_none())
        {
            return Err(fail(
                "--client-threads requires RPC, 1–16 callers, at most one core per caller, one pair and window 1",
            ));
        }
        if (self.client_threads.is_some() && mode != Mode::Rpc)
            || (self.caller_cores.is_some() && self.client_threads.is_none())
        {
            return Err(fail(
                "--client-threads and --caller-cores apply to shared RPC",
            ));
        }
        if (self.runtime || self.period_us.is_some())
            && (mode != Mode::Rpc
                || self.body != 64
                || self.pairs != 1
                || self.window != 1
                || self.threaded
                || self.wait_set
                || self.busy
                || self.diagnose()
                || self.client_threads.is_some()
                || self.runtime && self.period_us.is_some()
                || self.period_us.is_some() && self.duration < Duration::from_secs(3))
        {
            return Err(fail(
                "runtime and CPU measurement require single-pair 64-byte RPC and a CPU window of at least 3 seconds",
            ));
        }
        if let Some(cpus) = &self.child_cpus {
            let expected = 1 + usize::from(self.threaded);
            if mode.is_local() || cpus.len() != expected {
                return Err(fail("invalid server CPU mapping"));
            }
        }
        if (self.diagnose() || self.busy)
            && !(mode == Mode::RawEpoll
                || mode == Mode::Rpc
                    && !self.threaded
                    && !self.wait_set
                    && self.window == 1
                    && self.pairs == 1)
        {
            return Err(fail(
                "diagnostic options require raw-epoll or single-pair inline RPC with window 1",
            ));
        }
        if (self.socket_mimic != SocketMimic::None
            && (mode != Mode::RawEpoll || self.busy || !self.frame_header))
            || (self.long_heartbeat && mode != Mode::Rpc)
            || (!self.receive_spin.is_zero() && mode != Mode::RawEpoll)
            || (self.busy && self.segments)
            || (self.link_spin != Spin::Default
                && (mode != Mode::Rpc
                    || self.wait_set
                    || self.busy
                    || (self.runtime && self.link_spin != Spin::Off)))
        {
            return Err(fail(
                "comparison option does not apply to the selected mode",
            ));
        }
        if self.body > 65536
            && !mode.is_raw()
            && (mode != Mode::Rpc
                || self.threaded
                || self.client_threads.is_some()
                || self.pairs != 1
                || self.window != 1)
        {
            return Err(fail(
                "large Link bodies require single-pair inline RPC with window 1",
            ));
        }
        Ok(())
    }

    pub fn driver_mode(&self) -> Option<DriverMode> {
        if self.runtime {
            Some(DriverMode::Runtime)
        } else {
            self.period_us.map(|period| DriverMode::Cpu {
                period: Duration::from_micros(period),
                duration: self.duration,
            })
        }
    }

    pub fn uses_byte_value(&self) -> bool {
        self.body >= 65536 && self.value == ValueKind::Bytes && !self.mode.is_raw()
    }

    pub fn caller_core_count(&self) -> usize {
        self.caller_cores.or(self.client_threads).unwrap_or(0)
    }

    pub fn diagnose(&self) -> bool {
        self.segments || self.perf_control.is_some()
    }

    pub fn cpu_count(&self) -> usize {
        match self.mode {
            Mode::Local => 1,
            Mode::Handoff => 2,
            Mode::LocalRate => 1 + self.producers,
            _ => {
                self.pairs * (2 + usize::from(self.threaded))
                    + self.caller_core_count()
                    + usize::from(self.period_us.is_some())
            }
        }
    }

    pub fn print(&self, cpus: &[usize]) {
        let frame_bytes = match self.mode {
            Mode::Local | Mode::Handoff | Mode::LocalRate => 0,
            _ if self.frame_header => 56,
            _ => 0,
        };
        let value = if self.mode.is_raw() {
            "raw"
        } else if self.uses_byte_value() {
            "bytes"
        } else {
            "array"
        };
        println!(
            "config mode={:?} transport={:?} body={} header={} sample_count={} warmup={} window={} producers={} pairs={} threaded={} wait_set={} ep_spin={:?} link_spin={:?} spacing_us={} force_encode={} client_threads={} caller_cores={} runtime={} period_us={:?} duration_sec={} busy={} socket_mimic={:?} long_heartbeat={} receive_spin_ns={} cpus={} value={value}",
            self.mode,
            self.transport,
            self.body,
            frame_bytes,
            self.samples,
            self.warmup,
            self.window,
            self.producers,
            self.pairs,
            self.threaded,
            self.wait_set,
            self.spin,
            self.link_spin,
            self.spacing.as_micros(),
            self.force_encode,
            self.client_threads.unwrap_or(0),
            self.caller_core_count(),
            self.runtime,
            self.period_us,
            self.duration.as_secs(),
            self.busy,
            self.socket_mimic,
            self.long_heartbeat,
            self.receive_spin.as_nanos(),
            join_cpus(cpus),
        );
    }
}

fn join_cpus(cpus: &[usize]) -> String {
    cpus.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

pub fn pin(cpu: usize) -> Result<()> {
    if cpu >= libc::CPU_SETSIZE as usize {
        return Err(fail(format!("CPU {cpu} is out of range")));
    }
    let mut set = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    unsafe { libc::CPU_SET(cpu, &mut set) };
    if unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) } == -1 {
        return Err(fail(format!(
            "pinning to CPU {cpu}: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(())
}

type CpuTicks = BTreeMap<usize, (u64, u64)>;

fn cpu_ticks() -> Result<CpuTicks> {
    let mut cpus = BTreeMap::new();
    for line in fs::read_to_string("/proc/stat")?.lines() {
        let mut fields = line.split_whitespace();
        let Some(cpu) = fields.next().and_then(|s| s.strip_prefix("cpu")) else {
            continue;
        };
        if cpu.is_empty() {
            continue;
        }
        let fields = fields
            .take(8)
            .map(str::parse)
            .collect::<std::result::Result<Vec<u64>, _>>()?;
        let idle = fields[3] + fields[4];
        cpus.insert(cpu.parse()?, (fields.iter().sum(), idle));
    }
    Ok(cpus)
}

fn cpu_tick_ids(ticks: &CpuTicks) -> Result<Option<BTreeMap<usize, usize>>> {
    let mounts = fs::read_to_string("/proc/self/mountinfo")?;
    if !mounts.lines().any(|line| {
        line.split_whitespace().nth(4) == Some("/proc/stat") && line.contains(" - fuse.lxcfs ")
    }) {
        return Ok(None);
    }
    let effective = fs::read_to_string("/sys/fs/cgroup/cpuset.cpus.effective")
        .or_else(|_| fs::read_to_string("/sys/fs/cgroup/cpuset/cpuset.effective_cpus"))?;
    let mut cpus = cpu_list(&effective)?;
    cpus.sort_unstable();
    if ticks.keys().copied().eq(cpus.iter().copied()) {
        return Ok(None);
    }
    if !ticks.keys().copied().eq(0..cpus.len()) {
        return Err(fail(
            "cannot map lxcfs CPU counters to the effective cpuset",
        ));
    }
    // lxcfs presents the effective cpuset as a dense, ordered list in /proc/stat.
    Ok(Some(cpus.into_iter().zip(0..).collect()))
}

fn cpu_busy(first: &CpuTicks, last: &CpuTicks, id: usize) -> Option<f64> {
    let ((total0, idle0), (total1, idle1)) = first.get(&id).zip(last.get(&id))?;
    let total = total1.checked_sub(*total0)?;
    let idle = idle1.saturating_sub(*idle0);
    (total > 0).then(|| 100.0 * total.saturating_sub(idle) as f64 / total as f64)
}

pub struct CpuSnapshot {
    first: CpuTicks,
    ids: BTreeMap<usize, usize>,
    load: String,
    start: Instant,
}

impl CpuSnapshot {
    pub fn start(config: &Config, cpus: &[usize]) -> Result<Option<Self>> {
        if !config.diagnose() && !config.cpu_snapshot {
            return Ok(None);
        }
        let first = cpu_ticks()?;
        let mapping = cpu_tick_ids(&first)?;
        let mut ids = BTreeMap::new();
        for cpu in cpus {
            for sibling in cpu_list(&fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))?)? {
                if let Some(id) = mapping
                    .as_ref()
                    .map_or(Some(&sibling), |ids| ids.get(&sibling))
                {
                    ids.insert(sibling, *id);
                }
            }
        }
        Ok(Some(Self {
            first,
            ids,
            load: fs::read_to_string("/proc/loadavg")?,
            start: Instant::now(),
        }))
    }

    pub fn finish(snapshot: Option<Self>) -> Result<()> {
        let Some(snapshot) = snapshot else {
            return Ok(());
        };
        let last = cpu_ticks()?;
        let elapsed = snapshot.start.elapsed();
        let load = fs::read_to_string("/proc/loadavg")?;
        println!(
            "during_cpu elapsed_ms={:.3} loadavg_before={:?} loadavg_after={:?}",
            elapsed.as_secs_f64() * 1000.0,
            snapshot.load.trim(),
            load.trim()
        );
        for (cpu, id) in snapshot.ids {
            if let Some(busy) = cpu_busy(&snapshot.first, &last, id) {
                println!("during_cpu logical_cpu={cpu} busy_pct={busy:.2}");
            } else {
                println!("during_cpu logical_cpu={cpu} busy_pct=unknown");
            }
        }
        Ok(())
    }
}

pub struct ThreadCpu {
    user_us: i64,
    kernel_us: i64,
}

impl ThreadCpu {
    fn read() -> Result<Self> {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        if unsafe { libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) } == -1 {
            return Err(io::Error::last_os_error().into());
        }
        let usage = unsafe { usage.assume_init() };
        let micros = |v: libc::timeval| v.tv_sec * 1_000_000 + v.tv_usec;
        Ok(Self {
            user_us: micros(usage.ru_utime),
            kernel_us: micros(usage.ru_stime),
        })
    }

    pub fn start(enabled: bool) -> Result<Option<Self>> {
        enabled.then(Self::read).transpose()
    }

    pub fn stop(before: Option<Self>) -> Result<Option<Self>> {
        before
            .map(|before| {
                let after = Self::read()?;
                Ok(Self {
                    user_us: after.user_us - before.user_us,
                    kernel_us: after.kernel_us - before.kernel_us,
                })
            })
            .transpose()
    }

    pub fn print(role: &str, usage: Option<Self>) {
        if let Some(usage) = usage {
            let line = format!(
                "thread_cpu role={role} user_us={} kernel_us={}\n",
                usage.user_us, usage.kernel_us
            );
            let _ = io::stderr().lock().write_all(line.as_bytes());
        }
    }
}

pub struct PerfControl {
    command: File,
    ack: BufReader<File>,
}

impl PerfControl {
    pub fn open(config: &Config, role: &str) -> Result<Option<Self>> {
        let Some(dir) = &config.perf_control else {
            return Ok(None);
        };
        let open_fifo = |suffix| -> Result<File> {
            let path = dir.join(format!("{role}.{suffix}"));
            if !fs::metadata(&path)?.file_type().is_fifo() {
                return Err(fail(format!("expected perf FIFO at {}", path.display())));
            }
            // Hold both ends so startup does not depend on perf's attachment order.
            Ok(OpenOptions::new().read(true).write(true).open(path)?)
        };
        let command = open_fifo("ctl")?;
        let ack = BufReader::new(open_fifo("ack")?);
        fs::write(
            dir.join(format!("{role}.pid")),
            std::process::id().to_string(),
        )?;
        Ok(Some(Self { command, ack }))
    }

    pub fn change(control: &mut Option<Self>, command: &[u8]) -> Result<()> {
        let Some(control) = control else {
            return Ok(());
        };
        control.command.write_all(command)?;
        let mut fd = libc::pollfd {
            fd: control.ack.get_ref().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        match unsafe { libc::poll(&mut fd, 1, TIMEOUT.as_millis() as libc::c_int) } {
            -1 => return Err(io::Error::last_os_error().into()),
            0 => return Err(fail("perf stat command was not acknowledged")),
            _ => {}
        }
        let mut ack = Vec::with_capacity(8);
        control.ack.read_until(b'\n', &mut ack)?;
        if !ack
            .iter()
            .copied()
            .skip_while(|&byte| byte == 0)
            .eq(*b"ack\n")
        {
            return Err(fail(format!(
                "unexpected perf stat acknowledgement {ack:?}"
            )));
        }
        Ok(())
    }
}

pub fn select_cpus(config: &Config) -> Result<Vec<usize>> {
    let status = fs::read_to_string("/proc/self/status")?;
    let allowed = cpu_list(
        status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .ok_or_else(|| fail("missing CPU affinity in /proc/self/status"))?,
    )?;
    let model = fs::read_to_string("/proc/cpuinfo")?;
    let model = model
        .lines()
        .find_map(|line| line.strip_prefix("model name"))
        .and_then(|line| line.split_once(':'))
        .map_or("unknown", |(_, model)| model.trim());
    let first = cpu_ticks()?;
    let tick_ids = cpu_tick_ids(&first)?;
    let start = Instant::now();
    thread::sleep(Duration::from_millis(250));
    let last = cpu_ticks()?;
    let load = fs::read_to_string("/proc/loadavg")?;
    println!(
        "environment cpu_model={model:?} allowed_cpus={} loadavg={:?} busy_interval_ms={} max_busy_pct={} cpu_ticks={}",
        join_cpus(&allowed),
        load.trim(),
        start.elapsed().as_millis(),
        config.max_busy,
        if tick_ids.is_some() {
            "lxcfs-cpuset"
        } else {
            "proc-stat"
        },
    );

    let mut scores = BTreeMap::new();
    let mut cores = BTreeMap::new();
    for cpu in allowed {
        let siblings = cpu_list(&fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        ))?)?;
        let mut busy: f64 = 0.0;
        let mut report = Vec::new();
        for sibling in &siblings {
            let id = match &tick_ids {
                Some(ids) => ids.get(sibling),
                None => Some(sibling),
            };
            let Some(percent) = id.and_then(|id| cpu_busy(&first, &last, *id)) else {
                busy = f64::INFINITY;
                report.push(format!("{sibling}:unknown"));
                continue;
            };
            busy = busy.max(percent);
            report.push(format!("{sibling}:{percent:.1}"));
        }
        if let std::collections::btree_map::Entry::Vacant(entry) = scores.entry(siblings[0]) {
            entry.insert((busy, cpu));
            println!("cpu_busy logical_cpu_pct={}", report.join(","));
        }
        cores.insert(cpu, siblings[0]);
    }
    let count = config.cpu_count();
    let cpus = if let Some(list) = &config.cpus {
        cpu_list(list)?
    } else {
        let mut idle = scores
            .values()
            .copied()
            .filter(|(busy, _)| *busy <= config.max_busy)
            .collect::<Vec<_>>();
        idle.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        idle.into_iter()
            .take(count)
            .map(|(_, cpu)| cpu)
            .collect::<Vec<_>>()
    };
    if cpus.len() != count {
        return Err(fail(format!(
            "need {count} idle physical CPUs, found or specified {}",
            cpus.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for cpu in &cpus {
        let core = *cores
            .get(cpu)
            .ok_or_else(|| fail(format!("CPU {cpu} is outside the allowed set")))?;
        if !seen.insert(core) {
            return Err(fail(format!(
                "CPU {cpu} shares a physical core with another selected CPU"
            )));
        }
        if scores[&core].0 > config.max_busy {
            return Err(fail(format!("CPU {cpu} or its sibling exceeds --max-busy")));
        }
    }
    Ok(cpus)
}

pub fn monotonic_ns() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    assert_eq!(rc, 0, "clock_gettime(CLOCK_MONOTONIC)");
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

pub enum Allocations {
    Local(u64),
    Remote { client: u64, server: u64 },
}

pub fn print_latency(label: &str, samples_ns: &mut [u64]) {
    samples_ns.sort_unstable();
    if !samples_ns.is_empty() {
        let stats = keel_bench::Latency::from_sorted("ns", samples_ns, |ns| ns as f64);
        println!("{label} {stats}");
    }
}

pub fn print_results(
    samples_ns: &mut [u64],
    elapsed: Duration,
    count: usize,
    allocations: Option<Allocations>,
) {
    print_latency("latency", samples_ns);
    println!(
        "throughput count={count} elapsed_ns={} operations_per_second={:.2}",
        elapsed.as_nanos(),
        count as f64 / elapsed.as_secs_f64(),
    );
    match allocations {
        Some(Allocations::Local(total)) => println!(
            "allocations count={count} local={total} total_per_op={:.6}",
            total as f64 / count as f64,
        ),
        Some(Allocations::Remote { client, server }) => println!(
            "allocations count={count} client={client} server={server} client_per_op={:.6} server_per_op={:.6} total_per_op={:.6}",
            client as f64 / count as f64,
            server as f64 / count as f64,
            (client + server) as f64 / count as f64,
        ),
        None => {}
    }
}

pub struct ServerChild {
    child: Child,
    pub output: BufReader<ChildStdout>,
    path: Option<PathBuf>,
}

impl ServerChild {
    pub fn spawn(config: &Config, index: usize, cpus: &[usize]) -> Result<Self> {
        let path = match config.transport {
            Transport::Unix => {
                let dir = std::env::var_os("KEEL_LINK_BENCH_SOCKET_DIR")
                    .map_or_else(std::env::temp_dir, PathBuf::from);
                fs::create_dir_all(&dir)?;
                Some(dir.join(format!(
                    "keel-messaging-{}-{index}.sock",
                    std::process::id()
                )))
            }
            Transport::Tcp => None,
        };
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.args(std::env::args_os().skip(1))
            .arg("--child-cpus")
            .arg(join_cpus(cpus))
            .stdin(Stdio::null())
            .stdout(Stdio::piped());
        if let Some(path) = &path {
            cmd.arg("--socket-path").arg(path);
        }
        let mut child = cmd.spawn()?;
        let output = BufReader::new(child.stdout.take().expect("piped server stdout"));
        Ok(Self {
            child,
            output,
            path,
        })
    }

    pub fn address(&mut self) -> Result<String> {
        let ready = self.output.get_ref().as_fd();
        let mut fd = libc::pollfd {
            fd: ready.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let n = unsafe { libc::poll(&mut fd, 1, TIMEOUT.as_millis() as libc::c_int) };
        if n == -1 {
            return Err(io::Error::last_os_error().into());
        }
        if n == 0 {
            return Err(fail("server startup timed out"));
        }
        let mut line = String::new();
        if self.output.read_line(&mut line)? == 0 {
            return Err(fail("server exited before announcing its address"));
        }
        Ok(line.trim_end().to_owned())
    }

    pub fn wait(&mut self) -> Result<()> {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if let Some(status) = self.child.try_wait()? {
                return if status.success() {
                    Ok(())
                } else {
                    Err(fail(format!("server exited with {status}")))
                };
            }
            if Instant::now() >= deadline {
                return Err(fail("server shutdown timed out"));
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn samples(&mut self, max: usize) -> Result<Vec<u64>> {
        let mut word = [0; 8];
        self.output.read_exact(&mut word)?;
        let count = usize::try_from(u64::from_le_bytes(word))?;
        if count > max {
            return Err(fail("unexpected sample count from server"));
        }
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            self.output.read_exact(&mut word)?;
            samples.push(u64::from_le_bytes(word));
        }
        Ok(samples)
    }
}

pub fn write_samples(samples: &[u64]) -> Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    output.write_all(&(samples.len() as u64).to_le_bytes())?;
    for sample in samples {
        output.write_all(&sample.to_le_bytes())?;
    }
    Ok(output.flush()?)
}

impl Drop for ServerChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(path) = &self.path {
            let _ = fs::remove_file(path);
        }
    }
}

pub struct Epoll(OwnedFd);

impl Epoll {
    pub fn new() -> Result<Self> {
        let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if fd == -1 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    pub fn edge(&self, fd: impl AsRawFd, events: libc::c_int, token: u64) -> Result<()> {
        let mut event = libc::epoll_event {
            events: (events | libc::EPOLLET) as u32,
            u64: token,
        };
        let rc = unsafe {
            libc::epoll_ctl(
                self.0.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                fd.as_raw_fd(),
                &mut event,
            )
        };
        if rc == -1 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(())
    }

    pub fn wait(&self, timeout_ms: libc::c_int) -> Result<u64> {
        let mut event = libc::epoll_event { events: 0, u64: 0 };
        loop {
            match unsafe { libc::epoll_wait(self.0.as_raw_fd(), &mut event, 1, timeout_ms) } {
                -1 if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted => continue,
                -1 => return Err(io::Error::last_os_error().into()),
                0 => return Err(fail("epoll wait timed out")),
                _ => return Ok(event.u64),
            }
        }
    }
}
