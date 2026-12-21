//! Node-side IPC client implementing the unified Keel engine contract:
//! 24-byte control RPC multiplexer with `rpc_id` correlation & probe tombstones,
//! schema-digest verification before any FD exchange, full session lifecycle
//! (`Hello -> Select -> AttachRing -> BindRegion/ExportRegion -> Prepare -> Activate`),
//! and non-blocking 16-tag SHM ring transport.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::ipc::codec::{decode_event, encode_command};
use crate::ipc::control::{ControlMux, MuxError, deadline_after, interruptible_wait};
pub use crate::ipc::control::{inherit_startup_cancel, startup_cancel_token, with_startup_cancel};
use crate::ipc::ring::{Reader, Writer};
use crate::ipc::shm::{SharedRings, Signal};
use crate::prepare::{PreparePurpose, Prepared};
use crate::protocol::*;
use crate::schema_constants::*;
use crate::tlv::ExtensionRegistry;
use crate::writes::{PendingStepWrites, SpanKinds};

/// Observe the leader without releasing its PID. The supervisor needs the
/// private process group identity until it has finished fencing TP workers.
fn peek_exit(child: &Child) -> io::Result<Option<ExitStatus>> {
    loop {
        // SAFETY: waitid initializes a siginfo_t for this child on success.
        // Zeroing si_pid distinguishes WNOHANG with no pending exit.
        let mut info = unsafe { std::mem::zeroed::<libc::siginfo_t>() };
        // SAFETY: the uniquely owned Child supplies the process ID and the
        // kernel borrows info only for the duration of this call.
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                child.id(),
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        // SAFETY: P_PID and WEXITED select the child-status union fields.
        if unsafe { info.si_pid() } == 0 {
            return Ok(None);
        }
        // SAFETY: waitid reported a child exit.
        let status = unsafe { info.si_status() };
        let raw = match info.si_code {
            libc::CLD_EXITED => status << 8,
            libc::CLD_KILLED => status,
            libc::CLD_DUMPED => status | 0x80,
            _ => return Err(io::Error::other("unexpected child wait status")),
        };
        return Ok(Some(ExitStatus::from_raw(raw)));
    }
}

fn terminate_and_reap(child: &mut Child, supervised: bool) -> io::Result<()> {
    if supervised {
        // A reaped or externally owned PID must never be used as a signal target.
        peek_exit(child)?;
        let pid = child.id() as libc::pid_t;
        if pid <= 1 {
            return Err(io::Error::other("invalid supervised group"));
        }
        // SAFETY: Command::process_group(0) created this private group.
        // No code reaps the leader before this point, even on handshake errors.
        if unsafe { libc::kill(-pid, libc::SIGKILL) } < 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {
                return Err(error);
            }
        }
    } else {
        let _ = child.kill();
    }
    child.wait().map(|_| ())
}

fn apply_affinity(cmd: &mut Command, affinity: Option<&[usize]>) -> Result<(), OpenError> {
    let affinity_mask: Option<libc::cpu_set_t> = match affinity {
        Some(cpus) if !cpus.is_empty() => {
            // SAFETY: all-zero cpu_set_t is a valid empty mask.
            let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            for &cpu in cpus {
                if cpu >= libc::CPU_SETSIZE as usize {
                    return Err(OpenError::Invalid(format!(
                        "cpu_affinity CPU {cpu} exceeds CPU_SETSIZE"
                    )));
                }
                // SAFETY: cpu < CPU_SETSIZE.
                unsafe { libc::CPU_SET(cpu, &mut set) };
            }
            Some(set)
        }
        _ => None,
    };

    // SAFETY: The child only uses an immutable precomputed mask and a syscall.
    unsafe {
        cmd.pre_exec(move || {
            if let Some(ref set) = affinity_mask
                && libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), set) != 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(())
}

/// Local process group for an execution member without a request endpoint.
/// Checking health retains the leader PID until the entire group is fenced.
pub struct MemberProcess(Child);

impl MemberProcess {
    pub fn spawn(mut command: Command, affinity: Option<&[usize]>) -> Result<Self, OpenError> {
        command.process_group(0).env_remove(ENGINE_FD_ENV);
        apply_affinity(&mut command, affinity)?;
        #[cfg(target_os = "linux")]
        {
            let parent = std::process::id() as libc::pid_t;
            // SAFETY: only Linux syscalls between fork and exec. The agent
            // thread owns the member until teardown. Check for parent loss
            // between fork and installation of the kernel notification.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::getppid() != parent {
                        return Err(io::Error::from_raw_os_error(libc::ECHILD));
                    }
                    Ok(())
                });
            }
        }
        Ok(Self(command.spawn()?))
    }
    pub fn check(&self) -> io::Result<()> {
        match peek_exit(&self.0)? {
            None => Ok(()),
            Some(status) => Err(io::Error::other(format!(
                "execution member exited: {status}"
            ))),
        }
    }
}

impl Drop for MemberProcess {
    fn drop(&mut self) {
        if let Err(e) = terminate_and_reap(&mut self.0, true) {
            eprintln!(
                "keel: failed to fence execution member {}: {e}",
                self.0.id()
            );
        }
    }
}

/// Configuration for connecting to or spawning an Engine process.
#[derive(Debug, Clone)]
pub struct ClientConfig {
    pub node_name: String,
    pub build_id: String,
    pub local_limits: LocalLimits,
    pub cmd_ring_bytes: usize,
    pub evt_ring_bytes: usize,
    pub startup_timeout: Duration,
    pub control_timeout: Duration,
    pub prepare_timeout: Duration,
}

#[test]
fn oversized_timeouts_are_rejected_before_hello() {
    for index in 0..3 {
        let (sock, _peer) = UnixStream::pair().unwrap();
        let mut cfg = ClientConfig::default();
        match index {
            0 => cfg.startup_timeout = Duration::MAX,
            1 => cfg.control_timeout = Duration::MAX,
            _ => cfg.prepare_timeout = Duration::MAX,
        }
        assert!(matches!(EngineClient::from_stream(sock, cfg),
            Err(OpenError::Io(e)) if e.kind() == io::ErrorKind::InvalidInput));
    }
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            node_name: "keel-node".into(),
            build_id: "dev".into(),
            local_limits: LocalLimits::default(),
            cmd_ring_bytes: 4 << 20,
            evt_ring_bytes: 4 << 20,
            startup_timeout: Duration::from_secs(600),
            control_timeout: Duration::from_secs(60),
            prepare_timeout: Duration::from_secs(600),
        }
    }
}

/// Configuration for spawning a supervised Engine child process.
#[derive(Debug, Clone)]
pub struct SpawnConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cpu_affinity: Option<Vec<usize>>,
    pub client: ClientConfig,
}

impl SpawnConfig {
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            env: Vec::new(),
            cpu_affinity: None,
            client: ClientConfig::default(),
        }
    }
}

struct AttachedRings {
    shared: Arc<SharedRings>,
    cmd_writer: Writer,
    evt_reader: Reader,
    evt_signal: Signal,
}

/// Node-side IPC client for one Engine session.
pub struct EngineClient {
    child: Option<Child>,
    supervisor: Option<SpawnConfig>,
    control: UnixStream,
    mux: ControlMux<ControlReply>,
    cfg: ClientConfig,
    session_id: SessionId,
    state: SessionState,
    offer: Offer,
    selected_plan_id: Option<u64>,
    selected_plan: Option<Plan>,
    host_verify_limit: Option<u16>,
    effective_limits: LocalLimits,
    extensions: ExtensionRegistry,
    span_kinds: SpanKinds,
    rings: Option<AttachedRings>,
    evt_scratch: Vec<u8>,
    cmd_scratch: crate::ipc::codec::CodecScratch,
    epoll: OwnedFd,
    next_ticket: u64,
    last_submitted: Option<Ticket>,
    drained: VecDeque<RingEvent>,
    partial_deadline: Option<Instant>,
    extent_rpc: Option<(u64, u16, Instant, KvExtentMap, bool)>,
    profile_rpc: Option<(u64, u16, Instant)>,
    freeze_rpc: Option<(u64, u16, Instant, SlotRef, AttemptId, u64)>,
    next_stream_id: u64,
    last_stream: u64,
    streams: HashMap<StreamId, bool>,
    transfers: HashMap<Ticket, (TransferId, TransferOp, [u8; 32])>,
    in_flight_steps: VecDeque<PendingStepWrites>,
    in_flight_aux: HashMap<Ticket, ()>,
    ready: Option<Ready>,
    lost: Option<Lost>,
    lost_reported: bool,
}

impl EngineClient {
    /// Spawns a standalone Engine process with an inherited control socket (`KEEL_ENGINE_FD`)
    /// and completes `Hello -> Offer` (validating `CORE_SCHEMA_DIGEST` before any FD exchange).
    pub fn spawn(cfg: SpawnConfig, supervise: bool) -> Result<Self, OpenError> {
        interruptible_wait(cfg.client.startup_timeout)?;
        let (parent_sock, child_sock) = UnixStream::pair()?;
        let child_raw = child_sock.as_raw_fd();

        let mut cmd = Command::new(&cfg.program);
        if supervise {
            cmd.process_group(0);
        }
        // Prevent inherited distributed job env vars from causing port collisions
        // across co-located TP replicas unless explicitly configured in `cfg.env`.
        cmd.env_remove("MASTER_ADDR").env_remove("MASTER_PORT");
        // Engine ranks are pinned to narrow per-rank CPU slices; bound CPU BLAS/OpenMP
        // pools to 1 thread by default so libgomp never oversubscribes host-wide threads
        // onto a few cores unless explicitly configured in the environment or `cfg.env`.
        for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"] {
            if std::env::var_os(var).is_none() {
                cmd.env(var, "1");
            }
        }
        cmd.args(&cfg.args);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        cmd.env(ENGINE_FD_ENV, child_raw.to_string());

        apply_affinity(&mut cmd, cfg.cpu_affinity.as_deref())?;
        // SAFETY: async-signal-safe fcntl + sched_setaffinity in pre_exec.
        unsafe {
            cmd.pre_exec(move || {
                let flags = libc::fcntl(child_raw, libc::F_GETFD);
                if flags < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::fcntl(child_raw, libc::F_SETFD, flags & !libc::FD_CLOEXEC) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let child = cmd.spawn()?;
        drop(child_sock);

        Self::establish(
            parent_sock,
            Some(child),
            cfg.client.clone(),
            supervise.then_some(cfg),
        )
    }

    pub fn connect(path: impl AsRef<Path>, cfg: ClientConfig) -> Result<Self, OpenError> {
        let sock = UnixStream::connect(path)?;
        Self::from_stream(sock, cfg)
    }

    pub fn from_stream(sock: UnixStream, cfg: ClientConfig) -> Result<Self, OpenError> {
        Self::establish(sock, None, cfg, None)
    }

    fn establish(
        control: UnixStream,
        mut child: Option<Child>,
        cfg: ClientConfig,
        supervisor: Option<SpawnConfig>,
    ) -> Result<Self, OpenError> {
        let supervised = supervisor.is_some();
        let init = (|| -> Result<Self, OpenError> {
            let startup_deadline = deadline_after(cfg.startup_timeout)?;
            deadline_after(cfg.control_timeout)?;
            deadline_after(cfg.prepare_timeout)?;
            control.set_nonblocking(true)?;
            let mut mux = ControlMux::<ControlReply>::new();
            let session_id = SessionId::generate();

            // Step 1: Hello -> Offer (NO FDs exchanged yet! Schema digest verified first!).
            let hello = ControlRequest::Hello {
                protocol_version: PROTOCOL_VERSION,
                session_id,
                core_schema_digest: CORE_SCHEMA_DIGEST.to_owned(),
                node_name: cfg.node_name.clone(),
                build_id: cfg.build_id.clone(),
                limits: cfg.local_limits,
            };
            let rpc_id = mux
                .send_request(&control, &hello, &[], false, startup_deadline)
                .map_err(mux_to_open_err)?;
            let (reply, reply_fds) = mux
                .wait_reply(&control, rpc_id, false, startup_deadline)
                .map_err(mux_to_open_err)?;
            if !reply_fds.is_empty() {
                drop(reply_fds);
                return Err(OpenError::Invalid(
                    "Offer reply unexpectedly carried file descriptors".into(),
                ));
            }
            let offer = match reply {
                ControlReply::Offer(o) => *o,
                ControlReply::Error(f) => return Err(OpenError::Remote(f)),
                other => {
                    return Err(OpenError::Invalid(format!(
                        "unexpected Hello reply: {other:?}"
                    )));
                }
            };
            // Validate protocol_version, session_id nonce, and exact CORE_SCHEMA_DIGEST!
            offer.validate(session_id)?;

            let epoll = create_epoll(control.as_raw_fd())?;
            let span_kinds = SpanKinds::from_kinds(&offer.kv_kinds);
            let effective_limits = offer.limits;

            Ok(Self {
                child: child.take(),
                supervisor,
                control,
                mux,
                cfg,
                session_id,
                state: SessionState::Connected,
                offer,
                selected_plan_id: None,
                selected_plan: None,
                host_verify_limit: None,
                effective_limits,
                extensions: ExtensionRegistry::default(),
                span_kinds,
                rings: None,
                evt_scratch: Vec::with_capacity(4096),
                cmd_scratch: Default::default(),
                epoll,
                next_ticket: 1,
                last_submitted: None,
                drained: VecDeque::new(),
                partial_deadline: None,
                profile_rpc: None,
                extent_rpc: None,
                freeze_rpc: None,
                next_stream_id: 1,
                last_stream: 0,
                streams: HashMap::new(),
                transfers: HashMap::new(),
                in_flight_steps: VecDeque::new(),
                in_flight_aux: HashMap::new(),
                ready: None,
                lost: None,
                lost_reported: false,
            })
        })();

        if init.is_err()
            && let Some(mut c) = child
        {
            terminate_and_reap(&mut c, supervised)?;
        }
        init
    }

    pub fn session_id(&self) -> SessionId {
        self.session_id
    }

    pub fn state(&self) -> SessionState {
        self.state
    }

    pub fn offer(&self) -> &Offer {
        &self.offer
    }

    pub fn selected_plan(&self) -> Option<&Plan> {
        self.selected_plan.as_ref()
    }

    pub fn effective_limits(&self) -> LocalLimits {
        self.effective_limits
    }

    pub fn extensions(&self) -> &ExtensionRegistry {
        &self.extensions
    }

    pub fn ready_receipt(&self) -> Option<&Ready> {
        self.ready.as_ref()
    }

    pub fn tombstone_count(&self) -> usize {
        self.mux.tombstone_count()
    }

    pub fn has_pending_tickets(&self) -> bool {
        !self.in_flight_steps.is_empty()
            || !self.in_flight_aux.is_empty()
            || !self.transfers.is_empty()
            || !self.streams.is_empty()
    }

    /// A cancellation receipt and a control mutation both bound engine liveness.
    pub fn control_timeout(&self) -> Duration {
        self.cfg.control_timeout
    }

    pub fn control_deadline(&self) -> Option<Instant> {
        self.partial_deadline
            .into_iter()
            .chain(self.extent_rpc.as_ref().map(|r| r.2))
            .chain(self.profile_rpc.map(|r| r.2))
            .chain(self.freeze_rpc.map(|r| r.2))
            .min()
    }

    pub fn command_capacity(&self) -> usize {
        self.cfg.cmd_ring_bytes.saturating_sub(RING_REC_HDR_BYTES)
    }

    pub fn is_lost(&self) -> bool {
        self.lost.is_some()
    }

    pub fn wait_fd(&self) -> BorrowedFd<'_> {
        self.epoll.as_fd()
    }

    pub fn supervised_config(&self) -> Option<&SpawnConfig> {
        self.supervisor.as_ref()
    }

    pub fn child_id(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    pub fn next_ticket(&mut self) -> Result<Ticket, SubmitError> {
        let id = self.next_ticket;
        self.next_ticket = self.next_ticket.checked_add(1).ok_or_else(|| {
            SubmitError::Invalid("ticket counter exhausted (drain before wrap)".into())
        })?;
        Ok(Ticket(id))
    }

    pub fn next_stream_id(&mut self) -> Result<StreamId, SubmitError> {
        let id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.checked_add(1).ok_or_else(|| {
            SubmitError::Invalid("stream_id counter exhausted (drain before wrap)".into())
        })?;
        Ok(StreamId(id))
    }

    /// Step 2: `Select(plan_id, plan) -> Selected`. Freezes execution path, roles, limits, and schema IDs.
    pub fn select(&mut self, plan_id: u64, plan: Plan) -> Result<Selected, OpenError> {
        if self.state != SessionState::Connected {
            return Err(OpenError::Invalid(format!(
                "Select invalid in state {:?}",
                self.state
            )));
        }
        if plan_id == 0 {
            return Err(OpenError::Invalid("plan_id must be nonzero".into()));
        }
        plan.validate(&self.offer)?;
        let req = ControlRequest::Select {
            plan_id,
            plan: Box::new(plan.clone()),
        };
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, fds) = self.control_rpc(&req, &[], deadline)?;
        drop(fds);
        match reply {
            ControlReply::Selected(sel) => {
                let reg = sel.validate(plan_id, &plan)?;
                self.extensions = reg;
                self.mux.bind_cuts(&self.extensions);
                self.effective_limits = sel.effective_limits;
                self.selected_plan_id = Some(plan_id);
                self.host_verify_limit = plan.host_verify_limit();
                self.selected_plan = Some(plan);
                self.state = SessionState::Selected;
                Ok(sel)
            }
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected Select reply: {other:?}"
            ))),
        }
    }

    /// Allocates and attaches private SHM rings after `Select` succeeds.
    pub fn attach_rings(&mut self) -> Result<(), OpenError> {
        let plan_id = self.selected_plan_id.ok_or_else(|| {
            OpenError::Invalid("AttachRing requires an active Select plan".into())
        })?;
        if self.rings.is_some() {
            return Err(OpenError::Invalid("rings already attached".into()));
        }
        let (shared, ring_fd) =
            SharedRings::create(self.cfg.cmd_ring_bytes, self.cfg.evt_ring_bytes)?;
        let cmd_signal = Signal::new()?;
        let evt_signal = Signal::new()?;
        let req = ControlRequest::AttachRing {
            plan_id,
            cmd_capacity: self.cfg.cmd_ring_bytes as u64,
            evt_capacity: self.cfg.evt_ring_bytes as u64,
        };
        let fds = [
            ring_fd.as_raw_fd(),
            cmd_signal.fd().as_raw_fd(),
            evt_signal.fd().as_raw_fd(),
        ];
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, reply_fds) = self.control_rpc(&req, &fds, deadline)?;
        drop(reply_fds);
        drop(ring_fd);
        match reply {
            ControlReply::RingAttached { plan_id: ack } if ack == plan_id => {}
            ControlReply::Error(f) => return Err(OpenError::Remote(f)),
            other => {
                return Err(OpenError::Invalid(format!(
                    "unexpected AttachRing reply: {other:?}"
                )));
            }
        }

        add_epoll_fd(self.epoll.as_raw_fd(), evt_signal.fd().as_raw_fd(), 2)?;
        let cmd_writer = Writer::new(shared.clone(), true, cmd_signal.clone());
        let evt_reader = Reader::new(shared.clone(), false, cmd_signal);
        self.rings = Some(AttachedRings {
            shared,
            cmd_writer,
            evt_reader,
            evt_signal,
        });
        Ok(())
    }

    pub fn bind_region(
        &mut self,
        binding: RegionBinding,
        fds: &[RawFd],
    ) -> Result<(RegionId, u32), OpenError> {
        binding.validate()?;
        if fds.len() != binding.expected_fd_count() as usize {
            return Err(OpenError::Invalid(format!(
                "BindRegion expected {} fds for {:?}, got {}",
                binding.expected_fd_count(),
                binding.handle_kind,
                fds.len()
            )));
        }
        let rid = binding.region_id;
        let rgen = binding.region_gen;
        let req = ControlRequest::BindRegion(Box::new(binding));
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, fds, deadline)?;
        drop(rfds);
        match reply {
            ControlReply::RegionBound {
                region_id,
                region_gen,
            } if region_id == rid && region_gen == rgen => Ok((region_id, region_gen)),
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected BindRegion reply: {other:?}"
            ))),
        }
    }

    pub fn export_region(
        &mut self,
        region_id: RegionId,
        region_gen: u32,
        rank: u32,
        kind: KindId,
    ) -> Result<(RegionBinding, Vec<OwnedFd>), OpenError> {
        let req = ControlRequest::ExportRegion {
            region_id,
            region_gen,
            rank,
            kind,
        };
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, &[], deadline)?;
        match reply {
            ControlReply::RegionExported { binding } => {
                if (
                    binding.region_id,
                    binding.region_gen,
                    binding.rank,
                    binding.kind,
                ) != (region_id, region_gen, rank, kind)
                {
                    self.mark_lost("exported region identity mismatch");
                    return Err(OpenError::Invalid(
                        "exported region identity mismatch".into(),
                    ));
                }
                binding.validate()?;
                if rfds.len() != binding.expected_fd_count() as usize {
                    drop(rfds);
                    return Err(OpenError::Invalid(
                        "ExportRegion reply FD count mismatch".into(),
                    ));
                }
                Ok((*binding, rfds))
            }
            ControlReply::Error(f) => {
                drop(rfds);
                Err(OpenError::Remote(f))
            }
            other => {
                drop(rfds);
                Err(OpenError::Invalid(format!(
                    "unexpected ExportRegion reply: {other:?}"
                )))
            }
        }
    }

    pub fn unbind_region(&mut self, region_id: RegionId, region_gen: u32) -> Result<(), OpenError> {
        let req = ControlRequest::UnbindRegion {
            region_id,
            region_gen,
        };
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, &[], deadline)?;
        drop(rfds);
        match reply {
            ControlReply::RegionUnbound {
                region_id: ack_id,
                region_gen: ack_gen,
            } if ack_id == region_id && ack_gen == region_gen => Ok(()),
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected UnbindRegion reply: {other:?}"
            ))),
        }
    }

    pub fn attach_buffer(
        &mut self,
        spec: AuxBufferAttach,
        fd: BorrowedFd<'_>,
    ) -> Result<(), OpenError> {
        let bid = spec.buffer_id;
        let bgen = spec.generation;
        let req = ControlRequest::AttachBuffer(spec);
        let raw_fds = [fd.as_raw_fd()];
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, &raw_fds, deadline)?;
        drop(rfds);
        match reply {
            ControlReply::BufferAttached {
                buffer_id,
                generation,
            } if buffer_id == bid && generation == bgen => Ok(()),
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected AttachBuffer reply: {other:?}"
            ))),
        }
    }

    pub fn detach_buffer(&mut self, buffer_id: BufferId, generation: u32) -> Result<(), OpenError> {
        let req = ControlRequest::DetachBuffer {
            buffer_id,
            generation,
        };
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, &[], deadline)?;
        drop(rfds);
        match reply {
            ControlReply::BufferDetached {
                buffer_id: ack_id,
                generation: ack_gen,
            } if ack_id == buffer_id && ack_gen == generation => Ok(()),
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected DetachBuffer reply: {other:?}"
            ))),
        }
    }

    /// Step 3: `Prepare(plan_id, purpose, binding_digest) -> Prepared`.
    pub fn prepare(
        &mut self,
        purpose: PreparePurpose,
        binding_digest: impl Into<String>,
    ) -> Result<Prepared, OpenError> {
        let plan_id = self
            .selected_plan_id
            .ok_or_else(|| OpenError::Invalid("Prepare requires Selected state".into()))?;
        let plan = self
            .selected_plan
            .clone()
            .ok_or_else(|| OpenError::Invalid("missing selected plan".into()))?;
        let digest = binding_digest.into();
        let req = ControlRequest::Prepare {
            plan_id,
            purpose,
            binding_digest: digest.clone(),
        };
        let deadline = deadline_after(self.cfg.prepare_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, &[], deadline)?;
        drop(rfds);
        match reply {
            ControlReply::Prepared(prepared) => {
                prepared.validate(&plan, plan_id, purpose, &digest)?;
                self.effective_limits = prepared.effective_limits;
                self.state = SessionState::Prepared;
                Ok(*prepared)
            }
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected Prepare reply: {other:?}"
            ))),
        }
    }

    /// Step 4: `Activate(plan_id) -> Ready`.
    pub fn activate(&mut self) -> Result<Ready, OpenError> {
        let plan_id = self
            .selected_plan_id
            .ok_or_else(|| OpenError::Invalid("Activate requires Prepared state".into()))?;
        if self.state != SessionState::Prepared {
            return Err(OpenError::Invalid(format!(
                "Activate invalid in state {:?}",
                self.state
            )));
        }
        let req = ControlRequest::Activate { plan_id };
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, &[], deadline)?;
        drop(rfds);
        match reply {
            ControlReply::Ready(ready) => {
                if ready.plan_id != plan_id || ready.session_id != self.session_id {
                    return Err(OpenError::Invalid(
                        "Ready receipt plan_id or session_id mismatch".into(),
                    ));
                }
                self.state = SessionState::Active;
                self.ready = Some((*ready).clone());
                Ok(*ready)
            }
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected Activate reply: {other:?}"
            ))),
        }
    }

    /// Independently correlated read-only `Health` probe (timeout leaves bounded tombstone).
    pub fn health_with_timeout(
        &mut self,
        timeout: Duration,
    ) -> Result<(bool, SessionState, String), OpenError> {
        let deadline = deadline_after(timeout)?;
        let (reply, rfds) = self.control_rpc(&ControlRequest::Health, &[], deadline)?;
        drop(rfds);
        match reply {
            ControlReply::HealthOk {
                ready,
                session_state,
                detail,
            } => Ok((ready, session_state, detail)),
            ControlReply::Error(f) => Err(OpenError::Remote(f)),
            other => Err(OpenError::Invalid(format!(
                "unexpected Health reply: {other:?}"
            ))),
        }
    }

    pub fn health(&mut self) -> Result<(bool, SessionState, String), OpenError> {
        self.health_with_timeout(self.cfg.control_timeout)
    }

    pub fn kv_extent_map(
        &mut self,
        region_id: u32,
        region_gen: u32,
        rank: u32,
        mapping_gen: u64,
        plane_index: u32,
        ext_alloc_len: u64,
        ext_fd: RawFd,
    ) -> Result<KvExtentReply, OpenError> {
        self.extent_control(
            region_id,
            region_gen,
            rank,
            mapping_gen,
            Some((plane_index, ext_alloc_len, ext_fd)),
        )
    }
    pub fn kv_extent_unmap(
        &mut self,
        region_id: u32,
        region_gen: u32,
        rank: u32,
        mapping_gen: u64,
    ) -> Result<KvExtentReply, OpenError> {
        self.extent_control(region_id, region_gen, rank, mapping_gen, None)
    }
    fn extent_control(
        &mut self,
        region_id: u32,
        region_gen: u32,
        rank: u32,
        mapping_gen: u64,
        ext: Option<(u32, u64, RawFd)>,
    ) -> Result<KvExtentReply, OpenError> {
        let end = deadline_after(self.cfg.control_timeout)?;
        let map = KvExtentMap {
            region_id,
            region_gen,
            rank,
            mapping_gen,
            plane_index: ext.map_or(0, |x| x.0),
            ext_alloc_len: ext.map_or(0, |x| x.1),
        };
        self.start_extent_control(map, ext.map(|x| x.2), end)?;
        loop {
            if let Some(ack) = self.poll_extent_control()? {
                return Ok(ack);
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    fn mutation_pending(&self) -> bool {
        self.freeze_rpc.is_some() || self.profile_rpc.is_some() || self.extent_rpc.is_some()
    }

    /// One plane map or rank unmap, on the same mutation lane as profile changes.
    pub fn start_extent_control(
        &mut self,
        op: KvExtentMap,
        fd: Option<RawFd>,
        end: Instant,
    ) -> Result<(), OpenError> {
        if self.state != SessionState::Active
            || self.mutation_pending()
            || self.is_lost()
            || self.has_pending_tickets()
            || Instant::now() >= end
        {
            return Err(OpenError::Invalid(
                "invalid or expired extent mutation".into(),
            ));
        }
        let (name, params) = if fd.is_some() {
            (
                "kv_extent_map",
                serde_json::to_value(&op).map_err(|e| OpenError::Invalid(e.to_string()))?,
            )
        } else {
            (
                "kv_extent_unmap",
                serde_json::json!({
                    "region_id":op.region_id,"region_gen":op.region_gen,
                    "rank":op.rank,"mapping_gen":op.mapping_gen
                }),
            )
        };
        let schema_id = crate::elastic::binding(&self.extensions, name)
            .ok_or_else(|| OpenError::Unsupported(name.into()))?;
        let req = ControlRequest::ExtCall {
            schema_id,
            mutating: true,
            params,
        };
        let id = self
            .mux
            .try_send_mutation_fds(&self.control, &req, fd.as_slice())
            .map_err(|e| {
                self.mark_lost("extent publication failed");
                mux_to_open_err(e)
            })?;
        self.extent_rpc = Some((id, schema_id, end, op, fd.is_some()));
        Ok(())
    }

    /// An unanswered map cannot be reused or treated as an unapplied map.
    /// Only fence the same transaction on the same engine connection.
    pub fn fence_extent_control(&mut self, session: SessionId, generation: u64) {
        if session == self.session_id
            && self
                .extent_rpc
                .as_ref()
                .is_some_and(|(_, _, _, op, _)| op.mapping_gen == generation)
        {
            self.mark_lost("unconfirmed extent transaction");
        }
    }

    pub fn poll_extent_control(&mut self) -> Result<Option<KvExtentReply>, OpenError> {
        let (id, expected, deadline, op, map) = self
            .extent_rpc
            .take()
            .ok_or_else(|| OpenError::Invalid("missing extent control".into()))?;
        if Instant::now() >= deadline {
            self.mark_lost("extent deadline exceeded");
            return Err(OpenError::Invalid("unconfirmed extent mutation".into()));
        }
        let result = self.mux.try_mutation_reply(&self.control, id);
        if matches!(&result, Ok(None)) && Instant::now() < deadline {
            self.extent_rpc = Some((id, expected, deadline, op, map));
            return Ok(None);
        }
        self.check_disconnect();
        if self.is_lost() {
            return Err(OpenError::Invalid("lost extent session".into()));
        }
        if !self.mux.partial_reply() {
            self.partial_deadline = None;
        }
        match result {
            Ok(Some((ControlReply::ExtReply { schema_id, result }, fds)))
                if schema_id == expected
                    && fds.is_empty()
                    && (!map || result.get("plane_index").is_some()) =>
            {
                if let Ok(reply) = serde_json::from_value::<KvExtentReply>(result)
                    && reply.ok
                    && (reply.region_id, reply.rank, reply.mapping_gen)
                        == (op.region_id, op.rank, op.mapping_gen)
                    && if map {
                        reply.plane_index == op.plane_index
                    } else {
                        !reply.ext_mapped
                    }
                {
                    return Ok(Some(reply));
                }
            }
            Ok(Some((ControlReply::Error(e), fds)))
                if fds.is_empty() && e.mutation_status == MutationStatus::Unapplied =>
            {
                return Err(OpenError::Remote(e));
            }
            _ => {}
        }
        self.mark_lost("missing or indeterminate extent reply");
        Err(OpenError::Invalid("unconfirmed extent mutation".into()))
    }

    /// Profile activation shares the single mutation lane with slot fences.
    pub fn start_profile_control(
        &mut self,
        op: crate::elastic::ProfileControl,
    ) -> Result<(), OpenError> {
        if self.state != SessionState::Active
            || self.mutation_pending()
            || self.is_lost()
            || self.has_pending_tickets()
        {
            return Err(OpenError::Invalid("invalid profile control state".into()));
        }
        let schema_id = crate::elastic::binding(&self.extensions, "profile_activation")
            .ok_or_else(|| OpenError::Unsupported("profile_activation".into()))?;
        let params = serde_json::to_value(op).map_err(|e| OpenError::Invalid(e.to_string()))?;
        let req = ControlRequest::ExtCall {
            schema_id,
            mutating: true,
            params,
        };
        let end = deadline_after(self.cfg.control_timeout)?;
        let id = self
            .mux
            .try_send_mutation(&self.control, &req)
            .map_err(|e| {
                self.mark_lost("profile publication failed");
                mux_to_open_err(e)
            })?;
        self.profile_rpc = Some((id, schema_id, end));
        Ok(())
    }

    pub fn poll_profile_control(
        &mut self,
    ) -> Result<Option<crate::elastic::ResidentProfile>, OpenError> {
        let (id, expected, deadline) = self
            .profile_rpc
            .ok_or_else(|| OpenError::Invalid("missing profile control".into()))?;
        let result = self.mux.try_mutation_reply(&self.control, id);
        if matches!(&result, Ok(None)) && Instant::now() < deadline {
            return Ok(None);
        }
        self.profile_rpc = None;
        // A complete frame and a disconnect can become readable together.
        self.check_disconnect();
        if self.is_lost() {
            return Err(OpenError::Invalid("lost profile session".into()));
        }
        if !self.mux.partial_reply() {
            self.partial_deadline = None;
        }
        match result {
            Ok(Some((ControlReply::ExtReply { schema_id, result }, fds)))
                if schema_id == expected
                    && fds.is_empty()
                    && crate::elastic::check_size(&result) =>
            {
                if let Ok(profile) = serde_json::from_value(result) {
                    return Ok(Some(profile));
                }
            }
            Ok(Some((ControlReply::Error(e), fds)))
                if fds.is_empty() && e.mutation_status == MutationStatus::Unapplied =>
            {
                return Err(OpenError::Remote(e));
            }
            _ => {}
        }
        self.mark_lost("missing or indeterminate profile reply");
        Err(OpenError::Invalid("unconfirmed profile activation".into()))
    }

    /// Publish a small request after the per-member journal fence. Waiting for
    /// the device acknowledgement must not occupy the replica scheduler.
    pub fn start_slot_freeze(&mut self, op: &crate::elastic::SlotControl) -> Result<(), OpenError> {
        let crate::elastic::SlotControl::FreezeSlot {
            slot,
            attempt,
            owner_epoch,
            ..
        } = op
        else {
            return Err(OpenError::Invalid("expected freeze".into()));
        };
        if self.state != SessionState::Active || self.mutation_pending() || self.is_lost() {
            return Err(OpenError::Invalid("invalid freeze state".into()));
        }
        let schema_id = crate::elastic::binding(&self.extensions, op.schema())
            .ok_or_else(|| OpenError::Unsupported(op.schema().into()))?;
        let params = serde_json::to_value(op).map_err(|e| OpenError::Invalid(e.to_string()))?;
        let req = ControlRequest::ExtCall {
            schema_id,
            mutating: true,
            params,
        };
        let end = deadline_after(self.cfg.control_timeout)?;
        match self.mux.send_request(&self.control, &req, &[], false, end) {
            Ok(id) => {
                self.freeze_rpc = Some((id, schema_id, end, *slot, *attempt, *owner_epoch));
                Ok(())
            }
            Err(e) => {
                self.mark_lost("freeze publication failed");
                Err(mux_to_open_err(e))
            }
        }
    }

    pub fn poll_slot_freeze(&mut self) -> Result<Option<crate::elastic::SlotReply>, OpenError> {
        let (id, expected, deadline, slot, attempt, epoch) = self
            .freeze_rpc
            .ok_or_else(|| OpenError::Invalid("missing freeze".into()))?;
        let result = self.mux.try_mutation_reply(&self.control, id);
        if matches!(&result, Ok(None)) && Instant::now() < deadline {
            return Ok(None);
        }
        self.freeze_rpc = None;
        if !self.mux.partial_reply() {
            self.partial_deadline = None;
        }
        match result {
            Ok(Some((ControlReply::ExtReply { schema_id, result }, fds)))
                if schema_id == expected
                    && fds.is_empty()
                    && crate::elastic::check_size(&result) =>
            {
                if let Ok(reply) = serde_json::from_value(result)
                    && matches!(&reply, crate::elastic::SlotReply::Frozen { slot: actual, receipt, .. }
                        if *actual == slot && receipt.attempt == attempt && receipt.owner_epoch == epoch
                            && receipt.cut.validate().is_ok())
                {
                    return Ok(Some(reply));
                }
            }
            Ok(Some((ControlReply::Error(e), fds)))
                if fds.is_empty() && e.mutation_status == MutationStatus::Unapplied =>
            {
                return Err(OpenError::Remote(e));
            }
            _ => {}
        }
        self.mark_lost("missing or indeterminate freeze reply");
        Err(OpenError::Invalid("unconfirmed freeze".into()))
    }

    /// Cold control only. The caller owns the per-slot ticket and output barriers.
    pub fn slot_control(
        &mut self,
        op: &crate::elastic::SlotControl,
    ) -> Result<crate::elastic::SlotReply, OpenError> {
        use crate::elastic::{self, SlotControl, SlotReply, binding};
        if self.state != SessionState::Active {
            return Err(OpenError::Invalid("inactive session".into()));
        }
        let bulk_id = match op {
            SlotControl::ImportSlotInactive { .. } => {
                binding(self.extensions(), "resume_manifest_fd")
            }
            SlotControl::ExportSlotState { .. } => binding(self.extensions(), "cut_receipt_fd"),
            _ => None,
        };
        let id = bulk_id
            .or_else(|| binding(self.extensions(), op.schema()))
            .ok_or_else(|| OpenError::Unsupported(op.schema().into()))?;
        let (params, attachment) =
            if bulk_id.is_some() && matches!(op, SlotControl::ImportSlotInactive { .. }) {
                let (params, fd) = elastic::bulk::encode_import(op)?;
                (params, Some(fd))
            } else {
                if let SlotControl::ImportSlotInactive {
                    manifest,
                    state,
                    media,
                    ..
                } = op
                {
                    if !media.is_empty() || state.len() > elastic::INLINE_STATE_LIMIT {
                        return Err(OpenError::Unsupported("resume_manifest_fd".into()));
                    }
                    manifest
                        .validate(state)
                        .map_err(|e| OpenError::Invalid(e.into()))?;
                }
                if !elastic::check_size(op) {
                    return Err(OpenError::Invalid("slot request exceeds limit".into()));
                }
                (
                    serde_json::to_value(op).map_err(|e| OpenError::Invalid(e.to_string()))?,
                    None,
                )
            };
        if !elastic::valid_payload(&params) {
            return Err(OpenError::Invalid("invalid encoded slot request".into()));
        }
        if self.mutation_pending()
            && !matches!(op, crate::elastic::SlotControl::ExportSlotState { .. })
        {
            return Err(OpenError::Invalid("control mutation outstanding".into()));
        }
        let raw = attachment.as_ref().map(AsRawFd::as_raw_fd);
        let (result, fds) = match self.ext_call(id, params, raw.as_slice()) {
            Ok(pair) => pair,
            Err(e) => {
                if !matches!(op, crate::elastic::SlotControl::ExportSlotState { .. })
                    && !matches!(&e, OpenError::Remote(f) if f.mutation_status == MutationStatus::Unapplied)
                {
                    self.mark_lost("unconfirmed slot mutation");
                }
                return Err(e);
            }
        };
        let reply = if bulk_id.is_some() && matches!(op, SlotControl::ExportSlotState { .. }) {
            fds.into_iter()
                .next()
                .and_then(|fd| elastic::bulk::decode_export(result, fd).ok())
        } else if elastic::valid_payload(&result) {
            serde_json::from_value(result).ok()
        } else {
            None
        };
        if let Some(reply) = reply {
            let valid = match (op, &reply) {
                (
                    SlotControl::FreezeSlot {
                        slot,
                        attempt,
                        owner_epoch,
                        ..
                    },
                    SlotReply::Frozen {
                        slot: actual,
                        receipt,
                        ..
                    },
                ) => {
                    actual == slot
                        && receipt.attempt == *attempt
                        && receipt.owner_epoch == *owner_epoch
                        && receipt.cut.validate().is_ok()
                }
                (
                    SlotControl::ExportSlotState { slot },
                    SlotReply::Exported { slot: actual, .. },
                ) => actual == slot,
                (
                    SlotControl::ImportSlotInactive {
                        slot, owner_epoch, ..
                    }
                    | SlotControl::ActivateSlot { slot, owner_epoch }
                    | SlotControl::AbortImport { slot, owner_epoch }
                    | SlotControl::ThawSlot { slot, owner_epoch },
                    SlotReply::Applied {
                        slot: actual,
                        owner_epoch: epoch,
                    },
                ) => actual == slot && epoch == owner_epoch,
                _ => false,
            };
            if valid {
                return Ok(reply);
            }
        }
        self.mark_lost("invalid slot control reply");
        Err(OpenError::Invalid("invalid slot control reply".into()))
    }

    /// Invokes a `Select`-negotiated cold control extension RPC.
    pub fn ext_call(
        &mut self,
        schema_id: u16,
        params: Value,
        fds: &[RawFd],
    ) -> Result<(Value, Vec<OwnedFd>), OpenError> {
        let desc = self.extensions.get(schema_id).cloned().ok_or_else(|| {
            OpenError::Invalid(format!(
                "unregistered control extension schema_id {schema_id}"
            ))
        })?;
        if desc.scope != ExtensionScope::Control {
            return Err(OpenError::Invalid(format!(
                "extension schema_id {schema_id} is not Control scope"
            )));
        }
        if fds.len() != desc.control_fd_arity.0 as usize {
            return Err(OpenError::Invalid(format!(
                "ExtCall schema_id {schema_id} expected {} request fds, got {}",
                desc.control_fd_arity.0,
                fds.len()
            )));
        }
        let req = ControlRequest::ExtCall {
            schema_id,
            mutating: desc.control_mutating,
            params,
        };
        let deadline = deadline_after(self.cfg.control_timeout)?;
        let (reply, rfds) = self.control_rpc(&req, fds, deadline)?;
        match reply {
            ControlReply::ExtReply {
                schema_id: ack_id,
                result,
            } if ack_id == schema_id => {
                if rfds.len() != desc.control_fd_arity.1 as usize {
                    drop(rfds);
                    return Err(OpenError::Invalid(format!(
                        "ExtReply schema_id {schema_id} expected {} reply fds",
                        desc.control_fd_arity.1
                    )));
                }
                Ok((result, rfds))
            }
            ControlReply::Error(f) => {
                drop(rfds);
                Err(OpenError::Remote(f))
            }
            other => {
                drop(rfds);
                Err(OpenError::Invalid(format!(
                    "unexpected ExtCall reply: {other:?}"
                )))
            }
        }
    }

    fn request_shutdown(&mut self, drain: bool) -> Result<(), OpenError> {
        if self.mutation_pending() {
            self.mark_lost("unconfirmed control mutation at shutdown");
            return Err(OpenError::Invalid(
                "control mutation outstanding at shutdown".into(),
            ));
        }
        let end = deadline_after(self.cfg.control_timeout)?;
        let request = ControlRequest::Shutdown { drain };
        let (reply, fds) = if drain && self.rings.is_some() {
            let id = self
                .mux
                .send_request(&self.control, &request, &[], false, end)
                .map_err(mux_to_open_err)?;
            let mut completed = Vec::new();
            let result = (|| {
                loop {
                    if Instant::now() >= end {
                        return Err(OpenError::Io(io::ErrorKind::TimedOut.into()));
                    }
                    if let Some(pair) = self
                        .mux
                        .try_mutation_reply(&self.control, id)
                        .map_err(mux_to_open_err)?
                    {
                        // ACK follows publication, but the eventfd may still be unread.
                        if let Err(lost) = self.poll_events(&mut completed, usize::MAX) {
                            self.lost_reported = false;
                            return Err(OpenError::Invalid(lost.to_string()));
                        }
                        if self.has_pending_tickets() {
                            return Err(OpenError::Invalid("incomplete shutdown drain".into()));
                        }
                        return Ok(pair);
                    }
                    if !self.poll_events(&mut completed, 256).map_err(|e| {
                        self.lost_reported = false;
                        OpenError::Invalid(e.to_string())
                    })? {
                        crate::ipc::control::wait_poll(self.epoll.as_raw_fd(), libc::POLLIN, end)?;
                    }
                }
            })();
            self.drained.extend(completed);
            result?
        } else {
            self.control_rpc(&request, &[], end)?
        };
        if !matches!(reply, ControlReply::ShutdownAck) || !fds.is_empty() {
            return Err(OpenError::Invalid(
                "invalid shutdown acknowledgement".into(),
            ));
        }
        Ok(())
    }

    /// Stop an unresponsive supervised engine without waiting for another RPC.
    /// The owner still needs to confirm group exit before reusing shared memory.
    pub fn abort_supervised(&mut self) -> Result<(), OpenError> {
        let child = self
            .child
            .as_mut()
            .filter(|_| self.supervisor.is_some())
            .ok_or_else(|| OpenError::Invalid("no supervised process group".into()))?;
        terminate_and_reap(child, true)?;
        self.child = None;
        self.state = SessionState::Closed;
        let _ = self.control.shutdown(std::net::Shutdown::Both);
        Ok(())
    }

    pub fn shutdown(&mut self, drain: bool) -> Result<(), OpenError> {
        if self.state == SessionState::Closed {
            return Ok(());
        }
        self.state = SessionState::Draining;
        let result = if self.lost.is_none() {
            self.request_shutdown(drain)
        } else {
            Ok(())
        };
        self.state = SessionState::Closed;
        let _ = self.control.shutdown(std::net::Shutdown::Both);
        if let Some(mut c) = self.child.take() {
            // The coordinator owns its TP children and needs time to reap them.
            let start = Instant::now();
            while self.lost.is_none()
                && result.is_ok()
                && start.elapsed() < Duration::from_secs(2)
                && matches!(peek_exit(&c), Ok(None))
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            terminate_and_reap(&mut c, self.supervisor.is_some())?;
        }
        if drain { result } else { Ok(()) }
    }

    /// Low-level control RPC entrypoint honoring read-only probe tombstones vs fatal mutations.
    pub fn control_rpc(
        &mut self,
        request: &ControlRequest,
        fds: &[RawFd],
        deadline: Instant,
    ) -> Result<(ControlReply, Vec<OwnedFd>), OpenError> {
        if let Some(lost) = &self.lost {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, lost.to_string()).into());
        }
        if self.state == SessionState::Closed {
            return Err(OpenError::Invalid("session is closed".into()));
        }
        if matches!(
            request,
            ControlRequest::DetachBuffer { .. }
                | ControlRequest::UnbindRegion { .. }
                | ControlRequest::Prepare { .. }
        ) && self.has_pending_tickets()
        {
            return Err(OpenError::Invalid("engine references not drained".into()));
        }
        if let ControlRequest::ExtCall {
            schema_id,
            mutating,
            params,
        } = request
        {
            let Some(d) = self.extensions.get(*schema_id) else {
                return Err(OpenError::Invalid("unknown extension".into()));
            };
            if d.scope != ExtensionScope::Control
                || d.control_mutating != *mutating
                || usize::from(d.control_fd_arity.0) != fds.len()
                || (d.namespace == "std"
                    && crate::elastic::binding(&self.extensions, &d.name) == Some(*schema_id)
                    && (self.state != SessionState::Active
                        || !crate::elastic::valid_payload(params)))
            {
                return Err(OpenError::Invalid("invalid ExtCall contract".into()));
            }
        }
        let deadline = self
            .control_deadline()
            .map_or(deadline, |d| deadline.min(d));
        let read_only = request.is_read_only_probe();
        if !read_only && self.mutation_pending() {
            return Err(OpenError::Invalid("control mutation outstanding".into()));
        }
        let rpc_id = match self
            .mux
            .send_request(&self.control, request, fds, read_only, deadline)
        {
            Ok(id) => id,
            Err(MuxError::SessionFatal(e)) => {
                self.mark_lost(e.to_string());
                let _ = self.control.shutdown(std::net::Shutdown::Both);
                return Err(e.into());
            }
            Err(MuxError::ProbeTimedOut { rpc_id }) => {
                return Err(OpenError::ProbeTimedOut { rpc_id });
            }
        };

        match self
            .mux
            .wait_reply(&self.control, rpc_id, read_only, deadline)
        {
            Ok(pair) => {
                self.partial_deadline = None;
                let arity = match (&pair.0, request) {
                    (
                        ControlReply::RegionExported { binding },
                        ControlRequest::ExportRegion { .. },
                    ) => binding.expected_fd_count() as usize,
                    (
                        ControlReply::ExtReply { schema_id, .. },
                        ControlRequest::ExtCall {
                            schema_id: expected,
                            ..
                        },
                    ) if schema_id == expected => self
                        .extensions
                        .get(*schema_id)
                        .map_or(0, |d| d.control_fd_arity.1.into()),
                    _ => 0,
                };
                if pair.1.len() != arity {
                    self.mark_lost("unexpected reply descriptors");
                    let _ = self.control.shutdown(std::net::Shutdown::Both);
                    return Err(OpenError::Invalid("unexpected reply descriptors".into()));
                }
                if matches!(&pair.0, ControlReply::Error(f)
                    if matches!(f.mutation_status, MutationStatus::Indeterminate | MutationStatus::Partial | MutationStatus::Applied))
                {
                    self.mark_lost("unconfirmed control mutation");
                    let _ = self.control.shutdown(std::net::Shutdown::Both);
                }
                Ok(pair)
            }
            Err(MuxError::ProbeTimedOut { rpc_id }) => Err(OpenError::ProbeTimedOut { rpc_id }),
            Err(MuxError::SessionFatal(e)) => {
                self.mark_lost(e.to_string());
                let _ = self.control.shutdown(std::net::Shutdown::Both);
                Err(e.into())
            }
        }
    }

    /// Non-blocking submission of any of the 8 Node -> Engine ring command families.
    pub fn submit_command(&mut self, cmd: &RingCommand) -> Result<(), SubmitError> {
        self.submit_counted(cmd).map(|_| ())
    }

    /// Return the published record size including its header, excluding wrap padding.
    pub fn submit_counted(&mut self, cmd: &RingCommand) -> Result<usize, SubmitError> {
        if let Some(lost) = &self.lost {
            return Err(SubmitError::Lost(lost.clone()));
        }
        if self.state != SessionState::Active {
            return Err(SubmitError::Invalid("session is not active".into()));
        }
        if self.extent_rpc.is_some()
            && !matches!(
                cmd,
                RingCommand::RequestCancel(_) | RingCommand::AuxCancel(_) | RingCommand::Credit(_)
            )
        {
            return Err(SubmitError::Full);
        }
        let rings = self
            .rings
            .as_mut()
            .ok_or_else(|| SubmitError::Invalid("rings not attached".into()))?;

        let ticket = match cmd {
            RingCommand::StepSubmit(s) => Some(s.ticket),
            RingCommand::AuxSubmit(a) => Some(a.ticket),
            RingCommand::TransferCommand(t) => Some(t.ticket),
            _ => None,
        };
        if let Some(t) = ticket
            && t.0 <= self.last_submitted.map_or(0, |prev| prev.0)
        {
            return Err(SubmitError::Invalid(
                "tickets must strictly increase".into(),
            ));
        }
        match cmd {
            RingCommand::RequestStart(r) => {
                if r.stream_id.0 <= self.last_stream {
                    return Err(SubmitError::Invalid(
                        "stream IDs must strictly increase".into(),
                    ));
                }
                if self.streams.len() >= self.effective_limits.max_active_requests as usize {
                    return Err(SubmitError::Full);
                }
            }
            RingCommand::TransferCommand(_)
                if self.transfers.len() >= self.effective_limits.max_transfer_grants as usize =>
            {
                return Err(SubmitError::Full);
            }
            _ => {}
        }
        let pending_step = match cmd {
            RingCommand::StepSubmit(step) => {
                if self.in_flight_steps.len()
                    >= self.effective_limits.max_unretired_tickets as usize
                {
                    return Err(SubmitError::Full);
                }
                let page_tokens = match self.selected_plan.as_ref().map(|p| &p.execution) {
                    Some(ExecutionSpec::Step(s)) => {
                        if let Some(batch) = &step.step {
                            batch
                                .validate_selected_width(&s.speculation, self.host_verify_limit)
                                .map_err(|e| SubmitError::Invalid(e.into()))?;
                        }
                        s.page_tokens
                    }
                    _ => {
                        return Err(SubmitError::Invalid(
                            "StepSubmit requires Step execution".into(),
                        ));
                    }
                };
                Some(PendingStepWrites::new(
                    step,
                    &self.span_kinds,
                    page_tokens,
                    rings.shared.capacity(false),
                )?)
            }
            RingCommand::AuxSubmit(aux) => {
                if self.in_flight_aux.len() >= self.effective_limits.max_aux_tasks as usize {
                    return Err(SubmitError::Full);
                }
                if self.in_flight_aux.contains_key(&aux.ticket) {
                    return Err(SubmitError::Invalid(
                        "duplicate in-flight aux ticket".into(),
                    ));
                }
                None
            }
            _ => None,
        };

        let owned;
        let payload = match cmd {
            RingCommand::StepSubmit(step) => self
                .cmd_scratch
                .encode_step_submit(step)
                .map_err(|e| SubmitError::Invalid(e.into()))?,
            _ => {
                owned = encode_command(cmd)
                    .map_err(|e| SubmitError::Invalid(e.into()))?
                    .1;
                &owned[..]
            }
        };
        if payload.len() > rings.cmd_writer.max_payload() {
            return Err(SubmitError::Invalid(format!(
                "encoded command ({} bytes) exceeds command ring capacity",
                payload.len()
            )));
        }

        match rings.cmd_writer.try_push(cmd.tag(), 0, payload) {
            Ok(true) => {
                if let Some(t) = ticket {
                    self.last_submitted = Some(t);
                    self.next_ticket = self.next_ticket.max(t.0.saturating_add(1));
                }
                match cmd {
                    RingCommand::RequestStart(r) => {
                        self.last_stream = r.stream_id.0;
                        self.next_stream_id =
                            self.next_stream_id.max(self.last_stream.saturating_add(1));
                        self.streams.insert(r.stream_id, false);
                    }
                    RingCommand::TransferCommand(t) => {
                        self.transfers
                            .insert(t.ticket, (t.transfer_id, t.op, t.manifest_digest));
                    }
                    _ => {}
                }
                if let Some(p) = pending_step {
                    self.in_flight_steps.push_back(p);
                }
                if let RingCommand::AuxSubmit(aux) = cmd {
                    self.in_flight_aux.insert(aux.ticket, ());
                }
                Ok(payload.len() + RING_REC_HDR_BYTES)
            }
            Ok(false) => Err(SubmitError::Full),
            Err(reason) => Err(SubmitError::Lost(self.mark_lost(reason))),
        }
    }

    /// Poll one event and report the bytes charged to the caller's record budget.
    pub fn poll_one_counted(&mut self, out: &mut Vec<RingEvent>) -> Result<(bool, usize), Lost> {
        let from_shutdown = !self.drained.is_empty();
        let before = out.len();
        let more = self.poll_events(out, 1)?;
        let Some(event) = out.get(before) else {
            return Ok((more, 0));
        };
        let payload_len = if from_shutdown {
            // Shutdown retains decoded events after the ring has been detached.
            crate::ipc::codec::encode_event(event)
                .map_err(|e| Lost { reason: e.into() })?
                .1
                .len()
        } else {
            self.evt_scratch.len()
        };
        Ok((more, RING_REC_HDR_BYTES + payload_len))
    }

    /// Non-blocking drain of up to `limit.max(1)` events across all 8 Engine -> Node families.
    pub fn poll_events(&mut self, out: &mut Vec<RingEvent>, limit: usize) -> Result<bool, Lost> {
        let end = out.len().saturating_add(limit.max(1));
        let count = self.drained.len().min(limit.max(1));
        out.extend(self.drained.drain(..count));
        if out.len() == end {
            return Ok(true);
        }
        if let Some(rings) = self.rings.as_mut() {
            rings.evt_signal.drain();
        }
        loop {
            let pop = match self.rings.as_mut() {
                Some(rings) => rings.evt_reader.try_pop_into(&mut self.evt_scratch),
                None => Ok(None),
            };
            match pop {
                Ok(Some((tag, flags))) => {
                    if flags != 0 {
                        self.mark_lost("non-zero event ring record flags");
                        break;
                    }
                    match decode_event(tag, &self.evt_scratch) {
                        Ok(evt) => {
                            match &evt {
                                RingEvent::StepDone(done) => {
                                    let Some(pending) = self
                                        .in_flight_steps
                                        .front()
                                        .filter(|p| p.ticket == done.ticket)
                                    else {
                                        self.mark_lost("out-of-order StepDone ticket");
                                        break;
                                    };
                                    if !done.ext.is_empty()
                                        && self
                                            .extensions
                                            .validate_container(
                                                &done.ext,
                                                ExtensionScope::Result,
                                                ExtensionDirection::EngineToNode,
                                            )
                                            .is_err()
                                    {
                                        self.mark_lost("invalid StepDone extension");
                                        break;
                                    }
                                    if let Err(err) = pending.validate(done, &self.span_kinds) {
                                        self.mark_lost(err);
                                        break;
                                    }
                                    self.in_flight_steps.pop_front();
                                }
                                RingEvent::RequestDecision(d) => {
                                    if self.streams.get(&d.stream_id) != Some(&false) {
                                        self.mark_lost("unexpected request decision");
                                        break;
                                    }
                                    if d.accepted {
                                        self.streams.insert(d.stream_id, true);
                                    } else {
                                        self.streams.remove(&d.stream_id);
                                    }
                                }
                                RingEvent::RequestDelta(d)
                                    if self.streams.get(&d.stream_id) != Some(&true) =>
                                {
                                    self.mark_lost("delta outside accepted stream");
                                    break;
                                }
                                RingEvent::RequestEnd(d)
                                    if self.streams.remove(&d.stream_id) != Some(true) =>
                                {
                                    self.mark_lost("end outside accepted stream");
                                    break;
                                }
                                RingEvent::TransferResult(t)
                                    if self.transfers.remove(&t.ticket)
                                        != Some((t.transfer_id, t.op, t.manifest_digest)) =>
                                {
                                    self.mark_lost("unexpected transfer receipt");
                                    break;
                                }
                                RingEvent::AuxDone(aux)
                                    if !aux.readers_released
                                        || self.in_flight_aux.remove(&aux.ticket).is_none() =>
                                {
                                    self.mark_lost("unexpected AuxDone ticket");
                                    break;
                                }
                                _ => {}
                            }
                            out.push(evt);
                            if out.len() == end {
                                return Ok(true);
                            }
                        }
                        Err(e) => {
                            self.mark_lost(e);
                            break;
                        }
                    }
                }
                Ok(None) => {
                    // A final publication can race the empty read just before EOF.
                    if self.lost.is_none() && self.state != SessionState::Closed {
                        self.check_disconnect();
                        if self.lost.is_some() {
                            continue;
                        }
                    }
                    break;
                }
                Err(e) => {
                    self.mark_lost(e);
                    break;
                }
            }
        }

        if let Some(lost) = self.lost.clone()
            && !self.lost_reported
        {
            self.lost_reported = true;
            return Err(lost);
        }
        Ok(false)
    }

    fn check_disconnect(&mut self) {
        // Shutdown owns the correlated reply and can observe ACK and EOF together.
        if self.state == SessionState::Draining {
            return;
        }
        if self
            .partial_deadline
            .is_some_and(|end| Instant::now() >= end)
        {
            self.mark_lost("partial control reply timed out");
            self.partial_deadline = None;
        } else if let Err(err) = self.mux.pump_readable(&self.control) {
            let mut reason = mux_to_open_err(err).to_string();
            if let Some(child) = self.child.as_ref() {
                use std::fmt::Write;
                // Collect process evidence before recovery reaps or terminates
                // the coordinator. Never block the event loop waiting for exit.
                let pid = child.id();
                let exit = match peek_exit(child) {
                    Ok(Some(status)) => status.to_string(),
                    Ok(None) => "pending".to_string(),
                    Err(_) => "unknown".to_string(),
                };
                let _ = write!(
                    reason,
                    " pid={pid} exit={exit} steps={} aux={} oldest={:?}",
                    self.in_flight_steps.len(),
                    self.in_flight_aux.len(),
                    self.in_flight_steps.front().map(|p| p.ticket.0)
                );
            }
            self.mark_lost(reason);
        } else if self.mux.partial_reply() {
            if self.partial_deadline.is_none() {
                match deadline_after(self.cfg.control_timeout) {
                    Ok(end) => self.partial_deadline = Some(end),
                    Err(e) => {
                        self.mark_lost(e.to_string());
                    }
                }
            }
        } else {
            self.partial_deadline = None;
        }
    }

    fn mark_lost(&mut self, reason: impl Into<String>) -> Lost {
        self.extent_rpc = None;
        self.partial_deadline = None;
        self.mux.fence();
        self.lost
            .get_or_insert_with(|| Lost {
                reason: reason.into(),
            })
            .clone()
    }
}

impl Drop for EngineClient {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = terminate_and_reap(&mut c, self.supervisor.is_some());
        }
    }
}

fn mux_to_open_err(e: MuxError) -> OpenError {
    match e {
        MuxError::ProbeTimedOut { rpc_id } => OpenError::ProbeTimedOut { rpc_id },
        MuxError::SessionFatal(io_err) => OpenError::Io(io_err),
    }
}

fn create_epoll(control_fd: RawFd) -> io::Result<OwnedFd> {
    // SAFETY: plain epoll_create1 syscall.
    let ep = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    if ep < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: newly created valid fd.
    let epoll = unsafe { OwnedFd::from_raw_fd(ep) };
    add_epoll_fd(epoll.as_raw_fd(), control_fd, 1)?;
    Ok(epoll)
}

fn add_epoll_fd(epoll_fd: RawFd, target_fd: RawFd, token: u64) -> io::Result<()> {
    let mut ev = libc::epoll_event {
        events: (libc::EPOLLIN | libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32,
        u64: token,
    };
    // SAFETY: epoll_fd and target_fd are live descriptors.
    if unsafe { libc::epoll_ctl(epoll_fd, libc::EPOLL_CTL_ADD, target_fd, &mut ev) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::process::Stdio;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn rank(leader: &Child) -> Child {
        Command::new("sleep")
            .arg("5")
            .process_group(leader.id() as i32)
            .spawn()
            .unwrap()
    }

    #[test]
    fn disconnect_diagnostics_preserve_the_group_until_the_workers_are_fenced() {
        let mut leader = Command::new("sh")
            .args(["-c", "read end; exit 27"])
            .stdin(Stdio::piped())
            .process_group(0)
            .spawn()
            .unwrap();
        let mut worker = rank(&leader);
        drop(leader.stdin.take());
        let end = Instant::now() + Duration::from_secs(3);
        while peek_exit(&leader).unwrap().is_none() {
            assert!(Instant::now() < end);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(peek_exit(&leader).unwrap().unwrap().code(), Some(27));
        terminate_and_reap(&mut leader, true).unwrap();
        assert_eq!(worker.wait().unwrap().signal(), Some(libc::SIGKILL));
        assert_eq!(
            peek_exit(&leader).unwrap_err().raw_os_error(),
            Some(libc::ECHILD)
        );
    }

    #[test]
    fn cancelled_hello_reaps_private_group_and_restores_normal_waits() {
        let (client, mut peer) = UnixStream::pair().unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let leader = Command::new("sleep")
            .arg("5")
            .process_group(0)
            .spawn()
            .unwrap();
        let mut worker = rank(&leader);
        let trigger = std::thread::spawn(move || {
            peer.read_exact(&mut [0u8; 1]).unwrap();
            flag.store(true, Ordering::Release);
            // Hold the socket open until the client observes cancellation.
            let mut buffer = [0u8; 4096];
            while matches!(peer.read(&mut buffer), Ok(n) if n > 0) {}
        });
        let config = ClientConfig {
            startup_timeout: Duration::from_secs(4),
            ..Default::default()
        };
        let result = with_startup_cancel(cancel, || {
            EngineClient::establish(
                client,
                Some(leader),
                config,
                Some(SpawnConfig::new("sleep")),
            )
        });
        trigger.join().unwrap();
        assert!(
            matches!(result, Err(OpenError::Io(e)) if e.kind() == io::ErrorKind::ConnectionAborted)
        );
        assert_eq!(worker.wait().unwrap().signal(), Some(libc::SIGKILL));
        let normal = Duration::from_secs(10);
        assert_eq!(interruptible_wait(normal).unwrap(), normal);
    }
}
