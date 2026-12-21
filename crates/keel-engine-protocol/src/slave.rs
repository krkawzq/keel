//! Engine-side IPC connection implementing the unified 24-byte control plane and
//! 16-tag SHM ring transport matching `EngineClient`.

use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::ipc::codec::{decode_command, encode_event};
use crate::ipc::control::{
    ControlReader, KIND_REPLY, KIND_REQUEST, bind_unix_listener, deadline_after, peer_closed,
    send_frame,
};
use crate::ipc::ring::{Reader, Writer};
use crate::ipc::shm::{SharedRings, Signal};
use crate::prepare::{PreparePurpose, Prepared};
use crate::protocol::*;
use crate::schema_constants::*;
use crate::tlv::ExtensionRegistry;

/// Control-plane handler implemented by Rust Engine processes.
pub trait EngineHandler {
    fn offer(&self, session_id: SessionId) -> Offer;

    fn select(&mut self, plan_id: u64, plan: Plan) -> Result<Selected, StructuredFailure> {
        let bindings = ExtensionRegistry::assign(&plan.extensions).map_err(|e| {
            StructuredFailure::new(
                FaultDomain::Negotiation,
                fault_code_wire::INVALID_ARGUMENT,
                FaultScope::Session,
                false,
                MutationStatus::Unapplied,
                e.to_string(),
            )
        })?;
        Ok(Selected {
            plan_id,
            effective_limits: plan.limits,
            extension_table: bindings,
        })
    }

    fn bind_region(
        &mut self,
        binding: RegionBinding,
        _fds: Vec<OwnedFd>,
    ) -> Result<(RegionId, u32), StructuredFailure> {
        Ok((binding.region_id, binding.region_gen))
    }

    fn export_region(
        &mut self,
        _region_id: RegionId,
        _region_gen: u32,
        _rank: u32,
        _kind: KindId,
    ) -> Result<(RegionBinding, Vec<OwnedFd>), StructuredFailure> {
        Err(StructuredFailure::new(
            FaultDomain::Memory,
            fault_code_wire::UNSUPPORTED_FEATURE,
            FaultScope::Region,
            false,
            MutationStatus::Unapplied,
            "ExportRegion unsupported by this engine",
        ))
    }

    fn unbind_region(
        &mut self,
        _region_id: RegionId,
        _region_gen: u32,
    ) -> Result<(), StructuredFailure> {
        Ok(())
    }

    fn attach_buffer(
        &mut self,
        attach: AuxBufferAttach,
        _fd: OwnedFd,
    ) -> Result<(BufferId, u32), StructuredFailure> {
        Ok((attach.buffer_id, attach.generation))
    }

    fn detach_buffer(
        &mut self,
        _buffer_id: BufferId,
        _generation: u32,
    ) -> Result<(), StructuredFailure> {
        Ok(())
    }

    fn prepare(
        &mut self,
        plan_id: u64,
        purpose: PreparePurpose,
        binding_digest: String,
    ) -> Result<Prepared, StructuredFailure>;

    fn activate(&mut self, plan_id: u64, session_id: SessionId)
    -> Result<Ready, StructuredFailure>;

    fn health(&self) -> (bool, SessionState, String) {
        (true, SessionState::Active, String::new())
    }

    fn ext_call(
        &mut self,
        schema_id: u16,
        _params: Value,
        _fds: Vec<OwnedFd>,
    ) -> Result<(Value, Vec<OwnedFd>), StructuredFailure> {
        Err(StructuredFailure::new(
            FaultDomain::Protocol,
            fault_code_wire::UNSUPPORTED_FEATURE,
            FaultScope::Session,
            false,
            MutationStatus::Unapplied,
            format!("unsupported control extension schema_id {schema_id}"),
        ))
    }

    fn on_shutdown(&mut self, _drain: bool) {}
}

pub struct SlaveListener {
    listener: UnixListener,
}

impl SlaveListener {
    pub fn bind(path: impl AsRef<Path>) -> io::Result<Self> {
        let listener = bind_unix_listener(path.as_ref())?;
        Ok(Self { listener })
    }

    pub fn accept(&self) -> io::Result<SlaveConn> {
        let (stream, _) = self.listener.accept()?;
        SlaveConn::from_stream(stream)
    }
}

struct SlaveRings {
    _shared: Arc<SharedRings>,
    cmd_reader: Reader,
    evt_writer: Writer,
    cmd_signal: Signal,
}

pub struct SlaveConn {
    control: UnixStream,
    reader: ControlReader,
    session_id: Option<SessionId>,
    schema_verified: bool,
    offer: Option<Offer>,
    speculation: Option<SpeculationSupport>,
    host_verify_limit: Option<u16>,
    last_rpc: u64,
    plan_id: Option<u64>,
    state: SessionState,
    extensions: ExtensionRegistry,
    rings: Option<SlaveRings>,
    epoll: OwnedFd,
}

fn inherited_fd(raw_str: &str) -> io::Result<RawFd> {
    let raw_fd = raw_str
        .parse::<RawFd>()
        .ok()
        .filter(|&fd| fd >= 0)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid {ENGINE_FD_ENV} value: {raw_str}"),
            )
        })?;
    // SAFETY: F_GETFD checks the inherited descriptor without taking ownership.
    if unsafe { libc::fcntl(raw_fd, libc::F_GETFD) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(raw_fd)
}

#[test]
fn invalid_inherited_descriptor_is_rejected_before_adoption() {
    assert_eq!(
        inherited_fd("-1").unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        inherited_fd("2147483647").unwrap_err().raw_os_error(),
        Some(libc::EBADF)
    );
}

impl SlaveConn {
    pub fn from_env() -> io::Result<Self> {
        let raw_str = std::env::var(ENGINE_FD_ENV).map_err(|_| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("environment variable {ENGINE_FD_ENV} is not set"),
            )
        })?;
        let raw_fd = inherited_fd(&raw_str)?;
        // SAFETY: parent passed ownership of this UnixStream fd via spawn().
        let stream = unsafe { UnixStream::from_raw_fd(raw_fd) };
        Self::from_stream(stream)
    }

    pub fn from_stream(control: UnixStream) -> io::Result<Self> {
        // SAFETY: control is an open valid socket descriptor.
        if unsafe { libc::fcntl(control.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        control.set_nonblocking(true)?;
        // SAFETY: plain epoll_create1 syscall.
        let ep = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if ep < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: newly created valid fd.
        let epoll = unsafe { OwnedFd::from_raw_fd(ep) };
        let mut ev = libc::epoll_event {
            events: (libc::EPOLLIN | libc::EPOLLRDHUP | libc::EPOLLHUP | libc::EPOLLERR) as u32,
            u64: 1,
        };
        // SAFETY: epoll and control fds are live.
        if unsafe {
            libc::epoll_ctl(
                epoll.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                control.as_raw_fd(),
                &mut ev,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            control,
            reader: ControlReader::new(KIND_REQUEST),
            session_id: None,
            schema_verified: false,
            offer: None,
            speculation: None,
            host_verify_limit: None,
            last_rpc: 0,
            plan_id: None,
            state: SessionState::Connected,
            extensions: ExtensionRegistry::default(),
            rings: None,
            epoll,
        })
    }

    pub fn wait_fd(&self) -> BorrowedFd<'_> {
        self.epoll.as_fd()
    }

    pub fn master_closed(&self) -> io::Result<bool> {
        peer_closed(&self.control)
    }

    pub fn wait_any(&self, timeout: Duration) -> io::Result<(bool, bool)> {
        let start = Instant::now();
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 4];
        loop {
            let remaining = timeout.saturating_sub(start.elapsed());
            let ms = remaining
                .as_nanos()
                .div_ceil(1_000_000)
                .min(i32::MAX as u128) as i32;
            // SAFETY: events points to valid array storage.
            let n = unsafe {
                libc::epoll_wait(
                    self.epoll.as_raw_fd(),
                    events.as_mut_ptr(),
                    events.len() as i32,
                    ms,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    if start.elapsed() >= timeout {
                        return Ok((false, false));
                    }
                    continue;
                }
                return Err(err);
            }
            let mut ctrl_ready = false;
            let mut ring_ready = false;
            for ev in &events[..n as usize] {
                if ev.u64 == 1 {
                    ctrl_ready = true;
                } else if ev.u64 == 2 {
                    ring_ready = true;
                }
            }
            if ring_ready && let Some(rings) = &self.rings {
                rings.cmd_signal.drain();
            }
            return Ok((ctrl_ready, ring_ready));
        }
    }

    pub fn recv_control(
        &mut self,
        timeout: Duration,
    ) -> io::Result<(u64, ControlRequest, Vec<OwnedFd>)> {
        let frame = self
            .reader
            .recv_frame(&self.control, deadline_after(timeout)?)?;
        if frame.0 <= self.last_rpc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-monotone RPC ID",
            ));
        }
        self.last_rpc = frame.0;
        Ok(frame)
    }

    pub fn send_reply(
        &self,
        rpc_id: u64,
        reply: &ControlReply,
        fds: &[RawFd],
        timeout: Duration,
    ) -> io::Result<()> {
        send_frame(
            &self.control,
            KIND_REPLY,
            rpc_id,
            reply,
            fds,
            deadline_after(timeout)?,
        )
    }

    pub fn attach_ring(
        &mut self,
        cmd_capacity: u64,
        evt_capacity: u64,
        fds: Vec<OwnedFd>,
    ) -> io::Result<()> {
        if !self.schema_verified {
            drop(fds);
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "AttachRing rejected before successful Hello schema verification",
            ));
        }
        if self.rings.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "rings already attached",
            ));
        }
        let [shm_fd, cmd_fd, evt_fd] = <[_; 3]>::try_from(fds).map_err(|fds| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("AttachRing expected 3 fds, got {}", fds.len()),
            )
        })?;

        let shared = SharedRings::attach(shm_fd, cmd_capacity, evt_capacity)?;
        let cmd_signal = Signal::from_fd(cmd_fd);
        let evt_signal = Signal::from_fd(evt_fd);

        let mut ev = libc::epoll_event {
            events: libc::EPOLLIN as u32,
            u64: 2,
        };
        // SAFETY: epoll and cmd_signal fds are live.
        if unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                cmd_signal.fd().as_raw_fd(),
                &mut ev,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }

        let cmd_reader = Reader::new(shared.clone(), true, evt_signal.clone());
        let evt_writer = Writer::new(shared.clone(), false, evt_signal);
        self.rings = Some(SlaveRings {
            _shared: shared,
            cmd_reader,
            evt_writer,
            cmd_signal,
        });
        Ok(())
    }

    pub fn handle_control(
        &mut self,
        handler: &mut impl EngineHandler,
        rpc_id: u64,
        req: ControlRequest,
        fds: Vec<OwnedFd>,
        timeout: Duration,
    ) -> io::Result<bool> {
        let legal = match &req {
            ControlRequest::Hello { .. } => !self.schema_verified,
            ControlRequest::Health | ControlRequest::Shutdown { .. } => fds.is_empty(),
            _ if !self.schema_verified => true, // Return the schema-specific error below.
            ControlRequest::Select { plan_id, .. } => {
                fds.is_empty() && self.plan_id.is_none() && *plan_id != 0
            }
            ControlRequest::AttachRing { plan_id, .. } => {
                self.state == SessionState::Selected && Some(*plan_id) == self.plan_id
            }
            _ if self.rings.is_none() => false,
            ControlRequest::Prepare { plan_id, .. } => {
                fds.is_empty()
                    && self.state == SessionState::Selected
                    && Some(*plan_id) == self.plan_id
            }
            ControlRequest::Activate { plan_id } => {
                fds.is_empty()
                    && self.state == SessionState::Prepared
                    && Some(*plan_id) == self.plan_id
            }
            ControlRequest::BindRegion(_) => self.state == SessionState::Selected,
            ControlRequest::ExportRegion { .. } => {
                fds.is_empty() && self.state == SessionState::Selected
            }
            ControlRequest::AttachBuffer(_) => self.state != SessionState::Draining,
            ControlRequest::UnbindRegion { .. } | ControlRequest::DetachBuffer { .. } => {
                fds.is_empty()
            }
            ControlRequest::ExtCall {
                schema_id,
                mutating,
                params,
            } => self.extensions.get(*schema_id).is_some_and(|d| {
                d.scope == ExtensionScope::Control
                    && *mutating == d.control_mutating
                    && fds.len() == usize::from(d.control_fd_arity.0)
                    && (d.namespace != "std"
                        || crate::elastic::binding(&self.extensions, &d.name) != Some(*schema_id)
                        || self.state == SessionState::Active
                            && crate::elastic::valid_payload(params))
            }),
        };
        if !legal {
            let failure = StructuredFailure::new(
                FaultDomain::Protocol,
                fault_code_wire::INVALID_ARGUMENT,
                FaultScope::Session,
                false,
                MutationStatus::Unapplied,
                "control request does not match session state, plan or descriptor contract",
            );
            self.send_reply(
                rpc_id,
                &ControlReply::Error(Box::new(failure)),
                &[],
                timeout,
            )?;
            return Ok(true);
        }
        match req {
            ControlRequest::Hello {
                protocol_version,
                session_id,
                core_schema_digest,
                ..
            } => {
                if !fds.is_empty() {
                    drop(fds);
                    let err = ControlReply::Error(Box::new(StructuredFailure::new(
                        FaultDomain::Protocol,
                        fault_code_wire::UNEXPECTED_FD_COUNT,
                        FaultScope::Session,
                        false,
                        MutationStatus::Unapplied,
                        "Hello must not carry file descriptors",
                    )));
                    self.send_reply(rpc_id, &err, &[], timeout)?;
                    return Ok(true);
                }
                let reply = if protocol_version != PROTOCOL_VERSION {
                    ControlReply::Error(Box::new(StructuredFailure::new(
                        FaultDomain::Protocol,
                        fault_code_wire::UNSUPPORTED_VERSION,
                        FaultScope::Session,
                        false,
                        MutationStatus::Unapplied,
                        format!("unsupported protocol_version {protocol_version}"),
                    )))
                } else if core_schema_digest != CORE_SCHEMA_DIGEST {
                    ControlReply::Error(Box::new(StructuredFailure::new(
                        FaultDomain::Protocol,
                        fault_code_wire::SCHEMA_MISMATCH,
                        FaultScope::Session,
                        false,
                        MutationStatus::Unapplied,
                        format!(
                            "core_schema_digest mismatch: expected {CORE_SCHEMA_DIGEST}, got {core_schema_digest}"
                        ),
                    )))
                } else {
                    self.session_id = Some(session_id);
                    self.schema_verified = true;
                    let offer = handler.offer(session_id);
                    offer.validate(session_id).map_err(io::Error::other)?;
                    self.offer = Some(offer.clone());
                    ControlReply::Offer(Box::new(offer))
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            _ if !self.schema_verified => {
                drop(fds);
                let reply = ControlReply::Error(Box::new(StructuredFailure::new(
                    FaultDomain::Protocol,
                    fault_code_wire::SCHEMA_MISMATCH,
                    FaultScope::Session,
                    false,
                    MutationStatus::Unapplied,
                    "control request rejected before Hello schema verification",
                )));
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::Select { plan_id, plan } => {
                let offer = self
                    .offer
                    .as_ref()
                    .ok_or_else(|| io::Error::other("missing negotiated offer"))?;
                let selection = plan
                    .validate(offer)
                    .map_err(|e| {
                        StructuredFailure::new(
                            FaultDomain::Negotiation,
                            fault_code_wire::INVALID_ARGUMENT,
                            FaultScope::Session,
                            false,
                            MutationStatus::Unapplied,
                            e.to_string(),
                        )
                    })
                    .and_then(|()| handler.select(plan_id, (*plan).clone()));
                let reply = match selection {
                    Ok(sel) => {
                        self.extensions = sel.validate(plan_id, &plan).map_err(io::Error::other)?;
                        self.host_verify_limit = plan.host_verify_limit();
                        if let ExecutionSpec::Step(spec) = plan.execution {
                            self.speculation = Some(spec.speculation);
                        }
                        self.offer = None;
                        self.reader.bind_cuts(&self.extensions);
                        self.plan_id = Some(plan_id);
                        self.state = SessionState::Selected;
                        ControlReply::Selected(sel)
                    }
                    Err(f) => ControlReply::Error(Box::new(f)),
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::AttachRing {
                plan_id,
                cmd_capacity,
                evt_capacity,
            } => {
                let reply = match self.attach_ring(cmd_capacity, evt_capacity, fds) {
                    Ok(()) => ControlReply::RingAttached { plan_id },
                    Err(e) => ControlReply::Error(Box::new(StructuredFailure::new(
                        FaultDomain::Protocol,
                        fault_code_wire::INVALID_FRAME,
                        FaultScope::Session,
                        false,
                        MutationStatus::Unapplied,
                        e.to_string(),
                    ))),
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::BindRegion(binding) => {
                let expected = binding.expected_fd_count() as usize;
                let reply = if fds.len() != expected {
                    drop(fds);
                    ControlReply::Error(Box::new(StructuredFailure::new(
                        FaultDomain::Memory,
                        fault_code_wire::UNEXPECTED_FD_COUNT,
                        FaultScope::Region,
                        false,
                        MutationStatus::Unapplied,
                        format!("BindRegion expected {expected} fds"),
                    )))
                } else {
                    match handler.bind_region(*binding, fds) {
                        Ok((region_id, region_gen)) => ControlReply::RegionBound {
                            region_id,
                            region_gen,
                        },
                        Err(f) => ControlReply::Error(Box::new(f)),
                    }
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::ExportRegion {
                region_id,
                region_gen,
                rank,
                kind,
            } => {
                match handler.export_region(region_id, region_gen, rank, kind) {
                    Ok((binding, out_fds)) => {
                        let raw: Vec<RawFd> = out_fds.iter().map(AsRawFd::as_raw_fd).collect();
                        self.send_reply(
                            rpc_id,
                            &ControlReply::RegionExported {
                                binding: Box::new(binding),
                            },
                            &raw,
                            timeout,
                        )?;
                        drop(out_fds);
                    }
                    Err(f) => {
                        self.send_reply(rpc_id, &ControlReply::Error(Box::new(f)), &[], timeout)?;
                    }
                }
                Ok(true)
            }
            ControlRequest::UnbindRegion {
                region_id,
                region_gen,
            } => {
                let reply = match handler.unbind_region(region_id, region_gen) {
                    Ok(()) => {
                        self.state = SessionState::Draining;
                        ControlReply::RegionUnbound {
                            region_id,
                            region_gen,
                        }
                    }
                    Err(f) => ControlReply::Error(Box::new(f)),
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::AttachBuffer(spec) => {
                let got = fds.len();
                let reply = if let Ok([fd]) = <[_; 1]>::try_from(fds) {
                    match handler.attach_buffer(spec, fd) {
                        Ok((buffer_id, generation)) => ControlReply::BufferAttached {
                            buffer_id,
                            generation,
                        },
                        Err(f) => ControlReply::Error(Box::new(f)),
                    }
                } else {
                    ControlReply::Error(Box::new(StructuredFailure::new(
                        FaultDomain::Memory,
                        fault_code_wire::UNEXPECTED_FD_COUNT,
                        FaultScope::Region,
                        false,
                        MutationStatus::Unapplied,
                        format!("AttachBuffer expected 1 fd, got {got}"),
                    )))
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::DetachBuffer {
                buffer_id,
                generation,
            } => {
                let reply = match handler.detach_buffer(buffer_id, generation) {
                    Ok(()) => ControlReply::BufferDetached {
                        buffer_id,
                        generation,
                    },
                    Err(f) => ControlReply::Error(Box::new(f)),
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::Prepare {
                plan_id,
                purpose,
                binding_digest,
            } => {
                let reply = match handler.prepare(plan_id, purpose, binding_digest) {
                    Ok(p) => {
                        self.state = SessionState::Prepared;
                        ControlReply::Prepared(Box::new(p))
                    }
                    Err(f) => ControlReply::Error(Box::new(f)),
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::Activate { plan_id } => {
                let sid = self.session_id.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Activate without a session")
                })?;
                let reply = match handler.activate(plan_id, sid) {
                    Ok(r) => {
                        self.state = SessionState::Active;
                        ControlReply::Ready(Box::new(r))
                    }
                    Err(f) => ControlReply::Error(Box::new(f)),
                };
                self.send_reply(rpc_id, &reply, &[], timeout)?;
                Ok(true)
            }
            ControlRequest::Health => {
                let (ready, reported, detail) = handler.health();
                let session_state = if self.state == SessionState::Active {
                    reported
                } else {
                    self.state
                };
                let ready = ready && session_state == SessionState::Active;
                self.send_reply(
                    rpc_id,
                    &ControlReply::HealthOk {
                        ready,
                        session_state,
                        detail,
                    },
                    &[],
                    timeout,
                )?;
                Ok(true)
            }
            ControlRequest::Shutdown { drain } => {
                handler.on_shutdown(drain);
                let _ = self.send_reply(rpc_id, &ControlReply::ShutdownAck, &[], timeout);
                Ok(false)
            }
            ControlRequest::ExtCall {
                schema_id, params, ..
            } => {
                match handler.ext_call(schema_id, params, fds) {
                    Ok((result, out_fds)) => {
                        if self.extensions.get(schema_id).is_some_and(|d| {
                            d.namespace == "std"
                                && crate::elastic::binding(&self.extensions, &d.name)
                                    == Some(schema_id)
                                && (out_fds.len() != usize::from(d.control_fd_arity.1)
                                    || !crate::elastic::valid_payload(&result))
                        }) {
                            return Err(io::Error::other("invalid slot reply after dispatch"));
                        }
                        let raw: Vec<RawFd> = out_fds.iter().map(AsRawFd::as_raw_fd).collect();
                        self.send_reply(
                            rpc_id,
                            &ControlReply::ExtReply { schema_id, result },
                            &raw,
                            timeout,
                        )?;
                        drop(out_fds);
                    }
                    Err(f) => {
                        self.send_reply(rpc_id, &ControlReply::Error(Box::new(f)), &[], timeout)?;
                    }
                }
                Ok(true)
            }
        }
    }

    pub fn try_pop_command(&mut self) -> io::Result<Option<RingCommand>> {
        if self.state != SessionState::Active {
            return Ok(None);
        }
        let Some(rings) = self.rings.as_mut() else {
            return Ok(None);
        };
        rings.cmd_signal.drain();
        match rings.cmd_reader.try_pop() {
            Ok(Some(rec)) => {
                if rec.flags != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "non-zero command ring record flags",
                    ));
                }
                decode_command(rec.tag, &rec.bytes)
                    .and_then(|cmd| {
                        if let RingCommand::StepSubmit(sub) = &cmd {
                            let support = self
                                .speculation
                                .as_ref()
                                .ok_or("StepSubmit outside Step session")?;
                            if let Some(step) = &sub.step {
                                step.validate_selected_width(support, self.host_verify_limit)?;
                            }
                        }
                        Ok(Some(cmd))
                    })
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(io::Error::new(io::ErrorKind::InvalidData, e)),
        }
    }

    pub fn try_push_event(&mut self, evt: &RingEvent) -> io::Result<bool> {
        let Some(rings) = self.rings.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                "rings not attached",
            ));
        };
        let (tag, payload) =
            encode_event(evt).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        rings
            .evt_writer
            .try_push(tag, 0, &payload)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

#[test]
fn slave_rejects_unrepresentable_control_deadlines() {
    let (control, _peer) = UnixStream::pair().unwrap();
    let mut conn = SlaveConn::from_stream(control).unwrap();
    assert_eq!(
        conn.recv_control(Duration::MAX).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        conn.send_reply(1, &ControlReply::ShutdownAck, &[], Duration::MAX)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
}

#[test]
fn ring_attach_rejects_and_closes_incomplete_descriptor_sets() {
    use std::io::Read;
    let (control, _peer) = UnixStream::pair().unwrap();
    let mut conn = SlaveConn::from_stream(control).unwrap();
    conn.schema_verified = true;
    let (fd, mut observer) = UnixStream::pair().unwrap();
    observer.set_nonblocking(true).unwrap();
    let err = conn.attach_ring(4096, 4096, vec![fd.into()]).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(observer.read(&mut [0]).unwrap(), 0);
}
