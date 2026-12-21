//! 24-byte little-endian control-plane Unix Domain Socket framing (`JSON + SCM_RIGHTS`),
//! bounded incremental reader, strict FD cleanup, and `rpc_id` multiplexer with tombstones.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::io::{self, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::{SocketAddr, UnixDatagram, UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use keel_transport::fdpass;
use serde::{Serialize, de::DeserializeOwned};

use crate::schema_constants::{
    CTRL_FD_MARKER, CTRL_HDR_BYTES, CTRL_KIND_REPLY, CTRL_KIND_REQUEST, CTRL_MAX_BODY_BYTES,
    CTRL_MAX_FDS, CTRL_MAX_TOMBSTONES,
};

pub(crate) const KIND_REQUEST: u16 = CTRL_KIND_REQUEST;
pub(crate) const KIND_REPLY: u16 = CTRL_KIND_REPLY;

/// Parsed 24-byte control frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlHeader {
    pub body_len: u32,
    pub kind: u16,
    pub flags: u16,
    pub rpc_id: u64,
    pub fd_count: u16,
}

impl ControlHeader {
    pub fn encode(self) -> [u8; CTRL_HDR_BYTES] {
        let mut hdr = [0u8; CTRL_HDR_BYTES];
        hdr[0..4].copy_from_slice(&self.body_len.to_le_bytes());
        hdr[4..6].copy_from_slice(&self.kind.to_le_bytes());
        hdr[6..8].copy_from_slice(&self.flags.to_le_bytes());
        hdr[8..16].copy_from_slice(&self.rpc_id.to_le_bytes());
        hdr[16..18].copy_from_slice(&self.fd_count.to_le_bytes());
        // bytes 18..24 are zero reserved
        hdr
    }

    pub fn decode(raw: &[u8; CTRL_HDR_BYTES], expected_kind: u16) -> io::Result<Self> {
        fn field<const N: usize>(bytes: &mut &[u8]) -> io::Result<[u8; N]> {
            let (value, rest) = bytes.split_first_chunk().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "short control header")
            })?;
            *bytes = rest;
            Ok(*value)
        }
        let mut bytes = raw.as_slice();
        let body_len = u32::from_le_bytes(field(&mut bytes)?);
        let kind = u16::from_le_bytes(field(&mut bytes)?);
        let flags = u16::from_le_bytes(field(&mut bytes)?);
        let rpc_id = u64::from_le_bytes(field(&mut bytes)?);
        let fd_count = u16::from_le_bytes(field(&mut bytes)?);
        if bytes != [0; 6] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "control frame header has non-zero reserved bytes",
            ));
        }
        if kind != expected_kind || flags != 0 || rpc_id == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid control header (kind={kind}, expected={expected_kind}, flags={flags:#x}, rpc_id={rpc_id})"
                ),
            ));
        }
        if (body_len as usize) > CTRL_MAX_BODY_BYTES || fd_count > CTRL_MAX_FDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("control header exceeds limits (body_len={body_len}, fd_count={fd_count})"),
            ));
        }
        Ok(Self {
            body_len,
            kind,
            flags,
            rpc_id,
            fd_count,
        })
    }
}

/// Bind a local Unix listener, reclaiming a stale socket left by a crashed owner.
pub fn bind_unix_listener(path: &Path) -> io::Result<UnixListener> {
    let previous = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return UnixListener::bind(path);
        }
        Err(error) => return Err(error),
    };
    if !previous.file_type().is_socket() {
        return Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            "engine socket path exists and is not a socket",
        ));
    }

    // Linux returns EPROTOTYPE for a live stream socket. A stream
    // probe would consume the only accept of a single-client engine.
    let key = format!("keel-reclaim-{}-{}", previous.dev(), previous.ino());
    let probe = UnixDatagram::bind_addr(&SocketAddr::from_abstract_name(key)?)?;
    match probe.connect(path) {
        Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return UnixListener::bind(path);
        }
        Ok(()) | Err(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                "engine socket is already in use",
            ));
        }
    }

    let current = match std::fs::symlink_metadata(path) {
        Ok(current) => current,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return UnixListener::bind(path);
        }
        Err(error) => return Err(error),
    };
    if current.file_type().is_socket()
        && current.dev() == previous.dev()
        && current.ino() == previous.ino()
    {
        std::fs::remove_file(path)?;
    }
    UnixListener::bind(path)
}

thread_local! {
    static STARTUP_CANCEL: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

pub(crate) fn deadline_after(timeout: Duration) -> io::Result<Instant> {
    Instant::now().checked_add(timeout).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "engine control deadline overflow",
        )
    })
}

/// Make blocking control waits interruptible on this dedicated recovery thread.
/// The scope ends before another engine or normal reactor work can use the thread.
/// Cancellation is fatal to a partially negotiated session.
pub fn with_startup_cancel<T>(cancel: Arc<AtomicBool>, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STARTUP_CANCEL.set(self.0.take());
        }
    }
    let _restore = Restore(STARTUP_CANCEL.replace(Some(cancel)));
    run()
}

/// Shared cancellation for the current startup transaction, if any. Hosts
/// may cancel sibling tasks after a fatal construction error.
pub fn startup_cancel_token() -> Option<Arc<AtomicBool>> {
    STARTUP_CANCEL.with_borrow(Clone::clone)
}

/// Capture the caller's startup cancellation scope before dispatching work
/// to a helper. Nested launches restore the receiving thread's context.
pub fn inherit_startup_cancel<T>(work: impl FnOnce() -> T) -> impl FnOnce() -> T {
    let scope = startup_cancel_token();
    move || match scope {
        Some(flag) => with_startup_cancel(flag, work),
        None => work(),
    }
}

pub(crate) fn interruptible_wait(remaining: Duration) -> io::Result<Duration> {
    STARTUP_CANCEL.with_borrow(|cancel| match cancel {
        None => Ok(remaining),
        Some(flag) if flag.load(Ordering::Acquire) => Err(io::Error::new(
            io::ErrorKind::ConnectionAborted,
            "engine recovery cancelled",
        )),
        Some(_) => Ok(remaining.min(Duration::from_millis(50))),
    })
}

pub(crate) fn wait_poll(fd: RawFd, events: libc::c_short, deadline: Instant) -> io::Result<()> {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "engine control deadline",
            ));
        }
        let timeout = interruptible_wait(remaining)?
            .as_millis()
            .saturating_add(1)
            .min(i32::MAX as u128) as i32;
        let mut pfd = libc::pollfd {
            fd,
            events,
            revents: 0,
        };
        // SAFETY: pfd points to a single valid pollfd structure.
        let n = unsafe { libc::poll(&mut pfd, 1, timeout) };
        if n > 0 {
            return Ok(());
        }
        if n < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return Err(io::Error::last_os_error());
        }
    }
}

fn retry_io<T>(
    sock: &UnixStream,
    events: libc::c_short,
    end: Instant,
    mut op: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    loop {
        if Instant::now() >= end {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "engine control deadline",
            ));
        }
        match op() {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                wait_poll(sock.as_raw_fd(), events, end)?
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            other => return other,
        }
    }
}

fn write_all(mut sock: &UnixStream, mut buf: &[u8], end: Instant) -> io::Result<()> {
    while !buf.is_empty() {
        let n = retry_io(sock, libc::POLLOUT, end, || sock.write(buf))?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "engine control socket closed while writing",
            ));
        }
        buf = &buf[n..];
    }
    Ok(())
}

/// Low-level `recvmsg(..., MSG_CMSG_CLOEXEC)` that captures every received FD into `OwnedFd`
/// so all unclaimed descriptors are automatically closed on every error path.
fn recvmsg_cloexec(sock: &UnixStream, buf: &mut [u8]) -> io::Result<(usize, Vec<OwnedFd>, bool)> {
    // Allow space beyond CTRL_MAX_FDS so we can detect and cleanly close excess descriptors.
    const MAX_FDS: usize = CTRL_MAX_FDS as usize + 16;
    // SAFETY: CMSG_SPACE is a pure size computation.
    const SPACE: usize =
        unsafe { libc::CMSG_SPACE((MAX_FDS * std::mem::size_of::<RawFd>()) as u32) as usize };
    let mut control = [0u64; SPACE.div_ceil(8)];
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    let mut fds = Vec::new();
    // SAFETY: valid msghdr and buffers; every received raw fd is immediately wrapped in OwnedFd.
    unsafe {
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = SPACE as _;
        let n = libc::recvmsg(sock.as_raw_fd(), &mut msg, libc::MSG_CMSG_CLOEXEC);
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let data = libc::CMSG_DATA(cmsg);
                let bytes = (*cmsg).cmsg_len as usize - (data as usize - cmsg as usize);
                for i in 0..bytes / std::mem::size_of::<RawFd>() {
                    let fd = std::ptr::read_unaligned(data.cast::<RawFd>().add(i));
                    fds.push(OwnedFd::from_raw_fd(fd));
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
        let truncated = (msg.msg_flags & libc::MSG_CTRUNC) != 0;
        Ok((n as usize, fds, truncated))
    }
}

/// Sends one 24-byte-header JSON control frame and optional `0x66` SCM_RIGHTS marker.
pub fn send_frame<T: Serialize>(
    sock: &UnixStream,
    kind: u16,
    rpc_id: u64,
    msg: &T,
    fds: &[RawFd],
    end: Instant,
) -> io::Result<()> {
    if rpc_id == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "control frame rpc_id must be non-zero",
        ));
    }
    if fds.len() > CTRL_MAX_FDS as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "control frame fd_count {} exceeds max {CTRL_MAX_FDS}",
                fds.len()
            ),
        ));
    }
    let body = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    if body.len() > CTRL_MAX_BODY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "control frame body exceeds 4 MiB cap",
        ));
    }
    let hdr = ControlHeader {
        body_len: body.len() as u32,
        kind,
        flags: 0,
        rpc_id,
        fd_count: fds.len() as u16,
    }
    .encode();
    write_all(sock, &hdr, end)?;
    write_all(sock, &body, end)?;
    if !fds.is_empty() {
        retry_io(sock, libc::POLLOUT, end, || {
            fdpass::send_fds(sock, &[CTRL_FD_MARKER], fds)
        })?;
    }
    Ok(())
}

/// Raw decoded control frame before JSON deserialization.
pub struct RawControlFrame {
    pub header: ControlHeader,
    pub body: Vec<u8>,
    pub fds: Vec<OwnedFd>,
}

enum ReadPhase {
    Header {
        buf: [u8; CTRL_HDR_BYTES],
        filled: usize,
    },
    Body {
        header: ControlHeader,
        buf: Vec<u8>,
        filled: usize,
    },
    FdMarker {
        header: ControlHeader,
        body: Vec<u8>,
    },
}

/// Bounded incremental control-frame reader that tolerates arbitrary partial reads
/// and guarantees zero FD leaks on every error or drop path.
pub struct ControlReader {
    expected_kind: u16,
    phase: ReadPhase,
    cut_ids: Vec<u16>,
}

impl ControlReader {
    pub fn new(expected_kind: u16) -> Self {
        Self {
            expected_kind,
            cut_ids: Vec::new(),
            phase: ReadPhase::Header {
                buf: [0u8; CTRL_HDR_BYTES],
                filled: 0,
            },
        }
    }

    pub(crate) fn bind_cuts(&mut self, registry: &crate::ExtensionRegistry) {
        self.cut_ids = crate::ext::elastic_descriptors()
            .into_iter()
            .filter_map(|d| crate::elastic::binding(registry, &d.name))
            .collect();
    }

    pub fn is_mid_frame(&self) -> bool {
        !matches!(self.phase, ReadPhase::Header { filled: 0, .. })
    }

    fn reset(&mut self) {
        self.phase = ReadPhase::Header {
            buf: [0u8; CTRL_HDR_BYTES],
            filled: 0,
        };
    }

    /// Non-blocking single step toward completing the next frame.
    /// Returns `Ok(Some(frame))` when complete, `Ok(None)` when `WouldBlock`.
    pub fn try_read_frame(&mut self, sock: &UnixStream) -> io::Result<Option<RawControlFrame>> {
        loop {
            match &mut self.phase {
                ReadPhase::Header { buf, filled } => {
                    match recvmsg_cloexec(sock, &mut buf[*filled..]) {
                        Ok((0, fds, _)) => {
                            drop(fds);
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "engine control socket disconnected",
                            ));
                        }
                        Ok((n, fds, ctrunc)) => {
                            if !fds.is_empty() || ctrunc {
                                drop(fds);
                                self.reset();
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "unexpected file descriptors attached to control header",
                                ));
                            }
                            *filled += n;
                            if *filled == CTRL_HDR_BYTES {
                                let header = match ControlHeader::decode(buf, self.expected_kind) {
                                    Ok(h) => h,
                                    Err(e) => {
                                        self.reset();
                                        return Err(e);
                                    }
                                };
                                let body_len = header.body_len as usize;
                                if body_len == 0 {
                                    if header.fd_count == 0 {
                                        self.reset();
                                        return Ok(Some(RawControlFrame {
                                            header,
                                            body: Vec::new(),
                                            fds: Vec::new(),
                                        }));
                                    }
                                    self.phase = ReadPhase::FdMarker {
                                        header,
                                        body: Vec::new(),
                                    };
                                } else {
                                    self.phase = ReadPhase::Body {
                                        header,
                                        buf: vec![0u8; body_len],
                                        filled: 0,
                                    };
                                }
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                ReadPhase::Body {
                    header,
                    buf,
                    filled,
                } => match recvmsg_cloexec(sock, &mut buf[*filled..]) {
                    Ok((0, fds, _)) => {
                        drop(fds);
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "engine control socket disconnected mid-body",
                        ));
                    }
                    Ok((n, fds, ctrunc)) => {
                        if !fds.is_empty() || ctrunc {
                            drop(fds);
                            self.reset();
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "unexpected file descriptors attached to control body",
                            ));
                        }
                        *filled += n;
                        if *filled == buf.len() {
                            let hdr = *header;
                            let body = std::mem::take(buf);
                            if hdr.fd_count == 0 {
                                self.reset();
                                return Ok(Some(RawControlFrame {
                                    header: hdr,
                                    body,
                                    fds: Vec::new(),
                                }));
                            }
                            self.phase = ReadPhase::FdMarker { header: hdr, body };
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                },
                ReadPhase::FdMarker { header, body } => {
                    let mut mark = [0u8; 1];
                    match recvmsg_cloexec(sock, &mut mark) {
                        Ok((0, fds, _)) => {
                            drop(fds);
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "engine control socket disconnected before FD marker",
                            ));
                        }
                        Ok((n, fds, ctrunc)) => {
                            let hdr = *header;
                            let body = std::mem::take(body);
                            self.reset();
                            if ctrunc {
                                drop(fds);
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "SCM_RIGHTS descriptor list truncated (MSG_CTRUNC)",
                                ));
                            }
                            if n != 1 || mark != [CTRL_FD_MARKER] {
                                drop(fds);
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("invalid SCM_RIGHTS marker byte {:#x}", mark[0]),
                                ));
                            }
                            if fds.len() != hdr.fd_count as usize {
                                let got = fds.len();
                                drop(fds);
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!(
                                        "control frame FD count mismatch: header declared {}, received {got}",
                                        hdr.fd_count
                                    ),
                                ));
                            }
                            return Ok(Some(RawControlFrame {
                                header: hdr,
                                body,
                                fds,
                            }));
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
            }
        }
    }

    /// Reads one complete frame until `end`, deserializing its UTF-8 JSON body.
    pub fn recv_frame<T: DeserializeOwned>(
        &mut self,
        sock: &UnixStream,
        end: Instant,
    ) -> io::Result<(u64, T, Vec<OwnedFd>)> {
        loop {
            if let Some(raw) = self.try_read_frame(sock)? {
                crate::elastic::preflight(&raw.body, &self.cut_ids)?;
                let msg = serde_json::from_slice(&raw.body).map_err(|e| {
                    // raw.fds drops here, closing all descriptors cleanly!
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid control JSON: {e}"),
                    )
                })?;
                return Ok((raw.header.rpc_id, msg, raw.fds));
            }
            wait_poll(sock.as_raw_fd(), libc::POLLIN, end)?;
        }
    }
}

/// Client-side control RPC correlator supporting:
/// - serialized state-transition / mapping mutations,
/// - independently correlated read-only probes,
/// - bounded tombstone tracking (`CTRL_MAX_TOMBSTONES`) for timed-out probes,
/// - session closure on unknown replies, framing errors, mutation timeouts, or tombstone exhaustion.
pub struct ControlMux<R> {
    next_rpc_id: u64,
    fenced: bool,
    reader: ControlReader,
    active_mutation: Option<u64>,
    pending_probes: HashMap<u64, ()>,
    tombstones: VecDeque<u64>,
    ready: HashMap<u64, (R, Vec<OwnedFd>)>,
}

#[derive(Debug)]
pub enum MuxError {
    /// Read-only probe timed out cleanly and left a tombstone; session remains alive.
    ProbeTimedOut { rpc_id: u64 },
    /// Session-fatal control fault (unknown rpc_id, framing error, mutation timeout,
    /// tombstone exhaustion, EOF, or partial-frame timeout). Caller must close/fence session.
    SessionFatal(io::Error),
}

impl<R: DeserializeOwned> Default for ControlMux<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: DeserializeOwned> ControlMux<R> {
    pub fn new() -> Self {
        Self {
            next_rpc_id: 1,
            fenced: false,
            reader: ControlReader::new(KIND_REPLY),
            active_mutation: None,
            pending_probes: HashMap::new(),
            tombstones: VecDeque::new(),
            ready: HashMap::new(),
        }
    }

    pub(crate) fn bind_cuts(&mut self, registry: &crate::ExtensionRegistry) {
        self.reader.bind_cuts(registry);
    }

    pub(crate) fn partial_reply(&self) -> bool {
        self.reader.is_mid_frame()
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstones.len()
    }

    pub(crate) fn fence(&mut self) {
        self.fenced = true;
        self.ready.clear();
        self.pending_probes.clear();
        self.tombstones.clear();
        self.active_mutation = None;
        self.reader.reset();
    }

    fn fatal(&mut self, error: io::Error) -> MuxError {
        self.fence();
        MuxError::SessionFatal(error)
    }

    fn ensure_open(&self) -> io::Result<()> {
        if self.fenced {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "control session fenced",
            ));
        }
        Ok(())
    }

    pub fn alloc_rpc_id(&mut self) -> io::Result<u64> {
        self.ensure_open()?;
        let id = self.next_rpc_id;
        self.next_rpc_id = self
            .next_rpc_id
            .checked_add(1)
            .ok_or_else(|| io::Error::other("control rpc_id counter exhausted"))?;
        Ok(id)
    }

    /// The owner loop can publish a small FD-free mutation in one nonblocking
    /// write. A short write leaves an ambiguous frame and requires a fence.
    pub(crate) fn try_send_mutation<T: Serialize>(
        &mut self,
        sock: &UnixStream,
        msg: &T,
    ) -> Result<u64, MuxError> {
        self.try_send_mutation_fds(sock, msg, &[])
    }

    /// Publish the frame and its SCM_RIGHTS marker before yielding the mutation
    /// lane. A partial write at either boundary invalidates the session.
    pub(crate) fn try_send_mutation_fds<T: Serialize>(
        &mut self,
        mut sock: &UnixStream,
        msg: &T,
        fds: &[RawFd],
    ) -> Result<u64, MuxError> {
        if self.active_mutation.is_some() || fds.len() > CTRL_MAX_FDS as usize {
            return Err(self.fatal(io::Error::other("invalid mutation or descriptor count")));
        }
        let rpc_id = self.alloc_rpc_id().map_err(|e| self.fatal(e))?;
        let body = serde_json::to_vec(msg).map_err(|e| self.fatal(io::Error::other(e)))?;
        if body.len() > CTRL_MAX_BODY_BYTES {
            return Err(self.fatal(io::Error::other("oversized mutation")));
        }
        let hdr = ControlHeader {
            body_len: body.len() as u32,
            kind: KIND_REQUEST,
            flags: 0,
            rpc_id,
            fd_count: fds.len() as u16,
        }
        .encode();
        let frame = [io::IoSlice::new(&hdr), io::IoSlice::new(&body)];
        if sock.write_vectored(&frame).map_err(|e| self.fatal(e))? != hdr.len() + body.len() {
            return Err(self.fatal(io::Error::other("short mutation write")));
        }
        if !fds.is_empty() {
            fdpass::send_fds(sock, &[CTRL_FD_MARKER], fds).map_err(|e| self.fatal(e))?;
        }
        self.active_mutation = Some(rpc_id);
        Ok(rpc_id)
    }

    /// Sends a request (`read_only = true` for independent probes, `false` for serialized mutations).
    pub fn send_request<T: Serialize>(
        &mut self,
        sock: &UnixStream,
        msg: &T,
        fds: &[RawFd],
        read_only: bool,
        end: Instant,
    ) -> Result<u64, MuxError> {
        if !read_only && self.active_mutation.is_some() {
            return Err(self.fatal(io::Error::new(
                io::ErrorKind::InvalidInput,
                "concurrent mutating control RPC is prohibited",
            )));
        }
        let rpc_id = self.alloc_rpc_id().map_err(|e| self.fatal(e))?;
        send_frame(sock, KIND_REQUEST, rpc_id, msg, fds, end).map_err(|e| self.fatal(e))?;
        if read_only {
            self.pending_probes.insert(rpc_id, ());
        } else {
            self.active_mutation = Some(rpc_id);
        }
        Ok(rpc_id)
    }

    /// Reads at most one currently readable frame into internal correlation buffers.
    /// Returns `Ok(true)` if a frame was read (including tombstones), `Ok(false)` on `WouldBlock`.
    fn read_one_frame(&mut self, sock: &UnixStream) -> Result<bool, MuxError> {
        self.ensure_open().map_err(MuxError::SessionFatal)?;
        match self.reader.try_read_frame(sock) {
            Ok(Some(raw)) => {
                let rpc_id = raw.header.rpc_id;
                if let Some(pos) = self.tombstones.iter().position(|&id| id == rpc_id) {
                    self.tombstones.remove(pos);
                    drop(raw);
                    return Ok(true);
                }
                let is_known = self.active_mutation == Some(rpc_id)
                    || self.pending_probes.contains_key(&rpc_id);
                if !is_known || self.ready.contains_key(&rpc_id) {
                    drop(raw);
                    return Err(self.fatal(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "received control reply for unknown rpc_id {rpc_id} or duplicate reply"
                        ),
                    )));
                }
                crate::elastic::preflight(&raw.body, &self.reader.cut_ids)
                    .map_err(|e| self.fatal(e))?;
                let msg: R = serde_json::from_slice(&raw.body).map_err(|e| {
                    self.fatal(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid control reply JSON: {e}"),
                    ))
                })?;
                self.ready.insert(rpc_id, (msg, raw.fds));
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(e) => Err(self.fatal(e)),
        }
    }

    /// Non-blocking drain of all currently readable replies into internal correlation buffers.
    /// Consumes tombstoned replies (closing any attached FDs) and fails fatally on unknown rpc_ids.
    pub fn pump_readable(&mut self, sock: &UnixStream) -> Result<(), MuxError> {
        while self.read_one_frame(sock)? {}
        Ok(())
    }

    /// Accept late probe replies while a draining shutdown releases event space.
    pub(crate) fn try_mutation_reply(
        &mut self,
        sock: &UnixStream,
        rpc_id: u64,
    ) -> Result<Option<(R, Vec<OwnedFd>)>, MuxError> {
        while !self.ready.contains_key(&rpc_id) && self.read_one_frame(sock)? {}
        let reply = self.ready.remove(&rpc_id);
        if reply.is_some() {
            self.active_mutation = None;
        }
        Ok(reply)
    }

    /// Waits for the reply matching `rpc_id` until `end`.
    pub fn wait_reply(
        &mut self,
        sock: &UnixStream,
        rpc_id: u64,
        read_only: bool,
        end: Instant,
    ) -> Result<(R, Vec<OwnedFd>), MuxError> {
        loop {
            if let Some(pair) = self.ready.remove(&rpc_id) {
                if read_only {
                    self.pending_probes.remove(&rpc_id);
                } else if self.active_mutation == Some(rpc_id) {
                    self.active_mutation = None;
                }
                return Ok(pair);
            }
            if self.read_one_frame(sock)? {
                continue;
            }
            if let Err(e) = wait_poll(sock.as_raw_fd(), libc::POLLIN, end) {
                if e.kind() == io::ErrorKind::TimedOut {
                    if self.reader.is_mid_frame() {
                        return Err(self.fatal(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "partial control frame timed out",
                        )));
                    }
                    if !read_only {
                        self.active_mutation = None;
                        return Err(self.fatal(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!(
                                "mutating control RPC (rpc_id={rpc_id}) timed out (indeterminate mutation)"
                            ),
                        )));
                    }
                    // Read-only probe timeout -> record bounded tombstone.
                    self.pending_probes.remove(&rpc_id);
                    if self.tombstones.len() >= CTRL_MAX_TOMBSTONES {
                        return Err(self.fatal(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "control probe tombstone capacity exhausted",
                        )));
                    }
                    self.tombstones.push_back(rpc_id);
                    return Err(MuxError::ProbeTimedOut { rpc_id });
                }
                return Err(self.fatal(e));
            }
        }
    }
}

/// Non-blocking check whether the peer has closed the control Unix socket.
pub(crate) fn peer_closed(sock: &UnixStream) -> io::Result<bool> {
    let mut byte = 0u8;
    loop {
        // SAFETY: valid 1-byte destination with MSG_PEEK | MSG_DONTWAIT.
        let n = unsafe {
            libc::recv(
                sock.as_raw_fd(),
                (&raw mut byte).cast(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if n == 0 {
            return Ok(true);
        }
        if n > 0 {
            return Ok(false);
        }
        let err = io::Error::last_os_error();
        match err.kind() {
            io::ErrorKind::WouldBlock => return Ok(false),
            io::ErrorKind::Interrupted => {}
            _ => return Err(err),
        }
    }
}

#[cfg(test)]
mod mutation_tests {
    use super::*;

    fn assert_rights_closed(observer: &mut UnixStream) {
        use std::io::Read;
        // Concurrent child launches can hold inherited CLOEXEC descriptors
        // between fork and exec. Require EOF while the reader is still alive.
        observer.set_nonblocking(false).unwrap();
        observer
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        assert_eq!(observer.read(&mut [0]).unwrap(), 0);
    }

    #[test]
    fn fatal_reply_releases_buffered_rights_before_mux_drop() {
        use std::io::Read;
        let (client, server) = UnixStream::pair().unwrap();
        client.set_nonblocking(true).unwrap();
        let (sent, mut observer) = UnixStream::pair().unwrap();
        observer.set_nonblocking(true).unwrap();
        let mut mux = ControlMux::<u64>::new();
        let end = Instant::now() + Duration::from_secs(2);
        let id = mux.send_request(&client, &1, &[], true, end).unwrap();
        send_frame(&server, KIND_REPLY, id, &2, &[sent.as_raw_fd()], end).unwrap();
        drop(sent);
        mux.pump_readable(&client).unwrap();
        assert_eq!(
            observer.read(&mut [0]).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        send_frame(&server, KIND_REPLY, id, &3, &[], end).unwrap();
        assert!(matches!(
            mux.pump_readable(&client),
            Err(MuxError::SessionFatal(_))
        ));
        assert_rights_closed(&mut observer);
        assert!(mux.wait_reply(&client, id, true, end).is_err());
        assert!(mux.send_request(&client, &4, &[], true, end).is_err());
    }

    #[test]
    fn rejected_rights_close_every_received_copy() {
        for (marker, count) in [
            (CTRL_FD_MARKER ^ 1, 1),
            (CTRL_FD_MARKER, 2),
            (CTRL_FD_MARKER, CTRL_MAX_FDS as usize + 32),
        ] {
            let (mut tx, rx) = UnixStream::pair().unwrap();
            let (sent, mut observer) = UnixStream::pair().unwrap();
            let header = ControlHeader {
                body_len: 0,
                kind: KIND_REPLY,
                flags: 0,
                rpc_id: 1,
                fd_count: 1,
            };
            tx.write_all(&header.encode()).unwrap();
            fdpass::send_fds(&tx, &[marker], &vec![sent.as_raw_fd(); count]).unwrap();
            drop(sent);
            let mut reader = ControlReader::new(KIND_REPLY);
            let error = reader.try_read_frame(&rx).err().unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert_rights_closed(&mut observer);
        }
    }

    #[test]
    fn pending_fd_mutation_yields_to_the_owner_until_reply() {
        let (client, server) = UnixStream::pair().unwrap();
        client.set_nonblocking(true).unwrap();
        server.set_nonblocking(true).unwrap();
        let mut mux = ControlMux::<u64>::new();
        let (sent, mut observer) = UnixStream::pair().unwrap();
        let id = mux
            .try_send_mutation_fds(&client, &42, &[sent.as_raw_fd()])
            .unwrap();
        drop(sent);
        let mut reader = ControlReader::new(KIND_REQUEST);
        let request = reader.try_read_frame(&server).unwrap().unwrap();
        assert_eq!(request.header.rpc_id, id);
        assert_eq!(request.fds.len(), 1);
        assert_eq!(request.body, b"42");
        assert!(mux.try_mutation_reply(&client, id).unwrap().is_none());
        drop(request);
        assert_rights_closed(&mut observer);
        send_frame(
            &server,
            KIND_REPLY,
            id,
            &7,
            &[],
            Instant::now() + Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(mux.try_mutation_reply(&client, id).unwrap().unwrap().0, 7);
        assert!(mux.try_send_mutation(&client, &8).is_ok());
    }

    #[test]
    fn full_control_socket_fails_publication_without_waiting_for_the_peer() {
        let (mut sock, _peer) = UnixStream::pair().unwrap();
        sock.set_nonblocking(true).unwrap();
        let mut mux = ControlMux::<serde_json::Value>::new();
        loop {
            match sock.write(&[0; 4096]) {
                Ok(n) => assert!(n > 0),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => panic!("{e}"),
            }
        }
        assert!(matches!(
            mux.try_send_mutation(&sock, &serde_json::json!({"profile": {}})),
            Err(MuxError::SessionFatal(e)) if e.kind() == io::ErrorKind::WouldBlock
        ));
    }
}
