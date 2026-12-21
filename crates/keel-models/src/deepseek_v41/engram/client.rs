//! Master-side client for talking to the node-wide `keel-engram-host` service.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::Path;

use keel_engine_protocol::BufferId;

use super::protocol::{
    ENGRAM_PROTOCOL_VERSION, EngramCapabilities, EngramControlReply, EngramControlRequest,
    ExportedLayerDesc, KIND_CTRL_REP, KIND_CTRL_REQ, KIND_LOOKUP_REP, LookupReply, LookupRequest,
    TableExportLayout, decode_lookup_rep, encode_lookup_frame, recv_frame, send_frame,
    try_read_nonblocking,
};
use super::{EngramRowFormat, StepEngramRef};

/// Handle representing an in-flight asynchronous Engram lookup submitted over the UDS pipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingLookup {
    pub ticket: u64,
    pub buf_id: BufferId,
    pub format: EngramRowFormat,
    pub num_tokens: u32,
    pub rows_offset: u64,
    pub mask_offset: u64,
}

/// Low-latency pipelined client connected to a shared `keel-engram-host` process.
pub struct EngramHostClient {
    stream: UnixStream,
    capabilities: EngramCapabilities,
    next_ticket: u64,
    tx_buf: Vec<u8>,
    tx_sent: usize,
    expected_reply: u64,
    rx_buf: Vec<u8>,
    ready_replies: VecDeque<LookupReply>,
    in_flight_lookups: usize,
}

impl EngramHostClient {
    pub fn connect(uds_path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_stream(UnixStream::connect(uds_path)?)
    }

    fn from_stream(stream: UnixStream) -> io::Result<Self> {
        let req = EngramControlRequest::Hello {
            protocol_version: ENGRAM_PROTOCOL_VERSION,
        };
        let body =
            serde_json::to_vec(&req).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        send_frame(&stream, KIND_CTRL_REQ, &body, &[])?;
        let (kind, rep_body, _) = recv_frame(&stream)?;
        if kind != KIND_CTRL_REP {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected frame kind during engram Hello",
            ));
        }
        let reply: EngramControlReply = serde_json::from_slice(&rep_body)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        match reply {
            EngramControlReply::Welcome { capabilities }
                if capabilities.protocol_version != ENGRAM_PROTOCOL_VERSION =>
            {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Engram version mismatch",
                ))
            }
            EngramControlReply::Welcome { capabilities } => Ok(Self {
                stream,
                capabilities,
                next_ticket: 1,
                tx_buf: Vec::with_capacity(4096),
                tx_sent: 0,
                expected_reply: 1,
                rx_buf: Vec::with_capacity(1024),
                ready_replies: VecDeque::new(),
                in_flight_lookups: 0,
            }),
            EngramControlReply::Error { code, message } => Err(io::Error::other(format!(
                "engram host rejected Hello ({code}): {message}"
            ))),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected Hello reply: {other:?}"),
            )),
        }
    }

    pub fn capabilities(&self) -> &EngramCapabilities {
        &self.capabilities
    }

    /// Underlying Unix socket fd suitable for `epoll` registration.
    pub fn as_raw_fd(&self) -> RawFd {
        self.stream.as_raw_fd()
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.stream.as_fd()
    }

    pub fn in_flight_lookups(&self) -> usize {
        self.in_flight_lookups
    }

    fn require_idle(&self) -> io::Result<()> {
        if self.in_flight_lookups != 0 || !self.ready_replies.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "drain pending Engram lookups first",
            ));
        }
        Ok(())
    }

    /// While true, drive partial writes by calling try_recv_lookup on socket
    /// writability as well as readability, or use recv_next_lookup_reply.
    pub fn write_pending(&self) -> bool {
        !self.tx_buf.is_empty()
    }

    fn flush_lookup(&mut self) -> io::Result<()> {
        while self.tx_sent < self.tx_buf.len() {
            let bytes = &self.tx_buf[self.tx_sent..];
            // SAFETY: the socket and the unsent suffix remain live for this syscall.
            let n = unsafe {
                libc::send(
                    self.as_raw_fd(),
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                match err.kind() {
                    io::ErrorKind::Interrupted => continue,
                    io::ErrorKind::WouldBlock => return Ok(()),
                    _ => return Err(err),
                }
            }
            if n == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            self.tx_sent += n as usize;
        }
        self.tx_buf.clear();
        self.tx_sent = 0;
        Ok(())
    }

    fn accept_reply(&mut self, reply: &LookupReply) -> io::Result<()> {
        if self.in_flight_lookups == 0 || reply.ticket != self.expected_reply {
            let _ = self.stream.shutdown(std::net::Shutdown::Both);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "out-of-order Engram reply",
            ));
        }
        self.expected_reply = self.expected_reply.wrapping_add(1).max(1);
        self.in_flight_lookups -= 1;
        Ok(())
    }

    /// Shares a sealed Master-owned `EngramStaging` `memfd` (read-write) with the Host Engine.
    pub fn attach_staging(
        &mut self,
        buf_id: BufferId,
        byte_len: u64,
        fd: BorrowedFd<'_>,
    ) -> io::Result<()> {
        self.attach_staging_with_stride(buf_id, byte_len, None, fd)
    }

    /// Shares a sealed ring-slotted `EngramStaging` `memfd` with an explicit per-slot byte stride
    /// so the Host Engine enforces strict single-slot write isolation on every lookup.
    pub fn attach_staging_with_stride(
        &mut self,
        buf_id: BufferId,
        byte_len: u64,
        slot_stride: Option<u64>,
        fd: BorrowedFd<'_>,
    ) -> io::Result<()> {
        self.require_idle()?;
        let req = EngramControlRequest::AttachStaging {
            buf_id,
            byte_len,
            slot_stride,
        };
        let body =
            serde_json::to_vec(&req).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        send_frame(&self.stream, KIND_CTRL_REQ, &body, &[fd.as_raw_fd()])?;
        let (kind, rep_body, _) = recv_frame(&self.stream)?;
        if kind != KIND_CTRL_REP {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected frame kind for AttachStaging",
            ));
        }
        match serde_json::from_slice::<EngramControlReply>(&rep_body)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        {
            EngramControlReply::StagingAttached { buf_id: ack } if ack == buf_id => Ok(()),
            EngramControlReply::Error { code, message } => Err(io::Error::other(format!(
                "AttachStaging error ({code}): {message}"
            ))),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected AttachStaging reply: {other:?}"),
            )),
        }
    }

    pub fn detach_staging(&mut self, buf_id: BufferId) -> io::Result<()> {
        self.require_idle()?;
        let req = EngramControlRequest::DetachStaging { buf_id };
        let body =
            serde_json::to_vec(&req).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        send_frame(&self.stream, KIND_CTRL_REQ, &body, &[])?;
        let (_, rep_body, _) = recv_frame(&self.stream)?;
        match serde_json::from_slice::<EngramControlReply>(&rep_body)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        {
            EngramControlReply::StagingDetached { buf_id: ack } if ack == buf_id => Ok(()),
            EngramControlReply::Error { code, message } => Err(io::Error::other(format!(
                "DetachStaging error ({code}): {message}"
            ))),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected DetachStaging reply: {other:?}"),
            )),
        }
    }

    /// Requests read-only sealed shared-memory handles for all Engram layers in the given layout
    /// (e.g. `TableExportLayout::Record272` for the packed 272-byte row layout).
    pub fn export_tables(
        &mut self,
        layout: TableExportLayout,
    ) -> io::Result<Vec<(ExportedLayerDesc, OwnedFd)>> {
        self.require_idle()?;
        let req = EngramControlRequest::ExportTables { layout };
        let body =
            serde_json::to_vec(&req).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        send_frame(&self.stream, KIND_CTRL_REQ, &body, &[])?;
        let (kind, rep_body, fds) = recv_frame(&self.stream)?;
        if kind != KIND_CTRL_REP {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected frame kind for ExportTables",
            ));
        }
        match serde_json::from_slice::<EngramControlReply>(&rep_body)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        {
            EngramControlReply::TablesExported { layers, .. } => {
                self.validate_tables(&layers, &fds)?;
                Ok(layers.into_iter().zip(fds).collect())
            }
            EngramControlReply::Error { code, message } => Err(io::Error::other(format!(
                "ExportTables error ({code}): {message}"
            ))),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected ExportTables reply: {other:?}"),
            )),
        }
    }

    pub(super) fn validate_tables(
        &self,
        layers: &[ExportedLayerDesc],
        fds: &[OwnedFd],
    ) -> io::Result<()> {
        use super::table::{
            ENGRAM_PAGE_BYTES, ENGRAM_RECORD272_BYTES, ENGRAM_RECORDS_PER_PAGE, RECORD272_RO_SEALS,
        };
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Engram Record272 export",
            )
        };
        let caps = &self.capabilities;
        if layers.is_empty()
            || caps.head_dim != 256
            || layers.len() != caps.layer_ids.len()
            || layers.len() != fds.len()
        {
            return Err(invalid());
        }
        let mut total = 0u64;
        for ((layer, fd), &id) in layers.iter().zip(fds).zip(&caps.layer_ids) {
            let expected = layer
                .num_embeddings
                .div_ceil(ENGRAM_RECORDS_PER_PAGE as u64)
                .checked_mul(ENGRAM_PAGE_BYTES as u64);
            // SAFETY: F_GET_SEALS only queries the live received descriptor.
            let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
            if layer.layer_id != id
                || layer.head_dim != caps.head_dim
                || layer.scale_cols != 8
                || usize::from(layer.record_bytes) != ENGRAM_RECORD272_BYTES
                || usize::from(layer.records_per_page) != ENGRAM_RECORDS_PER_PAGE
                || layer.byte_len == 0
                || expected != Some(layer.byte_len)
                || seals < 0
                || seals & RECORD272_RO_SEALS != RECORD272_RO_SEALS
                || std::fs::File::from(fd.try_clone()?).metadata()?.len() != layer.byte_len
            {
                return Err(invalid());
            }
            total = total.checked_add(layer.byte_len).ok_or_else(invalid)?;
        }
        if total != caps.total_table_bytes {
            return Err(invalid());
        }
        Ok(())
    }

    /// Submits an asynchronous CPU Engram lookup into `buf_id[rows_offset..]` and
    /// `buf_id[mask_offset..]` without blocking for the reply, enabling Prefill chunk prefetch.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_lookup(
        &mut self,
        buf_id: BufferId,
        format: EngramRowFormat,
        rows_offset: u64,
        mask_offset: u64,
        query_starts: Vec<u32>,
        positions: Vec<u64>,
        lookback_tokens: Vec<i32>,
        tokens: Vec<u32>,
    ) -> io::Result<PendingLookup> {
        if self.write_pending() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "Engram socket is full",
            ));
        }
        let ticket = self.next_ticket;
        let num_tokens = tokens.len() as u32;
        let req = LookupRequest {
            ticket,
            buf_id,
            format,
            rows_offset,
            mask_offset,
            query_starts,
            positions,
            lookback_tokens,
            tokens,
        };
        encode_lookup_frame(&req, &mut self.tx_buf)?;
        if let Err(error) = self.flush_lookup() {
            self.tx_buf.clear();
            self.tx_sent = 0;
            let _ = self.stream.shutdown(std::net::Shutdown::Both);
            return Err(error);
        }
        self.next_ticket = self.next_ticket.wrapping_add(1).max(1);
        self.in_flight_lookups += 1;
        Ok(PendingLookup {
            ticket,
            buf_id,
            format,
            num_tokens,
            rows_offset,
            mask_offset,
        })
    }

    /// Non-blocking drain of one completed `LookupReply` from the UDS socket, if ready.
    pub fn try_recv_lookup(&mut self) -> io::Result<Option<LookupReply>> {
        if self.write_pending() {
            self.flush_lookup()?;
        }
        if let Some(rep) = self.ready_replies.pop_front() {
            return Ok(Some(rep));
        }
        try_read_nonblocking(&self.stream, &mut self.rx_buf)?;
        self.parse_buffered_lookup_replies()?;
        Ok(self.ready_replies.pop_front())
    }

    /// Blocks until the next `LookupReply` arrives in FIFO order.
    pub fn recv_next_lookup_reply(&mut self) -> io::Result<LookupReply> {
        if let Some(rep) = self.ready_replies.pop_front() {
            return Ok(rep);
        }
        if self.in_flight_lookups == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "no pending lookup",
            ));
        }
        // Earlier replies may be holding up the peer's read loop.
        if self.in_flight_lookups == 1 && self.write_pending() {
            self.stream.write_all(&self.tx_buf[self.tx_sent..])?;
            self.tx_buf.clear();
            self.tx_sent = 0;
        }
        if self.rx_buf.is_empty() {
            let (kind, rep_body, _) = recv_frame(&self.stream)?;
            if kind != KIND_LOOKUP_REP {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected frame kind for Lookup",
                ));
            }
            let rep = decode_lookup_rep(&rep_body)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            self.accept_reply(&rep)?;
            return Ok(rep);
        }
        loop {
            self.parse_buffered_lookup_replies()?;
            if let Some(rep) = self.ready_replies.pop_front() {
                return Ok(rep);
            }
            let mut tmp = [0u8; 4096];
            // SAFETY: valid socket fd and live stack slice.
            let n = unsafe {
                libc::recv(
                    self.stream.as_raw_fd(),
                    tmp.as_mut_ptr().cast(),
                    tmp.len(),
                    0,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "engram peer disconnected",
                ));
            }
            self.rx_buf.extend_from_slice(&tmp[..n as usize]);
        }
    }

    /// Converts a completed `LookupReply` matching `pending` into a ready `StepEngramRef`.
    pub fn finish_lookup(
        &self,
        pending: PendingLookup,
        rep: LookupReply,
    ) -> io::Result<StepEngramRef> {
        if rep.ticket != pending.ticket || rep.status != 0 {
            return Err(io::Error::other(format!(
                "engram lookup failed (ticket={}, expected={}, status={})",
                rep.ticket, pending.ticket, rep.status
            )));
        }
        let reference = StepEngramRef {
            format: pending.format,
            buf_id: pending.buf_id.0,
            num_layers: u16::try_from(self.capabilities.layer_ids.len()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "too many Engram layers")
            })?,
            n_hash_cols: self.capabilities.n_hash_cols,
            head_dim: self.capabilities.head_dim,
            num_tokens: pending.num_tokens,
            rows_offset: pending.rows_offset,
            rows_byte_len: rep.rows_byte_len,
            mask_offset: pending.mask_offset,
            mask_byte_len: rep.mask_byte_len,
        };
        reference
            .validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(reference)
    }

    /// Requests a parallel CPU Engram lookup directly into `buf_id[rows_offset..]` and
    /// `buf_id[mask_offset..]`, returning the ready-to-attach `StepEngramRef` header.
    #[allow(clippy::too_many_arguments)]
    pub fn lookup_into_staging(
        &mut self,
        buf_id: BufferId,
        format: EngramRowFormat,
        rows_offset: u64,
        mask_offset: u64,
        query_starts: Vec<u32>,
        positions: Vec<u64>,
        lookback_tokens: Vec<i32>,
        tokens: Vec<u32>,
    ) -> io::Result<StepEngramRef> {
        self.require_idle()?;
        let pending = self.submit_lookup(
            buf_id,
            format,
            rows_offset,
            mask_offset,
            query_starts,
            positions,
            lookback_tokens,
            tokens,
        )?;
        let rep = self.recv_next_lookup_reply()?;
        self.finish_lookup(pending, rep)
    }

    fn parse_buffered_lookup_replies(&mut self) -> io::Result<()> {
        let mut consumed = 0usize;
        while self.rx_buf.len() - consumed >= 8 {
            let hdr = &self.rx_buf[consumed..consumed + 8];
            let len = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
            let kind = u16::from_le_bytes(hdr[4..6].try_into().unwrap());
            if len != 28 || kind != KIND_LOOKUP_REP || hdr[6..8] != [0, 0] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected frame kind while draining pipelined LookupReply",
                ));
            }
            let total = 8 + len;
            if self.rx_buf.len() - consumed < total {
                break;
            }
            let rep = decode_lookup_rep(&self.rx_buf[consumed + 8..consumed + total])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            self.accept_reply(&rep)?;
            self.ready_replies.push_back(rep);
            consumed += total;
        }
        if consumed > 0 {
            self.rx_buf.drain(..consumed);
        }
        Ok(())
    }

    pub fn shutdown(self) -> io::Result<()> {
        if self.in_flight_lookups != 0 {
            return self.stream.shutdown(std::net::Shutdown::Both);
        }
        let body = serde_json::to_vec(&EngramControlRequest::Shutdown)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let _ = send_frame(&self.stream, KIND_CTRL_REQ, &body, &[]);
        let _ = recv_frame(&self.stream);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::protocol::{KIND_LOOKUP_REQ, decode_lookup_req, encode_lookup_rep};
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn a_partial_lookup_resumes_once_after_the_server_starts_reading() {
        let (master, peer) = UnixStream::pair().unwrap();
        let limit = Duration::from_secs(5);
        master.set_write_timeout(Some(limit)).unwrap();
        peer.set_read_timeout(Some(limit)).unwrap();
        let size = 4096i32;
        // SAFETY: the option points to a live i32 on a connected socket.
        assert_eq!(
            unsafe {
                libc::setsockopt(
                    master.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_SNDBUF,
                    (&raw const size).cast(),
                    std::mem::size_of_val(&size) as _,
                )
            },
            0
        );
        let (resume, wait) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let _hello = recv_frame(&peer).unwrap();
            let reply = EngramControlReply::Welcome {
                capabilities: EngramCapabilities {
                    checkpoint_id: None,
                    protocol_version: ENGRAM_PROTOCOL_VERSION,
                    layer_ids: vec![1],
                    n_hash_cols: 1,
                    head_dim: 64,
                    max_ngram_size: 2,
                    lookback_depth: 1,
                    total_table_bytes: 0,
                    meta_path: None,
                },
            };
            send_frame(
                &peer,
                KIND_CTRL_REP,
                &serde_json::to_vec(&reply).unwrap(),
                &[],
            )
            .unwrap();
            wait.recv_timeout(limit).unwrap();
            let (kind, frame, _) = recv_frame(&peer).unwrap();
            assert_eq!(kind, KIND_LOOKUP_REQ);
            let req = decode_lookup_req(&frame).unwrap();
            assert_eq!(req.tokens, vec![42; 65536]);
            let reply = LookupReply {
                ticket: req.ticket,
                rows_byte_len: 0,
                mask_byte_len: 0,
                status: 0,
            };
            send_frame(&peer, KIND_LOOKUP_REP, &encode_lookup_rep(&reply), &[]).unwrap();
        });
        let mut client = EngramHostClient::from_stream(master).unwrap();
        let pending = client
            .submit_lookup(
                BufferId(1),
                EngramRowFormat::Bf16,
                0,
                0,
                vec![0, 65536],
                vec![0; 65536],
                vec![-1],
                vec![42; 65536],
            )
            .unwrap();
        assert!(client.write_pending());
        assert!(client.try_recv_lookup().unwrap().is_none());
        resume.send(()).unwrap();
        let deadline = Instant::now() + limit;
        loop {
            if let Some(reply) = client.try_recv_lookup().unwrap() {
                assert_eq!(reply.ticket, pending.ticket);
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(!client.write_pending());
        assert_eq!(client.in_flight_lookups(), 0);
        server.join().unwrap();
    }
}
