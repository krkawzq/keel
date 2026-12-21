//! UDS framing and wire protocol for `keel-engram-host`.
//!
//! Frame header (8 bytes little-endian): `[len: u32][kind: u16][flags: u16]`.
//! - `KIND_CTRL_REQ (1)` / `KIND_CTRL_REP (2)`: UTF-8 JSON (+ optional `SCM_RIGHTS` fd when `FLAG_FDS` is set).
//! - `KIND_LOOKUP_REQ (3)` / `KIND_LOOKUP_REP (4)`: Compact little-endian binary hot path.

use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;

use keel_engine_protocol::BufferId;
use serde::{Deserialize, Serialize};

use super::EngramRowFormat;

pub const ENGRAM_PROTOCOL_VERSION: u32 = 1;
pub const KIND_CTRL_REQ: u16 = 1;
pub const KIND_CTRL_REP: u16 = 2;
pub const KIND_LOOKUP_REQ: u16 = 3;
pub const KIND_LOOKUP_REP: u16 = 4;

const FLAG_FDS: u16 = 1;
const FD_MARKER: u8 = 0x66;
const MAX_FRAME: usize = 16 << 20;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngramCapabilities {
    /// Fingerprint of the associated model checkpoint. Synthetic tables lack a source.
    #[serde(default)]
    pub checkpoint_id: Option<[u8; 32]>,
    pub protocol_version: u32,
    pub layer_ids: Vec<u32>,
    pub n_hash_cols: u16,
    pub head_dim: u16,
    pub max_ngram_size: u16,
    pub lookback_depth: u16,
    pub total_table_bytes: u64,
    /// Optional path to the host's `engram_meta.json` config so local workers can
    /// auto-attach read-only `Record272` SHM tables without manual env wiring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_path: Option<String>,
}

/// Shared-memory read-only table export layout for Phase 2 GPU zero-copy access.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TableExportLayout {
    Record272,
}

/// Metadata for one exported read-only sealed shared-memory Engram layer table.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExportedLayerDesc {
    pub layer_id: u32,
    pub num_embeddings: u64,
    pub head_dim: u16,
    pub scale_cols: u16,
    pub record_bytes: u16,
    pub records_per_page: u16,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum EngramControlRequest {
    Hello {
        protocol_version: u32,
    },
    AttachStaging {
        buf_id: BufferId,
        byte_len: u64,
        #[serde(default)]
        slot_stride: Option<u64>,
    },
    DetachStaging {
        buf_id: BufferId,
    },
    ExportTables {
        layout: TableExportLayout,
    },
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EngramControlReply {
    Welcome {
        capabilities: EngramCapabilities,
    },
    StagingAttached {
        buf_id: BufferId,
    },
    StagingDetached {
        buf_id: BufferId,
    },
    TablesExported {
        layout: TableExportLayout,
        layers: Vec<ExportedLayerDesc>,
    },
    ShutdownAck,
    Error {
        code: String,
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupRequest {
    pub ticket: u64,
    pub buf_id: BufferId,
    pub format: EngramRowFormat,
    pub rows_offset: u64,
    pub mask_offset: u64,
    pub query_starts: Vec<u32>,
    pub positions: Vec<u64>,
    pub lookback_tokens: Vec<i32>,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupReply {
    pub ticket: u64,
    pub rows_byte_len: u64,
    pub mask_byte_len: u64,
    pub status: u32, // 0 = ok, non-zero = error code
}

pub fn encode_lookup_req(req: &LookupRequest) -> Vec<u8> {
    let mut out = Vec::new();
    encode_lookup_req_into(req, &mut out);
    out
}

pub fn encode_lookup_req_into(req: &LookupRequest, out: &mut Vec<u8>) {
    out.clear();
    append_lookup_req(req, out);
}

pub(super) fn encode_lookup_frame(req: &LookupRequest, out: &mut Vec<u8>) -> io::Result<()> {
    out.clear();
    out.extend_from_slice(&[0; 8]);
    append_lookup_req(req, out);
    let len = out.len() - 8;
    if len > MAX_FRAME {
        out.clear();
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "lookup frame too large",
        ));
    }
    out[..4].copy_from_slice(&(len as u32).to_le_bytes());
    out[4..6].copy_from_slice(&KIND_LOOKUP_REQ.to_le_bytes());
    Ok(())
}

fn append_lookup_req(req: &LookupRequest, out: &mut Vec<u8>) {
    let num_reqs = req.query_starts.len().saturating_sub(1) as u32;
    let num_tokens = req.tokens.len() as u32;
    let lookback_len = req.lookback_tokens.len() as u32;
    let needed = 44
        + req.query_starts.len() * 4
        + req.positions.len() * 8
        + req.lookback_tokens.len() * 4
        + req.tokens.len() * 4;
    out.reserve(needed);
    out.extend_from_slice(&req.ticket.to_le_bytes());
    out.extend_from_slice(&req.buf_id.0.to_le_bytes());
    out.extend_from_slice(&(req.format as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&req.rows_offset.to_le_bytes());
    out.extend_from_slice(&req.mask_offset.to_le_bytes());
    out.extend_from_slice(&num_reqs.to_le_bytes());
    out.extend_from_slice(&num_tokens.to_le_bytes());
    out.extend_from_slice(&lookback_len.to_le_bytes());
    #[cfg(target_endian = "little")]
    {
        // SAFETY: primitive integer slices have no padding and match little-endian wire layout.
        unsafe {
            out.extend_from_slice(std::slice::from_raw_parts(
                req.query_starts.as_ptr().cast::<u8>(),
                std::mem::size_of_val(req.query_starts.as_slice()),
            ));
            out.extend_from_slice(std::slice::from_raw_parts(
                req.positions.as_ptr().cast::<u8>(),
                std::mem::size_of_val(req.positions.as_slice()),
            ));
            out.extend_from_slice(std::slice::from_raw_parts(
                req.lookback_tokens.as_ptr().cast::<u8>(),
                std::mem::size_of_val(req.lookback_tokens.as_slice()),
            ));
            out.extend_from_slice(std::slice::from_raw_parts(
                req.tokens.as_ptr().cast::<u8>(),
                std::mem::size_of_val(req.tokens.as_slice()),
            ));
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &q in &req.query_starts {
            out.extend_from_slice(&q.to_le_bytes());
        }
        for &p in &req.positions {
            out.extend_from_slice(&p.to_le_bytes());
        }
        for &lb in &req.lookback_tokens {
            out.extend_from_slice(&lb.to_le_bytes());
        }
        for &t in &req.tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
    }
}

pub fn decode_lookup_req(bytes: &[u8]) -> Result<LookupRequest, &'static str> {
    if bytes.len() < 44 {
        return Err("truncated LookupRequest header");
    }
    let ticket = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let buf_id = BufferId(u32::from_le_bytes(bytes[8..12].try_into().unwrap()));
    let format = EngramRowFormat::from_wire(u16::from_le_bytes(bytes[12..14].try_into().unwrap()))?;
    let rows_offset = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let mask_offset = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let num_reqs = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    let num_tokens = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
    let lookback_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;

    let q_count = num_reqs + 1;
    let expected = 44 + q_count * 4 + num_tokens * 8 + lookback_len * 4 + num_tokens * 4;
    if bytes.len() != expected {
        return Err("LookupRequest length mismatch");
    }
    let mut off = 44;
    let mut query_starts = Vec::with_capacity(q_count);
    for _ in 0..q_count {
        query_starts.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        off += 4;
    }
    let mut positions = Vec::with_capacity(num_tokens);
    for _ in 0..num_tokens {
        positions.push(u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()));
        off += 8;
    }
    let mut lookback_tokens = Vec::with_capacity(lookback_len);
    for _ in 0..lookback_len {
        lookback_tokens.push(i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        off += 4;
    }
    let mut tokens = Vec::with_capacity(num_tokens);
    for _ in 0..num_tokens {
        tokens.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        off += 4;
    }
    Ok(LookupRequest {
        ticket,
        buf_id,
        format,
        rows_offset,
        mask_offset,
        query_starts,
        positions,
        lookback_tokens,
        tokens,
    })
}

pub fn encode_lookup_rep(rep: &LookupReply) -> [u8; 28] {
    let mut out = [0u8; 28];
    out[0..8].copy_from_slice(&rep.ticket.to_le_bytes());
    out[8..16].copy_from_slice(&rep.rows_byte_len.to_le_bytes());
    out[16..24].copy_from_slice(&rep.mask_byte_len.to_le_bytes());
    out[24..28].copy_from_slice(&rep.status.to_le_bytes());
    out
}

pub fn decode_lookup_rep(bytes: &[u8]) -> Result<LookupReply, &'static str> {
    if bytes.len() != 28 {
        return Err("invalid LookupReply byte len");
    }
    Ok(LookupReply {
        ticket: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        rows_byte_len: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        mask_byte_len: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        status: u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
    })
}

fn write_all(sock: &UnixStream, mut buf: &[u8]) -> io::Result<()> {
    let fd = sock.as_raw_fd();
    while !buf.is_empty() {
        // SAFETY: valid fd and live slice.
        let n = unsafe { libc::send(fd, buf.as_ptr().cast(), buf.len(), libc::MSG_NOSIGNAL) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "engram socket closed while writing",
            ));
        }
        buf = &buf[n as usize..];
    }
    Ok(())
}

fn read_exact(sock: &UnixStream, mut buf: &mut [u8]) -> io::Result<()> {
    let fd = sock.as_raw_fd();
    while !buf.is_empty() {
        // SAFETY: valid fd and live mutable slice.
        let n = unsafe { libc::recv(fd, buf.as_mut_ptr().cast(), buf.len(), 0) };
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
        buf = &mut buf[n as usize..];
    }
    Ok(())
}

fn retry_interrupted<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match op() {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            result => return result,
        }
    }
}

fn send_fds(sock: &UnixStream, fds: &[RawFd]) -> io::Result<()> {
    retry_interrupted(|| keel_transport::fdpass::send_fds(sock, &[FD_MARKER], fds))
}

fn recv_fds(sock: &UnixStream) -> io::Result<Vec<OwnedFd>> {
    let mut marker = [0u8; 1];
    let (received, fds) =
        retry_interrupted(|| keel_transport::fdpass::recv_fds(sock, &mut marker))?;
    if received == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "engram peer closed while sending fds",
        ));
    }
    if marker[0] != FD_MARKER || fds.len() > 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Engram descriptor list or marker",
        ));
    }
    Ok(fds)
}

pub fn send_frame(sock: &UnixStream, kind: u16, body: &[u8], fds: &[RawFd]) -> io::Result<()> {
    if body.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "engram frame exceeds max size",
        ));
    }
    let flags = if fds.is_empty() { 0 } else { FLAG_FDS };
    let mut hdr = [0u8; 8];
    hdr[0..4].copy_from_slice(&(body.len() as u32).to_le_bytes());
    hdr[4..6].copy_from_slice(&kind.to_le_bytes());
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    write_all(sock, &hdr)?;
    if !body.is_empty() {
        write_all(sock, body)?;
    }
    if !fds.is_empty() {
        send_fds(sock, fds)?;
    }
    Ok(())
}

pub fn try_read_nonblocking(sock: &UnixStream, buf: &mut Vec<u8>) -> io::Result<usize> {
    let mut tmp = [0u8; 4096];
    let fd = sock.as_raw_fd();
    let mut total = 0usize;
    loop {
        // SAFETY: valid socket fd and writable stack buffer.
        let n = unsafe { libc::recv(fd, tmp.as_mut_ptr().cast(), tmp.len(), libc::MSG_DONTWAIT) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if err.kind() == io::ErrorKind::WouldBlock {
                return Ok(total);
            }
            return Err(err);
        }
        if n == 0 {
            if total > 0 {
                return Ok(total);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "engram peer disconnected",
            ));
        }
        buf.extend_from_slice(&tmp[..n as usize]);
        total += n as usize;
        if (n as usize) < tmp.len() {
            return Ok(total);
        }
    }
}

pub fn recv_frame(sock: &UnixStream) -> io::Result<(u16, Vec<u8>, Vec<OwnedFd>)> {
    let mut hdr = [0u8; 8];
    read_exact(sock, &mut hdr)?;
    let len = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let kind = u16::from_le_bytes(hdr[4..6].try_into().unwrap());
    let flags = u16::from_le_bytes(hdr[6..8].try_into().unwrap());
    if len > MAX_FRAME || (flags & !FLAG_FDS) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid engram frame header",
        ));
    }
    let mut body = vec![0u8; len];
    if len > 0 {
        read_exact(sock, &mut body)?;
    }
    let fds = if (flags & FLAG_FDS) != 0 {
        recv_fds(sock)?
    } else {
        Vec::new()
    };
    Ok((kind, body, fds))
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::path::Path;

    use super::*;

    #[test]
    fn recv_frame_rejects_unknown_flags() {
        let (mut sender, receiver) = UnixStream::pair().unwrap();
        let mut header = [0; 8];
        header[4..6].copy_from_slice(&KIND_CTRL_REQ.to_le_bytes());
        header[6..8].copy_from_slice(&2u16.to_le_bytes());
        sender.write_all(&header).unwrap();

        let error = recv_frame(&receiver).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn recv_fds_rejects_a_truncated_descriptor_list() {
        let (sender, receiver) = UnixStream::pair().unwrap();
        let file = File::open("/dev/null").unwrap();
        let fds = [file.as_raw_fd(); 17];
        send_fds(&sender, &fds).unwrap();

        let error = recv_fds(&receiver).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn recv_fds_closes_descriptors_when_the_marker_is_invalid() {
        let path = std::env::temp_dir().join(format!(
            "keel-engram-invalid-marker-{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap()
            .write_all(b"fd marker test")
            .unwrap();
        let file = OpenOptions::new().read(true).open(&path).unwrap();
        let (sender, receiver) = UnixStream::pair().unwrap();
        keel_transport::fdpass::send_fds(&sender, &[0], &[file.as_raw_fd()]).unwrap();
        drop(file);

        let error = recv_fds(&receiver).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(open_descriptors_for(&path), 0);
        std::fs::remove_file(path).unwrap();
    }

    fn open_descriptors_for(path: &Path) -> usize {
        std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| std::fs::read_link(entry.path()).is_ok_and(|target| target == path))
            .count()
    }
}
