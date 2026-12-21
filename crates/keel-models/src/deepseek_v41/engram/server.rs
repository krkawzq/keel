//! Multi-client UDS server for `keel-engram-host`.
//!
//! All connected Master / Replica clients share a single lock-free `Arc<EngramTableStore>`,
//! while each client attaches its own sealed `memfd` `EngramStaging` buffer(s).

use std::collections::HashMap;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use keel_engine_protocol::{BufferId, SharedMapping};

use super::protocol::{
    ENGRAM_PROTOCOL_VERSION, EngramCapabilities, EngramControlReply, EngramControlRequest,
    ExportedLayerDesc, KIND_CTRL_REP, KIND_CTRL_REQ, KIND_LOOKUP_REP, KIND_LOOKUP_REQ, LookupReply,
    TableExportLayout, decode_lookup_req, encode_lookup_rep, recv_frame, send_frame,
};
use super::table::EngramTableStore;

/// Serves concurrent Master/Replica clients over a Unix Domain Socket using one shared table.
pub struct EngramHostServer {
    uds_path: PathBuf,
    listener: Arc<UnixListener>,
    identity: (u64, u64),
    handle: Option<JoinHandle<()>>,
}

impl EngramHostServer {
    pub fn start(uds_path: impl AsRef<Path>, store: Arc<EngramTableStore>) -> io::Result<Self> {
        let path = uds_path.as_ref().to_path_buf();
        let listener = Arc::new(keel_engine_protocol::ipc::bind_unix_listener(&path)?);
        let meta = std::fs::symlink_metadata(&path)?;
        let mut server = Self {
            uds_path: path,
            listener: listener.clone(),
            identity: (meta.dev(), meta.ino()),
            handle: None,
        };
        server.handle = Some(
            thread::Builder::new()
                .name("keel-engram-accept".into())
                .spawn(move || {
                    let mut clients = Vec::new();
                    loop {
                        let stream = match listener.accept() {
                            Ok((stream, _)) => Arc::new(stream),
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(_) => break,
                        };
                        clients.retain(|(_, handle): &(_, JoinHandle<()>)| !handle.is_finished());
                        let socket = Arc::downgrade(&stream);
                        let store = store.clone();
                        if let Ok(handle) = thread::Builder::new()
                            .name("keel-engram-conn".into())
                            .spawn(move || {
                                let _ = serve_session(&stream, &store);
                            })
                        {
                            clients.push((socket, handle));
                        }
                    }
                    // Interrupt both incomplete frames and blocked replies before joining.
                    for (socket, _) in &clients {
                        if let Some(stream) = socket.upgrade() {
                            let _ = stream.shutdown(std::net::Shutdown::Both);
                        }
                    }
                    for (_, handle) in clients {
                        let _ = handle.join();
                    }
                })?,
        );
        Ok(server)
    }

    pub fn uds_path(&self) -> &Path {
        &self.uds_path
    }

    pub fn stop(self) {
        drop(self);
    }
}

impl Drop for EngramHostServer {
    fn drop(&mut self) {
        // SAFETY: the listener remains owned until the accept thread returns.
        unsafe { libc::shutdown(self.listener.as_raw_fd(), libc::SHUT_RDWR) };
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if std::fs::symlink_metadata(&self.uds_path)
            .is_ok_and(|m| (m.dev(), m.ino()) == self.identity)
        {
            let _ = std::fs::remove_file(&self.uds_path);
        }
    }
}

struct AttachedStaging {
    mapping: SharedMapping,
    slot_stride: usize,
}

/// Runs the blocking request loop for a single connected client (exported for direct CLI/tests).
pub fn serve_connection(stream: UnixStream, store: &EngramTableStore) -> io::Result<()> {
    serve_session(&stream, store)
}

fn serve_session(stream: &UnixStream, store: &EngramTableStore) -> io::Result<()> {
    let mut staging: HashMap<BufferId, AttachedStaging> = HashMap::new();
    let caps = EngramCapabilities {
        checkpoint_id: store.checkpoint_id,
        protocol_version: ENGRAM_PROTOCOL_VERSION,
        layer_ids: store.hasher.layer_ids.clone(),
        n_hash_cols: store.hasher.n_hash_cols as u16,
        head_dim: store.hasher.head_dim as u16,
        max_ngram_size: store.hasher.max_ngram_size as u16,
        lookback_depth: store.hasher.lookback_depth as u16,
        total_table_bytes: store.total_table_bytes(),
        meta_path: store.meta_path.clone(),
    };

    loop {
        let (kind, body, fds) = match recv_frame(stream) {
            Ok(v) => v,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e),
        };

        match kind {
            KIND_CTRL_REQ => {
                let req: EngramControlRequest = serde_json::from_slice(&body)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let mut exit_conn = false;
                let mut reply_fds = Vec::new();
                let reply = match req {
                    EngramControlRequest::Hello { protocol_version } => {
                        if protocol_version != ENGRAM_PROTOCOL_VERSION {
                            EngramControlReply::Error {
                                code: "unsupported_version".into(),
                                message: format!("unsupported engram protocol {protocol_version}"),
                            }
                        } else {
                            EngramControlReply::Welcome {
                                capabilities: caps.clone(),
                            }
                        }
                    }
                    EngramControlRequest::AttachStaging {
                        buf_id,
                        byte_len,
                        slot_stride,
                    } => {
                        if fds.len() != 1 {
                            EngramControlReply::Error {
                                code: "invalid_fds".into(),
                                message: format!("expected 1 memfd, got {}", fds.len()),
                            }
                        } else if byte_len == 0 {
                            EngramControlReply::Error {
                                code: "invalid_len".into(),
                                message: "staging byte_len must be positive".into(),
                            }
                        } else {
                            let stride = slot_stride.unwrap_or(byte_len);
                            if stride == 0 || stride > byte_len || !byte_len.is_multiple_of(stride)
                            {
                                EngramControlReply::Error {
                                    code: "invalid_slot_stride".into(),
                                    message: format!(
                                        "slot_stride {stride} must evenly divide byte_len {byte_len}"
                                    ),
                                }
                            } else {
                                let fd = fds.into_iter().next().unwrap();
                                match SharedMapping::map(&fd, byte_len as usize, false) {
                                    Ok(mapping) => {
                                        staging.insert(
                                            buf_id,
                                            AttachedStaging {
                                                mapping,
                                                slot_stride: stride as usize,
                                            },
                                        );
                                        EngramControlReply::StagingAttached { buf_id }
                                    }
                                    Err(e) => EngramControlReply::Error {
                                        code: "attach_failed".into(),
                                        message: e.to_string(),
                                    },
                                }
                            }
                        }
                    }
                    EngramControlRequest::DetachStaging { buf_id } => {
                        staging.remove(&buf_id);
                        EngramControlReply::StagingDetached { buf_id }
                    }
                    EngramControlRequest::ExportTables { layout } => match layout {
                        TableExportLayout::Record272 => match store.export_record272_shm() {
                            Ok(exported) => {
                                let layers: Vec<ExportedLayerDesc> = exported
                                    .iter()
                                    .map(|l| ExportedLayerDesc {
                                        layer_id: l.layer_id,
                                        num_embeddings: l.num_embeddings as u64,
                                        head_dim: l.head_dim as u16,
                                        scale_cols: l.scale_cols as u16,
                                        record_bytes: l.record_bytes as u16,
                                        records_per_page: l.records_per_page as u16,
                                        byte_len: l.byte_len,
                                    })
                                    .collect();
                                reply_fds = exported.into_iter().map(|l| l.fd).collect();
                                EngramControlReply::TablesExported { layout, layers }
                            }
                            Err(e) => EngramControlReply::Error {
                                code: "export_failed".into(),
                                message: e.to_string(),
                            },
                        },
                    },
                    EngramControlRequest::Shutdown => {
                        exit_conn = true;
                        EngramControlReply::ShutdownAck
                    }
                };
                let raw_fds: Vec<_> = reply_fds.iter().map(|f| f.as_raw_fd()).collect();
                let encoded = serde_json::to_vec(&reply)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                send_frame(stream, KIND_CTRL_REP, &encoded, &raw_fds)?;
                drop(reply_fds);
                if exit_conn {
                    return Ok(());
                }
            }
            KIND_LOOKUP_REQ => {
                let req = decode_lookup_req(&body)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let rep = handle_lookup(store, &staging, &req);
                send_frame(stream, KIND_LOOKUP_REP, &encode_lookup_rep(&rep), &[])?;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown engram frame kind {kind}"),
                ));
            }
        }
    }
}

fn handle_lookup(
    store: &EngramTableStore,
    staging: &HashMap<BufferId, AttachedStaging>,
    req: &super::protocol::LookupRequest,
) -> LookupReply {
    let Some(attached) = staging.get(&req.buf_id) else {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 1, // unknown buffer
        };
    };
    let map = &attached.mapping;
    let slot_stride = attached.slot_stride;

    let num_tokens = req.tokens.len();
    let bytes_per_head = req.format.bytes_per_head(store.hasher.head_dim);
    let Some(rows_len) = store
        .layers
        .len()
        .checked_mul(num_tokens)
        .and_then(|v| v.checked_mul(store.hasher.n_hash_cols))
        .and_then(|v| v.checked_mul(bytes_per_head))
    else {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 2, // out of bounds
        };
    };
    let Ok(rows_start) = usize::try_from(req.rows_offset) else {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 2,
        };
    };
    let Ok(mask_start) = usize::try_from(req.mask_offset) else {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 2,
        };
    };

    // Enforce strict single-slot containment so a lookup can never spill into an adjacent
    // ring slot that may still be read asynchronously by an in-flight GPU H2D transfer.
    let slot_idx = mask_start / slot_stride;
    let Some(slot_start) = slot_idx.checked_mul(slot_stride) else {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 2,
        };
    };
    let Some(slot_end) = slot_start.checked_add(slot_stride) else {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 2,
        };
    };

    let mask_end = mask_start.checked_add(num_tokens);
    let rows_end = rows_start.checked_add(rows_len);
    if slot_end > map.len()
        || mask_start < slot_start
        || rows_start < slot_start
        || mask_end.is_none_or(|e| e > slot_end)
        || rows_end.is_none_or(|e| e > slot_end)
    {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 2, // out of bounds / crosses slot boundary
        };
    }

    // Check non-overlapping slices before taking two mutable views into `map`.
    let rows_end = rows_end.unwrap();
    let mask_end = mask_end.unwrap();
    if rows_start < mask_end && mask_start < rows_end {
        return LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 3, // overlapping ranges
        };
    }

    // SAFETY: bounds & disjointness verified above; connection owns exclusive write access
    // to the requested staging range for the duration of this Lookup RPC.
    let (rows_slice, mask_slice) = unsafe {
        let base = map.ptr().as_ptr();
        (
            std::slice::from_raw_parts_mut(base.add(rows_start), rows_len),
            std::slice::from_raw_parts_mut(base.add(mask_start), num_tokens),
        )
    };

    match store.gather_batch_into(
        req.format,
        &req.query_starts,
        &req.positions,
        &req.lookback_tokens,
        &req.tokens,
        rows_slice,
        mask_slice,
    ) {
        Ok((written_rows, written_mask)) => LookupReply {
            ticket: req.ticket,
            rows_byte_len: written_rows as u64,
            mask_byte_len: written_mask as u64,
            status: 0,
        },
        Err(_) => LookupReply {
            ticket: req.ticket,
            rows_byte_len: 0,
            mask_byte_len: 0,
            status: 4,
        },
    }
}
