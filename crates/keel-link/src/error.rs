use std::io;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("target has no route")]
    NoRoute,
    #[error("target endpoint does not exist")]
    NoEndpoint,
    #[error("session lost")]
    PeerLost,
    #[error("deadline expired")]
    Timeout,
    #[error("call was cancelled")]
    Cancelled,
    #[error("capacity exhausted")]
    Full,
    #[error("source epoch is fenced")]
    Fenced,
    #[error("invalid message value or method")]
    Codec,
    #[error("frame body is too large")]
    TooLarge,
    #[error("request rejected: {0:?}")]
    Rejected(RejectReason),
    #[error("link or stream is closed")]
    Closed,
    #[error("stream aborted")]
    Aborted,
    #[error("endpoint already exists")]
    Exists,
    #[error("address is in use")]
    AddrInUse,
    #[error(transparent)]
    Io(#[from] io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RejectReason {
    UnknownMethod,
    Dropped,
    Busy,
    App(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialError {
    Io(i32),
    Timeout,
    Version,
    SelfConnect,
    NameMismatch,
    Protocol,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownReason {
    Closed,
    Timeout,
    Io(i32),
    Protocol,
    Restarted,
    Local,
    Shutdown,
}
