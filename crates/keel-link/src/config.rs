use std::fmt;
use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::{Addr, Error, Peer, Spin};

pub const DEFAULT_MAX_PEERS: usize = 4096;

#[derive(Debug, Clone)]
pub struct LinkConfig {
    pub name: String,
    pub listen: Option<LinkAddr>,
    pub heartbeat: Duration,
    pub session_timeout: Duration,
    /// Busy-poll policy before blocking in `Link::poll_wait`.
    pub spin: Spin,
    pub limits: Limits,
    pub force_encode: bool,
    /// Limit on new names learned by dialing, handshakes and delegated replies.
    /// Explicit `Link::peer` reservations are trusted. Zero disables the cap.
    pub max_peers: usize,
}

impl Default for LinkConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            listen: None,
            heartbeat: Duration::from_millis(500),
            session_timeout: Duration::from_secs(3),
            spin: Spin::default(),
            limits: Limits::default(),
            force_encode: false,
            max_peers: DEFAULT_MAX_PEERS,
        }
    }
}

impl LinkConfig {
    pub fn with_max_peers(mut self, max_peers: usize) -> Self {
        self.max_peers = max_peers;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkAddr {
    Tcp(SocketAddr),
    Unix(PathBuf),
}

impl FromStr for LinkAddr {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        if let Some(addr) = s.strip_prefix("tcp:") {
            return addr
                .parse()
                .map(Self::Tcp)
                .map_err(io::Error::other)
                .map_err(Error::from);
        }
        if let Some(path) = s.strip_prefix("unix:").filter(|path| !path.is_empty()) {
            return Ok(Self::Unix(path.into()));
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected tcp:address or unix:path",
        )
        .into())
    }
}

impl fmt::Display for LinkAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tcp(addr) => write!(f, "tcp:{addr}"),
            Self::Unix(path) => write!(f, "unix:{}", path.display()),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_body: usize,
    pub send_high_water: usize,
    pub urgent_limit: usize,
    /// Pause socket reads above this budget for received buffers and their events.
    pub recv_buffered: usize,
    pub max_calls: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_body: 128 << 20,
            send_high_water: 256 << 20,
            urgent_limit: 16 << 20,
            recv_buffered: 256 << 20,
            max_calls: 65536,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DialSpec {
    pub name: String,
    pub addr: LinkAddr,
    pub retry: Retry,
}

#[derive(Debug, Clone, Copy, Default)]
pub enum Retry {
    #[default]
    Never,
    Backoff {
        initial: Duration,
        max: Duration,
        attempts: Option<u32>,
    },
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EndpointOpts {
    pub epoch: u64,
    /// Busy-poll policy before blocking in `Endpoint::poll_timeout`.
    pub spin: Spin,
    pub announce: bool,
    /// Consume this endpoint immediately after driving its Link on the same thread.
    pub inline: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum Target<'a> {
    Addr(Addr),
    /// Resolve only if the address still uses this remote Link session.
    Session(Addr, crate::SessionId),
    Service(&'a str),
}

impl From<Addr> for Target<'_> {
    fn from(addr: Addr) -> Self {
        Self::Addr(addr)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Prio {
    #[default]
    Normal,
    Urgent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flush {
    #[default]
    Now,
    Defer,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SendOpts {
    pub prio: Prio,
    pub flush: Flush,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CallOpts {
    pub prio: Prio,
    pub flush: Flush,
    pub deadline: Option<Instant>,
}

#[derive(Debug, Clone, Copy)]
pub struct StreamOpts {
    pub prio: Prio,
    pub flush: Flush,
    pub credit: u32,
}

impl Default for StreamOpts {
    fn default() -> Self {
        Self {
            prio: Prio::Normal,
            flush: Flush::Now,
            credit: 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Watch {
    Peer(Peer),
    All,
}
