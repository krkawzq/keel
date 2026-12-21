//! Poll-driven, typed control messages within or between Linux processes.

mod buf;
mod config;
mod conn;
mod endpoint;
mod error;
mod frame;
mod id;
mod incoming;
mod link;
mod mailbox;
#[cfg(feature = "runtime")]
mod runtime;
mod spin;
mod stats;
mod stream;
mod sys;
mod waitset;
mod wire;

pub use config::*;
pub use endpoint::Endpoint;
pub use error::*;
pub use id::*;
pub use incoming::{Envelope, Incoming, PeerEvent, ReplyBody, Request, Responder};
pub use link::Link;
#[cfg(feature = "runtime")]
pub use runtime::LinkSource;
pub use spin::{AdaptiveSpin, Spin};
pub use stats::{Histogram, LinkStats, MethodStats, ReceivePressure, SessionStats};
pub use stream::{Item, StreamRx, StreamTx};
pub use waitset::WaitSet;
