//! Session-bound handoff of a managed node. Use the normal-priority
//! control FIFO for both directions, including the seal and its receipt.
use crate::{IncarnationId, NodeId};
use keel_link::Message;
use serde::{Deserialize, Serialize};

/// Identity of one lane. The current controller owns `term`; its single
/// successor owns `term + 1` after the durable decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Key {
    pub cluster: u128,
    pub attempt: u128,
    pub source_epoch: u64,
    pub target_epoch: u64,
    pub term: u64,
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Command {
    pub key: Key,
    pub action: Action,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Action {
    /// Use a distinct Link process name in `name@transport:address`.
    Prepare {
        target_peer: String,
        target_ep: String,
    },
    Seal,
    Abort,
    Activate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Receipt {
    pub key: Key,
    pub phase: Phase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Prepared,
    Sealed,
    Resumed,
    Active,
    /// All retained control reports precede this marker on the new FIFO.
    CaughtUp,
    Rejected,
}

pub const HANDOFF: Message<Command> = Message::new("node.master_handoff", 1);
pub const BIND: Message<Key> = Message::new("router.master_bind", 1);
pub const BOUND: Message<Key> = Message::new("node.master_bound", 1);
pub const RECEIPT: Message<Receipt> = Message::new("router.master_receipt", 1);

/// Issued on the same FIFO as all held cancellations after authority commits.
pub const GATEWAY_CAUGHT_UP: Message<u128> = Message::new("gateway.handoff_caught_up", 1);
