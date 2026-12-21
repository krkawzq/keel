//! Operations, batches and submission options.

use std::time::Instant;

use crate::completion::{Notifier, Ticket};
use crate::loc::Transfer;
use crate::region::{Owner, Peer};

/// What an operation does.
#[derive(Clone, Debug)]
pub enum OpKind {
    /// Local copy, one-sided read (source on a peer) or one-sided write
    /// (destinations on a peer), by where each end of each transfer lives.
    /// A source and a destination both on peers is an error; destinations
    /// may mix local and remote.
    Move(Vec<Transfer>),
    /// Asks `peer` to run the transfers. Ends on `peer` are regions imported
    /// from it (its coordinates); ends in this process are local regions,
    /// which the peer reaches one-sided. Every transfer needs an end on the
    /// peer.
    RemoteCopy {
        peer: Peer,
        transfers: Vec<Transfer>,
    },
    /// Delivers `payload` to the peer's notification queue; done once the
    /// peer has queued it. Notifications of one batch reach a peer in batch
    /// order.
    Notify { peer: Peer, payload: Vec<u8> },
}

/// One operation of a batch.
#[derive(Clone, Debug)]
pub struct Op {
    pub kind: OpKind,
    /// Earlier operations of the batch (by index) that must succeed before
    /// this one starts; if one fails or is skipped, every transfer of this
    /// one is [`Skipped`](crate::Error::Skipped).
    pub after: Vec<u32>,
    /// Overrides [`SubmitOpts::gpu_after`] for this operation.
    pub gpu_after: Option<GpuWait>,
}

impl Op {
    pub fn new(kind: OpKind) -> Op {
        Op {
            kind,
            after: Vec::new(),
            gpu_after: None,
        }
    }

    pub fn moves(transfers: Vec<Transfer>) -> Op {
        Op::new(OpKind::Move(transfers))
    }

    pub fn remote_copy(peer: Peer, transfers: Vec<Transfer>) -> Op {
        Op::new(OpKind::RemoteCopy { peer, transfers })
    }

    pub fn notify(peer: Peer, payload: Vec<u8>) -> Op {
        Op::new(OpKind::Notify { peer, payload })
    }

    /// Adds dependencies on earlier operations.
    pub fn after(mut self, ops: &[u32]) -> Op {
        self.after.extend_from_slice(ops);
        self
    }

    pub fn gpu_after(mut self, w: GpuWait) -> Op {
        self.gpu_after = Some(w);
        self
    }

    /// Transfers of the operation; a `Notify` has none.
    pub(crate) fn transfers(&self) -> &[Transfer] {
        match &self.kind {
            OpKind::Move(t) | OpKind::RemoteCopy { transfers: t, .. } => t,
            OpKind::Notify { .. } => &[],
        }
    }
}

/// Operations submitted, and completed, together.
#[derive(Clone, Default)]
pub struct Batch {
    pub ops: Vec<Op>,
    /// Caller's label, returned in the [`Completion`](crate::Completion).
    pub tag: u64,
    /// Kept alive until the batch has completed (its result is in the
    /// ticket and the completion queue), e.g. the page sets it moves.
    pub hold: Vec<Owner>,
}

impl Batch {
    pub fn new(ops: Vec<Op>) -> Batch {
        Batch {
            ops,
            ..Batch::default()
        }
    }

    /// Appends an operation; returns its index.
    pub fn push(&mut self, op: Op) -> u32 {
        self.ops.push(op);
        self.ops.len() as u32 - 1
    }

    /// Appends a `Notify` that depends on every operation before it.
    pub fn notify_after_all(&mut self, peer: Peer, payload: Vec<u8>) -> u32 {
        let all: Vec<u32> = (0..self.ops.len() as u32).collect();
        self.push(Op::notify(peer, payload).after(&all))
    }

    pub fn hold(&mut self, owner: Owner) {
        self.hold.push(owner);
    }
}

impl std::fmt::Debug for Batch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Batch")
            .field("ops", &self.ops)
            .field("tag", &self.tag)
            .field("hold", &self.hold.len())
            .finish()
    }
}

/// Queueing class of a batch. Every shared resource serves its queue in
/// this order, first in first out within a class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Priority {
    /// The caller is waiting for it now.
    Expedited,
    #[default]
    Normal,
    /// Write-back, prefetch.
    Background,
}

impl Priority {
    pub(crate) fn index(self) -> usize {
        match self {
            Priority::Expedited => 0,
            Priority::Normal => 1,
            Priority::Background => 2,
        }
    }
}

/// A position on a GPU, captured when the batch is submitted: parts of the
/// batch that touch GPU memory wait for the work before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuWait {
    /// A `CUstream`: the work enqueued on it so far.
    Stream(u64),
    /// A `CUevent`: the work its latest record captured. Recording it again
    /// later does not affect submitted batches.
    Event(u64),
}

#[derive(Clone, Debug, Default)]
pub struct SubmitOpts {
    pub priority: Priority,
    /// Parts not started by then fail with [`Error::TimedOut`](crate::Error::TimedOut);
    /// in-flight parts must finish. A lost remote acknowledgement can
    /// quarantine exposed memory (see [`crate::Region::is_quarantined`]).
    pub deadline: Option<Instant>,
    /// GPU position every GPU access of the batch waits for (see
    /// [`GpuWait`]); [`Op::gpu_after`] overrides it per operation.
    pub gpu_after: Option<GpuWait>,
    /// Batches of the same fabric that must all complete with
    /// [`Status::Ok`](crate::Status::Ok) before this one starts; otherwise
    /// every transfer of this one is skipped.
    pub after: Vec<Ticket>,
    /// Signaled once when this batch's result is available from its ticket.
    pub notify: Option<Notifier>,
}
