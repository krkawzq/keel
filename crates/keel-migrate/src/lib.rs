//! Model-neutral contract for a planned, single-writer handoff.
//!
//! A receiver checks one authenticated transfer in application order. Buffering,
//! state ownership, durable authority and network I/O belong to the embedding host.
//! See docs/protocols/master-migration.md for the ordering and failure contract.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const WIRE_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// Written once in the base. A change invalidates the transfer.
    Fixed,
    /// Base followed by committed changes.
    Live,
    /// Must be idle before capture and held idle through commit.
    Drain,
    /// Establish a fresh local binding to a surviving participant.
    Rebind,
    /// Restore from authoritative rows or a local factory.
    Rebuild,
    /// Stays at the current owner.
    Local,
}

impl Mode {
    fn carried(self) -> bool {
        matches!(self, Self::Fixed | Self::Live)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Section {
    pub id: u16,
    pub name: String,
    pub mode: Mode,
    /// Prerequisite base sections, in increasing ID order.
    pub requires: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Offer<B> {
    pub wire: u16,
    pub family: String,
    pub version: u32,
    pub sections: Vec<Section>,
    pub binding: B,
}

/// Implemented by a model or external application. The framework has no
/// knowledge of a serving binary, cache layout, or model-specific record.
pub trait Protocol {
    type Binding: Eq;
    type Record;
    const FAMILY: &'static str;
    const VERSION: u32;
    fn sections() -> Vec<Section>;
    fn validate_binding(binding: &Self::Binding) -> bool;
    /// Validate the model envelope and identify its owning section.
    fn section(record: &Self::Record, snapshot: bool) -> Option<u16>;
}

pub fn offer<P: Protocol>(binding: P::Binding) -> Result<Offer<P::Binding>, Error> {
    if P::FAMILY.is_empty() || P::VERSION == 0 || !P::validate_binding(&binding) {
        return Err(Error::Incompatible);
    }
    let sections = P::sections();
    let mut names = BTreeSet::new();
    let mut previous = 0;
    let mut carried = BTreeSet::new();
    for s in &sections {
        if s.id <= previous
            || s.name.is_empty()
            || !names.insert(&s.name)
            || s.requires.iter().any(|id| !carried.contains(id))
            || s.requires.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::Manifest);
        }
        previous = s.id;
        if s.mode.carried() {
            carried.insert(s.id);
        }
    }
    if carried.is_empty() {
        return Err(Error::Manifest);
    }
    Ok(Offer {
        wire: WIRE_VERSION,
        family: P::FAMILY.into(),
        version: P::VERSION,
        sections,
        binding,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transfer {
    pub cluster: u128,
    pub attempt: u128,
    pub source_epoch: u64,
    pub target_epoch: u64,
    pub term: u64,
    pub base: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneCut {
    pub participant: u128,
    pub incarnation: u64,
    pub lane: u16,
    pub accepted_command: u64,
    pub applied_report: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Seal {
    pub through: u64,
    pub state_root: [u8; 32],
    pub lanes: Vec<LaneCut>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frame<R> {
    pub transfer: Transfer,
    pub body: Body<R>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Body<R> {
    Base {
        section: u16,
        part: u32,
        last: bool,
        rows: Vec<R>,
    },
    Batch {
        position: u64,
        changes: Vec<R>,
    },
    Seal(Seal),
}

/// Only shadow stores may implement this contract. A failed call leaves the
/// shadow unchanged. A batch is atomic across sections. No method may execute
/// a command, acknowledge a live request or publish the shadow to readers.
pub trait Shadow<R> {
    fn stage(&mut self, section: u16, rows: &[R], last: bool) -> Result<(), Error>;
    fn apply(&mut self, position: u64, changes: &[R]) -> Result<(), Error>;
    /// Compare the state root and the complete expected participant set,
    /// validate cross-section invariants and reconcile per-lane positions.
    fn verify(&mut self, transfer: Transfer, seal: &Seal) -> Result<(), Error>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("incompatible migration contract or deployment binding")]
    Incompatible,
    #[error("invalid section IDs, names or dependency order")]
    Manifest,
    #[error("invalid or stale transfer identity")]
    Transfer,
    #[error("unexpected section, chunk, or transaction position")]
    Order,
    #[error("invalid model record or non-mutable section")]
    Record,
    #[error("inconsistent final state or lane cut")]
    Verification,
    #[error("shadow store could not commit the batch")]
    Storage,
    #[error("transfer is already sealed")]
    Sealed,
}

/// The host authenticates both offers and ties them to this transfer before
/// constructing the receiver. Reordered network frames must be staged upstream.
pub struct Receiver<P: Protocol, S> {
    transfer: Transfer,
    manifest: Offer<P::Binding>,
    next: usize,
    part: u32,
    applied: u64,
    shadow: S,
    seal: Option<Seal>,
}

impl<P: Protocol, S: Shadow<P::Record>> Receiver<P, S> {
    pub fn new(
        transfer: Transfer,
        local: P::Binding,
        peer: &Offer<P::Binding>,
        shadow: S,
    ) -> Result<Self, Error> {
        let manifest = offer::<P>(local)?;
        if &manifest != peer {
            return Err(Error::Incompatible);
        }
        if transfer.cluster == 0
            || transfer.attempt == 0
            || transfer.source_epoch == 0
            || transfer.target_epoch == 0
            || transfer.source_epoch == transfer.target_epoch
            || transfer.term == 0
            || transfer.term == u64::MAX
        {
            return Err(Error::Transfer);
        }
        Ok(Self {
            transfer,
            manifest,
            next: 0,
            part: 0,
            applied: transfer.base,
            shadow,
            seal: None,
        })
    }

    fn next_section(&self) -> Option<(usize, u16)> {
        self.manifest
            .sections
            .iter()
            .enumerate()
            .skip(self.next)
            .find(|(_, s)| s.mode.carried())
            .map(|(i, s)| (i, s.id))
    }

    /// The base position is not acknowledged until every section has closed.
    pub fn applied(&self) -> Option<u64> {
        self.next_section().is_none().then_some(self.applied)
    }

    /// Inspect an installed image for early preparation of immutable state.
    /// This does not imply verification or authority to publish.
    pub fn staged(&self) -> Option<&S> {
        self.applied().map(|_| &self.shadow)
    }

    /// Prepared evidence never grants authority to serve.
    pub fn prepared(&self) -> Option<&Seal> {
        self.seal.as_ref()
    }

    pub fn accept(&mut self, frame: Frame<P::Record>) -> Result<(), Error> {
        if self.transfer != frame.transfer {
            return Err(Error::Transfer);
        }
        if self.seal.is_some() {
            return Err(Error::Sealed);
        }
        match frame.body {
            Body::Base {
                section,
                part,
                last,
                rows,
            } => {
                let (index, expected) = self.next_section().ok_or(Error::Order)?;
                if expected != section
                    || part != self.part
                    || (!last && (rows.is_empty() || part == u32::MAX))
                {
                    return Err(Error::Order);
                }
                if rows
                    .iter()
                    .any(|row| P::section(row, true) != Some(section))
                {
                    return Err(Error::Record);
                }
                self.shadow.stage(section, &rows, last)?;
                if last {
                    self.part = 0;
                    self.next = index + 1;
                } else {
                    self.part += 1;
                }
            }
            Body::Batch { position, changes } => {
                if self.applied().and_then(|v| v.checked_add(1)) != Some(position) {
                    return Err(Error::Order);
                }
                if changes.is_empty()
                    || changes.iter().any(|row| {
                        let Some(id) = P::section(row, false) else {
                            return true;
                        };
                        let sections = &self.manifest.sections;
                        !sections
                            .binary_search_by_key(&id, |s| s.id)
                            .is_ok_and(|i| sections[i].mode == Mode::Live)
                    })
                {
                    return Err(Error::Record);
                }
                self.shadow.apply(position, &changes)?;
                self.applied = position;
            }
            Body::Seal(seal) => {
                if self.applied() != Some(seal.through) {
                    return Err(Error::Order);
                }
                let mut lanes = BTreeSet::new();
                if seal
                    .lanes
                    .iter()
                    .any(|l| !lanes.insert((l.participant, l.lane)))
                {
                    return Err(Error::Verification);
                }
                self.shadow.verify(self.transfer, &seal)?;
                self.seal = Some(seal);
            }
        }
        Ok(())
    }

    /// Consume the verified image for the separate authority protocol.
    pub fn into_prepared(self) -> Result<(Transfer, Seal, S), Error> {
        Ok((
            self.transfer,
            self.seal.ok_or(Error::Verification)?,
            self.shadow,
        ))
    }
}

pub mod authority;
pub mod host;
#[cfg(test)]
mod tests;
pub mod transport;
