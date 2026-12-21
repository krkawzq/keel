use super::{Binding, MasterV2, Row, Table, tree::Tree, validate_changes};
use keel_migrate::{
    Body, Error, Frame, LaneCut, Offer, Receiver, Seal, Shadow, Transfer,
    host::{Decoder, Encoder, Hello, HostProfile, Parts},
    offer,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// The ordinal is the first byte of the canonical key. Keep section order.
pub(super) const OWNERS: [(&str, Table); 13] = [
    ("config", Table::Configuration),
    ("usage_base", Table::Configuration),
    ("cache_base", Table::Configuration),
    ("topology", Table::Participants),
    ("cache", Table::Directory),
    ("work", Table::Execution),
    ("resource_policy", Table::Resources),
    ("policy", Table::Scheduling),
    ("role_policy", Table::Scheduling),
    ("usage_policy", Table::Accounting),
    ("chunks", Table::Chunks),
    ("effects", Table::Effects),
    ("ops", Table::Management),
];
pub(super) const BLOCK: usize = 64 << 10;
const MAX_IMAGE: usize = 16 << 30;
const MAX_PACKET: usize = (64 << 20) - 1024;
// Leave space for keys, row metadata and the envelope in a full packet.
const PART_ROWS: usize = MAX_PACKET / (BLOCK + 64);
const MAX_ROWS: usize = MAX_IMAGE / BLOCK + 2 * OWNERS.len();
const MAX_LANES: usize = 65_536;

pub(super) type Key = [u8; 5];

fn key(owner: usize, index: usize) -> Key {
    let mut bytes = [owner as u8; 5];
    bytes[1..].copy_from_slice(&(index as u32).to_be_bytes());
    bytes
}

fn parse(row: &Row) -> Result<(Key, usize, usize), Error> {
    let k: Key = row.key.as_slice().try_into().map_err(|_| Error::Record)?;
    let owner = k[0] as usize;
    let index = u32::from_be_bytes(k[1..].try_into().unwrap()) as usize;
    if OWNERS.get(owner).map(|x| x.1) != Some(row.table) || index > MAX_IMAGE / BLOCK {
        return Err(Error::Record);
    }
    Ok((k, owner, index))
}

fn header(row: &Row) -> Result<usize, Error> {
    let bytes = row.image.as_deref().ok_or(Error::Record)?;
    let len = u64::from_be_bytes(bytes.try_into().map_err(|_| Error::Record)?);
    if len > MAX_IMAGE as u64 {
        return Err(Error::Storage);
    }
    Ok(len as usize)
}

fn chunk_size(len: usize, index: usize) -> Option<usize> {
    let start = (index - 1) * BLOCK;
    (start < len).then(|| (len - start).min(BLOCK))
}

#[derive(Clone, Copy, Default)]
struct Owner {
    len: Option<usize>,
    blocks: usize,
}

#[derive(Default)]
struct Image {
    owners: [Owner; OWNERS.len()],
    rows: BTreeMap<Key, Row>,
    tree: Tree,
}

impl Image {
    // Validate all edits against the previous image. Only the two boundary
    // blocks of a resized component can change width without changing index.
    fn install(&mut self, rows: &[Row], base: Option<(u16, bool)>) -> Result<(), Error> {
        if base.is_none() {
            validate_changes(rows, |_, k| {
                self.rows.get(k).map(|r| (r.revision, r.image.is_some()))
            })?;
        }
        let mut owners = self.owners;
        let mut staged = BTreeMap::new();
        let mut last = self.rows.last_key_value().map(|(k, _)| *k);
        for row in rows {
            let (k, id, index) = parse(row)?;
            if base.is_some() && last.is_some_and(|prev| prev >= k) {
                return Err(Error::Order);
            }
            last = Some(k);
            staged.insert(k, row);
            if index == 0 {
                owners[id].len = Some(header(row)?);
            }
        }
        let total = owners.iter().filter_map(|o| o.len).sum::<usize>();
        if total > MAX_IMAGE {
            return Err(Error::Storage);
        }
        for (&k, row) in &staged {
            let (_, id, index) = parse(row)?;
            if index == 0 {
                continue;
            }
            let o = &mut owners[id];
            let len = o.len.ok_or(Error::Record)?;
            if chunk_size(len, index) != row.image.as_ref().map(Vec::len) {
                return Err(Error::Record);
            }
            let present = self.rows.get(&k).is_some_and(|r| r.image.is_some());
            if row.image.is_some() && !present {
                o.blocks += 1;
            } else if row.image.is_none() {
                o.blocks = o.blocks.checked_sub(1).ok_or(Error::Record)?;
            }
        }
        for (id, o) in owners.iter().enumerate() {
            if let Some((section, last)) = base
                && (!last || OWNERS[id].1.id() != section)
            {
                continue;
            }
            let len = o.len.ok_or(Error::Record)?;
            let count = len.div_ceil(BLOCK);
            if o.blocks != count {
                return Err(Error::Record);
            }
            let old = self.owners[id].blocks;
            // A shrinking image must explicitly delete every truncated block.
            if old > count && base.is_none() {
                for index in count + 1..=old {
                    if !staged.contains_key(&key(id, index)) {
                        return Err(Error::Record);
                    }
                }
            }
            for index in [old, count] {
                if index == 0 {
                    continue;
                }
                let k = key(id, index);
                let bytes = staged
                    .get(&k)
                    .copied()
                    .or_else(|| self.rows.get(&k))
                    .and_then(|r| r.image.as_ref())
                    .map(Vec::len);
                if bytes != chunk_size(len, index) {
                    return Err(Error::Record);
                }
            }
        }
        // All checks precede publication. A failed batch leaves revisions,
        // active bytes and cached hashes at the previous contiguous position.
        self.owners = owners;
        for (&k, &row) in &staged {
            self.rows.insert(k, row.clone());
        }
        self.tree.update(&self.rows, staged.keys().copied());
        Ok(())
    }

    // Each section is complete before the receiver acknowledges it. Assemble
    // the contiguous buffers while A is still serving. Fixed rows are never
    // legal batch targets, so only their boundary and Merkle state need stay.
    fn assemble(&mut self, section: u16, parts: &mut Parts) {
        for (id, &(name, table)) in OWNERS.iter().enumerate() {
            if table.id() != section {
                continue;
            }
            let owner = self.owners[id];
            let mut data = Vec::with_capacity(owner.len.expect("validated owner length"));
            for i in 1..=owner.blocks {
                let k = key(id, i);
                if table == Table::Configuration && i < owner.blocks {
                    let row = self.rows.remove(&k).expect("validated immutable block");
                    data.extend_from_slice(row.image.as_deref().expect("base block"));
                } else {
                    data.extend_from_slice(self.rows[&k].image.as_deref().expect("base block"));
                }
            }
            parts.insert(name.to_owned(), data);
        }
    }
}

struct Store {
    offer: Offer<Binding>,
    image: Image,
    live: Parts,
    fixed: std::cell::RefCell<Parts>,
}

impl Shadow<Row> for Store {
    fn stage(&mut self, section: u16, rows: &[Row], last: bool) -> Result<(), Error> {
        self.image.install(rows, Some((section, last)))?;
        if last {
            let out = if section == Table::Configuration.id() {
                self.fixed.get_mut()
            } else {
                &mut self.live
            };
            self.image.assemble(section, out);
        }
        Ok(())
    }

    fn apply(&mut self, _: u64, rows: &[Row]) -> Result<(), Error> {
        self.image.install(rows, None)?;
        // A validated batch may carry blocks before its length row. Reclaim
        // obsolete capacity before growing a different owner so rotating
        // writes cannot retain one high-water allocation per component.
        for (id, &(name, table)) in OWNERS.iter().enumerate() {
            if table == Table::Configuration {
                continue;
            }
            let bytes = self.live.get_mut(name).expect("live owner");
            let len = self.image.owners[id].len.expect("validated length");
            bytes.truncate(len);
            if bytes.capacity() > BLOCK.max(len.saturating_mul(2)) {
                bytes.shrink_to_fit();
            }
        }
        for row in rows {
            let (_, id, i) = parse(row).expect("validated row");
            if i > 0
                && let Some(data) = row.image.as_deref()
            {
                let bytes = self.live.get_mut(OWNERS[id].0).expect("live owner");
                bytes.resize(self.image.owners[id].len.expect("validated length"), 0);
                let offset = (i - 1) * BLOCK;
                bytes[offset..offset + data.len()].copy_from_slice(data);
            }
        }
        Ok(())
    }

    fn verify(&mut self, transfer: Transfer, seal: &Seal) -> Result<(), Error> {
        if self.image.tree.root(&self.offer, transfer, seal.through) != seal.state_root {
            return Err(Error::Verification);
        }
        Ok(())
    }
}

impl HostProfile for Binding {
    fn hello(&self) -> Result<Hello, String> {
        let typed = offer::<MasterV2>(self.clone()).map_err(err)?;
        Ok(Offer {
            wire: typed.wire,
            family: typed.family,
            version: typed.version,
            sections: typed.sections,
            binding: postcard::to_stdvec(self).map_err(err)?,
        })
    }

    fn encoder(&self, transfer: Transfer) -> Result<Box<dyn Encoder>, String> {
        Ok(Box::new(Source {
            offer: offer::<MasterV2>(self.clone()).map_err(err)?,
            transfer,
            through: None,
            image: Image::default(),
            closed: false,
        }))
    }

    fn decoder(&self, transfer: Transfer, source: &Hello) -> Result<Box<dyn Decoder>, String> {
        if self.hello()? != *source {
            return Err(err(Error::Incompatible));
        }
        let offer = offer::<MasterV2>(self.clone()).map_err(err)?;
        let store = Store {
            offer: offer.clone(),
            image: Image::default(),
            fixed: Default::default(),
            live: Parts::new(),
        };
        let rx =
            Receiver::<MasterV2, _>::new(transfer, self.clone(), &offer, store).map_err(err)?;
        Ok(Box::new(Target {
            fixed_taken: false,
            rx,
            transfer,
            pending: Vec::new(),
            staged_bytes: 0,
        }))
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

// A fragment is transport staging only. The receiver sees one complete Batch.
#[derive(Serialize, Deserialize)]
enum Packet<R> {
    Frame(Frame<R>),
    Fragment {
        transfer: Transfer,
        position: u64,
        part: u32,
        last: bool,
        changes: Vec<R>,
    },
}

fn encode<R: Serialize>(packet: Packet<R>) -> Result<Vec<u8>, String> {
    let bytes = postcard::to_stdvec(&packet).map_err(err)?;
    if bytes.len() > MAX_PACKET {
        return Err(err(Error::Storage));
    }
    Ok(bytes)
}

// Inspect the postcard length prefix before serde allocates the row or
// lane vector. The size of the encoded packet alone cannot bound expansion.
fn preflight(bytes: &[u8], expected: Transfer) -> Result<(), String> {
    fn take<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
        postcard::take_from_bytes::<T>(bytes)
            .map(|(v, _)| v)
            .map_err(err)
    }
    let ((tag, transfer), rest) =
        postcard::take_from_bytes::<(u32, Transfer)>(bytes).map_err(err)?;
    if transfer != expected {
        return Err(err(Error::Transfer));
    }
    let bounded = match tag {
        0 => {
            let (body, rest) = postcard::take_from_bytes::<u32>(rest).map_err(err)?;
            match body {
                0 => take::<(u16, u32, bool, usize)>(rest)?.3 <= PART_ROWS,
                1 => take::<(u64, usize)>(rest)?.1 <= PART_ROWS,
                2 => take::<(u64, [u8; 32], usize)>(rest)?.2 <= MAX_LANES,
                _ => false,
            }
        }
        1 => take::<(u64, u32, bool, usize)>(rest)?.3 <= PART_ROWS,
        _ => false,
    };
    if !bounded {
        return Err(err(Error::Storage));
    }
    Ok(())
}

struct Source {
    transfer: Transfer,
    through: Option<u64>,
    offer: Offer<Binding>,
    image: Image,
    closed: bool,
}

impl Source {
    fn diff(&self, parts: &Parts) -> Result<Vec<Row>, Error> {
        let reuse_base = self.through.is_some()
            && !parts.contains_key("usage_base")
            && !parts.contains_key("cache_base");
        if parts.len() + 2 * usize::from(reuse_base) != OWNERS.len()
            || parts.values().map(Vec::len).sum::<usize>() > MAX_IMAGE
        {
            return Err(Error::Storage);
        }
        let mut rows = Vec::new();
        for (id, (name, table)) in OWNERS.iter().copied().enumerate() {
            if reuse_base && matches!(name, "usage_base" | "cache_base") {
                continue;
            }
            let bytes = parts.get(name).ok_or(Error::Manifest)?;
            let mut change = |index: usize, new: Option<&[u8]>| -> Result<(), Error> {
                let k = key(id, index);
                let old = self.image.rows.get(&k);
                if old.and_then(|row| row.image.as_deref()) == new {
                    return Ok(());
                }
                if self.through.is_some() && table == Table::Configuration {
                    return Err(Error::Incompatible);
                }
                let revision = old
                    .map_or(0, |r| r.revision)
                    .checked_add(1)
                    .ok_or(Error::Record)?;
                rows.push(Row {
                    table,
                    key: k.to_vec(),
                    revision,
                    image: new.map(<[u8]>::to_vec),
                });
                Ok(())
            };
            change(0, Some(&(bytes.len() as u64).to_be_bytes()))?;
            for (i, block) in bytes.chunks(BLOCK).enumerate() {
                change(i + 1, Some(block))?;
            }
            for i in bytes.len().div_ceil(BLOCK) + 1..=self.image.owners[id].blocks {
                change(i, None)?;
            }
        }
        Ok(rows)
    }

    fn export(
        &mut self,
        parts: Parts,
        send: &mut dyn FnMut(Vec<u8>) -> Result<(), String>,
    ) -> Result<u64, String> {
        let rows = self.diff(&parts).map_err(err)?;
        drop(parts);
        let transfer = self.transfer;
        if let Some(prev) = self.through {
            if rows.is_empty() {
                return Ok(prev);
            }
            let position = prev.checked_add(1).ok_or_else(|| err(Error::Order))?;
            self.image.install(&rows, None).map_err(err)?;
            if rows.len() <= PART_ROWS {
                send(encode(Packet::Frame(Frame {
                    transfer,
                    body: Body::Batch {
                        position,
                        changes: rows,
                    },
                }))?)?;
            } else {
                for (i, chunk) in rows.chunks(PART_ROWS).enumerate() {
                    send(encode(Packet::Fragment {
                        transfer,
                        position,
                        part: i as u32,
                        last: i + 1 == rows.len().div_ceil(PART_ROWS),
                        changes: chunk.iter().collect(),
                    })?)?;
                }
            }
            self.through = Some(position);
            Ok(position)
        } else {
            let mut rest = &rows[..];
            for section in 1..=Table::Management.id() {
                let (section_rows, next) =
                    rest.split_at(rest.partition_point(|r| r.table.id() == section));
                rest = next;
                let parts = section_rows.len().div_ceil(PART_ROWS).max(1);
                for n in 0..parts {
                    let chunk =
                        &section_rows[n * PART_ROWS..section_rows.len().min((n + 1) * PART_ROWS)];
                    let last = n + 1 == parts;
                    self.image
                        .install(chunk, Some((section, last)))
                        .map_err(err)?;
                    send(encode(Packet::Frame(Frame {
                        transfer,
                        body: Body::Base {
                            section,
                            part: n as u32,
                            last,
                            rows: chunk.iter().collect(),
                        },
                    }))?)?;
                }
            }
            self.through = Some(transfer.base);
            Ok(transfer.base)
        }
    }
}

impl Encoder for Source {
    fn update(
        &mut self,
        parts: Parts,
        send: &mut dyn FnMut(Vec<u8>) -> Result<(), String>,
    ) -> Result<u64, String> {
        if self.closed {
            return Err(err(Error::Sealed));
        }
        // A failed send may already have delivered a prefix. Only a fresh
        // transfer may resume after losing the host's delivery proof.
        self.closed = true;
        let through = self.export(parts, send)?;
        self.closed = false;
        Ok(through)
    }

    fn seal(&mut self, lanes: Vec<LaneCut>) -> Result<(Seal, Vec<u8>), String> {
        if self.closed {
            return Err(err(Error::Sealed));
        }
        let through = self.through.ok_or_else(|| err(Error::Order))?;
        let mut seen = BTreeSet::new();
        if lanes.len() > MAX_LANES || lanes.iter().any(|l| !seen.insert((l.participant, l.lane))) {
            return Err(err(Error::Verification));
        }
        let seal = Seal {
            through,
            lanes,
            state_root: self.image.tree.root(&self.offer, self.transfer, through),
        };
        let bytes = encode(Packet::Frame(Frame::<Row> {
            transfer: self.transfer,
            body: Body::Seal(seal.clone()),
        }))?;
        self.closed = true;
        Ok((seal, bytes))
    }
}

struct Target {
    fixed_taken: bool,
    rx: Receiver<MasterV2, Store>,
    transfer: Transfer,
    pending: Vec<Row>,
    staged_bytes: usize,
}

impl Decoder for Target {
    fn fixed(&mut self) -> Result<Parts, String> {
        if self.fixed_taken
            || self.rx.applied() != Some(self.transfer.base)
            || !self.pending.is_empty()
        {
            return Err(err(Error::Order));
        }
        let parts = self
            .rx
            .staged()
            .ok_or_else(|| err(Error::Order))?
            .fixed
            .take();
        self.fixed_taken = true;
        Ok(parts)
    }
    fn receive(&mut self, bytes: &[u8]) -> Result<Option<u64>, String> {
        if bytes.len() > MAX_PACKET {
            return Err(err(Error::Storage));
        }
        preflight(bytes, self.transfer)?;
        let (packet, tail) = postcard::take_from_bytes::<Packet<Row>>(bytes).map_err(err)?;
        if !tail.is_empty() {
            return Err(err(Error::Record));
        }
        let frame = match packet {
            Packet::Frame(frame) => {
                if !self.pending.is_empty() {
                    return Err(err(Error::Order));
                }
                frame
            }
            Packet::Fragment {
                transfer,
                position,
                part,
                last,
                changes,
            } => {
                if transfer != self.transfer
                    || self.rx.prepared().is_some()
                    || self.rx.applied().and_then(|n| n.checked_add(1)) != Some(position)
                    || part as usize * PART_ROWS != self.pending.len()
                    || changes.is_empty()
                    || changes.len() > PART_ROWS
                    || (!last && changes.len() != PART_ROWS)
                    || self.pending.len() + changes.len() > MAX_ROWS * 2
                {
                    return Err(err(Error::Order));
                }
                let mut size = self.staged_bytes;
                for row in &changes {
                    parse(row).map_err(err)?;
                    size += row.image.as_ref().map_or(0, Vec::len);
                }
                if size > MAX_IMAGE + 8 * OWNERS.len() {
                    return Err(err(Error::Storage));
                }
                self.pending.extend(changes);
                self.staged_bytes = size;
                if !last {
                    return Ok(self.rx.applied());
                }
                self.staged_bytes = 0;
                Frame {
                    transfer,
                    body: Body::Batch {
                        position,
                        changes: std::mem::take(&mut self.pending),
                    },
                }
            }
        };
        self.rx.accept(frame).map_err(err)?;
        Ok(self.rx.applied())
    }

    fn finish(self: Box<Self>, expected: &Seal) -> Result<Parts, String> {
        let (_, seal, store) = self.rx.into_prepared().map_err(err)?;
        if &seal != expected {
            return Err(err(Error::Verification));
        }
        let mut parts = store.live;
        parts.extend(store.fixed.into_inner());
        Ok(parts)
    }
}

#[cfg(test)]
mod tests;
