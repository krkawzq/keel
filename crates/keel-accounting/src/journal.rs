//! Per-domain, ordered tree writes during a transfer. Record what the
//! owner removed so replay never runs retention or admission policy.
use super::*;
use std::io::{self, Write};

pub(super) const MAX_LOG: usize = 64 << 20;

#[derive(Serialize, Deserialize)]
enum Edit<P> {
    Assign(P, i64, u32),
    Remove(Option<P>, u32, u64),
}

struct Buffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for Buffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            return Err(io::Error::other("history log full"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) struct Journal<P> {
    epoch: u64,
    data: Option<Buffer>,
    // Ordinary stores accept partition types without a serialization codec.
    encode: fn(&mut Buffer, Edit<P>) -> bool,
}

impl<P> Journal<P> {
    pub fn new(epoch: u64, limit: usize) -> Self
    where
        P: Serialize,
    {
        Self {
            epoch,
            data: Some(Buffer {
                bytes: Vec::new(),
                limit,
            }),
            encode: |out, edit| postcard::to_io(&edit, out).is_ok(),
        }
    }

    pub fn bytes(&self) -> Result<&[u8], String> {
        self.data
            .as_ref()
            .map(|b| b.bytes.as_slice())
            .ok_or_else(|| "history migration log exhausted".into())
    }

    pub fn assign(&mut self, partition: P, keys: &[PageKey], stamp: u64) {
        if keys.is_empty() {
            return;
        }
        let Some(out) = self.data.as_mut() else {
            return;
        };
        let delta = i64::try_from(i128::from(stamp) - i128::from(self.epoch));
        if !delta.is_ok_and(|d| (self.encode)(out, Edit::Assign(partition, d, keys.len() as u32)))
            || keys
                .iter()
                .any(|k| out.write_all(&k.0.to_le_bytes()).is_err())
        {
            self.data = None;
        }
    }

    pub fn remove(&mut self, partition: Option<P>, n: IndexSize) {
        if n.records != 0
            && let Some(out) = self.data.as_mut()
            && !(self.encode)(out, Edit::Remove(partition, n.records, n.pages))
        {
            self.data = None;
        }
    }
}

pub(super) fn replay<P: Copy + Eq + Hash + serde::de::DeserializeOwned>(
    tree: &mut HistoryIndex<P>,
    mut data: &[u8],
    epoch: u64,
    base_floor: u64,
) -> Result<u64, String> {
    let mut previous = base_floor;
    while !data.is_empty() {
        let (edit, rest) =
            postcard::take_from_bytes::<Edit<P>>(data).map_err(|_| "invalid history edit")?;
        data = rest;
        match edit {
            Edit::Assign(partition, offset, count) => {
                let stamp = epoch
                    .checked_add_signed(offset)
                    .filter(|&t| t >= previous)
                    .ok_or("invalid history assignment time")?;
                previous = stamp;
                if count == 0 || count as usize > data.len() / 16 {
                    return Err("invalid history key count".into());
                }
                let (keys, rest) = data.split_at(count as usize * 16);
                let keys: Vec<_> = keys
                    .chunks_exact(16)
                    .map(|k| PageKey(u128::from_le_bytes(k.try_into().unwrap())))
                    .collect();
                tree.assign(partition, &keys, stamp);
                data = rest;
            }
            Edit::Remove(partition, records, pages) => {
                if records == 0 || records > tree.size().records {
                    return Err("invalid history removal".into());
                }
                let removed = match partition {
                    Some(p) => tree
                        .trim_bounded(p, IndexSize::default(), records, |_| true)
                        .removed(),
                    None => tree.sweep(IndexSize::default(), records, |_| true),
                };
                if removed != (IndexSize { pages, records }) {
                    return Err("history removal mismatch".into());
                }
            }
        }
    }
    Ok(previous)
}
