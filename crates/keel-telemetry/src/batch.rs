use keel_observability::{self as obs, Record};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::fmt;
use std::io::{self, Write};
use std::sync::mpsc::SyncSender;
use std::time::Instant;

const BYTES: usize = 64 * 1024;
const RECORDS: usize = 32;

/// A byte string lets postcard check the incoming size before copying the batch.
#[derive(Default, Clone)]
pub(super) struct Payload(Vec<u8>);

impl Serialize for Payload {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for Payload {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl de::Visitor<'_> for Visitor {
            type Value = Payload;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a nonempty telemetry payload up to 64 KiB")
            }
            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
                if bytes.is_empty() || bytes.len() > BYTES {
                    return Err(E::invalid_length(bytes.len(), &self));
                }
                Ok(Payload(bytes.to_vec()))
            }
        }
        deserializer.deserialize_bytes(Visitor)
    }
}

impl Write for Payload {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > BYTES - self.0.len() {
            return Err(io::ErrorKind::WriteZero.into());
        }
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Payload {
    fn append(&mut self, record: &Record) -> bool {
        let start = self.0.len();
        if start != 0 && start < BYTES {
            self.0.push(b'\n');
        }
        if serde_json::to_writer(&mut *self, record).is_err() {
            self.0.truncate(start);
            return false;
        }
        true
    }

    pub(super) fn decode(self, peer: &str) -> Option<Vec<Record>> {
        let mut records = Vec::new();
        for row in self.0.split(|&b| b == b'\n') {
            if records.len() == RECORDS {
                return None;
            }
            let record: Record = serde_json::from_slice(row).ok()?;
            if record.source != peer || !valid(&record) {
                return None;
            }
            records.push(record);
        }
        Some(records)
    }
}

fn valid(r: &Record) -> bool {
    fn name(s: &str) -> bool {
        !s.is_empty()
            && s.len() <= 128
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b':'))
    }
    (r.request_id.is_empty()
        || (r.request_id.len() == 32 && r.request_id.bytes().all(|b| b.is_ascii_hexdigit())))
        && (r.req_id.is_empty()
            || (r.req_id.len() <= 20
                && r.req_id.bytes().all(|b| b.is_ascii_digit())
                && r.req_id.parse::<u64>().is_ok()))
        && r.instance.len() <= 128
        && name(&r.component)
        && name(&r.event)
        && matches!(
            r.level.as_str(),
            "trace" | "debug" | "info" | "warn" | "error" | "audit"
        )
        && r.fields.len() <= 128
        && r.fields
            .iter()
            .all(|(k, v)| name(k) && !v.is_array() && !v.is_object())
}

pub(super) struct Batch {
    pub created: Instant,
    pub count: usize,
    pub payload: Payload,
}

impl Batch {
    fn new() -> Self {
        Self {
            created: Instant::now(),
            count: 0,
            payload: Payload::default(),
        }
    }
    fn append(&mut self, record: &Record) -> bool {
        if self.count == RECORDS || !self.payload.append(record) {
            return false;
        }
        self.count += 1;
        true
    }

    pub(super) fn merge(&mut self, next: &Self) -> bool {
        if self.count + next.count > RECORDS
            || self.payload.0.len() + 1 + next.payload.0.len() > BYTES
        {
            return false;
        }
        self.payload.0.push(b'\n');
        self.payload.0.extend_from_slice(&next.payload.0);
        self.count += next.count;
        true
    }

    fn enqueue(self, tx: &SyncSender<Self>) -> bool {
        let count = self.count;
        if count > 0 && tx.try_send(self).is_err() {
            obs::count("keel_telemetry_dropped_total", count as u64);
            return false;
        }
        true
    }
}

pub(super) fn submit(tx: &SyncSender<Batch>, records: &[Record]) {
    let mut batch = Batch::new();
    for (i, record) in records.iter().enumerate() {
        if !valid(record) {
            obs::count("keel_telemetry_invalid_records_total", 1);
            continue;
        }
        if batch.append(record) {
            continue;
        }
        if batch.count != 0 {
            if !batch.enqueue(tx) {
                obs::count("keel_telemetry_dropped_total", (records.len() - i) as u64);
                return;
            }
            batch = Batch::new();
            if batch.append(record) {
                continue;
            }
        }
        obs::count("keel_telemetry_oversized_total", 1);
    }
    batch.enqueue(tx);
}
