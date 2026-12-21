//! DeepSeek V4.1 master handoff contract. The model owns the state inventory,
//! compatibility tuple and row format. See docs/protocols/deepseek-v41-migration.md.

use keel_migrate::{Error, Mode, Protocol, Section};
use serde::{Deserialize, Serialize};

use super::wire::DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST;

mod binding;
mod host;
mod tree;
pub use binding::profile;

/// Derived from the effective deployment and negotiated worker contracts.
/// Process-local addresses, release paths and listener settings are excluded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Binding {
    pub model_id: String,
    pub checkpoint: [u8; 32],
    pub tokenizer: [u8; 32],
    pub cache_layout: [u8; 32],
    pub frontier_restore: String,
    pub job_codec: [u8; 32],
    pub billing: [u8; 32],
    pub worker_control: [u8; 32],
    pub policies: [u8; 32],
    pub row_schemas: [u8; 32],
}

/// The enum order is part of the v2 postcard encoding. Each table owns
/// one key space. Local and drained sections have no wire representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Table {
    Configuration,
    Members,
    Layouts,
    Allocators,
    Participants,
    Directory,
    Grants,
    Frontiers,
    IoFences,
    Jobs,
    Queues,
    Execution,
    Media,
    Resources,
    Scheduling,
    Accounting,
    Chunks,
    Effects,
    Management,
}

impl Table {
    pub fn id(self) -> u16 {
        self as u16 + 1
    }
}

/// One canonical object image or tombstone. Keys include the owning scope
/// and allocation generation so recycled slot numbers cannot alias old work.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row {
    pub table: Table,
    pub key: Vec<u8>,
    pub revision: u64,
    #[serde(with = "image_bytes")]
    pub image: Option<Vec<u8>>,
}

// Postcard byte strings encode exactly like Vec<u8>, but reach the hash
// and transport writers in a single call per block.
mod image_bytes {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    struct Bytes<'a>(&'a [u8]);
    impl Serialize for Bytes<'_> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            s.serialize_bytes(self.0)
        }
    }

    pub fn serialize<S: Serializer>(image: &Option<Vec<u8>>, s: S) -> Result<S::Ok, S::Error> {
        image.as_deref().map(Bytes).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec<u8>>, D::Error> {
        if d.is_human_readable() {
            return Option::<Vec<u8>>::deserialize(d);
        }
        let image = Option::<&[u8]>::deserialize(d)?;
        if image.is_some_and(|bytes| bytes.len() > super::host::BLOCK) {
            return Err(serde::de::Error::custom("oversized migration block"));
        }
        Ok(image.map(<[u8]>::to_vec))
    }
}

/// Validate against the pre-transaction image before staging any writes.
/// The lookup returns the revision and presence bit, including deletion floors.
/// A shadow must also check the decoded object graph before committing.
pub fn validate_changes(
    rows: &[Row],
    mut previous: impl FnMut(Table, &[u8]) -> Option<(u64, bool)>,
) -> Result<(), Error> {
    let mut seen = std::collections::BTreeSet::new();
    for row in rows {
        let id = MasterV2::section(row, false).ok_or(Error::Record)?;
        let (revision, present) = previous(row.table, &row.key).unwrap_or((0, false));
        if !seen.insert((id, &row.key))
            || revision.checked_add(1) != Some(row.revision)
            || (row.image.is_none() && !present)
        {
            return Err(Error::Record);
        }
    }
    Ok(())
}

pub struct MasterV2;

impl Protocol for MasterV2 {
    type Binding = Binding;
    type Record = Row;
    const FAMILY: &'static str = "keel.deepseek_v41.master";
    const VERSION: u32 = 2;

    fn sections() -> Vec<Section> {
        use Mode::*;
        let section = |id, name: &str, mode, requires: &[u16]| Section {
            id,
            name: name.into(),
            mode,
            requires: requires.to_vec(),
        };
        vec![
            section(Table::Configuration.id(), "configuration", Fixed, &[]),
            section(Table::Members.id(), "membership", Fixed, &[1]),
            section(Table::Layouts.id(), "layouts", Fixed, &[2]),
            section(Table::Allocators.id(), "allocators", Live, &[3]),
            section(Table::Participants.id(), "participants", Live, &[2, 4]),
            section(Table::Directory.id(), "directory", Live, &[3, 4]),
            section(Table::Grants.id(), "grants", Live, &[6]),
            section(Table::Frontiers.id(), "frontiers", Live, &[6, 7]),
            section(Table::IoFences.id(), "io_fences", Live, &[5, 7, 8]),
            section(Table::Jobs.id(), "jobs", Live, &[5]),
            section(Table::Queues.id(), "queues", Live, &[7, 10]),
            section(Table::Execution.id(), "execution", Live, &[9, 10, 11]),
            section(Table::Media.id(), "media", Live, &[5, 10, 12]),
            section(Table::Resources.id(), "resources", Live, &[2, 12]),
            section(Table::Scheduling.id(), "scheduling", Live, &[11, 14]),
            section(Table::Accounting.id(), "accounting", Live, &[10, 12]),
            section(Table::Chunks.id(), "chunks", Live, &[5]),
            section(Table::Effects.id(), "effects", Live, &[9, 12, 13, 16, 17]),
            section(Table::Management.id(), "management", Live, &[14, 18]),
            section(20, "transitions", Drain, &[]),
            section(21, "native_execution", Drain, &[]),
            section(22, "control_sessions", Rebind, &[5, 18]),
            section(23, "indices_and_timers", Rebuild, &[19]),
            section(24, "gateway_streams", Local, &[5]),
            section(25, "worker_memory", Local, &[3]),
            section(26, "diagnostics", Local, &[]),
        ]
    }

    fn validate_binding(b: &Binding) -> bool {
        !b.model_id.trim().is_empty()
            && b.frontier_restore == DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST
            && [
                b.checkpoint,
                b.tokenizer,
                b.cache_layout,
                b.job_codec,
                b.billing,
                b.worker_control,
                b.policies,
                b.row_schemas,
            ]
            .iter()
            .all(|digest| *digest != [0; 32])
    }

    fn section(row: &Row, snapshot: bool) -> Option<u16> {
        let image_ok = match &row.image {
            Some(bytes) => !bytes.is_empty(),
            None => !snapshot,
        };
        (row.revision != 0 && !row.key.is_empty() && image_ok).then_some(row.table.id())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_migrate::{Body, Frame, Transfer, offer};

    fn binding() -> Binding {
        Binding {
            model_id: "test".into(),
            checkpoint: [1; 32],
            tokenizer: [2; 32],
            cache_layout: [3; 32],
            frontier_restore: DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST.into(),
            job_codec: [4; 32],
            billing: [5; 32],
            worker_control: [6; 32],
            policies: [7; 32],
            row_schemas: [8; 32],
        }
    }

    #[test]
    fn profile_requires_real_layouts_and_a_matching_frontier_contract() {
        let mut b = binding();
        let hello = offer::<MasterV2>(b.clone()).unwrap();
        let bytes = postcard::to_stdvec(&hello).unwrap();
        assert_eq!(
            postcard::from_bytes::<keel_migrate::Offer<Binding>>(&bytes).unwrap(),
            hello
        );
        b.cache_layout = [0; 32];
        assert!(offer::<MasterV2>(b.clone()).is_err());
        b.cache_layout = [3; 32];
        b.frontier_restore.clear();
        assert!(offer::<MasterV2>(b).is_err());
    }

    #[test]
    fn tombstones_are_only_valid_in_deltas() {
        let row = Row {
            table: Table::Execution,
            key: vec![1],
            revision: 2,
            image: None,
        };
        assert_eq!(MasterV2::section(&row, true), None);
        assert_eq!(MasterV2::section(&row, false), Some(12));
        let frame = Frame {
            transfer: Transfer {
                cluster: 1,
                attempt: 2,
                source_epoch: 3,
                target_epoch: 4,
                term: 5,
                base: 6,
            },
            body: Body::Batch {
                position: 7,
                changes: vec![row],
            },
        };
        let bytes = postcard::to_stdvec(&frame).unwrap();
        assert!(postcard::from_bytes::<Frame<Row>>(&bytes).unwrap() == frame);
    }

    #[test]
    fn reject_a_partial_reservation_then_accept_the_complete_transition() {
        use keel_migrate::{Receiver, Seal, Shadow};
        use std::collections::BTreeMap;

        // In this trace one live preparation owns one grant and one command.
        #[derive(Default)]
        struct Trace(BTreeMap<u16, (u64, bool)>);
        impl Shadow<Row> for Trace {
            fn stage(&mut self, _: u16, rows: &[Row], _: bool) -> Result<(), Error> {
                assert!(rows.is_empty());
                Ok(())
            }
            fn apply(&mut self, _: u64, rows: &[Row]) -> Result<(), Error> {
                validate_changes(rows, |table, _| self.0.get(&table.id()).copied())?;
                let mut next = self.0.clone();
                for row in rows {
                    next.insert(row.table.id(), (row.revision, row.image.is_some()));
                }
                let live = |t: Table| next.get(&t.id()).is_some_and(|(_, present)| *present);
                if live(Table::Grants) != live(Table::Execution)
                    || live(Table::Execution) != live(Table::Effects)
                {
                    return Err(Error::Verification);
                }
                self.0 = next;
                Ok(())
            }
            fn verify(&mut self, _: Transfer, _: &Seal) -> Result<(), Error> {
                Err(Error::Verification)
            }
        }
        let transfer = Transfer {
            cluster: 1,
            attempt: 2,
            source_epoch: 3,
            target_epoch: 4,
            term: 1,
            base: 10,
        };
        let offer = offer::<MasterV2>(binding()).unwrap();
        let mut rx =
            Receiver::<MasterV2, _>::new(transfer, binding(), &offer, Trace::default()).unwrap();
        for section in offer.sections {
            if matches!(section.mode, Mode::Fixed | Mode::Live) {
                rx.accept(Frame {
                    transfer,
                    body: Body::Base {
                        section: section.id,
                        part: 0,
                        last: true,
                        rows: vec![],
                    },
                })
                .unwrap();
            }
        }
        let batch = |position, changes| Frame {
            transfer,
            body: Body::Batch { position, changes },
        };
        let rows = |revision, create: bool| {
            [Table::Grants, Table::Execution, Table::Effects]
                .map(|table| Row {
                    table,
                    key: vec![42],
                    revision,
                    image: create.then(|| vec![1]),
                })
                .to_vec()
        };
        let mut partial = rows(1, true);
        partial.pop();
        assert_eq!(rx.accept(batch(11, partial)), Err(Error::Verification));
        assert_eq!(rx.applied(), Some(10));
        rx.accept(batch(11, rows(1, true))).unwrap();
        let mut stale = rows(2, false);
        stale[2].revision = 1;
        assert_eq!(rx.accept(batch(12, stale)), Err(Error::Record));
        rx.accept(batch(12, rows(2, false))).unwrap();
        assert_eq!(rx.accept(batch(13, rows(1, true))), Err(Error::Record));
        assert_eq!(rx.accept(batch(13, rows(3, false))), Err(Error::Record));
        rx.accept(batch(13, rows(3, true))).unwrap();
    }
}
