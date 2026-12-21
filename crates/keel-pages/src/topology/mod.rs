//! Compressed prefix topology and typed, host-owned metadata.
//!
//! [PrefixTree] owns its records and maintains the columns supplied by its
//! caller. The physical directory shares the segment and intrusive list
//! implementations, while keeping its own residency and pinning rules.
//!
//! A tuple attaches independent columns to the same ranges. Cheap values
//! stay in the record. Other values are borrowed from a [MetaColumn].
//!
//! ```
//! use keel_pages::{PageKey, topology::{Inline, MetaColumn, PrefixTree}};
//!
//! type Columns = (Inline<u64>, MetaColumn<String>);
//! let mut tree = PrefixTree::<u32, Columns>::default();
//! let keys = [PageKey(1), PageKey(2)];
//! tree.assign(7, &keys, (42, "session".into()));
//! let hit = tree.lookup(7, &keys, |(stamp, label)| stamp == 42 && label == "session");
//! assert_eq!(hit, 2);
//! ```
pub(crate) mod lru;
mod meta;
pub(crate) mod prefix;

pub use crate::index::PrefixTree;
pub use meta::{Inline, MetaAttachment, MetaColumn, RecordId};

pub use crate::catalog::{ReqNode, ReqNodeId, RequestTree};
