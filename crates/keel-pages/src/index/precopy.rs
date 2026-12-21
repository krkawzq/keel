//! Cooperatively copy the inline snapshot inputs. Children, hash tables and
//! maintenance lists are derived state and need not be cloned on the owner.
use super::*;
use crate::{
    Slab,
    prefix::{Children, Node},
};
use std::{
    io::{self, Write},
    sync::Arc,
};

struct CopyRows<T> {
    len: usize,
    data: Vec<T>,
}
impl<T> CopyRows<T> {
    fn start(src: &mut Slab<T>) -> Self {
        src.start();
        let len = src.len();
        Self {
            len,
            data: Vec::with_capacity(len + (len / 16).clamp(16, 1 << 20)),
        }
    }
    fn advance(
        &mut self,
        src: &Slab<T>,
        limit: usize,
        project: fn(&T) -> T,
    ) -> Result<bool, String> {
        let end = self.len.min(self.data.len() + limit);
        self.data.extend(
            src.get(self.data.len()..end)
                .ok_or("prefix slab shrank")?
                .iter()
                .map(project),
        );
        Ok(end == self.len)
    }
    fn finish(mut self, src: &mut Slab<T>, project: fn(&T) -> T) -> Result<Slab<T>, String> {
        if self.data.len() != self.len {
            return Err("incomplete prefix copy".into());
        }
        for id in src.changes()? {
            let i = id as usize;
            if i == self.data.len() {
                self.data.push(project(&src[i]));
            } else {
                *self.data.get_mut(i).ok_or("invalid prefix row")? = project(&src[i]);
            }
        }
        src.stop();
        Ok(self.data.into())
    }
}

fn segment(n: &Node<Segment>) -> Node<Segment> {
    Node {
        parent: n.parent,
        start: n.start,
        live: n.live,
        children: Children::new(),
        data: n.data.clone(),
    }
}

/// Use with the originating tree until frozen or cancelled.
pub struct PrefixCopy<S, V> {
    capture: Arc<()>,
    nodes: CopyRows<Node<Segment>>,
    records: CopyRows<Record<S, V>>,
    blocks: CopyRows<keys::Block>,
}

/// Read-only export input. Rebuild the optional dictionary off the scheduler.
pub struct FrozenPrefix<S, V: Copy>(PrefixIndex<S, V>);

impl<S: Copy + Eq + Hash, V: Copy + 'static> PrefixIndex<S, V> {
    pub fn begin_prefix_copy(&mut self) -> PrefixCopy<S, V> {
        let capture = Arc::new(());
        self.capture = Some(capture.clone());
        PrefixCopy {
            capture,
            nodes: CopyRows::start(&mut self.tree.entries),
            records: CopyRows::start(&mut self.records),
            blocks: CopyRows::start(&mut self.store.blocks),
        }
    }
    pub fn prefix_copy_active(&self) -> bool {
        self.capture.is_some()
    }
    pub fn cancel_prefix_copy(&mut self) {
        self.capture = None;
        self.records.stop();
        self.tree.entries.stop();
        self.store.blocks.stop();
    }
}
impl<S: Copy + Eq + Hash, V: Copy + 'static> PrefixCopy<S, V> {
    fn check(&self, src: &PrefixIndex<S, V>) -> Result<(), String> {
        if src
            .capture
            .as_ref()
            .is_some_and(|token| Arc::ptr_eq(token, &self.capture))
        {
            Ok(())
        } else {
            Err("prefix copy cancelled or source changed".into())
        }
    }

    pub fn advance(&mut self, src: &PrefixIndex<S, V>) -> Result<bool, String> {
        self.check(src)?;
        Ok(self.records.advance(&src.records, 32768, Clone::clone)?
            && self.nodes.advance(&src.tree.entries, 8192, segment)?
            && self.blocks.advance(&src.store.blocks, 4096, Clone::clone)?)
    }
    pub fn freeze(self, src: &mut PrefixIndex<S, V>) -> Result<FrozenPrefix<S, V>, String> {
        self.check(src)?;
        src.capture = None;
        let mut shadow = PrefixIndex::default();
        shadow.global = src.global;
        shadow.pages = src.pages;
        shadow.records = self.records.finish(&mut src.records, Clone::clone)?;
        shadow.tree.entries = self.nodes.finish(&mut src.tree.entries, segment)?;
        shadow.store.blocks = self.blocks.finish(&mut src.store.blocks, Clone::clone)?;
        Ok(FrozenPrefix(shadow))
    }
}

impl<S: Copy + Eq + Hash, V: Copy + 'static> FrozenPrefix<S, V> {
    pub fn write_snapshot<W: Write>(
        mut self,
        out: &mut W,
        encode: impl FnMut(&mut W, S, V) -> io::Result<()>,
    ) -> io::Result<IndexSize> {
        self.0.store.rebuild_snapshot_index();
        self.0.write_snapshot(out, |_, _| true, encode)
    }
}
