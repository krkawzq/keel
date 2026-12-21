use keel_pages::{
    IndexSize, PageKey, PrefixIndex,
    topology::{Inline, MetaAttachment, MetaColumn, PrefixTree},
};
use std::{cell::Cell, io::Read, rc::Rc};

#[test]
fn retirement_does_not_touch_a_reused_row_or_a_foreign_column() {
    let mut col = MetaColumn::default();
    let mut other = MetaColumn::default();
    let id = col.insert(String::from("a"));
    let foreign = other.insert(String::from("b"));
    assert_eq!(col.remove(foreign), None);
    col.get_mut(id).unwrap().push('1');
    assert_eq!(col.remove(id).as_deref(), Some("a1"));
    let second = col.insert(String::from("c"));
    assert_ne!(id, second);
    assert!(col.get_mut(id).is_none());
    assert!(!col.detach(id));
    assert_eq!(col.get(second).unwrap(), "c");
    assert_eq!(other.get(foreign).unwrap(), "b");
}

#[test]
fn split_and_merge_keep_only_the_surviving_side_values() {
    struct Tracked(Rc<Cell<u32>>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    let drops = Rc::new(Cell::new(0));
    let a = [1, 2, 3, 4].map(PageKey);
    let b = [1, 2, 5].map(PageKey);
    let mut tree = PrefixTree::<u32, (Inline<u64>, MetaColumn<Tracked>)>::default();
    tree.assign_with(0, &a, |_| (1, Tracked(drops.clone())));
    let mut old = None;
    tree.visit_records(0, &a, |range, (_, id), (stamp, _)| {
        assert_eq!(range, 0..4);
        assert_eq!(stamp, 1);
        old = Some(id);
        true
    });
    let old = old.unwrap();
    tree.assign_with(0, &b, |_| (2, Tracked(drops.clone())));
    assert_eq!(tree.columns().1.len(), 3);
    assert_eq!(drops.get(), 0);
    let mut survivors = vec![];
    tree.visit_records(0, &b, |range, (_, id), (stamp, _)| {
        assert_eq!(stamp, 2);
        survivors.push((range, id));
        true
    });
    assert_eq!(survivors[0].0, 0..2);
    assert_eq!(survivors[1].0, 2..3);
    assert!(tree.columns().1.get(old).is_some());

    let removed = tree.sweep(IndexSize::default(), 1, |_| true);
    assert_eq!(removed.pages, 2);
    assert_eq!(drops.get(), 1);
    assert!(tree.columns().1.get(old).is_none());
    for (_, id) in &survivors {
        assert!(tree.columns().1.get(*id).is_some());
    }
    tree.assign_with(0, &b[..2], |_| (3, Tracked(drops.clone())));
    assert_eq!(drops.get(), 2);
    assert!(tree.columns().1.get(survivors[0].1).is_none());
    assert!(tree.columns().1.get(survivors[1].1).is_some());
    assert_eq!(tree.oldest().map(|(_, (stamp, _))| stamp), Some(2));
    tree.sweep(IndexSize::default(), u32::MAX, |_| true);
    assert_eq!(drops.get(), 4);
    assert_eq!(tree.active_bytes(), 0);
    assert!(tree.columns().1.is_empty());
}

#[test]
fn snapshots_encode_values_and_charge_live_columns_without_persisting_handles() {
    type Tree = PrefixTree<u8, MetaColumn<Box<u8>>>;
    let mut tree = Tree::default();
    let keys = [1, 2, 3].map(PageKey);
    tree.assign(7, &keys, Box::new(3));
    assert_eq!(tree.observe(7, &keys[..2], Box::new(5), |n| **n == 3), 2);
    let mut before = None;
    tree.visit_records(7, &keys, |_, id, _| {
        before = Some(id);
        true
    });
    let mut data = Vec::new();
    let size = tree
        .write_snapshot(
            &mut data,
            |_, _| true,
            |out, scope, value| {
                out.extend_from_slice(&[scope, **value]);
                Ok(())
            },
        )
        .unwrap();
    let load = |bound| {
        Tree::read_snapshot_bounded(&mut data.as_slice(), size, bound, |r| {
            let mut b = [0; 2];
            r.read_exact(&mut b)?;
            Ok((b[0], Box::new(b[1])))
        })
    };
    assert!(tree.active_bytes() <= tree.memory());
    assert!(load(tree.active_bytes() - 1).is_err());
    let restored = load(tree.active_bytes()).unwrap();
    assert_eq!(restored.size(), size);
    assert!(restored.columns().get(before.unwrap()).is_none());
    assert_eq!(restored.lookup(7, &keys, |n| **n == 5), 2);
    assert_eq!(restored.lookup(7, &keys, |n| **n > 0), 3);

    let mut stamps = PrefixIndex::default();
    stamps.assign(7u8, &keys, 3u64);
    stamps.assign(7, &keys[..2], 5);
    assert_eq!(stamps.columns().memory(), 0);
    assert!(tree.active_bytes() > stamps.active_bytes());
}
