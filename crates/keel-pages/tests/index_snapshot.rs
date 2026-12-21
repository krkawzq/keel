use keel_pages::{IndexSize, PageKey, PrefixIndex};
use std::io::{self, Read, Write};

type Index = PrefixIndex<u32, u32>;

fn dump(index: &Index, filter: impl FnMut(u32, u32) -> bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    index
        .write_snapshot(&mut bytes, filter, |out, scope, value| {
            out.write_all(&scope.to_le_bytes())?;
            out.write_all(&value.to_le_bytes())
        })
        .unwrap();
    bytes
}

fn decode(r: &mut impl Read) -> io::Result<(u32, u32)> {
    let mut field = [0; 4];
    r.read_exact(&mut field)?;
    let scope = u32::from_le_bytes(field);
    r.read_exact(&mut field)?;
    Ok((scope, u32::from_le_bytes(field)))
}

fn load(mut input: &[u8], budget: IndexSize) -> io::Result<Index> {
    Index::read_snapshot(&mut input, budget, decode)
}

fn path(fork: usize, branch: u32) -> Vec<PageKey> {
    let mut key = PageKey(19);
    (0..127)
        .map(|i| {
            key = key.next(&[if i == fork { branch } else { 0 }], None);
            key
        })
        .collect()
}

#[test]
fn restart_preserves_ranges_and_both_eviction_orders() {
    let mut a = Index::default();
    let common = path(0, 0);
    for i in 1..180u32 {
        let branch = path(i as usize % 112, i);
        a.assign(i % 7, &branch, i / 10);
        a.assign(i % 7, &common[..(i % 85 + 1) as usize], i / 10);
        if i % 4 == 0 {
            a.sweep(IndexSize::default(), 2, |_| false);
        }
    }
    let data = dump(&a, |_, _| true);
    let mut b = load(&data, a.size()).unwrap();
    assert_eq!(a.size(), b.size());
    assert_eq!(data, dump(&b, |_, _| true));
    for i in 0..180u32 {
        let scope = i % 7;
        let branch = path(i as usize % 112, i);
        assert_eq!(
            a.lookup(scope, &branch, |t| t >= i / 15),
            b.lookup(scope, &branch, |t| t >= i / 15)
        );
        let limit = IndexSize {
            records: 30,
            pages: 700,
        };
        assert_eq!(
            a.trim(scope, limit, |_| true),
            b.trim(scope, limit, |_| true)
        );
        a.assign(scope, &branch, i + 20);
        b.assign(scope, &branch, i + 20);
        assert_eq!(
            a.sweep(IndexSize::default(), 3, |_| false),
            b.sweep(IndexSize::default(), 3, |_| false)
        );
        assert_eq!(dump(&a, |_, _| true), dump(&b, |_, _| true));
    }
}

#[test]
fn filter_drops_descendants_and_unselected_scope_data() {
    let mut a = Index::default();
    let key = path(0, 0);
    a.assign(1, &key, 1);
    a.assign(2, &key, 2);
    a.assign(1, &key[..83], 3);
    a.assign(1, &key[..30], 4);
    let data = dump(&a, |scope, v| scope == 1 && v != 3);
    let b = load(&data, a.size()).unwrap();
    assert_eq!(
        b.size(),
        IndexSize {
            records: 1,
            pages: 30
        }
    );
    assert_eq!(b.lookup(1, &key, |v| v == 4), 30);
    assert_eq!(b.lookup(2, &key, |_| true), 0);
    assert!(!data.windows(16).any(|raw| raw == key[30].0.to_le_bytes()));
    assert_eq!(
        load(&dump(&a, |_, _| false), IndexSize::default())
            .unwrap()
            .size(),
        IndexSize::default()
    );
}

#[test]
fn bad_structure_and_truncation_are_rejected_without_mutating_input() {
    let mut a = Index::default();
    a.assign(1, &path(0, 0)[..4], 1);
    let data = dump(&a, |_, _| true);
    for n in 0..data.len() {
        assert!(load(&data[..n], a.size()).is_err());
    }
    for offset in [0, 4, 8] {
        let mut bad = data.clone();
        bad[offset] = 255;
        assert!(load(&bad, a.size()).is_err());
    }
    let mut dup = data[..data.len() - 4].to_vec();
    dup.extend_from_slice(&data);
    assert!(
        load(
            &dup,
            IndexSize {
                records: 2,
                pages: 8
            }
        )
        .is_err()
    );
    assert!(load(&data, IndexSize::default()).is_err());
    assert_eq!(data, dump(&a, |_, _| true));
}

#[test]
fn bounded_restore_charges_key_blocks_while_streaming_one_long_run() {
    let keys: Vec<_> = (1..=16384).map(PageKey).collect();
    let mut index = Index::default();
    index.assign(1, &keys, 1);
    let data = dump(&index, |_, _| true);
    let mut input = data.as_slice();
    assert!(Index::read_snapshot_bounded(&mut input, index.size(), 4096, decode).is_err());
    assert!(
        data.len() - input.len() < 8192,
        "must stop within the first few aligned blocks"
    );
    let limit = index.active_bytes();
    assert!(
        Index::read_snapshot_bounded(&mut data.as_slice(), index.size(), limit - 1, decode)
            .is_err()
    );
    let restored =
        Index::read_snapshot_bounded(&mut data.as_slice(), index.size(), limit, decode).unwrap();
    assert_eq!(restored.lookup(1, &keys, |_| true), 16384);
}

#[test]
fn aligned_blocks_are_shared_in_the_stream_and_do_not_pin_removed_scopes() {
    let mut index = Index::default();
    let keys = path(0, 0);
    for n in 0..200 {
        index.assign(n, &keys[..96], n);
    }
    let mut data = dump(&index, |_, _| true);
    assert!(data.len() < 10_000);
    let mut restored = load(&data, index.size()).unwrap();
    for n in (1..200).rev() {
        restored.trim(n, IndexSize::default(), |_| true);
        assert_eq!(restored.lookup(0, &keys, |_| true), 96);
    }
    // The first full block has no valid predecessors.
    data[17..21].copy_from_slice(&1u32.to_le_bytes());
    assert!(load(&data, index.size()).is_err());
}
