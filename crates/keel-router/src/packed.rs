//! Bulk fields in binary Link payloads. Chained hashes are uniformly
//! distributed. Token IDs tend to fit a small width within a local block.
use crate::PageKey;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

pub(crate) mod keys {
    use super::*;

    pub fn serialize<S: Serializer>(keys: &[PageKey], s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            return keys.serialize(s);
        }
        #[cfg(target_endian = "little")]
        {
            const _: () = assert!(std::mem::size_of::<PageKey>() == 16);
            // SAFETY: PageKey is a single u128 (16 bytes, no padding) and on
            // little-endian targets its in-memory representation matches to_le_bytes().
            let bytes =
                unsafe { std::slice::from_raw_parts(keys.as_ptr().cast::<u8>(), keys.len() * 16) };
            return s.serialize_bytes(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut bytes = Vec::with_capacity(keys.len() * 16);
            for key in keys {
                bytes.extend_from_slice(&key.0.to_le_bytes());
            }
            s.serialize_bytes(&bytes)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<PageKey>, D::Error> {
        if d.is_human_readable() {
            return Vec::deserialize(d);
        }
        let bytes = <&[u8]>::deserialize(d)?;
        if !bytes.len().is_multiple_of(16) {
            return Err(D::Error::custom("partial page key"));
        }
        Ok(bytes
            .chunks_exact(16)
            .map(|chunk| PageKey(u128::from_le_bytes(chunk.try_into().unwrap())))
            .collect())
    }
}

pub(crate) mod tokens {
    use super::*;
    const BLOCK: usize = 128;

    fn append<const N: usize>(out: &mut Vec<u8>, block: &[u32]) {
        let mut encoded = [0; BLOCK * 4 + 1];
        encoded[0] = N as u8;
        for (&id, dst) in block.iter().zip(encoded[1..].chunks_exact_mut(N)) {
            dst.copy_from_slice(&id.to_le_bytes()[..N]);
        }
        out.extend_from_slice(&encoded[..1 + block.len() * N]);
    }

    pub fn serialize<S: Serializer>(tokens: &[u32], s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            return tokens.serialize(s);
        }
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|cell| {
            let mut bytes = cell.take();
            bytes.clear();
            let needed = tokens.len() * 3 + tokens.len().div_ceil(BLOCK);
            if bytes.capacity() < needed {
                bytes.reserve(needed);
            }
            for block in tokens.chunks(BLOCK) {
                let bits = block.iter().fold(0, |a, &id| a | id);
                match bits {
                    0..=0xff => append::<1>(&mut bytes, block),
                    0x100..=0xffff => append::<2>(&mut bytes, block),
                    0x10000..=0xffffff => append::<3>(&mut bytes, block),
                    _ => append::<4>(&mut bytes, block),
                }
            }
            let res = s.serialize_bytes(&bytes);
            if bytes.capacity() <= 4 * 1024 * 1024 {
                cell.replace(bytes);
            }
            res
        })
    }

    fn read<const N: usize>(out: &mut Vec<u32>, bytes: &[u8]) {
        out.extend(bytes.chunks_exact(N).map(|id| {
            let mut raw = [0; 4];
            raw[..N].copy_from_slice(id);
            u32::from_le_bytes(raw)
        }));
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u32>, D::Error> {
        if d.is_human_readable() {
            return Vec::deserialize(d);
        }
        let mut bytes = <&[u8]>::deserialize(d)?;
        let mut tokens = Vec::with_capacity(bytes.len() / 2);
        while let Some((&width, body)) = bytes.split_first() {
            let width = width as usize;
            if !(1..=4).contains(&width) {
                return Err(D::Error::custom("invalid token width"));
            }
            let (block, rest) = body.split_at((width * BLOCK).min(body.len()));
            if block.is_empty() || !block.len().is_multiple_of(width) {
                return Err(D::Error::custom("partial token block"));
            }
            match width {
                1 => read::<1>(&mut tokens, block),
                2 => read::<2>(&mut tokens, block),
                3 => read::<3>(&mut tokens, block),
                _ => read::<4>(&mut tokens, block),
            }
            bytes = rest;
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    struct Arrays {
        #[serde(with = "tokens")]
        ids: Vec<u32>,
        #[serde(with = "keys")]
        keys: Vec<PageKey>,
    }

    #[test]
    fn round_trip_mixed_widths_and_partial_tail() {
        let mut ids = Vec::new();
        for top in [255, 256, 65535, 65536, 0xff_ffff, 0x100_0000, u32::MAX] {
            ids.extend((0..128).map(|n| top - n));
        }
        ids.push(0);
        let keys: Vec<_> = [0, 1, u64::MAX as u128, u128::MAX].map(PageKey).to_vec();
        for n in [0, 1, 127, 128, 129, ids.len() - 1, ids.len()] {
            let a = Arrays {
                ids: ids[..n].to_vec(),
                keys: keys.clone(),
            };
            let data = postcard::to_stdvec(&a).unwrap();
            assert_eq!(postcard::from_bytes::<Arrays>(&data).unwrap(), a);
            assert_eq!(
                serde_json::from_slice::<Arrays>(&serde_json::to_vec(&a).unwrap()).unwrap(),
                a
            );
        }
    }

    #[test]
    fn postcard_bytes_include_packed_lengths_and_little_endian_values() {
        let keys: Vec<_> = (0..9).map(|i| PageKey((i << 120) | 0x1234)).collect();
        let mut ids = vec![0x42; 128];
        ids.extend([0x0102_0304, 0]);
        let input = Arrays { ids, keys };
        // 138 token bytes, then 144 key bytes, each prefixed by a postcard varint.
        let mut bytes = vec![0x8a, 1, 1];
        bytes.extend([0x42; 128]);
        bytes.extend([4, 4, 3, 2, 1, 0, 0, 0, 0, 0x90, 1]);
        for key in &input.keys {
            bytes.extend(key.0.to_le_bytes());
        }
        assert_eq!(postcard::to_stdvec(&input).unwrap(), bytes);
        assert_eq!(postcard::from_bytes::<Arrays>(&bytes).unwrap(), input);
    }

    #[test]
    fn malformed_blocks_and_partial_keys_fail_decoding() {
        for data in [
            &[1, 0, 0][..],
            &[2, 5, 1, 0],
            &[2, 2, 0, 0],
            &[3, 3, 0, 0, 0],
            &[0, 1, 1],
        ] {
            assert!(postcard::from_bytes::<Arrays>(data).is_err());
        }
    }
}
