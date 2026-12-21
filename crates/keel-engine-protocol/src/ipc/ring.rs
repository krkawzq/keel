use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use super::shm::{SharedRings, Signal};

pub(crate) const REC_HEADER: usize = 8;
const TAG_PADDING: u16 = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Record {
    pub(crate) tag: u16,
    pub(crate) flags: u16,
    pub(crate) bytes: Vec<u8>,
}

fn pack_header(total_bytes: usize, tag: u16, flags: u16) -> u64 {
    (total_bytes as u64) | (u64::from(tag) << 32) | (u64::from(flags) << 48)
}

fn unpack_header(word: u64) -> (usize, u16, u16) {
    let total = (word & 0xffff_ffff) as usize;
    let tag = ((word >> 32) & 0xffff) as u16;
    let flags = ((word >> 48) & 0xffff) as u16;
    (total, tag, flags)
}

struct End {
    rings: Arc<SharedRings>,
    commands: bool,
    signal: Signal,
}

impl End {
    fn cap(&self) -> usize {
        self.rings.capacity(self.commands)
    }

    fn pos(&self, cursor: u64) -> usize {
        (cursor % self.cap() as u64) as usize
    }
}

pub(crate) struct Writer {
    end: End,
    tail: u64,
    seen_head: u64,
    published_tail: u64,
}

impl Writer {
    pub(crate) fn new(rings: Arc<SharedRings>, commands: bool, signal: Signal) -> Self {
        Self {
            end: End {
                rings,
                commands,
                signal,
            },
            tail: 0,
            seen_head: 0,
            published_tail: 0,
        }
    }

    pub(crate) fn max_payload(&self) -> usize {
        self.end.cap() - REC_HEADER
    }

    pub(crate) fn try_push(
        &mut self,
        tag: u16,
        flags: u16,
        bytes: &[u8],
    ) -> Result<bool, &'static str> {
        let ok = self.push_buffered(tag, flags, bytes)?;
        self.flush();
        Ok(ok)
    }

    pub(crate) fn push_buffered(
        &mut self,
        tag: u16,
        flags: u16,
        bytes: &[u8],
    ) -> Result<bool, &'static str> {
        if tag == TAG_PADDING || bytes.len() > self.max_payload() {
            return Err("invalid ring record tag or payload size");
        }
        let size = (REC_HEADER + bytes.len()).next_multiple_of(REC_HEADER);
        let mut pos = self.end.pos(self.tail);
        let remaining = self.end.cap() - pos;
        let padding = if size > remaining { remaining } else { 0 };
        if padding != 0 && !self.has_space(padding + size)? {
            if self.has_space(padding)? {
                self.end
                    .rings
                    .word(self.end.commands, pos)
                    .store(pack_header(padding, TAG_PADDING, 0), Ordering::Relaxed);
                self.advance(padding)?;
            }
            return Ok(false);
        }
        if padding != 0 {
            self.end
                .rings
                .word(self.end.commands, pos)
                .store(pack_header(padding, TAG_PADDING, 0), Ordering::Relaxed);
            pos = 0;
        } else if !self.has_space(size)? {
            return Ok(false);
        }
        self.end
            .rings
            .word(self.end.commands, pos)
            .store(pack_header(size, tag, flags), Ordering::Relaxed);
        if !bytes.is_empty() {
            let dst = self
                .end
                .rings
                .word(self.end.commands, pos + REC_HEADER)
                .as_ptr()
                .cast::<u8>();
            let pad_tail = (size - REC_HEADER) - bytes.len();
            // SAFETY: `[pos, pos + size)` is contiguous within the ring buffer (`size <= remaining`)
            // and `has_space` guarantees it does not overlap unread bytes owned by `Reader`.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                if pad_tail != 0 {
                    std::ptr::write_bytes(dst.add(bytes.len()), 0, pad_tail);
                }
            }
        }
        self.advance(size + padding)?;
        Ok(true)
    }

    fn refresh_room(&mut self) -> Result<usize, &'static str> {
        let head = self
            .end
            .rings
            .ctl(self.end.commands)
            .head
            .load(Ordering::Acquire);
        if head < self.seen_head
            || head > self.published_tail
            || !head.is_multiple_of(REC_HEADER as u64)
        {
            return Err("corrupted peer ring head");
        }
        self.seen_head = head;
        let used = self.tail - head;
        if used > self.end.cap() as u64 {
            return Err("peer ring head exceeds capacity");
        }
        Ok(self.end.cap() - used as usize)
    }

    fn room_at_least(&mut self, needed: usize) -> Result<bool, &'static str> {
        let cached_used = (self.tail - self.seen_head) as usize;
        if self.end.cap() - cached_used >= needed {
            return Ok(true);
        }
        Ok(self.refresh_room()? >= needed)
    }

    fn has_space(&mut self, needed: usize) -> Result<bool, &'static str> {
        if self.room_at_least(needed)? {
            return Ok(true);
        }
        self.end
            .rings
            .ctl(self.end.commands)
            .space_wait
            .store(1, Ordering::Relaxed);
        // Dekker barrier: pair with Reader's `head.store(Release); fence(SeqCst); space_wait.load(Acquire)`.
        fence(Ordering::SeqCst);
        Ok(self.refresh_room()? >= needed)
    }

    fn advance(&mut self, n: usize) -> Result<(), &'static str> {
        self.tail = self
            .tail
            .checked_add(n as u64)
            .ok_or("ring tail overflow")?;
        Ok(())
    }

    pub(crate) fn flush(&mut self) {
        if self.tail == self.published_tail {
            return;
        }
        self.published_tail = self.tail;
        let ctl = self.end.rings.ctl(self.end.commands);
        ctl.tail.store(self.tail, Ordering::Release);
        // Dekker barrier: prevent `data_wait` load from reordering before `tail` store.
        fence(Ordering::SeqCst);
        if ctl.data_wait.load(Ordering::Acquire) != 0
            && ctl.data_wait.swap(0, Ordering::AcqRel) != 0
        {
            self.end.signal.notify();
        }
    }
}

pub(crate) struct Reader {
    end: End,
    head: u64,
    seen_tail: u64,
}

impl Reader {
    pub(crate) fn new(rings: Arc<SharedRings>, commands: bool, signal: Signal) -> Self {
        Self {
            end: End {
                rings,
                commands,
                signal,
            },
            head: 0,
            seen_tail: 0,
        }
    }

    fn refresh_available(&mut self) -> Result<usize, &'static str> {
        let tail = self
            .end
            .rings
            .ctl(self.end.commands)
            .tail
            .load(Ordering::Acquire);
        if tail < self.seen_tail || tail < self.head || !tail.is_multiple_of(REC_HEADER as u64) {
            return Err("corrupted peer ring tail");
        }
        let avail = tail - self.head;
        if avail > self.end.cap() as u64 {
            return Err("peer ring tail exceeds capacity");
        }
        self.seen_tail = tail;
        Ok(avail as usize)
    }

    fn available_at_least(&mut self, needed: usize) -> Result<usize, &'static str> {
        let cached = (self.seen_tail - self.head) as usize;
        if cached >= needed {
            return Ok(cached);
        }
        self.refresh_available()
    }

    pub(crate) fn try_pop(&mut self) -> Result<Option<Record>, &'static str> {
        let mut bytes = Vec::new();
        match self.try_pop_into(&mut bytes)? {
            Some((tag, flags)) => Ok(Some(Record { tag, flags, bytes })),
            None => Ok(None),
        }
    }

    pub(crate) fn try_pop_into(
        &mut self,
        out: &mut Vec<u8>,
    ) -> Result<Option<(u16, u16)>, &'static str> {
        loop {
            let mut avail = self.available_at_least(REC_HEADER)?;
            if avail < REC_HEADER {
                self.end
                    .rings
                    .ctl(self.end.commands)
                    .data_wait
                    .store(1, Ordering::Relaxed);
                // Dekker barrier: pair with Writer's `tail.store(Release); fence(SeqCst); data_wait.load(Acquire)`.
                fence(Ordering::SeqCst);
                avail = self.refresh_available()?;
                if avail < REC_HEADER {
                    return Ok(None);
                }
            }
            let pos = self.end.pos(self.head);
            let hdr_word = self
                .end
                .rings
                .word(self.end.commands, pos)
                .load(Ordering::Relaxed);
            let (total, tag, flags) = unpack_header(hdr_word);
            let remaining = self.end.cap() - pos;
            if total < REC_HEADER || !total.is_multiple_of(REC_HEADER) || total > remaining {
                return Err("corrupted ring record header");
            }
            if total > avail {
                avail = self.refresh_available()?;
                if total > avail {
                    return Err("corrupted ring record header");
                }
            }
            if tag == TAG_PADDING {
                self.advance(total)?;
                continue;
            }
            let payload_len = total - REC_HEADER;
            out.clear();
            if payload_len > 0 {
                out.reserve(payload_len);
                let src = self
                    .end
                    .rings
                    .word(self.end.commands, pos + REC_HEADER)
                    .as_ptr()
                    .cast::<u8>();
                // SAFETY: `pos + total <= cap` and `total <= avail` guarantee `[pos + REC_HEADER, pos + total)`
                // was written by Writer before `tail.store(Release)` observed by `refresh_available(Acquire)`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), payload_len);
                    out.set_len(payload_len);
                }
            }
            self.advance(total)?;
            return Ok(Some((tag, flags)));
        }
    }

    fn advance(&mut self, n: usize) -> Result<(), &'static str> {
        self.head = self
            .head
            .checked_add(n as u64)
            .ok_or("ring head overflow")?;
        let ctl = self.end.rings.ctl(self.end.commands);
        ctl.head.store(self.head, Ordering::Release);
        // Dekker barrier: prevent `space_wait` load from reordering before `head` store.
        fence(Ordering::SeqCst);
        if ctl.space_wait.load(Ordering::Acquire) != 0
            && ctl.space_wait.swap(0, Ordering::AcqRel) != 0
        {
            self.end.signal.notify();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spsc_ring_multithreaded_stress_wraparound_and_order() {
        let (rings, _fd) = SharedRings::create(8192, 8192).expect("create rings");
        let sig = Signal::new().expect("signal");
        let mut writer = Writer::new(rings.clone(), true, sig.clone());
        let mut reader = Reader::new(rings, true, sig);

        const COUNT: usize = 20_000;
        let producer = std::thread::spawn(move || {
            let mut payload = Vec::with_capacity(512);
            for i in 0..COUNT {
                let len = (i * 17) % 333; // exercises unaligned lengths 0..332 and padding zeroing
                payload.resize(len, 0);
                for (j, b) in payload.iter_mut().enumerate() {
                    *b = ((i + j) & 0xff) as u8;
                }
                while !writer.try_push(1, (i & 0xffff) as u16, &payload).unwrap() {
                    std::thread::yield_now();
                }
            }
        });

        let mut scratch = Vec::with_capacity(512);
        for i in 0..COUNT {
            let (tag, flags) = loop {
                if let Some(hdr) = reader.try_pop_into(&mut scratch).unwrap() {
                    break hdr;
                }
                std::thread::yield_now();
            };
            assert_eq!(tag, 1);
            assert_eq!(flags, (i & 0xffff) as u16);
            let expected_len = (i * 17) % 333;
            assert_eq!(scratch.len(), expected_len.next_multiple_of(REC_HEADER));
            for (j, &b) in scratch[..expected_len].iter().enumerate() {
                assert_eq!(b, ((i + j) & 0xff) as u8);
            }
            assert!(
                scratch[expected_len..].iter().all(|&b| b == 0),
                "alignment padding must be zeroed"
            );
        }
        producer.join().unwrap();
    }

    #[test]
    #[ignore]
    fn bench_shm_ring_throughput() {
        use std::time::Instant;

        let (rings, _fd) = SharedRings::create(65536, 65536).expect("create rings");
        let sig = Signal::new().expect("signal");
        let mut writer = Writer::new(rings.clone(), true, sig.clone());
        let mut reader = Reader::new(rings, true, sig);

        const ITERS: usize = 200_000;
        let payload = vec![0x5Au8; 1024];
        let mut scratch = Vec::with_capacity(1024);

        for _ in 0..1000 {
            assert!(writer.try_push(1, 0, &payload).unwrap());
            assert!(reader.try_pop_into(&mut scratch).unwrap().is_some());
        }

        let t0 = Instant::now();
        for _ in 0..ITERS {
            assert!(writer.try_push(1, 0, &payload).unwrap());
            assert!(reader.try_pop_into(&mut scratch).unwrap().is_some());
        }
        let elapsed = t0.elapsed();
        let ns_per_rt = elapsed.as_secs_f64() * 1e9 / ITERS as f64;
        let mb_per_s =
            (ITERS as f64 * payload.len() as f64) / (1024.0 * 1024.0) / elapsed.as_secs_f64();
        println!(
            "RING_BENCH payload=1024B iters={ITERS} ns_per_roundtrip={ns_per_rt:.1} throughput_MiB_s={mb_per_s:.1}"
        );
    }
}
