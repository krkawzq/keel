//! Hierarchical timer wheel with 1 µs ticks (see `docs/components/runtime.md`).
//! The event loop decides when to call `advance`.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

const LEVELS: usize = 8;
const SLOT_BITS: usize = 6;
const SLOTS: usize = 1 << SLOT_BITS;
const MAX_TICK: u64 = (1 << (LEVELS * SLOT_BITS)) - 1;
const NONE: u32 = u32::MAX;

/// Names one entry; stale keys (removed or fired entries) are recognised by
/// their generation and never touch a reused slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TimerKey {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

#[derive(Clone, Copy)]
enum Location {
    Slot(usize, usize),
    Spill,
}

struct Entry<T> {
    value: Option<T>,
    tick: u64,
    generation: u32,
    location: Location,
    prev: u32,
    next: u32,
}

#[derive(Clone, Copy)]
struct List {
    head: u32,
    tail: u32,
}

impl List {
    const EMPTY: Self = Self {
        head: NONE,
        tail: NONE,
    };

    fn is_empty(self) -> bool {
        self.head == NONE
    }

    fn push<T>(&mut self, index: u32, entries: &mut [Entry<T>]) {
        entries[index as usize].prev = self.tail;
        entries[index as usize].next = NONE;
        if self.is_empty() {
            self.head = index;
        } else {
            entries[self.tail as usize].next = index;
        }
        self.tail = index;
    }

    fn remove<T>(&mut self, index: u32, entries: &mut [Entry<T>]) {
        let Entry { prev, next, .. } = entries[index as usize];
        if prev == NONE {
            self.head = next;
        } else {
            entries[prev as usize].next = next;
        }
        if next == NONE {
            self.tail = prev;
        } else {
            entries[next as usize].prev = prev;
        }
    }

    fn pop<T>(&mut self, entries: &mut [Entry<T>]) -> Option<u32> {
        let index = self.head;
        if index == NONE {
            return None;
        }
        self.remove(index, entries);
        Some(index)
    }
}

struct Slot {
    entries: List,
    min_tick: u64,
}

impl Slot {
    const EMPTY: Self = Self {
        entries: List::EMPTY,
        min_tick: MAX_TICK,
    };
}

struct Level {
    slots: [Slot; SLOTS],
    occupied: u64,
}

impl Level {
    const EMPTY: Self = Self {
        slots: [const { Slot::EMPTY }; SLOTS],
        occupied: 0,
    };
}

pub(crate) struct Wheel<T> {
    origin: Instant,
    current: u64,
    levels: [Level; LEVELS],
    target: u64,
    partial: Option<(usize, usize)>,
    spill: BTreeMap<u64, List>,
    entries: Vec<Entry<T>>,
    free: u32,
    len: usize,
}

impl<T> Wheel<T> {
    /// `origin` is tick 0; earlier deadlines count as tick 0.
    pub(crate) fn new(origin: Instant) -> Wheel<T> {
        Self::with_capacity(origin, 0)
    }

    pub(crate) fn with_capacity(origin: Instant, capacity: usize) -> Wheel<T> {
        Wheel {
            origin,
            current: 0,
            levels: [const { Level::EMPTY }; LEVELS],
            target: 0,
            partial: None,
            spill: BTreeMap::new(),
            entries: Vec::with_capacity(capacity),
            free: NONE,
            len: 0,
        }
    }

    /// Deadlines are rounded up to the next tick, so an entry never fires
    /// early. A deadline at or before the wheel's current time fires at the
    /// next `advance`.
    pub(crate) fn insert(&mut self, deadline: Instant, value: T) -> TimerKey {
        let tick = self.deadline_tick(deadline);
        let index = if self.free == NONE {
            let index = u32::try_from(self.entries.len()).expect("timer index overflow");
            assert_ne!(index, NONE, "timer index overflow");
            self.entries.push(Entry {
                value: None,
                tick,
                generation: 0,
                location: Location::Spill,
                prev: NONE,
                next: NONE,
            });
            index
        } else {
            let index = self.free;
            self.free = self.entries[index as usize].next;
            index
        };
        let entry = &mut self.entries[index as usize];
        entry.value = Some(value);
        entry.tick = tick;
        let key = TimerKey {
            index,
            generation: entry.generation,
        };
        self.schedule(index);
        self.len += 1;
        key
    }

    pub(crate) fn remove(&mut self, key: TimerKey) -> Option<T> {
        self.live(key)?;
        self.unlink(key.index);
        Some(self.release(key.index))
    }

    /// Moves a live entry to a new deadline; false for a stale key.
    pub(crate) fn reset(&mut self, key: TimerKey, deadline: Instant) -> bool {
        let Some(entry) = self.live(key) else {
            return false;
        };
        let tick = self.deadline_tick(deadline);
        if tick != entry.tick {
            self.unlink(key.index);
            self.entries[key.index as usize].tick = tick;
            self.schedule(key.index);
        }
        true
    }

    pub(crate) fn get(&self, key: TimerKey) -> Option<&T> {
        self.live(key)?.value.as_ref()
    }

    pub(crate) fn get_mut(&mut self, key: TimerKey) -> Option<&mut T> {
        self.live(key)?;
        self.entries[key.index as usize].value.as_mut()
    }

    pub(crate) fn deadline(&self, key: TimerKey) -> Option<Instant> {
        Some(self.instant(self.live(key)?.tick))
    }

    /// The earliest deadline of the live entries, or an earlier lower bound
    /// after removals; never later than the true earliest deadline.
    pub(crate) fn next_deadline(&self) -> Option<Instant> {
        let regular = self
            .next_slot()
            .map(|(level, slot)| self.levels[level].slots[slot].min_tick);
        regular
            .into_iter()
            .chain(self.spill.keys().next().copied())
            .min()
            .map(|tick| self.instant(tick))
    }

    /// Reference driver for testing exact expiry order independent of the
    /// event loop's migration budget.
    #[cfg(test)]
    pub(crate) fn advance(
        &mut self,
        now: Instant,
        limit: usize,
        mut fire: impl FnMut(TimerKey, T),
    ) -> bool {
        self.advance_slice(now, limit, usize::MAX, |key, value, _| fire(key, value))
    }

    /// Report lateness in whole ticks. A full slot can require several
    /// rounds of redistribution even before its earliest timer fires.
    pub(crate) fn advance_with_lateness(
        &mut self,
        now: Instant,
        limit: usize,
        fire: impl FnMut(TimerKey, T, u64),
    ) -> bool {
        self.advance_slice(now, limit, limit.saturating_mul(LEVELS), fire)
    }

    fn advance_slice(
        &mut self,
        now: Instant,
        mut limit: usize,
        mut migrations: usize,
        mut fire: impl FnMut(TimerKey, T, u64),
    ) -> bool {
        let tick = now
            .saturating_duration_since(self.origin)
            .as_micros()
            .min(MAX_TICK as u128) as u64;
        self.target = self.target.max(tick);
        loop {
            let next = self.next_slot();
            let boundary = next.map_or(u64::MAX, |(level, slot)| {
                let shift = level * SLOT_BITS;
                let prefix = self.current >> (shift + SLOT_BITS) << (shift + SLOT_BITS);
                prefix | (slot as u64) << shift
            });
            // A spill at the same tick follows every entry already in the slot.
            if let Some((&at, list)) = self.spill.first_key_value()
                && at < boundary
                && at <= self.target
            {
                if limit == 0 {
                    return true;
                }
                let index = list.head;
                self.unlink(index);
                self.fire(index, &mut fire);
                limit -= 1;
                continue;
            }
            if boundary > self.target {
                self.current = self.target;
                return false;
            }
            let (level, slot) = next.unwrap();
            self.current = boundary;
            while !self.levels[level].slots[slot].entries.is_empty() {
                let index = self.levels[level].slots[slot].entries.head;
                let expires = self.entries[index as usize].tick == boundary;
                if (expires && limit == 0) || (!expires && migrations == 0) {
                    self.partial = next;
                    return true;
                }
                self.levels[level].slots[slot]
                    .entries
                    .pop(&mut self.entries);
                if expires {
                    self.fire(index, &mut fire);
                    limit -= 1;
                } else {
                    self.link_slot(index);
                    migrations -= 1;
                }
            }
            let state = &mut self.levels[level];
            state.occupied &= !(1 << slot);
            state.slots[slot] = Slot::EMPTY;
            self.partial = None;
        }
    }

    fn fire(&mut self, index: u32, fire: &mut impl FnMut(TimerKey, T, u64)) {
        let key = TimerKey {
            index,
            generation: self.entries[index as usize].generation,
        };
        let late = self.target - self.entries[index as usize].tick;
        fire(key, self.release(index), late);
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn instant(&self, tick: u64) -> Instant {
        self.origin + Duration::from_micros(tick)
    }

    fn deadline_tick(&self, deadline: Instant) -> u64 {
        deadline
            .saturating_duration_since(self.origin)
            .as_nanos()
            .div_ceil(1000)
            .min(MAX_TICK as u128) as u64
    }

    fn live(&self, key: TimerKey) -> Option<&Entry<T>> {
        self.entries
            .get(key.index as usize)
            .filter(|entry| entry.generation == key.generation && entry.value.is_some())
    }

    fn next_slot(&self) -> Option<(usize, usize)> {
        if self.partial.is_some() {
            return self.partial;
        }
        // Each level shares the cursor's higher digits. Its occupied digits
        // are greater than the cursor's, so the lowest bit is the first slot.
        self.levels.iter().enumerate().find_map(|(level, state)| {
            (state.occupied != 0).then(|| (level, state.occupied.trailing_zeros() as usize))
        })
    }

    fn schedule(&mut self, index: u32) {
        let entry = &mut self.entries[index as usize];
        // An interrupted cascade owns the whole range until it finishes.
        // Keep later arrivals separate so they cannot overtake an older
        // sibling or extend the batch the loop must redistribute.
        let tick = entry.tick;
        if tick <= self.current
            || self
                .partial
                .is_some_and(|(level, _)| (tick ^ self.current) >> (level * SLOT_BITS) == 0)
            || (!self.spill.is_empty() && self.spill.contains_key(&tick))
        {
            entry.location = Location::Spill;
            self.spill
                .entry(tick)
                .or_insert(List::EMPTY)
                .push(index, &mut self.entries);
        } else {
            self.link_slot(index);
        }
    }

    fn link_slot(&mut self, index: u32) {
        let entry = &mut self.entries[index as usize];
        let highest_bit = (entry.tick ^ self.current).ilog2() as usize;
        let level = highest_bit / SLOT_BITS;
        let slot = (entry.tick >> (level * SLOT_BITS)) as usize & (SLOTS - 1);
        entry.location = Location::Slot(level, slot);
        let level = &mut self.levels[level];
        level.occupied |= 1 << slot;
        let slot = &mut level.slots[slot];
        slot.min_tick = slot.min_tick.min(entry.tick);
        slot.entries.push(index, &mut self.entries);
    }

    fn unlink(&mut self, index: u32) {
        match self.entries[index as usize].location {
            Location::Spill => {
                let tick = self.entries[index as usize].tick;
                let entries = self.spill.get_mut(&tick).unwrap();
                entries.remove(index, &mut self.entries);
                if entries.is_empty() {
                    self.spill.remove(&tick);
                }
            }
            Location::Slot(level, slot) => {
                let position = (level, slot);
                let level = &mut self.levels[level];
                let state = &mut level.slots[slot];
                state.entries.remove(index, &mut self.entries);
                if state.entries.is_empty() {
                    if self.partial == Some(position) {
                        self.partial = None;
                    }
                    *state = Slot::EMPTY;
                    level.occupied &= !(1 << slot);
                }
            }
        }
    }

    fn release(&mut self, index: u32) -> T {
        let entry = &mut self.entries[index as usize];
        // Retire the index before a generation can wrap to a stale key.
        if let Some(generation) = entry.generation.checked_add(1) {
            entry.generation = generation;
            entry.next = self.free;
            self.free = index;
        }
        self.len -= 1;
        entry.value.take().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::hint::black_box;

    fn at(origin: Instant, tick: u64) -> Instant {
        origin + Duration::from_micros(tick)
    }

    fn ticks(origin: Instant, instant: Instant) -> u64 {
        instant.duration_since(origin).as_micros() as u64
    }

    fn random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn random_operations_match_reference() {
        let seeds = std::env::var("KEEL_RT_SEEDS")
            .map_or(40, |value| value.parse::<u64>().unwrap())
            .max(40);
        for seed in 1..=seeds {
            let mut rng = seed;
            let origin = Instant::now();
            let mut wheel = Wheel::new(origin);
            let mut reference = BTreeMap::new();
            let mut keys = Vec::new();
            let mut now = 0u64;
            for sequence in 0..4000u64 {
                let value = random(&mut rng);
                let tick = match value % 6 {
                    0 => now,
                    1 => now.saturating_sub(value % 129),
                    2 => now + value % 129,
                    3 => now + value % 100_000,
                    4 => now + value % (1 << 41),
                    _ => value & MAX_TICK,
                }
                .min(MAX_TICK);
                match (value >> 4) % 6 {
                    0..=2 => {
                        let key = wheel.insert(at(origin, tick), sequence);
                        keys.push((key, (tick, sequence), sequence));
                        reference.insert((tick, sequence), (key, sequence));
                    }
                    3 | 4 if !keys.is_empty() => {
                        let index = (random(&mut rng) as usize) % keys.len();
                        let (key, stamp, value) = &mut keys[index];
                        if let Some(expected) = reference.remove(stamp) {
                            if sequence % 2 == 0 {
                                assert_eq!(wheel.remove(*key), Some(*value));
                            } else {
                                assert!(wheel.reset(*key, at(origin, tick)));
                                if stamp.0 != tick {
                                    *stamp = (tick, sequence);
                                }
                                assert_eq!(wheel.deadline(*key), Some(at(origin, tick)));
                                reference.insert(*stamp, expected);
                            }
                        } else {
                            assert!(!wheel.reset(*key, at(origin, tick)));
                            assert_eq!(wheel.remove(*key), None);
                        }
                    }
                    _ => {
                        let target = match value % 4 {
                            0 => now.saturating_sub(value % 1000),
                            1 => now + value % 51,
                            2 => now + value % 100_000,
                            _ => now + value % (1 << 37),
                        }
                        .min(MAX_TICK);
                        now = now.max(target);
                        let limit = (value >> 16) as usize % 16;
                        let expected: Vec<_> = reference
                            .range(..=(now, u64::MAX))
                            .take(limit)
                            .map(|(stamp, _)| *stamp)
                            .collect();
                        let mut expected = expected
                            .into_iter()
                            .map(|stamp| reference.remove(&stamp).unwrap());
                        let more = wheel.advance(at(origin, target), limit, |key, value| {
                            assert_eq!(
                                Some((key, value)),
                                expected.next(),
                                "seed {seed}, step {sequence}"
                            );
                        });
                        assert_eq!(expected.next(), None, "seed {seed}, step {sequence}");
                        assert_eq!(
                            more,
                            reference
                                .first_key_value()
                                .is_some_and(|((tick, _), _)| *tick <= now)
                        );
                    }
                }
                assert_eq!(wheel.len(), reference.len());
                match reference.first_key_value() {
                    Some(((tick, _), _)) => {
                        assert!(ticks(origin, wheel.next_deadline().unwrap()) <= *tick)
                    }
                    None => assert_eq!(wheel.next_deadline(), None),
                }
            }
            let mut expected = reference.into_values();
            assert!(
                !wheel.advance(at(origin, MAX_TICK), usize::MAX, |key, value| {
                    assert_eq!(Some((key, value)), expected.next());
                })
            );
            assert_eq!(expected.next(), None);
            assert!(wheel.is_empty());
        }
    }

    #[test]
    fn sliced_cascade_preserves_fifo_across_cancellation_and_earlier_arrivals() {
        let origin = Instant::now();
        let mut wheel = Wheel::new(origin);
        let mut old = Vec::new();
        let group = 1 << 24;
        let target = at(origin, group + 11);
        for seq in 0..LEVELS + 2 {
            old.push(wheel.insert(target, seq));
        }
        assert!(wheel.advance_with_lateness(target, 1, |_, _, _| unreachable!()));
        // Exactly one migration allowance has been spent. A new timer for the
        // same tick cannot jump ahead of the two unprocessed entries.
        let (level, slot) = wheel.partial.unwrap();
        assert_eq!(
            wheel.levels[level].slots[slot].entries.head,
            old[LEVELS].index
        );
        let last = wheel.insert(target, LEVELS + 2);
        let early = wheel.insert(at(origin, group - 1), LEVELS + 3);
        assert_eq!(wheel.remove(old[0]), Some(0));
        assert!(wheel.reset(old[1], at(origin, group + 1)));
        assert_eq!(wheel.remove(old[LEVELS]), Some(LEVELS));
        assert_eq!(wheel.next_deadline(), Some(at(origin, group - 1)));
        assert!(wheel.advance_with_lateness(target, 1, |key, _, late| {
            assert_eq!((key, late), (early, 12));
        }));
        let mut fired = Vec::new();
        for _ in 0..old.len() + 2 {
            if !wheel.advance_with_lateness(target, 1, |key, _, _| fired.push(key)) {
                break;
            }
        }
        old.remove(LEVELS);
        old.remove(0);
        old.push(last);
        assert_eq!(fired, old);
        assert_eq!(wheel.next_deadline(), None);
    }

    #[test]
    fn sliced_cascade_matches_ordered_timers_through_bursts_and_resets() {
        let origin = Instant::now();
        let mut wheel = Wheel::new(origin);
        let mut pending = BTreeMap::new();
        let mut rng = 123;
        let mut sequence = 0;
        let mut now = 0;
        for round in 0..600 {
            if round % 40 == 0 {
                now += 4096;
                for _ in 0..128 {
                    let tick = now + random(&mut rng) % 65;
                    let key = wheel.insert(at(origin, tick), sequence);
                    pending.insert((tick, sequence), key);
                    sequence += 1;
                }
            }
            now += random(&mut rng) % 8;
            if let Some(((tick, stamp), key)) = pending.pop_last() {
                let reset = now.saturating_sub(random(&mut rng) % 128);
                if round % 3 == 0 {
                    assert!(wheel.remove(key).is_some());
                } else {
                    assert!(wheel.reset(key, at(origin, reset)));
                    pending.insert((reset, if reset == tick { stamp } else { sequence }), key);
                    sequence += 1;
                }
            }
            let mut fired = 0;
            let more = wheel.advance_with_lateness(at(origin, now), 3, |key, _, late| {
                let ((tick, _), expected) = pending.pop_first().unwrap();
                assert_eq!(key, expected);
                assert_eq!(tick + late, now);
                fired += 1;
            });
            assert!(fired <= 3);
            assert_eq!(wheel.len(), pending.len());
            if let Some((&(tick, _), _)) = pending.first_key_value() {
                assert!(wheel.next_deadline().unwrap() <= at(origin, tick));
                assert!(more || tick > now);
            }
        }
        assert!(
            !wheel.advance_with_lateness(at(origin, MAX_TICK), usize::MAX, |key, _, _| {
                assert_eq!(pending.pop_first().unwrap().1, key);
            })
        );
        assert!(pending.is_empty());
    }

    #[test]
    fn rounding_wide_spans_and_saturation() {
        let origin = Instant::now();
        let mut wheel = Wheel::new(origin);
        let one_year = 365 * 24 * 60 * 60 * 1_000_000;
        let deadlines = [MAX_TICK + one_year, one_year, 3_600_000_000, 1_000_000];
        for tick in deadlines {
            wheel.insert(at(origin, tick), tick);
        }
        let sub_tick = origin + Duration::from_nanos(1001);
        let rounded = wheel.insert(sub_tick, 2);
        assert_eq!(wheel.deadline(rounded), Some(at(origin, 2)));
        assert_eq!(wheel.next_deadline(), Some(at(origin, 2)));
        assert!(!wheel.advance(sub_tick, 1, |_, _| panic!("timer fired before its tick")));
        for tick in std::iter::once(2).chain(deadlines.into_iter().rev()) {
            let mut fired = None;
            assert!(
                !wheel.advance(at(origin, tick.min(MAX_TICK)), 1, |_, value| fired =
                    Some(value))
            );
            assert_eq!(fired, Some(tick));
        }

        let past = wheel.insert(origin - Duration::from_micros(10), 0);
        assert_eq!(wheel.deadline(past), Some(origin));
        assert!(!wheel.advance(origin, 1, |key, value| assert_eq!((key, value), (past, 0))));
    }

    #[test]
    fn budget_retains_order_and_live_keys() {
        let origin = Instant::now();
        let mut wheel = Wheel::with_capacity(origin, 5);
        let first = wheel.insert(at(origin, 85), "first");
        let second = wheel.insert(at(origin, 85), "second");
        let third = wheel.insert(at(origin, 85), "third");
        let other = wheel.insert(at(origin, 64), "other");
        assert!(wheel.advance(at(origin, 85), 0, |_, _| unreachable!()));
        assert_eq!(wheel.remove(other), Some("other"));
        assert!(wheel.advance(at(origin, 85), 1, |key, value| assert_eq!(
            (key, value),
            (first, "first")
        )));
        assert_eq!(wheel.next_deadline(), Some(at(origin, 85)));

        let recycled = wheel.insert(at(origin, 120), "recycled");
        assert_eq!(first.index, recycled.index);
        assert_ne!(first.generation, recycled.generation);
        assert_eq!(wheel.get(first), None);
        assert_eq!(wheel.get_mut(first), None);
        assert_eq!(wheel.deadline(first), None);
        assert!(!wheel.reset(first, origin));
        assert_eq!(wheel.remove(first), None);
        *wheel.get_mut(third).unwrap() = "last";
        assert!(wheel.advance(at(origin, 85), 1, |key, value| assert_eq!(
            (key, value),
            (second, "second")
        )));
        assert!(!wheel.advance(at(origin, 85), 1, |key, value| assert_eq!(
            (key, value),
            (third, "last")
        )));
        assert_eq!(wheel.remove(recycled), Some("recycled"));
        assert!(wheel.is_empty());
    }

    #[test]
    #[ignore]
    fn wheel_bench() {
        const TIMERS: usize = 100_000;
        let origin = Instant::now();
        let mut wheel = Wheel::with_capacity(origin, TIMERS);
        let mut keys = Vec::with_capacity(TIMERS);

        let started = Instant::now();
        for i in 0..TIMERS {
            keys.push(black_box(
                wheel.insert(at(origin, (i * 7919 % TIMERS) as u64), i),
            ));
        }
        let inserted = started.elapsed();
        let started = Instant::now();
        for &key in &keys {
            black_box(wheel.remove(key));
        }
        let cancelled = started.elapsed();

        for i in 0..TIMERS {
            wheel.insert(at(origin, (i * 7919 % TIMERS) as u64), i);
        }
        let mut fired = 0;
        let started = Instant::now();
        assert!(
            !wheel.advance(at(origin, TIMERS as u64), TIMERS, |key, value| {
                black_box((key, value));
                fired += 1;
            })
        );
        let expired = started.elapsed();
        assert_eq!(fired, TIMERS);
        for (operation, duration) in [
            ("insert", inserted),
            ("cancel", cancelled),
            ("expire", expired),
        ] {
            println!(
                "{operation}: {TIMERS} timers in {duration:?}, {:.1} ns/timer",
                duration.as_nanos() as f64 / TIMERS as f64
            );
        }
    }

    #[test]
    #[ignore]
    fn timer_burst_bench() {
        for n in [8192u64, 16384, 32768] {
            let origin = Instant::now();
            let mut wheel = Wheel::new(origin);
            let deadline = |i| origin + Duration::from_micros(i);
            for i in 0..n {
                wheel.insert(deadline(2 * i + 1), i);
            }
            let target = deadline(4 * n);
            let start = Instant::now();
            let mut fired = 0;
            let mut count = |_: TimerKey, _: u64, _: u64| fired += 1;
            assert!(wheel.advance_with_lateness(target, 1, &mut count));
            let first = start.elapsed();
            for i in 0..n / 8 {
                wheel.insert(deadline(n + 2 * i), i);
                assert!(wheel.advance_with_lateness(target, 1, &mut count));
            }
            while wheel.advance_with_lateness(target, 1024, &mut count) {}
            assert_eq!(fired, n + n / 8);
            assert!(wheel.is_empty());
            println!("storm {n}, first {first:?}, total {:?}", start.elapsed());
        }
    }
}
