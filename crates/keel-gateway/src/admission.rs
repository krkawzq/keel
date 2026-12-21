//! Tier reservations for HTTP uploads, preprocessing and retained media.
//! Only configured names get counters. Other names share one overflow slot.

use keel_router::wire::PreprocessHeadroom;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdmissionConfig {
    pub http: RequestLimits,
    pub preprocess: RequestLimits,
    pub media: MediaLimits,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RequestLimits {
    pub max_requests: Option<u64>,
    pub max_bytes: Option<u64>,
    pub tiers: BTreeMap<String, RequestQuota>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RequestQuota {
    pub reserve_requests: u64,
    pub reserve_bytes: u64,
    pub max_requests: Option<u64>,
    pub max_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MediaLimits {
    pub max_bytes: Option<u64>,
    pub max_pixels: Option<u64>,
    pub tiers: BTreeMap<String, MediaQuota>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MediaQuota {
    pub reserve_pixels: u64,
    pub reserve_bytes: u64,
    pub max_pixels: Option<u64>,
    pub max_bytes: Option<u64>,
}

impl AdmissionConfig {
    pub fn validate(&self, http_requests: usize, stash_bytes: u64) -> Result<(), String> {
        self.http
            .budget(Some(http_requests as u64))
            .map_err(|e| format!("http admission: {e}"))?;
        self.preprocess
            .budget(None)
            .map_err(|e| format!("preprocess admission: {e}"))?;
        self.media
            .budget(stash_bytes)
            .map_err(|e| format!("media admission: {e}"))?;
        Ok(())
    }

    pub fn tiers(&self) -> impl Iterator<Item = &str> {
        self.http
            .tiers
            .keys()
            .chain(self.preprocess.tiers.keys())
            .chain(self.media.tiers.keys())
            .map(String::as_str)
    }
}

impl RequestLimits {
    pub(crate) fn budget(&self, watermark: Option<u64>) -> Result<Budget, String> {
        if self == &Self::default() {
            return Ok(Budget::default());
        }
        if matches!((self.max_requests, watermark), (Some(n), Some(max)) if n > max) {
            return Err("max_requests exceeds the HTTP concurrency watermark".into());
        }
        Budget::new(
            [self.max_requests.or(watermark), self.max_bytes],
            self.tiers.iter().map(|(name, q)| {
                (
                    name,
                    [q.reserve_requests, q.reserve_bytes],
                    [q.max_requests, q.max_bytes],
                )
            }),
        )
    }
}

impl MediaLimits {
    pub(crate) fn budget(&self, capacity: u64) -> Result<Budget, String> {
        if self == &Self::default() {
            return Ok(Budget::default());
        }
        if self.max_bytes.is_some_and(|v| v > capacity) {
            return Err("media max_bytes exceeds stash capacity".into());
        }
        Budget::new(
            [self.max_pixels, Some(self.max_bytes.unwrap_or(capacity))],
            self.tiers.iter().map(|(name, q)| {
                (
                    name,
                    [q.reserve_pixels, q.reserve_bytes],
                    [q.max_pixels, q.max_bytes],
                )
            }),
        )
    }
}

/// Stable handles for a managed gateway. Even an unrestricted stage tracks
/// outstanding permits so a newly imposed ceiling accounts for them.
pub struct LiveAdmission {
    pub(crate) http: Budget,
    pub(crate) preprocess: Budget,
    pub(crate) media: Budget,
}
impl LiveAdmission {
    pub fn new(cfg: &AdmissionConfig, http_slots: usize, stash_bytes: u64) -> Result<Self, String> {
        let slots = Some(http_slots as u64);
        Ok(Self {
            http: cfg.http.budget(slots)?.tracked([slots, None]),
            preprocess: cfg.preprocess.budget(None)?.tracked([None, None]),
            media: cfg
                .media
                .budget(stash_bytes)?
                .tracked([None, Some(stash_bytes)]),
        })
    }
    pub fn install(&self, next: Self) {
        self.http.replace(&next.http);
        self.preprocess.replace(&next.preprocess);
        self.media.replace(&next.media);
    }
}
// The first dimension is a request count or planned pixel count. The
// second is the request body or retained compressed image size.
type Charge = [u64; 2];

#[derive(Clone, Default)]
pub(crate) struct Budget(Option<Arc<Pool>>);

struct Pool {
    balance: Mutex<Balance>,
}

struct Balance {
    names: BTreeMap<String, usize>,
    rows: Vec<Row>,
    /// Unused capacity after setting aside every tier's unspent reservation.
    shared: [i128; 2],
}

struct Row {
    reserve: Charge,
    max: Charge,
    used: Charge,
}

impl Balance {
    fn available(&self, i: usize) -> Charge {
        let r = &self.rows[i];
        std::array::from_fn(|d| {
            r.max[d].saturating_sub(r.used[d]).min(
                (self.shared[d] + i128::from(r.reserve[d].saturating_sub(r.used[d]))).max(0) as u64,
            )
        })
    }

    fn charge(&mut self, i: usize, amount: Charge) -> Result<(), ()> {
        let free = self.available(i);
        if amount[0] > free[0] || amount[1] > free[1] {
            return Err(());
        }
        let row = &mut self.rows[i];
        for (d, n) in amount.into_iter().enumerate() {
            let reserved = row.reserve[d].saturating_sub(row.used[d]);
            self.shared[d] -= i128::from(n.saturating_sub(reserved));
            row.used[d] += n;
        }
        Ok(())
    }

    fn release(&mut self, i: usize, amount: Charge) {
        let row = &mut self.rows[i];
        for (d, n) in amount.into_iter().enumerate() {
            let borrowed = row.used[d].saturating_sub(row.reserve[d]);
            self.shared[d] += i128::from(n.min(borrowed));
            row.used[d] -= n;
        }
    }
}

impl Budget {
    fn new<'a>(
        limits: [Option<u64>; 2],
        quotas: impl Iterator<Item = (&'a String, Charge, [Option<u64>; 2])>,
    ) -> Result<Self, String> {
        let total = limits.map(|n| n.unwrap_or(u64::MAX));
        let mut shared = total;
        let mut names = BTreeMap::new();
        let mut rows = vec![Row {
            reserve: [0; 2],
            max: total,
            used: [0; 2],
        }];
        for (name, reserve, cap) in quotas {
            if name.is_empty() || name.trim() != name || name.len() > 128 || names.len() >= 256 {
                return Err(
                    "expected at most 256 tier names of 1–128 bytes without surrounding whitespace"
                        .into(),
                );
            }
            let max = std::array::from_fn(|d| cap[d].unwrap_or(total[d]));
            for d in 0..2 {
                if reserve[d] > 0 && limits[d].is_none() {
                    return Err(format!("reservation for {name} needs a stage limit"));
                }
                if reserve[d] > max[d] || max[d] > total[d] || reserve[d] > shared[d] {
                    return Err(format!(
                        "tier {name} ceiling or reservation exceeds available capacity"
                    ));
                }
                shared[d] -= reserve[d];
            }
            names.insert(name.clone(), rows.len());
            rows.push(Row {
                reserve,
                max,
                used: [0; 2],
            });
        }
        Ok(Self(Some(Arc::new(Pool {
            balance: Mutex::new(Balance {
                names,
                rows,
                shared: shared.map(i128::from),
            }),
        }))))
    }

    fn tracked(self, limits: [Option<u64>; 2]) -> Self {
        if self.enabled() {
            self
        } else {
            Self::new(limits, std::iter::empty()).expect("unreserved budget")
        }
    }

    fn replace(&self, fresh: &Budget) {
        let mut b = self.0.as_ref().unwrap().balance.lock();
        let next = fresh.0.as_ref().unwrap().balance.lock();
        // Permits retain their original slot, even across a tier removal.
        // Reuse a retired slot only after its last charge is released.
        let mut slots = std::collections::BTreeMap::new();
        for (name, &i) in &b.names {
            if next.names.contains_key(name) || b.rows[i].used != [0; 2] {
                slots.insert(name.clone(), i);
            }
        }
        let mut taken = vec![false; b.rows.len()];
        for &i in slots.values() {
            taken[i] = true;
        }
        let mut free = (1..taken.len()).filter(|&i| !taken[i]);
        for name in next.names.keys() {
            slots.entry(name.clone()).or_insert_with(|| {
                free.next().unwrap_or_else(|| {
                    b.rows.push(Row {
                        used: [0; 2],
                        reserve: [0; 2],
                        max: [0; 2],
                    });
                    b.rows.len() - 1
                })
            });
        }
        b.names = slots;
        for row in &mut b.rows {
            row.reserve = [0; 2];
            row.max = next.rows[0].max;
        }
        for (name, &j) in &next.names {
            let i = b.names[name];
            b.rows[i].max = next.rows[j].max;
            b.rows[i].reserve = next.rows[j].reserve;
        }
        b.shared = next.shared;
        for i in 0..b.rows.len() {
            for d in 0..2 {
                b.shared[d] -= i128::from(b.rows[i].used[d].saturating_sub(b.rows[i].reserve[d]));
            }
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn has_headroom(&self, tier: &str, amount: Charge) -> bool {
        let Some(pool) = &self.0 else {
            return true;
        };
        let Some(balance) = pool.balance.try_lock() else {
            return false;
        };
        let index = balance.names.get(tier).copied().unwrap_or(0);
        let free = balance.available(index);
        amount[0] <= free[0] && amount[1] <= free[1]
    }

    pub(crate) fn acquire(&self, tier: &str, amount: Charge) -> Result<Permit, ()> {
        let Some(pool) = &self.0 else {
            return Ok(Permit::default());
        };
        let mut balance = pool.balance.lock();
        let index = balance.names.get(tier).copied().unwrap_or(0);
        balance.charge(index, amount)?;
        Ok(Permit {
            budget: self.clone(),
            index,
            amount,
        })
    }

    /// These samples only influence worker preference. RPC dispatch always
    /// checks the live balance, including for fixed-target deployments.
    pub(crate) fn headroom(&self, media: &Self) -> Vec<PreprocessHeadroom> {
        if self.0.is_none() && media.0.is_none() {
            return vec![];
        }
        // A contended sample cannot provide a headroom guarantee. Report
        // an exhausted default tier and retry on the next heartbeat.
        let busy = || {
            vec![PreprocessHeadroom {
                tier: String::new(),
                requests: 0,
                body_bytes: 0,
                pixels: 0,
                media_bytes: 0,
            }]
        };
        let requests = match &self.0 {
            Some(pool) => match pool.balance.try_lock() {
                Some(guard) => Some(guard),
                None => return busy(),
            },
            None => None,
        };
        let media = match &media.0 {
            Some(pool) => match pool.balance.try_lock() {
                Some(guard) => Some(guard),
                None => return busy(),
            },
            None => None,
        };
        let mut tiers = std::collections::BTreeSet::new();
        for b in [&requests, &media].into_iter().flatten() {
            tiers.extend(b.names.keys().map(String::as_str));
        }
        let mut rows = Vec::with_capacity(tiers.len() + 1);
        for tier in std::iter::once("").chain(tiers) {
            let available = |b: Option<&Balance>| {
                b.map_or([u64::MAX; 2], |b| {
                    b.available(b.names.get(tier).copied().unwrap_or(0))
                })
            };
            let [requests, body_bytes] = available(requests.as_deref());
            let [pixels, media_bytes] = available(media.as_deref());
            rows.push(PreprocessHeadroom {
                tier: tier.to_owned(),
                requests,
                body_bytes,
                pixels,
                media_bytes,
            });
        }
        rows
    }
}

/// A single owner follows the work through cancellation and asynchronous handoffs.
#[derive(Default)]
pub(crate) struct Permit {
    budget: Budget,
    index: usize,
    amount: Charge,
}

impl Permit {
    pub(crate) fn grow_bytes(&mut self, bytes: u64) -> Result<(), ()> {
        if let Some(pool) = &self.budget.0 {
            pool.balance.lock().charge(self.index, [0, bytes])?;
            self.amount[1] += bytes;
        }
        Ok(())
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        if let Some(pool) = &self.budget.0 {
            pool.balance.lock().release(self.index, self.amount);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_caps_keep_uploads_and_reservations_across_tier_edits() {
        let mut cfg = AdmissionConfig::default();
        let live = LiveAdmission::new(&cfg, 8, 1024).unwrap();
        let old = live.http.acquire("a", [1, 90]).unwrap();
        cfg.http.max_bytes = Some(80);
        cfg.http.tiers.insert(
            "fast".into(),
            RequestQuota {
                reserve_bytes: 30,
                ..Default::default()
            },
        );
        live.install(LiveAdmission::new(&cfg, 8, 1024).unwrap());
        assert!(live.http.acquire("fast", [1, 1]).is_err());
        drop(old);
        let slow = live.http.acquire("slow", [1, 50]).unwrap();
        let mut fast = live.http.acquire("fast", [1, 30]).unwrap();
        cfg.http.tiers.clear();
        live.install(LiveAdmission::new(&cfg, 8, 1024).unwrap());
        assert!(fast.grow_bytes(1).is_err());
        drop(slow);
        fast.grow_bytes(50).unwrap();
        drop(fast);
        assert!(live.http.acquire("x", [1, 80]).is_ok());
    }

    #[test]
    fn independent_dimensions_and_partial_uploads_release_their_budgets() {
        let mut limits = RequestLimits {
            max_requests: Some(4),
            max_bytes: Some(100),
            ..Default::default()
        };
        limits.tiers.insert(
            "fast".into(),
            RequestQuota {
                reserve_requests: 1,
                reserve_bytes: 40,
                max_requests: Some(2),
                ..Default::default()
            },
        );
        let b = limits.budget(None).unwrap();
        let mut bulk = b.acquire("bulk", [1, 40]).unwrap();
        assert!(bulk.grow_bytes(21).is_err());
        bulk.grow_bytes(20).unwrap();
        assert!(b.acquire("other", [1, 1]).is_err());
        let fast = b.acquire("fast", [2, 40]).unwrap();
        assert!(b.acquire("fast", [1, 0]).is_err());
        drop(bulk);
        let extra = b.acquire("other", [2, 60]).unwrap();
        drop(fast);
        let one = b.acquire("bulk", [1, 0]).unwrap();
        assert!(b.acquire("bulk", [1, 0]).is_err());
        drop((one, extra));
        assert!(b.acquire("bulk", [3, 60]).is_ok());
    }

    #[test]
    fn contended_admission_does_not_hold_up_a_heartbeat() {
        let b = RequestLimits {
            max_requests: Some(2),
            ..Default::default()
        }
        .budget(None)
        .unwrap();
        let held = b.0.as_ref().unwrap().balance.lock();
        let query = b.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            tx.send((
                query.headroom(&Budget::default()),
                query.has_headroom("test", [1, 1]),
            ))
            .unwrap();
        });
        let sample = rx.recv_timeout(std::time::Duration::from_secs(2));
        drop(held);
        thread.join().unwrap();
        let (rows, local) = sample.unwrap();
        assert!(!local);
        assert_eq!(rows[0].requests, 0);
        assert_eq!(b.headroom(&Budget::default())[0].requests, 2);
        assert!(b.has_headroom("test", [1, 1]));
    }

    #[test]
    fn invalid_and_overflowing_reservations_are_rejected() {
        let mut cfg = AdmissionConfig::default();
        cfg.preprocess.tiers.insert(
            "one".into(),
            RequestQuota {
                reserve_bytes: u64::MAX,
                ..Default::default()
            },
        );
        assert!(cfg.validate(4, 10).is_err());
        cfg.preprocess.max_bytes = Some(u64::MAX);
        assert!(cfg.validate(4, 10).is_ok());
        cfg.preprocess.tiers.insert(
            "two".into(),
            RequestQuota {
                reserve_bytes: 1,
                ..Default::default()
            },
        );
        assert!(cfg.validate(4, 10).is_err());
    }
}
