//! Per-replica admission of prompt work. A reservation protects the unused
//! part of an entitlement, so its owner's running jobs consume it first.
use super::QosConfig;
use keel_router::resource::ActivePrefills;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ActiveQuota {
    pub reserve_requests: u32,
    pub max_requests: Option<u32>,
    pub reserve_pages: u32,
    pub max_pages: Option<u32>,
    /// Idle reservations may be used by prompts up to this many pages.
    /// Once the owner queues work, existing borrowers finish normally.
    pub lend_idle_max_pages: Option<u32>,
}

impl QosConfig {
    pub(super) fn validate_running(&self) -> Result<(), String> {
        let mut requests = self.max_active_prefills.unwrap_or(u32::MAX);
        let mut pages = self.max_admitted_kv_pages.unwrap_or(u32::MAX);
        for g in &self.groups {
            let q = g.running;
            if q.max_requests
                .is_some_and(|n| n == 0 || n < q.reserve_requests)
                || q.max_pages.is_some_and(|n| n == 0 || n < q.reserve_pages)
                || q.lend_idle_max_pages == Some(0)
            {
                return Err(format!("invalid running quota for {}", g.tier));
            }
            requests = requests
                .checked_sub(q.reserve_requests)
                .ok_or("running reservations exceed max_active_prefills")?;
            pages = pages
                .checked_sub(q.reserve_pages)
                .ok_or("running reservations exceed max_admitted_kv_pages")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Entry {
    quota: ActiveQuota,
    used: ActivePrefills,
    waiting: bool,
}

impl Entry {
    fn reserved(&self) -> ActivePrefills {
        ActivePrefills {
            requests: self
                .quota
                .reserve_requests
                .saturating_sub(self.used.requests),
            pages: self.quota.reserve_pages.saturating_sub(self.used.pages),
        }
    }
}

/// A transaction-local projection shared by routing and virtual-clock replay.
/// `free` is already net of existing leases, including ungrouped work.
pub struct RunningPool {
    free: ActivePrefills,
    protected: ActivePrefills,
    groups: Vec<Entry>,
    loans: Vec<usize>,
}

impl RunningPool {
    /// Supply one tuple per group in configuration order.
    pub fn new(
        free: ActivePrefills,
        groups: impl Iterator<Item = (ActiveQuota, ActivePrefills, bool)>,
    ) -> Self {
        let mut pool = Self {
            free,
            protected: ActivePrefills::default(),
            groups: Vec::with_capacity(groups.size_hint().0),
            loans: Vec::new(),
        };
        for (quota, used, waiting) in groups {
            let entry = Entry {
                quota,
                used,
                waiting,
            };
            let hold = entry.reserved();
            pool.protected.requests = pool.protected.requests.saturating_add(hold.requests);
            pool.protected.pages = pool.protected.pages.saturating_add(hold.pages);
            if !entry.waiting && quota.lend_idle_max_pages.is_some() {
                pool.loans.push(pool.groups.len());
            }
            pool.groups.push(entry);
        }
        pool
    }

    pub fn allows(&self, index: usize, pages: u32) -> bool {
        let Some(entry) = self.groups.get(index) else {
            return false;
        };
        if entry.used.requests >= entry.quota.max_requests.unwrap_or(u32::MAX)
            || pages
                > entry
                    .quota
                    .max_pages
                    .unwrap_or(u32::MAX)
                    .saturating_sub(entry.used.pages)
            || self.free.requests == 0
            || self.free.pages < pages
        {
            return false;
        }
        let own = entry.reserved();
        let mut slots = self.protected.requests.saturating_sub(own.requests);
        let mut held = self.protected.pages.saturating_sub(own.pages);
        let fits = |s, p| s < self.free.requests && p <= self.free.pages - pages;
        if fits(slots, held) {
            return true;
        }
        for &i in &self.loans {
            let other = &self.groups[i];
            if i != index
                && other
                    .quota
                    .lend_idle_max_pages
                    .is_some_and(|limit| pages <= limit)
            {
                let idle = other.reserved();
                slots = slots.saturating_sub(idle.requests);
                held = held.saturating_sub(idle.pages);
                if fits(slots, held) {
                    return true;
                }
            }
        }
        false
    }

    /// Charge a proposal after selection. The projection is discarded on yield.
    pub fn charge(&mut self, index: usize, pages: u32) {
        debug_assert!(self.allows(index, pages));
        self.free.requests -= 1;
        self.free.pages -= pages;
        let entry = &mut self.groups[index];
        let own = entry.reserved();
        self.protected.requests -= own.requests.min(1);
        self.protected.pages -= own.pages.min(pages);
        entry.used.requests += 1;
        entry.used.pages += pages;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unused_reservations_and_borrower_size_are_checked_per_dimension() {
        let quota = ActiveQuota {
            reserve_requests: 1,
            reserve_pages: 16,
            lend_idle_max_pages: Some(4),
            ..Default::default()
        };
        let pool = |waiting| {
            RunningPool::new(
                ActivePrefills {
                    requests: 2,
                    pages: 24,
                },
                [
                    (quota, ActivePrefills::default(), waiting),
                    (ActiveQuota::default(), ActivePrefills::default(), true),
                ]
                .into_iter(),
            )
        };
        let mut p = pool(true);
        assert!(!p.allows(1, 9));
        p.charge(1, 8);
        assert!(!p.allows(1, 1));
        assert!(p.allows(0, 16));
        let mut p = pool(false);
        p.charge(1, 8);
        assert!(!p.allows(1, 5));
        assert!(p.allows(1, 4));
    }

    #[test]
    fn a_running_owner_releases_only_the_unused_portion_to_itself() {
        let owner = ActivePrefills {
            requests: 1,
            pages: 8,
        };
        let tier = ActiveQuota {
            reserve_requests: 2,
            reserve_pages: 32,
            max_requests: Some(2),
            ..Default::default()
        };
        let mut p = RunningPool::new(
            ActivePrefills {
                requests: 3,
                pages: 40,
            },
            [
                (tier, owner, true),
                (ActiveQuota::default(), ActivePrefills::default(), true),
            ]
            .into_iter(),
        );
        assert!(p.allows(1, 16));
        assert!(!p.allows(1, 17));
        p.charge(0, 24);
        assert!(!p.allows(0, 1));
        assert!(p.allows(1, 16));
    }
}
