use super::*;
use crate::migration::Offset;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Serialize, Deserialize)]
pub(in crate::qos::planner) struct ElasticImage {
    status: ElasticPoolStatus,
    origin: Option<Offset>,
    residence: BTreeMap<ReplicaId, Offset>,
    returned: Option<Offset>,
    high: Option<Offset>,
    low: Option<Offset>,
    below: BTreeMap<TierId, Offset>,
    wakeup: Option<Offset>,
}

impl Pool {
    pub(in crate::qos::planner) fn snapshot(&self, now: Instant) -> Result<ElasticImage, String> {
        if self.issued.is_some() || self.replay_ack.is_some() || self.status.pending.is_some() {
            return Err("drain pending elastic moves before migration".into());
        }
        let offset = |t| Offset::at(t, now);
        Ok(ElasticImage {
            status: self.status.clone(),
            origin: self.origin.map(offset),
            residence: self
                .residence
                .iter()
                .map(|(&id, &t)| (id, offset(t)))
                .collect(),
            returned: self.returned.map(offset),
            high: self.high.map(offset),
            low: self.low.map(offset),
            below: self
                .below
                .iter()
                .map(|(tier, &t)| (tier.clone(), offset(t)))
                .collect(),
            wakeup: self.wakeup.map(offset),
        })
    }
}

impl ElasticImage {
    pub(in crate::qos::planner) fn restore(
        self,
        now: Instant,
        config: &QosConfig,
    ) -> Result<Pool, String> {
        let resolve = |t: Offset| t.resolve(now);
        let pool = Pool {
            status: self.status,
            origin: self.origin.map(resolve).transpose()?,
            issued: None,
            replay_ack: None,
            residence: self
                .residence
                .into_iter()
                .map(|(id, t)| Ok((id, resolve(t)?)))
                .collect::<Result<_, String>>()?,
            returned: self.returned.map(resolve).transpose()?,
            high: self.high.map(resolve).transpose()?,
            low: self.low.map(resolve).transpose()?,
            below: self
                .below
                .into_iter()
                .map(|(tier, t)| Ok((tier, resolve(t)?)))
                .collect::<Result<_, String>>()?,
            wakeup: self.wakeup.map(resolve).transpose()?,
        };
        pool.validate_groups(config)?;
        let status = &pool.status;
        let order = &config.rebalance.elastic.idle_decode_order;
        let mut loans = HashMap::new();
        if status.pending.is_some()
            || pool.high.is_some() && pool.low.is_some()
            || status.loans.len() != pool.residence.len()
            || status.members.windows(2).any(|pair| pair[0] >= pair[1])
            || pool
                .below
                .keys()
                .any(|tier| config.group(tier.as_str()).is_none())
        {
            return Err("invalid elastic pool or unfinished transition".into());
        }
        for loan in &status.loans {
            let id = loan.replica;
            let at = pool.residence.get(&id).ok_or("missing loan residence")?;
            let origin = pool.origin.ok_or("missing elastic origin")?;
            if !matches!(
                (loan.home_role, &loan.home_tier, &loan.tier),
                (ReplicaRole::Prefill, None, Some(_)) | (ReplicaRole::Decode, Some(_), None)
            ) || origin > *at
                || elapsed(origin, *at) != loan.lent_at_ms
                || status.members.binary_search(&id).is_err()
                || loans.insert(id, loan).is_some()
            {
                return Err("invalid elastic loan identity or age".into());
            }
        }
        let mut occupied = HashSet::new();
        for (&slot, id) in &status.occupied_slots {
            let tier = loans
                .get(id)
                .and_then(|l| l.tier.as_ref())
                .ok_or("unowned elastic slot")?;
            if !occupied.insert(id) || order.get(slot).is_none_or(|name| name != tier.as_str()) {
                return Err("invalid elastic slot ownership".into());
            }
        }
        Ok(pool)
    }
}
