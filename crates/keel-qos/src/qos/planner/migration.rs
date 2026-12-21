use super::*;
use crate::migration::{Offset, check_plugins, decode, encode};
use crate::qos::live::PoolKey;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const SCHEMA: &str = "qos-planner/1";

// The router exposes static reason labels. Never intern arbitrary peer strings.
fn reason(label: &str) -> Result<&'static str, String> {
    const REASONS: &[&str] = &[
        "return_home",
        "preempt_handover",
        "recall",
        "failover",
        "prewarm",
        "prefill_to_decode",
        "preemption",
        "decode_overflow",
        "vision_recovery",
        "prefill_capacity",
        "idle_return",
        "donor_pressure",
        "floor_recall",
        "pressure_recall",
        "floor_borrow",
        "pressure_borrow",
        "idle_lend",
    ];
    REASONS
        .iter()
        .copied()
        .find(|s| *s == label)
        .ok_or_else(|| "unknown move reason".into())
}

#[derive(Serialize, Deserialize)]
struct Held {
    cmd: AdminReplicaRoleReq,
    reason: String,
    delay_ms: u64,
    since: Offset,
}

#[derive(Serialize, Deserialize)]
struct Lane {
    held: Option<Held>,
    last_move: Option<Offset>,
}

impl MoveClock {
    fn snapshot(&self, now: Instant) -> Result<Lane, String> {
        if self.issued.is_some() {
            return Err("drain issued role moves before migration".into());
        }
        Ok(Lane {
            held: self.held.as_ref().map(|(proposal, t)| Held {
                cmd: proposal.cmd.clone(),
                reason: proposal.reason.into(),
                delay_ms: proposal.delay_ms,
                since: Offset::at(*t, now),
            }),
            last_move: self.last_move.map(|t| Offset::at(t, now)),
        })
    }
}

impl Lane {
    fn restore(self, now: Instant, config: &QosConfig) -> Result<MoveClock, String> {
        let held = if let Some(h) = self.held {
            if h.delay_ms == 0
                || h.cmd.role == ReplicaRole::Hybrid
                || h.cmd.role.can_decode() != h.cmd.tier.is_some()
                || h.cmd
                    .tier
                    .as_ref()
                    .is_some_and(|t| config.group(t.as_str()).is_none())
            {
                return Err("invalid sustained move".into());
            }
            Some((
                Proposal {
                    cmd: h.cmd,
                    // Missing routes bypass the sustain window and are never held.
                    missing: false,
                    reason: reason(&h.reason)?,
                    delay_ms: h.delay_ms,
                },
                h.since.resolve(now)?,
            ))
        } else {
            None
        };
        Ok(MoveClock {
            held,
            last_move: self.last_move.map(|t| t.resolve(now)).transpose()?,
            issued: None,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Clocks {
    tier: Lane,
    pd: Lane,
    last_tier: bool,
    elastic: elastic::ElasticImage,
}

impl MoveClocks {
    fn snapshot(&self, now: Instant) -> Result<Clocks, String> {
        Ok(Clocks {
            tier: self.tier.snapshot(now)?,
            pd: self.pd.snapshot(now)?,
            last_tier: self.last_tier,
            elastic: self.elastic.snapshot(now)?,
        })
    }
}

impl Clocks {
    fn restore(self, now: Instant, config: &QosConfig) -> Result<MoveClocks, String> {
        if self.tier.held.is_some() && self.pd.held.is_some() {
            return Err("multiple sustained moves in one pool".into());
        }
        Ok(MoveClocks {
            tier: self.tier.restore(now, config)?,
            pd: self.pd.restore(now, config)?,
            last_tier: self.last_tier,
            elastic: self.elastic.restore(now, config)?,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct PlannerImage {
    clock: Clocks,
    // Named encoding preserves tagged execution receipts and optional layout fields.
    pools: BTreeMap<Vec<u8>, Clocks>,
    wakeup: Option<Offset>,
    reasons: BTreeMap<ReplicaId, String>,
    targets: BTreeMap<ReplicaId, u32>,
}

impl QosPlanner {
    fn binding(&self) -> Result<impl Serialize + '_, String> {
        check_plugins(&self.planning, &self.cost_model)?;
        Ok((&self.planning.models, &self.config, &self.cost))
    }

    pub(in crate::qos) fn export_planner(&self, now: Instant) -> Result<Vec<u8>, String> {
        let binding = self.binding()?;
        let mut pools = BTreeMap::new();
        for (key, clock) in &self.clocks {
            let key = serde_json::to_vec(key).map_err(|e| e.to_string())?;
            if pools.insert(key, clock.snapshot(now)?).is_some() {
                return Err("duplicate planner pool".into());
            }
        }
        encode(
            SCHEMA,
            binding,
            PlannerImage {
                clock: self.clock.snapshot(now)?,
                pools,
                wakeup: self.wakeup.map(|t| Offset::at(t, now)),
                reasons: self
                    .reasons
                    .iter()
                    .map(|(&id, &r)| (id, r.into()))
                    .collect(),
                targets: self.targets.iter().map(|(&id, &n)| (id, n)).collect(),
            },
        )
    }

    pub(in crate::qos) fn import_planner(
        &mut self,
        data: &[u8],
        now: Instant,
    ) -> Result<(), String> {
        let image: PlannerImage = decode(SCHEMA, self.binding()?, data)?;
        let mut clocks = HashMap::new();
        for (bytes, state) in image.pools {
            let key: PoolKey =
                serde_json::from_slice(&bytes).map_err(|_| "invalid planner pool")?;
            if serde_json::to_vec(&key).map_err(|e| e.to_string())? != bytes
                || clocks
                    .insert(key, state.restore(now, &self.config)?)
                    .is_some()
            {
                return Err("non-canonical or duplicate planner pool".into());
            }
        }
        let reasons = image
            .reasons
            .into_iter()
            .map(|(id, r)| Ok((id, reason(&r)?)))
            .collect::<Result<_, String>>()?;
        let wakeup = image.wakeup.map(|t| t.resolve(now)).transpose()?;
        self.clock = image.clock.restore(now, &self.config)?;
        self.clocks = clocks;
        self.wakeup = wakeup;
        self.reasons = reasons;
        self.targets = image.targets.into_iter().collect();
        Ok(())
    }
}
