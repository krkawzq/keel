//! Keep the planner's wall-clock interface on a fixed virtual epoch.
use super::*;

pub(super) struct Planning {
    planner: QosPlanner,
    start: Instant,
    pub next: u64,
    pub changes: usize,
}

impl Planning {
    pub fn new(planner: QosPlanner) -> Self {
        Self {
            planner,
            start: Instant::now(),
            next: 0,
            changes: 0,
        }
    }

    pub fn update(
        &mut self,
        now: u64,
        changed: bool,
        s: &Scenario,
        workers: &mut [Worker],
        states: &mut [Replica],
        lanes: &mut [Lane],
    ) -> Result<(), String> {
        for (lane, group) in lanes.iter_mut().zip(&s.qos.groups) {
            lane.metrics.high_water = lane.metrics.high_water.max(lane.p.len + lane.d.len());
            if let Some(oldest) = lane.oldest() {
                let trigger =
                    oldest.saturating_add(group.decode.degrade_after_ms.saturating_mul(1000));
                if trigger >= now {
                    self.next = self.next.min(trigger);
                }
            }
        }
        if now < self.next && !changed {
            return Ok(());
        }
        let draining = states.iter().any(|st| st.pending.is_some());
        for w in workers.iter_mut() {
            w.locked = draining;
        }
        let loads: Vec<_> = lanes
            .iter()
            .map(|l| Demand {
                tier: l.demand.tier.clone(),
                prefill: l.p.len as u32,
                decode: l.d.len() as u32,
                unbound_prefills: l.demand.unbound_prefills,
                oldest_wait_ms: l.oldest().map_or(0, |at| (now - at) / 1000),
                prefill_us: workers
                    .iter()
                    .filter(|w| w.role.can_prefill())
                    .map(|w| l.p.work_ns(w.profile(&s.cost).curve()))
                    .min()
                    .unwrap_or_else(|| l.p.work_ns(s.cost.default.curve()))
                    .div_ceil(1000),
                ..Default::default()
            })
            .collect();
        let at = self
            .start
            .checked_add(Duration::from_micros(now))
            .ok_or("virtual clock overflow")?;
        if changed {
            self.planner.acknowledge_move(Some(at));
        }
        for action in self.planner.project(at, workers, &loads).actions {
            match action {
                ResourceAction::SetLimits {
                    replica_id, limits, ..
                } => {
                    workers[replica_id.0 as usize].limits = limits;
                    self.changes += 1;
                }
                ResourceAction::ChangeRole(op) => {
                    let i = op.replica_id.0 as usize;
                    states[i].pending = Some(op);
                }
            }
        }
        self.next = now.saturating_add(200_000);
        if let Some(when) = self.planner.next_wakeup() {
            let delta = when
                .saturating_duration_since(at)
                .as_micros()
                .clamp(1, u128::from(u64::MAX)) as u64;
            self.next = self.next.min(now.saturating_add(delta));
        }
        Ok(())
    }
}
