import { memo, useMemo, useState } from "react";
import { ArrowRight, ArrowRightLeft, LockKeyhole } from "lucide-react";
import { type Cluster, type Replica } from "./api";
import { Panel, Grid, Pill, Empty, Description, Drawer } from "./components";
import {
  active,
  base,
  expanded,
  limit,
  loan,
  pending,
  serving,
  throttled,
  type Placement,
  type TierRule,
} from "./fleet";
import { millis, num, pct, sum } from "./format";
import { Meter, type MeterMarker } from "./inventory";
import { replicaHealthLabel } from "./samples";

function state(r: Replica) {
  const health = replicaHealthLabel(r);
  if (health) return health;
  if (pending(r)) return "Switching";
  if (r.draining || r.admin_draining) return "Draining";
  if (loan(r)) return "Borrowed";
  if (r.draining_other_tier_seqs) return "Finishing prior tier";
  if (r.resource?.manual) return "Manual";
  if (expanded(r)) return "Expanded";
  return "Base";
}

export const Loans = memo(function Loans({
  c,
  compact = false,
}: {
  c: Cluster;
  compact?: boolean;
}) {
  const policy = c.fleet?.policy;
  const [chosen, choose] = useState<string>();

  const { placements, groups, moving, ruleByTier, tierBuckets } =
    useMemo(() => {
      const placementByReplica = new Map<number, Placement>();
      for (const pl of c.fleet?.placements ?? [])
        placementByReplica.set(pl.replica, pl);

      const placements = c.nodes.flatMap((n) =>
        n.replicas
          .filter(
            (r) =>
              r.role === "Decode" ||
              r.role === "Hybrid" ||
              r.pending_role === "Decode",
          )
          .map((r) => ({
            ...r,
            node: n.name,
            ready: serving(n, r),
            assignment: placementByReplica.get(r.replica_id),
          })),
      );

      const ruleByTier = new Map<string, TierRule>();
      for (const g of policy?.groups ?? []) ruleByTier.set(g.tier, g);

      const groups = [
        ...new Set([
          ...(policy?.groups ?? []).map((g) => g.tier),
          ...placements
            .flatMap((r) => [base(r), r.tier, r.assignment?.target_tier])
            .filter((s): s is string => s != null),
        ]),
      ];

      type Row = (typeof placements)[number];
      const tierBuckets = new Map<
        string,
        {
          assigned: Row[];
          current: Row[];
          incoming: Row[];
        }
      >();
      const bucket = (tier: string) => {
        let b = tierBuckets.get(tier);
        if (!b) {
          b = { assigned: [], current: [], incoming: [] };
          tierBuckets.set(tier, b);
        }
        return b;
      };

      const moving: Row[] = [];
      for (const r of placements) {
        const bTier = base(r);
        if (bTier != null) bucket(bTier).assigned.push(r);
        if (r.tier != null) bucket(r.tier).current.push(r);
        const targetTier = r.assignment?.target_tier;
        if (pending(r) && targetTier != null && r.tier !== targetTier) {
          bucket(targetTier).incoming.push(r);
        }
        if (loan(r) || pending(r) || r.draining_other_tier_seqs) {
          moving.push(r);
        }
      }

      return { placements, groups, moving, ruleByTier, tierBuckets };
    }, [c, policy]);

  const rule = chosen ? ruleByTier.get(chosen) : undefined;

  return (
    <>
      <Panel
        title="Decode preemption"
        tools={
          compact ? (
            <a href="#scheduler">
              View scheduler <ArrowRight />
            </a>
          ) : policy ? (
            <Pill tone={policy.enabled ? "good" : "neutral"}>
              {policy.enabled ? "Automatic" : "Automatic moves off"}
            </Pill>
          ) : null
        }
      >
        {policy ? (
          <div className="rule-strip">
            <span>
              Tier moves <b>{policy.enabled ? "On" : "Off"}</b>
            </span>
            <span>
              P/D balance{" "}
              <b>{policy.enabled && policy.pd_balance ? "On" : "Off"}</b>
            </span>
            <span>
              Sustain <b>{millis(policy.tier_sustain_ms)}</b>
            </span>
            <span>
              Cooldown <b>{millis(policy.tier_cooldown_ms)}</b>
            </span>
            <span>
              Min prefill <b>{num(policy.min_prefill_replicas)}</b>
            </span>
            {!compact && (
              <>
                <span>
                  Prefill cap <b>{num(policy.max_active_prefills)}</b>
                </span>
                <span>
                  Page cap <b>{num(policy.max_admitted_kv_pages)}</b>
                </span>
              </>
            )}
          </div>
        ) : (
          <p className="caveat">
            The planner has no published rules. Showing reported placement only.
          </p>
        )}
        <div className="tiers-grid">
          {groups.map((tier) => {
            const g = ruleByTier.get(tier);
            const bucket = tierBuckets.get(tier);
            const assigned = bucket?.assigned ?? [];
            const current = bucket?.current ?? [];
            const incoming = bucket?.incoming ?? [];
            const servingList = current.filter(
              (r) => r.ready && (r.decode_batch_limit ?? limit(r)) > 0,
            );
            const from = current.filter(loan);
            const to = assigned.filter(loan);
            const charge = sum(
                servingList,
                (r) => r.resource?.active_decodes ?? active(r),
              ),
              cap = sum(servingList, (r) => r.decode_batch_limit ?? limit(r));
            const donor =
              g &&
              (!g.allow_borrow || g.max_borrowed_replicas === 0
                ? "Disabled"
                : g.preempt_order.join(" → ") ||
                  g.borrow_from.join(", ") ||
                  "Priority order");
            const markers: MeterMarker[] = [];
            if (g?.allow_borrow) {
              if (
                g.return_batch == null &&
                g.return_below_percent > 0 &&
                g.return_below_percent < 100
              ) {
                markers.push({
                  pct: g.return_below_percent,
                  label: "Return below " + g.return_below_percent + "%",
                  kind: "return",
                });
              }
              if (g.borrow_at_percent > 0 && g.borrow_at_percent <= 100) {
                markers.push({
                  pct: g.borrow_at_percent,
                  label: "Borrow at " + g.borrow_at_percent + "%",
                  kind: "borrow",
                });
              }
            }
            const utilPct = cap > 0 ? pct(charge, cap) : null;
            return (
              <button
                type="button"
                key={tier}
                disabled={!g}
                className="tier-block"
                onClick={() => choose(tier)}
              >
                <span className="tier-name">
                  <b>{tier}</b>
                  {g && <small>Priority {g.priority}</small>}
                  {g && !g.allow_lend && !g.allow_borrow && <LockKeyhole />}
                </span>
                <span className="tier-math">
                  <b>{assigned.length}</b> base <ArrowRight />
                  <b>{servingList.length}</b> serving
                  {utilPct && <em className="tier-util">{utilPct}</em>}
                </span>
                <span className="ledger">
                  <span className={from.length ? "ledger-in" : undefined}>
                    +{from.length} borrowed
                  </span>
                  <span className={to.length ? "ledger-out" : undefined}>
                    −{to.length} lent
                  </span>
                  {incoming.length > 0 && (
                    <span className="ledger-pending">
                      {incoming.length} pending
                    </span>
                  )}
                </span>
                <Meter
                  label={tier + " serving decode slots"}
                  used={charge}
                  total={cap}
                  animated={incoming.length > 0}
                  markers={markers.length ? markers : undefined}
                />
                <small>
                  {num(charge)} / {num(cap)} active on serving decoders
                </small>
                {g && (
                  <>
                    <span className="rule-pair">
                      <em>Borrow from</em>
                      <b>{donor}</b>
                    </span>
                    <span className="rule-pair">
                      <em>Floor / loan cap</em>
                      <b>
                        {g.min_replicas} /{" "}
                        {g.allow_borrow
                          ? (g.max_borrowed_replicas ?? "Uncapped")
                          : 0}
                      </b>
                    </span>
                    <span className="rule-pair">
                      <em>Can lend</em>
                      <b>{g.allow_lend ? "Yes" : "No"}</b>
                    </span>
                    {!compact && (
                      <>
                        <span className="rule-pair">
                          <em>Preempt / queue batch</em>
                          <b>
                            {g.preempt_batch} / {g.queue_batch}
                          </b>
                        </span>
                        <span className="rule-pair">
                          <em>Borrow at</em>
                          <b>
                            {g.allow_borrow ? g.borrow_at_percent + "%" : "—"}
                          </b>
                        </span>
                        <span className="rule-pair">
                          <em>Return below</em>
                          <b>
                            {g.allow_borrow
                              ? (g.return_batch != null
                                  ? g.return_batch + " seq"
                                  : g.return_below_percent + "%") +
                                " · " +
                                millis(g.return_hold_ms)
                              : "—"}
                          </b>
                        </span>
                        <span className="rule-pair">
                          <em>Prefill share / cap</em>
                          <b>
                            {g.prefill_share} / {g.max_requests ?? "Inherit"}
                          </b>
                        </span>
                      </>
                    )}
                  </>
                )}
              </button>
            );
          })}
        </div>
        {!groups.length && <Empty>No tier assignments.</Empty>}
        {moving.map((r) => (
          <div className="move-row" key={r.replica_id}>
            <ArrowRightLeft className="flow-icon" />
            <b>
              {r.node} · #{r.replica_id}
            </b>
            <span className="move-path">
              {base(r) ?? "Shared"} → {r.tier ?? r.role}
              {pending(r)
                ? " → " +
                  (r.assignment?.target_tier ?? r.pending_role ?? "Pending")
                : ""}
            </span>
            <Pill>{state(r)}</Pill>
            <small>
              {num(r.draining_other_tier_seqs)} prior-tier sequences ·{" "}
              {r.assignment?.pending_reason ??
                r.resource?.last_role_reason ??
                "Reason unavailable"}
            </small>
          </div>
        ))}
        {!moving.length && (
          <p className="caveat">
            No active loans, pending switches or prior-tier sequences.
          </p>
        )}
        {rule && <RuleDetail group={rule} close={() => choose(undefined)} />}
      </Panel>
      {!compact && (
        <div className="assignments">
          <Panel
            title="Decode assignments"
            note="Serving capacity excludes pending moves. Previous-tier work still occupies slots. Inspect a row to see its limits and charges."
          >
            <Grid
              rows={placements}
              attention={(r) =>
                !r.ready ||
                loan(r) ||
                !!r.draining_other_tier_seqs ||
                expanded(r)
              }
              cols={[
                ["Node", "node"],
                ["ID", "replica_id"],
                ["Base", base],
                ["Serving tier", "tier"],
                ["Target", (r) => r.assignment?.target_tier ?? r.pending_role],
                [
                  "State",
                  state,
                  (r) => (
                    <Pill tone={loan(r) ? "warn" : undefined}>{state(r)}</Pill>
                  ),
                ],
                ["Active", (r) => r.resource?.active_decodes ?? active(r)],
                ["Limit", (r) => r.decode_batch_limit ?? limit(r)],
                ["Normal", (r) => r.resource?.normal_decode_limit],
                ["Prior tier", "draining_other_tier_seqs"],
                [
                  "By origin",
                  (r) =>
                    Object.entries(r.resource?.active_decodes_by_tier ?? {})
                      .map(([tier, n]) => tier + " " + n)
                      .join(" · "),
                ],
                [
                  "Protection",
                  (r) =>
                    r.resource?.manual
                      ? "Manual"
                      : r.resource?.tier_locked
                        ? "Tier locked"
                        : throttled(r)
                          ? "Protected"
                          : "—",
                ],
                ["Node slot", (r) => r.resource?.node_slot],
                ["Tier slot", (r) => r.resource?.tier_slot],
                ["Changes", (r) => r.resource?.applied_role_changes],
                ["Last reason", (r) => r.resource?.last_role_reason],
              ]}
            />
          </Panel>
        </div>
      )}
    </>
  );
});

function RuleDetail({ group, close }: { group: TierRule; close: () => void }) {
  return (
    <Drawer title={group.tier + " · Scheduling rules"} close={close}>
      <p>
        Limits apply within compatible model and cache domains. Donor floors,
        placement constraints, health and locks can prevent a loan. An
        acknowledged tier change determines current placement.
      </p>
      <Description data={group} />
    </Drawer>
  );
}
