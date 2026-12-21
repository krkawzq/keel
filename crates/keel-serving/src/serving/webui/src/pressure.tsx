import { memo, useContext, useEffect, useMemo, useState } from "react";
import { PollInterval, type Cluster, type Replica, type Machine } from "./api";
import { active, limit, loan, workspace, type Selection } from "./fleet";
import { Grid, Panel, Pill, Empty } from "./components";
import { Inspector, replicaStatus } from "./topology";
import { num, sum, whole } from "./format";
import { admitting, trouble } from "./samples";
import { Share, Slots, peakRatio, percentage } from "./occupancy";

type Point = {
  at: number;
  admitted: number | undefined;
  submitted: number | undefined;
  decoded: number | undefined;
};
type History = Map<string, Point[]>;
const identity = (c: Cluster, n: Machine, r: Replica) =>
  JSON.stringify([
    c.epoch,
    n.node_id,
    n.incarnation,
    r.replica_id,
    r.replica_epoch,
    r.role_generation,
    r.role,
    r.tier,
  ]);
const ratio = (v?: number | null, max?: number | null) =>
  v != null && max && max > 0 ? v / max : undefined;

// Use only replica counters. An epoch, role or tier change starts a fresh series.
export function useReplicaHistory(c: Cluster | undefined, at: number) {
  const [series, set] = useState<History>(() => new Map());
  const cadence = useContext(PollInterval);
  useEffect(() => {
    if (!c || !at) return;
    set((prev) => {
      const next: History = new Map();
      for (const node of c.nodes)
        for (const r of node.replicas) {
          const key = identity(c, node, r);
          const before = prev.get(key) ?? [];
          const last = before.at(-1);
          if (last && last.at >= at) {
            next.set(key, before);
            continue;
          }
          const usage = r.resource?.usage;
          const submitted = usage?.length
            ? sum(usage, (g) => g.submitted)
            : undefined;
          const decoded =
            typeof r.decoded_tokens === "number" ? r.decoded_tokens : undefined;
          const point = {
            at,
            submitted,
            decoded,
            admitted: ratio(active(r), limit(r)),
          };
          const reset =
            !last ||
            at - last.at > 2 * (cadence || 30000) + 1500 ||
            (last.submitted != null &&
              submitted != null &&
              submitted < last.submitted) ||
            (last.decoded != null && decoded != null && decoded < last.decoded);
          next.set(
            key,
            reset
              ? [point]
              : [...before.filter((p) => at - p.at <= 60000), point].slice(-61),
          );
        }
      return next;
    });
  }, [c, at, cadence]);
  return series;
}

function counterRate(points: Point[], pick: (p: Point) => number | undefined) {
  const first = points.find((p) => pick(p) != null);
  const last = points.at(-1);
  const start = first ? pick(first) : undefined;
  const end = last ? pick(last) : undefined;
  const elapsed = first && last ? (last.at - first.at) / 1000 : 0;
  const tps =
    elapsed >= 1 && start != null && end != null
      ? (end - start) / elapsed
      : undefined;
  return { tps, elapsed };
}

function recent(points: Point[]) {
  const values = points.flatMap((p) =>
    p.admitted == null ? [] : [p.admitted],
  );
  const peak = values.length ? Math.max(...values) : undefined;
  const last = points.at(-1);
  const prefill = counterRate(points, (p) => p.submitted);
  const decode = counterRate(points, (p) => p.decoded);
  return {
    peak,
    prefillTps: prefill.tps,
    prefillElapsed: prefill.elapsed,
    decodeTps: decode.tps,
    decodeElapsed: decode.elapsed,
    observed: last ? (last.at - points[0].at) / 1000 : 0,
  };
}

export const Pressure = memo(function Pressure({
  c,
  history,
}: {
  c: Cluster;
  history: History;
}) {
  const [selected, inspect] = useState<Selection>();
  const [nodeId, filter] = useState("");

  const { hosts, rows, roles, nodeById } = useMemo(() => {
    const hosts = c.nodes.filter((n) => n.replicas.length);
    const nodeById = new Map(c.nodes.map((n) => [n.node_id, n]));
    const pools = new Map(c.cache_pools?.map((p) => [p.pool, p]));
    const rows = hosts
      .filter((n) => !nodeId || String(n.node_id) === nodeId)
      .flatMap((node) =>
        node.replicas.map((replica) => {
          const pool = pools.get(workspace(c, node, replica) ?? -1);
          const metrics = recent(history.get(identity(c, node, replica)) ?? []);
          return {
            node: node.name,
            id: replica.replica_id,
            replica,
            host: node.node_id,
            status:
              !admitting(node) && !trouble(replica)
                ? "Blocked"
                : replicaStatus(replica),
            role: replica.role,
            pool,
            ...metrics,
            used: active(replica),
            cap: limit(replica),
            pages: replica.resource?.active_prefill_pages,
            maxPages: replica.resource?.limits?.prefill_pages,
          };
        }),
      )
      .sort((a, b) => a.id - b.id);
    const roles = ["Prefill", "Decode", "Hybrid"].filter((role) =>
      rows.some((r) => r.role === role),
    );
    return { hosts, rows, roles, nodeById };
  }, [c, history, nodeId]);

  return (
    <>
      <div className="pressure-intro">
        <div>
          <b>Replica load</b>
          <p>
            Admission uses the current scheduling limit. KV shows writable slots
            by kind. Neither measures GPU compute utilization.
          </p>
        </div>
        <select
          aria-label="Pressure node"
          value={nodeId}
          onChange={(e) => filter(e.target.value)}
        >
          <option value="">All workers</option>
          {hosts.map((n) => (
            <option key={n.node_id} value={n.node_id}>
              {n.name}
            </option>
          ))}
        </select>
      </div>
      {!rows.length && <Empty>No matching replicas.</Empty>}
      {roles.map((role) => {
        const group = rows.filter((r) => r.role === role);
        type Row = (typeof group)[number];
        type Col = [
          string,
          string | ((r: Row) => unknown),
          ((r: Row) => React.ReactNode)?,
        ];
        const prefill = role !== "Decode";
        const decode = role !== "Prefill";
        const rateCol = (
          label: string,
          tps: (r: Row) => number | undefined,
          elapsed: (r: Row) => number,
        ): Col => [
          label,
          tps,
          (r) => {
            const value = tps(r);
            return (
              <span
                title={
                  value != null
                    ? num(elapsed(r)) + " s observed"
                    : "Waiting for two counter samples"
                }
              >
                {whole(value)}
              </span>
            );
          },
        ];
        const throughputCols: Col[] = [
          ...(prefill
            ? [
                rateCol(
                  "Prefill t/s",
                  (r) => r.prefillTps,
                  (r) => r.prefillElapsed,
                ),
              ]
            : []),
          ...(decode
            ? [
                rateCol(
                  "Decode t/s",
                  (r) => r.decodeTps,
                  (r) => r.decodeElapsed,
                ),
              ]
            : []),
        ];
        const extra: Col[] = prefill
          ? [
              [
                "Page budget",
                (r) => ratio(r.pages, r.maxPages),
                (r) =>
                  r.pages != null && r.maxPages != null ? (
                    <Share
                      label="Admitted prompt pages"
                      used={r.pages}
                      total={r.maxPages}
                    />
                  ) : (
                    "—"
                  ),
              ],
            ]
          : [
              [
                "Tier",
                (r) => r.replica.tier,
                (r) => (
                  <span>
                    {r.replica.tier ?? "Shared"}
                    {loan(r.replica) && <small>Borrowed</small>}
                  </span>
                ),
              ],
              ["Prior tier", (r) => r.replica.draining_other_tier_seqs],
            ];
        const note =
          role === "Decode"
            ? "Decode t/s counts aggregate generated decode tokens across active sequences. The active count includes work finishing from a previous tier."
            : role === "Hybrid"
              ? "Page budget includes admitted prompt pages. Prefill t/s counts submitted token rows; Decode t/s counts aggregate generated decode tokens."
              : "Page budget includes admitted prompt pages. Prefill t/s counts submitted token rows.";
        return (
          <div className={"pressure-section " + role} key={role}>
            <Panel title={role + " · " + group.length} note={note}>
              <Grid
                rows={group}
                search={false}
                open={(r) => {
                  const node = nodeById.get(r.host);
                  if (node) inspect({ node, replica: r.replica });
                }}
                cols={[
                  [
                    "Replica",
                    "id",
                    (r) => (
                      <b className="rep-id">
                        {role[0]}
                        {r.id}
                      </b>
                    ),
                  ],
                  ["Node", "node"],
                  ["Status", "status", (r) => <Pill>{r.status}</Pill>],
                  [
                    "Active / limit",
                    (r) => r.used,
                    (r) => num(r.used) + " / " + num(r.cap),
                  ],
                  ...throughputCols,
                  [
                    role === "Hybrid" ? "Physical" : "Admission",
                    (r) => ratio(r.used, r.cap),
                    (r) => (
                      <Share
                        used={r.used}
                        total={r.cap}
                        label={role + " concurrency"}
                      />
                    ),
                  ],
                  [
                    "Peak · 1m",
                    (r) => r.peak,
                    (r) => (
                      <span title={num(r.observed) + " s observed"}>
                        {r.peak != null ? percentage(r.peak, 1) : "—"}
                      </span>
                    ),
                  ],
                  ...extra,
                  [
                    "GPU KV",
                    (r) => peakRatio(r.pool),
                    (r) => (r.pool ? <Slots pool={r.pool} /> : "—"),
                  ],
                  ["Pool", (r) => r.pool?.pool],
                ]}
              />
            </Panel>
          </div>
        );
      })}
      <p className="pressure-note">
        Peak and throughput rates use up to one minute of samples collected in
        this tab. Hover for counts or open a replica to inspect its slot limits
        and cache membership.
      </p>
      {selected && (
        <Inspector c={c} target={selected} close={() => inspect(undefined)} />
      )}
    </>
  );
});
