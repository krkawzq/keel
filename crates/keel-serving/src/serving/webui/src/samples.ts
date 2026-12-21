import { useEffect, useState, useContext } from "react";
import {
  PollInterval,
  type Cluster,
  type Delivery,
  type Machine,
  type Replica,
} from "./api";
import { sum, num, millis } from "./format";

// A Degraded host that remains Connected, Active and Enabled still admits work
// on healthy sibling replicas while a peer replica recovers.
export const admitting = (node: Machine) =>
  node.lifecycle === "Active" &&
  node.healthy &&
  !node.state?.blockers?.length &&
  !["Unhealthy", "Quarantined"].includes(node.state?.health) &&
  node.state?.connectivity === "Connected" &&
  (!node.state.admission || node.state.admission === "Enabled") &&
  (!node.state.workload || node.state.workload === "Running");
export const ready = (node: Machine) =>
  admitting(node) && node.state?.health !== "Degraded";
export function replicaHealthLabel(r: Replica): string | null {
  const hs = r.health_state;
  if (hs && typeof hs === "object") {
    if ("Quarantined" in hs) return "Quarantined";
    if ("Recovering" in hs) return "Recovering";
  }
  return r.healthy ? null : "Unhealthy";
}
export function replicaHealthDetail(r: Replica): string | null {
  const hs = r.health_state;
  if (!hs || typeof hs !== "object") return null;
  if ("Quarantined" in hs) {
    const q = hs.Quarantined;
    return (
      "Quarantined" +
      (q.hardware_fault ? " (hardware fault)" : "") +
      (q.reason ? ": " + q.reason : "")
    );
  }
  if ("Recovering" in hs) {
    const rec = hs.Recovering;
    return (
      "Recovering (" +
      rec.mode +
      ", attempt " +
      rec.attempt +
      ")" +
      (rec.reason ? ": " + rec.reason : "")
    );
  }
  return null;
}
export const issues = (n: Machine) =>
  !ready(n) ||
  n.unfenced_operations ||
  n.preprocess_draining ||
  n.kv_migration?.moves_failed ||
  n.replicas.some(trouble);
export const trouble = (r: Replica) =>
  !r.healthy ||
  !!replicaHealthLabel(r) ||
  r.draining ||
  r.admin_draining ||
  r.restart_pending ||
  !!r.pending_role;
export function rate(n: number, s: number) {
  return s > 0 ? n / s : null;
}

export function snapshot(c: Cluster, at: number) {
  const groups = c.group_load.filter((g) => g.window_seconds > 0);
  const anomalies = new Map<string, { label: string; count: number }>();
  for (const g of c.group_load) {
    for (const k of [
      "prefill_queue_rejected",
      "degraded_decode_admissions",
      "prefill_timeouts",
      "decode_timeouts",
    ] as const) {
      anomalies.set(JSON.stringify([g.model_id, g.tier, k]), {
        label: g.model_id + " · " + g.tier + " · " + k.replaceAll("_", " "),
        count: g[k],
      });
    }
  }
  const prompts = sum(c.cache_usage, (g) => Number(g.prompt_tokens));
  const cached = sum(c.cache_usage, (g) => Number(g.cached_tokens));
  return {
    at,
    gap: false,
    hit: prompts > 0 ? (100 * cached) / prompts : null,
    epoch: c.epoch,
    anomalies,
    prefill: groups.length
      ? sum(groups, (g) => g.window_prefill_submitted_tokens / g.window_seconds)
      : null,
    finished: groups.length
      ? sum(groups, (g) => g.window_finished_tokens / g.window_seconds)
      : null,
    active: c.active_requests,
    waiting: c.prefill_queue_len + c.decode_queue_len,
    wait: Math.max(0, ...c.group_load.map((g) => g.oldest_queue_wait_ms)),
    window: Math.max(0, ...groups.map((g) => g.window_seconds)),
    partial: groups.length !== c.group_load.length,
  };
}
type Sample = ReturnType<typeof snapshot>;
export function useSamples(c: Cluster | undefined, at: number) {
  const [series, setSeries] = useState<Sample[]>([]);
  const interval = useContext(PollInterval);
  useEffect(() => {
    if (!c) return;
    const point = snapshot(c, at);
    const gapThreshold = (interval || 30000) * 2 + 1500;
    setSeries((prev) => {
      const latest = prev.at(-1);
      if (latest && latest.epoch === point.epoch && latest.at > at) return prev;
      const retained = prev.filter(
        (p) => p.epoch === point.epoch && at - p.at < 900000 && p.at < at,
      );
      const last = retained.at(-1);
      if (last && at - last.at > gapThreshold)
        retained.push({
          ...point,
          at: at - 1,
          gap: true,
          finished: null,
          prefill: null,
          anomalies: new Map(),
        });
      return [...retained, point].slice(-901);
    });
  }, [c, at, interval]);
  return series;
}
export type AlertSeverity = "critical" | "warning";
export type AlertCategory = "nodes" | "replicas" | "cache" | "scheduler";
export interface ClusterAlert {
  id: string;
  signature: string;
  severity: AlertSeverity;
  category: AlertCategory;
  subject: string;
  status: string;
  summary: string;
  detail?: string;
  href: string;
  label: string;
}

const HEALTHY_STATES = new Set([
  "Active",
  "Healthy",
  "Connected",
  "Running",
  "Enabled",
]);

function nodeAlertStatus(n: Machine): string {
  if (n.state?.connectivity && n.state.connectivity !== "Connected")
    return n.state.connectivity;
  if (n.state?.health === "Quarantined" || n.state?.health === "Unhealthy")
    return n.state.health;
  if (n.lifecycle && n.lifecycle !== "Active") return n.lifecycle;
  if (n.state?.admission && n.state.admission !== "Enabled")
    return n.state.admission;
  if (n.state?.workload && n.state.workload !== "Running")
    return n.state.workload;
  if (n.state?.health && n.state.health !== "Healthy") return n.state.health;
  return n.state?.blockers?.[0] ?? "Blocked";
}

function replicaAlertDetails(r: Replica): {
  severity: AlertSeverity;
  status: string;
  summary: string;
  detail?: string;
  signature: string;
} {
  const hs = r.health_state;
  if (hs && typeof hs === "object") {
    if ("Quarantined" in hs) {
      const q = hs.Quarantined;
      return {
        severity: "critical",
        status: "Quarantined",
        summary:
          (q.hardware_fault ? "Hardware fault" : "Circuit breaker open") +
          " · " +
          num(q.failures_in_window) +
          " failures in window · epoch " +
          num(q.epoch),
        detail: q.reason || undefined,
        signature: [
          "critical",
          "Quarantined",
          q.epoch,
          q.hardware_fault,
          q.failures_in_window,
          q.reason,
        ].join("|"),
      };
    }
    if ("Recovering" in hs) {
      const rec = hs.Recovering;
      return {
        severity: "warning",
        status: "Recovering",
        summary:
          rec.mode +
          " · attempt " +
          num(rec.attempt) +
          " · epoch " +
          num(rec.epoch),
        detail: rec.reason || undefined,
        signature: [
          "warning",
          "Recovering",
          rec.epoch,
          rec.mode,
          rec.attempt,
          rec.reason,
        ].join("|"),
      };
    }
  }
  const tierPart = r.tier ? "tier " + r.tier + " · " : "";
  const seqsPart =
    num(r.active_seqs) +
    " active" +
    (r.reserved_seqs ? ", " + num(r.reserved_seqs) + " reserved" : "");
  if (!r.healthy) {
    return {
      severity: "critical",
      status: "Unhealthy",
      summary:
        tierPart +
        seqsPart +
        (r.replica_epoch != null ? " · epoch " + num(r.replica_epoch) : ""),
      signature: ["critical", "Unhealthy", r.replica_epoch ?? ""].join("|"),
    };
  }
  if (r.restart_pending) {
    return {
      severity: "warning",
      status: "Restarting",
      summary:
        (r.pending_role ? "Target " + r.pending_role + " · " : "") +
        tierPart +
        seqsPart,
      signature: ["warning", "Restarting", r.pending_role ?? ""].join("|"),
    };
  }
  if (r.pending_role) {
    return {
      severity: "warning",
      status: "Switching",
      summary: "Switching to " + r.pending_role + " · " + seqsPart,
      signature: ["warning", "Switching", r.pending_role].join("|"),
    };
  }
  return {
    severity: "warning",
    status: "Draining",
    summary:
      (r.admin_draining ? "Admin drain · " : "") +
      tierPart +
      seqsPart +
      " remaining",
    signature: ["warning", "Draining", r.admin_draining].join("|"),
  };
}

export function warnings(c: Cluster, series: Sample[]): ClusterAlert[] {
  const result: ClusterAlert[] = [];
  const push = (
    item: Omit<ClusterAlert, "signature" | "label"> & {
      label?: string;
      signature?: string;
    },
  ) => {
    const label =
      item.label ??
      `${item.subject} · ${item.status}${item.summary ? " — " + item.summary : ""}`;
    // Default signature excludes live counters so draining or queue-wait ticks
    // do not re-trigger an already-viewed badge every poll cycle.
    const signature =
      item.signature ??
      [item.severity, item.status, item.detail ?? ""].join("|");
    result.push({ ...item, label, signature });
  };

  for (const n of c.nodes) {
    const troubledReplicas = n.replicas.filter(trouble);
    const replicaOnlyDegraded =
      admitting(n) &&
      n.state?.health === "Degraded" &&
      troubledReplicas.length > 0;
    const hostUnready = !ready(n) && !replicaOnlyDegraded;

    if (hostUnready) {
      const status = nodeAlertStatus(n);
      const severe =
        !n.healthy ||
        n.state?.connectivity !== "Connected" ||
        n.state?.health === "Unhealthy" ||
        n.state?.health === "Quarantined" ||
        n.lifecycle === "Failed";
      const abnormal = new Set<string>();
      for (const value of [
        n.lifecycle,
        n.state?.health,
        n.state?.connectivity,
        n.state?.workload,
        n.state?.admission,
        ...(n.state?.blockers ?? []),
      ]) {
        if (value && !HEALTHY_STATES.has(value) && value !== status)
          abnormal.add(value);
      }
      const parts: string[] = [];
      if (n.preprocess_draining) parts.push("preprocessing draining");
      if (troubledReplicas.length) {
        parts.push(
          troubledReplicas.length +
            (troubledReplicas.length === 1
              ? " replica affected"
              : " replicas affected"),
        );
      }
      if (n.active_requests > 0) {
        parts.push(
          num(n.active_requests) +
            (n.active_requests === 1 ? " active request" : " active requests"),
        );
      }
      const summary =
        parts.join(" · ") ||
        (abnormal.size
          ? [...abnormal].join(" · ")
          : "Node admission unavailable");
      const detail =
        parts.length && abnormal.size
          ? "Flags: " + [...abnormal].join(", ")
          : undefined;
      push({
        id: `node:${n.node_id}:state`,
        severity: severe ? "critical" : "warning",
        category: "nodes",
        subject: n.name,
        status,
        summary,
        detail,
        signature: [
          severe ? "critical" : "warning",
          status,
          [...abnormal].sort().join(","),
          n.preprocess_draining,
        ].join("|"),
        href: "#nodes",
      });
    } else if (n.preprocess_draining) {
      push({
        id: `node:${n.node_id}:preprocess`,
        severity: "warning",
        category: "nodes",
        subject: n.name,
        status: "Draining",
        summary: "Preprocessing tasks draining",
        href: "#nodes",
      });
    }

    if (n.unfenced_operations) {
      push({
        id: `node:${n.node_id}:fence`,
        severity: "critical",
        category: "nodes",
        subject: n.name,
        status: "I/O fence",
        summary:
          num(n.unfenced_operations) +
          (n.unfenced_operations === 1
            ? " operation awaiting I/O fence"
            : " operations awaiting I/O fence"),
        detail:
          "Backing memory remains reserved until outstanding transfers settle",
        href: "#retired",
      });
    }

    if (n.kv_migration?.moves_failed) {
      push({
        id: `node:${n.node_id}:migration`,
        severity: "warning",
        category: "cache",
        subject: n.name,
        status: "Migration failed",
        summary: num(n.kv_migration.moves_failed) + " failed KV moves",
        href: "#migrations",
      });
    }

    for (const r of troubledReplicas) {
      const info = replicaAlertDetails(r);
      push({
        id: `replica:${n.node_id}:${r.replica_id}`,
        severity: info.severity,
        category: "replicas",
        subject: `${n.name} · ${r.role} #${r.replica_id}`,
        status: info.status,
        summary: info.summary,
        detail: info.detail,
        signature: info.signature,
        href: "#pressure",
      });
    }
  }

  const inventory = c.fleet;
  if (inventory) {
    const names = new Map(c.nodes.map((n) => [n.node_id, n.name]));
    for (const f of inventory.frontiers ?? []) {
      if (!f.writable) {
        const nodeName = String(names.get(f.node) ?? f.node);
        push({
          id: `frontier:${f.node}:${f.tier}`,
          severity: "warning",
          category: "cache",
          subject: `${nodeName} · ${f.tier}`,
          status: "Frontier full",
          summary: "Frontier writes unavailable",
          detail: `${num(f.free_groups)} / ${num(f.groups)} free groups`,
          href: "#kv",
        });
      }
    }
    const regionStats = new Map<
      number,
      { draining: number; unavailable: number }
    >();
    for (const r of inventory.regions ?? []) {
      const unavailable = r.shares.some((s) => s.used == null);
      if (!r.draining && !unavailable) continue;
      const cur = regionStats.get(r.node) ?? { draining: 0, unavailable: 0 };
      if (r.draining) cur.draining += 1;
      if (unavailable) cur.unavailable += 1;
      regionStats.set(r.node, cur);
    }
    for (const [id, st] of regionStats) {
      const nodeName = String(names.get(id) ?? id);
      const parts: string[] = [];
      if (st.draining)
        parts.push(
          st.draining +
            (st.draining === 1 ? " region draining" : " regions draining"),
        );
      if (st.unavailable)
        parts.push(
          st.unavailable +
            (st.unavailable === 1
              ? " region occupancy unavailable"
              : " regions occupancy unavailable"),
        );
      push({
        id: `regions:${id}`,
        severity: st.unavailable ? "critical" : "warning",
        category: "cache",
        subject: nodeName,
        status: "KV regions",
        summary: parts.join(" · "),
        signature: [
          st.unavailable ? "critical" : "warning",
          st.draining,
          st.unavailable,
        ].join("|"),
        href: "#kv",
      });
    }
  }

  for (const g of c.group_load) {
    if (g.oldest_queue_wait_ms >= 5000) {
      const severity = g.oldest_queue_wait_ms >= 30000 ? "critical" : "warning";
      push({
        id: `queue:${g.model_id}:${g.tier}:wait`,
        severity,
        category: "scheduler",
        subject: g.tier,
        status: "Queue wait",
        summary: "Longest wait " + millis(g.oldest_queue_wait_ms),
        detail: `${num(g.prefill_queued)} prefill queued · ${num(g.decode_queued)} decode queued`,
        signature: `${severity}|Queue wait`,
        href: "#scheduler",
      });
    }
    if (g.decode_capacity > 0 && g.active_decodes >= g.decode_capacity) {
      push({
        id: `queue:${g.model_id}:${g.tier}:slots`,
        severity: "warning",
        category: "scheduler",
        subject: g.tier,
        status: "Slots full",
        summary: `Decode slots full (${num(g.active_decodes)} / ${num(g.decode_capacity)})`,
        detail:
          g.decode_queued > 0
            ? `${num(g.decode_queued)} decode queued`
            : undefined,
        signature: "warning|Slots full",
        href: "#scheduler",
      });
    }
  }

  const latest = series.at(-1);
  if (latest) {
    const changes = new Map<string, number>();
    let prev: Sample | undefined;
    for (const p of series) {
      if (latest.at - p.at > 300000) continue;
      for (const [k, { count }] of p.anomalies) {
        const before = prev?.anomalies.get(k);
        if (before)
          changes.set(
            k,
            (changes.get(k) ?? 0) +
              (count >= before.count ? count - before.count : count),
          );
      }
      prev = p;
    }
    for (const [k, change] of changes) {
      const field = latest.anomalies.get(k);
      if (field && change > 0) {
        const [model, tier, metric] = JSON.parse(k) as [string, string, string];
        push({
          id: `counter:${model}:${tier}:${metric}`,
          severity: metric.includes("timeout") ? "critical" : "warning",
          category: "scheduler",
          subject: `${tier} · ${model}`,
          status: metric.replaceAll("_", " "),
          summary: `+${num(change)} in the last 5 min`,
          href: "#scheduler",
        });
      }
    }
  }

  const sevRank: Record<AlertSeverity, number> = { critical: 0, warning: 1 };
  const catRank: Record<AlertCategory, number> = {
    nodes: 0,
    replicas: 1,
    cache: 2,
    scheduler: 3,
  };
  result.sort(
    (a, b) =>
      sevRank[a.severity] - sevRank[b.severity] ||
      catRank[a.category] - catRank[b.category] ||
      a.subject.localeCompare(b.subject),
  );
  return result;
}

export type Counts = {
  tier: string | null;
  started: number;
  failed: number;
  rejected: number;
  abandoned: number;
  completed: number;
  cancelled: number;
};
export type Point = {
  epoch: string;
  at: number;
  cadence: number;
  tiers: Counts[];
};
type TrafficWindow = {
  start: number;
  end: number;
  seconds: number;
  rows: Counts[];
  total: Counts;
};
const counters = [
  "started",
  "failed",
  "completed",
  "cancelled",
  "rejected",
  "abandoned",
] as const;
// Delivery and cluster polls may return in either order. Only gateway timestamps
// delimit counter intervals, including when consecutive responses are identical.
export function useTraffic(
  epoch: string | undefined,
  delivery: Delivery | null | undefined,
  at: number,
) {
  const [history, setHistory] = useState<Point[]>([]);
  const cadence = useContext(PollInterval);
  useEffect(() => {
    if (!epoch || !delivery || !at) return;
    const tiers = delivery.groups.map((g) => ({
      tier: g.tier,
      started: g.started,
      failed: g.failed,
      rejected: g.rejected ?? 0,
      abandoned: g.abandoned ?? 0,
      completed: g.completed_buffered + g.completed_streams,
      cancelled: g.cancelled,
    }));
    const point = { epoch, at, cadence, tiers };
    setHistory((prev) => {
      const last = prev.at(-1);
      if (last && last.at === at) return prev;
      if (
        !last ||
        last.epoch !== epoch ||
        at < last.at ||
        at - last.at > Math.max(cadence, last.cadence) * 2 + 1500
      )
        return [point];
      const now = new Map(tiers.map((t) => [t.tier, t]));
      if (
        last.tiers.some((t) => {
          const next = now.get(t.tier);
          return !next || counters.some((k) => next[k] < t[k]);
        })
      )
        return [point];
      return [...prev.filter((p) => at - p.at <= 900000), point].slice(-901);
    });
  }, [epoch, delivery, at, cadence]);
  return history.at(-1)?.epoch === epoch && delivery ? history : [];
}

const zero = (tier: string | null): Counts => ({
  tier,
  started: 0,
  completed: 0,
  failed: 0,
  rejected: 0,
  abandoned: 0,
  cancelled: 0,
});

export function trafficWindow(
  points: Point[],
  seconds: number,
): TrafficWindow | undefined {
  const end = points.at(-1);
  if (!end) return;
  const start = points.find((p) => end.at - p.at <= seconds * 1000);
  if (!start || end.at - start.at < 1000) return;
  const before = new Map(start.tiers.map((t) => [t.tier, t]));
  const total = zero(null);
  const rows = end.tiers.map((t) => {
    const row = zero(t.tier),
      base = before.get(t.tier);
    for (const k of counters) {
      row[k] = t[k] - (base?.[k] ?? 0);
      total[k] += row[k];
    }
    return row;
  });
  return {
    start: start.at,
    end: end.at,
    seconds: (end.at - start.at) / 1000,
    total,
    rows,
  };
}
