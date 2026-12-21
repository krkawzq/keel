import type { Cluster, Machine, Replica, Snapshot, Pool } from "./api";
import { sum } from "./format";
import { admitting, trouble } from "./samples";

export interface Resources {
  usage?: {
    id: number;
    submitted: number;
    completed: number;
    aborted: number;
  }[];
  base_tier?: string | null;
  home_tier?: string | null;
  tier_slot?: number | null;
  node_slot?: number;
  preemptible?: boolean;
  manual?: boolean;
  locked?: boolean;
  tier_locked?: boolean;
  role_locked?: boolean;
  normal_decode_limit?: number | null;
  limits?: {
    prefill?: number | null;
    decode?: number | null;
    prefill_pages?: number | null;
  };
  active_prefills?: number;
  active_prefill_pages?: number;
  active_decodes?: number;
  active_decodes_by_tier?: Record<string, number>;
  last_role_reason?: string | null;
  applied_role_changes?: number;
}
export interface TierRule extends Snapshot {
  tier: string;
  priority: number;
  prefill_share: number;
  max_requests: number | null;
  min_replicas: number;
  allow_borrow: boolean;
  allow_lend: boolean;
  max_borrowed_replicas: number | null;
  preempt_order: string[];
  borrow_from: string[];
  overflow_nodes: string[];
  borrow_at_percent: number;
  return_below_percent: number;
  return_hold_ms: number;
  preempt_batch: number;
  queue_batch: number;
  return_batch: number | null;
  degrade_after_ms: number;
}
export interface Policy {
  enabled: boolean;
  pd_balance: boolean;
  min_prefill_replicas: number;
  tier_sustain_ms: number;
  tier_cooldown_ms: number;
  max_active_prefills: number | null;
  max_admitted_kv_pages: number | null;
  groups: TierRule[];
}
export interface Host extends Snapshot {
  node: number;
  heartbeat_age_ms: number;
  cpu_cores: number | null;
  host_bytes: number;
  host_kv_budget_bytes: number | null;
  gpu_names: string[];
  gpu_bytes: number[];
  rdma_nics: string[];
}
export interface Placement {
  replica: number;
  workspace: number;
  target_tier: string | null;
  pending_reason: string | null;
  managed: boolean;
}
export interface Region extends Snapshot {
  node: number;
  region: number;
  tier: Pool["tier"];
  scope: string;
  kind: number;
  name: string | null;
  slots: number;
  exports: number;
  draining: boolean;
  shares: { pool: number; used: number | null; free: number | null }[];
  slot_bytes: number | null;
  arena_capacity_bytes: number | null;
  arena_reserved_bytes: number | null;
}
export interface Frontier extends Snapshot {
  node: number;
  tier: string;
  regions: number[];
  groups: number;
  free_groups: number | null;
  writable: boolean;
  allocated_bytes: number;
  group_bytes: number;
}
export interface Fleet {
  hosts?: Host[];
  placements?: Placement[];
  regions?: Region[];
  frontiers?: Frontier[];
  policy?: Policy | null;
}
export type Selection = { node: Machine; replica?: Replica };
// An embedded master preprocess registration shares the master process and
// hosts no compute replicas or KV regions. Keep it out of cluster node counts
// while still allowing inspection of master-side preprocessing.
export const isMasterHost = (n: Machine) =>
  !n.replicas.length &&
  !(n.region_count ?? 0) &&
  n.has_preprocess &&
  (n.local === true ||
    (n.local === undefined &&
      (n.proc_name === "master" || n.name === "master")));
export const clusterNodes = (c: Cluster) =>
  c.nodes.filter((n) => !isMasterHost(n));
export const masterHost = (c: Cluster) => c.nodes.find((n) => isMasterHost(n));
export const base = (r: Replica) =>
  r.resource?.base_tier ?? r.home_tier ?? r.tier;
export const loan = (r: Replica) => r.preempted === true;
export const pending = (r: Replica) => !!r.pending_role || r.restart_pending;
export const throttled = (r: Replica) =>
  r.resource?.manual ||
  r.resource?.locked ||
  r.resource?.tier_locked ||
  r.resource?.preemptible === false;
export const active = (r: Replica) =>
  r.role === "Decode"
    ? (r.resource?.active_decodes ?? r.active_seqs)
    : r.role === "Prefill"
      ? (r.resource?.active_prefills ?? r.active_seqs)
      : r.active_seqs;
export const limit = (r: Replica) =>
  r.role === "Decode"
    ? (r.decode_batch_limit ?? r.max_seqs)
    : r.role === "Prefill"
      ? (r.resource?.limits?.prefill ?? r.max_seqs)
      : r.max_seqs;
export const expanded = (r: Replica) =>
  r.role === "Decode" &&
  r.resource?.normal_decode_limit != null &&
  limit(r) > r.resource.normal_decode_limit;
export const serving = (n: Machine, r: Replica) =>
  admitting(n) &&
  !trouble(r) &&
  limit(r) > 0 &&
  (r.role !== "Prefill" || r.resource?.limits?.prefill_pages !== 0);
export const placement = (c: Cluster, r: Replica) =>
  c.fleet?.placements?.find((x) => x.replica === r.replica_id);
export function workspace(c: Cluster, n: Machine, r: Replica) {
  const managed = n.runtime_resources?.find(
    (x) => x.Managed?.replica === r.replica_id,
  )?.Managed;
  return (placement(c, r)?.workspace ?? managed?.workspace) as
    number | undefined;
}
export function tierName(t: Pool["tier"]) {
  if (typeof t === "string")
    return (
      (
        {
          GpuWorkspace: "GPU",
          HostLocal: "Host local",
          HostPool: "Host pool",
        } as Record<string, string>
      )[t] ?? t
    );
  if (t && "Storage" in t)
    return "Storage " + (t.Storage as { priority: number }).priority;
  return "Unknown";
}
export function sortTier(t: Pool["tier"]) {
  if (t === "GpuWorkspace") return 0;
  if (t === "HostLocal") return 1;
  if (t === "HostPool") return 2;
  return (
    3 +
    Number((t as { Storage?: { priority: number } })?.Storage?.priority ?? 0)
  );
}
export function layers(c: Cluster) {
  const groups = new Map<string, Pool[]>();
  for (const p of [...(c.cache_pools ?? [])].sort(
    (a, b) => sortTier(a.tier) - sortTier(b.tier) || a.pool - b.pool,
  )) {
    const name = tierName(p.tier);
    const items = groups.get(name) ?? [];
    items.push(p);
    groups.set(name, items);
  }
  return [...groups].map(([name, pools]) => ({
    name,
    pools,
    members: new Set(pools.flatMap((p) => p.members)),
    kinds: new Set(pools.flatMap((p) => p.occupancy.map((o) => o.kind))),
  }));
}
// Byte totals are only defined for known geometry. Shared pools contribute
// once per physical region. Staging and frontier arenas have independent budgets.
export function capacity(regions: Region[]) {
  if (!regions.length) return null;
  let total = 0,
    used = 0,
    unknown = false;
  for (const r of regions) {
    if (r.arena_capacity_bytes != null) {
      total += r.arena_capacity_bytes;
      if (r.arena_reserved_bytes == null) unknown = true;
      else used += r.arena_reserved_bytes;
    } else {
      if (!r.slot_bytes) return null;
      total += r.slots * r.slot_bytes;
      if (!r.shares.length || r.shares.some((s) => s.used == null))
        unknown = true;
      else used += sum(r.shares, (s) => s.used ?? 0) * r.slot_bytes;
    }
  }
  return { total, used: unknown ? null : used };
}
export function poolRegions(c: Cluster, pools: Pool[], node?: number) {
  const ids = new Set(pools.map((p) => p.pool));
  return (c.fleet?.regions ?? []).filter(
    (r) =>
      (node == null || r.node === node) &&
      r.shares.some((s) => ids.has(s.pool)),
  );
}
export function busiest(pools: Pool[]) {
  return pools
    .flatMap((p) => p.occupancy)
    .filter((o) => o.quota > 0)
    .sort((a, b) => b.used / b.quota - a.used / a.quota)[0];
}

export function estimatedSize(pools: Pool[]) {
  return pools.length && pools.every((p) => p.estimated_payload_bytes != null)
    ? sum(pools, (p) => p.estimated_payload_bytes!)
    : null;
}
