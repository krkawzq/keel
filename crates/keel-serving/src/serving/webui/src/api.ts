import type { Fleet, Resources } from "./fleet";
import { createContext, useContext } from "react";
import { useQuery } from "@tanstack/react-query";

export type Scalar = number | string | boolean | null;
export type Snapshot = Record<string, unknown>;
export interface Entry extends Snapshot {
  timestamp_us: number;
  source: string;
  instance: string;
  sequence: number;
  component: string;
  level: string;
  event: string;
  request_id: string;
  req_id: string;
  fields: Record<string, Scalar>;
}
export interface Records {
  records: Entry[];
  active?: Entry;
  next_cursor?: string;
  coverage?: {
    missing_start: boolean;
    has_execution: boolean;
    has_terminal: boolean;
    sampled?: boolean;
  };
  truncated: boolean;
  source: string;
}
export interface Telemetry extends Snapshot {
  enabled: boolean;
  history_enabled: boolean;
  active: number;
  dropped: number;
  received: number;
  retained: number;
  sample_ratio: number;
  level: string;
}
export type ReplicaHealthState =
  | { Online: { epoch: number } }
  | {
      Recovering: {
        epoch: number;
        mode: string;
        attempt: number;
        reason: string;
      };
    }
  | {
      Quarantined: {
        epoch: number;
        reason: string;
        failures_in_window: number;
        hardware_fault: boolean;
      };
    };
export interface Replica extends Snapshot {
  resource?: Resources;
  health_state?: ReplicaHealthState;
  home_tier?: string | null;
  preempted?: boolean;
  decode_batch_limit?: number | null;
  draining_other_tier_seqs?: number;
  decoded_tokens?: number;
  replica_epoch?: number;
  preview_tp?: number;
  replica_id: number;
  tier: string | null;
  role: string;
  healthy: boolean;
  admin_draining: boolean;
  draining: boolean;
  restart_pending: boolean;
  pending_role: string | null;
  model_id: string;
  active_seqs: number;
  reserved_seqs: number;
  max_seqs: number;
  free_kv_slots: number;
  free_handoff_slots: number;
  retained_checkpoints: number;
  arenas: Snapshot[];
  sched: Snapshot;
}
export interface Machine extends Snapshot {
  region_count?: number;
  name: string;
  proc_name?: string;
  node_id: number;
  incarnation: number | string;
  state: {
    blockers: string[];
    health: string;
    connectivity: string;
    admission?: string;
    workload?: string;
    cache?: string;
  };
  replicas: Replica[];
  runtime_resources: Record<string, Snapshot>[];
  lifecycle: string;
  active_requests: number;
  healthy: boolean;
  unfenced_operations: number;
  has_preprocess: boolean;
  preprocess_draining: boolean;
  local?: boolean;
  kv_migration?: { active: boolean; moves_failed: number };
}
export interface Group extends Snapshot {
  model_id: string;
  tier: string;
  window_seconds: number;
  window_prefill_submitted_tokens: number;
  window_finished_tokens: number;
  active_decodes: number;
  decode_capacity: number;
  active_prefills: number;
  prefill_queued: number;
  decode_queued: number;
  oldest_queue_wait_ms: number;
  prefill_timeouts: number;
  decode_timeouts: number;
  prefill_queue_rejected: number;
  degraded_decode_admissions: number;
}
export interface Pool extends Snapshot {
  estimated_payload_bytes?: number;
  next?: number | null;
  pool: number;
  tier: string | Record<string, unknown>;
  members: number[];
  occupancy: {
    kind: number;
    used: number;
    quota: number;
    available: number;
    evacuating: number;
  }[];
  reclaim?: Snapshot;
}
export interface Cluster {
  fleet?: Fleet;
  epoch: string;
  sequence: number;
  nodes: Machine[];
  group_load: Group[];
  active_requests: number;
  prefill_queue_len: number;
  decode_queue_len: number;
  prefill_planning: Snapshot[];
  cache_usage: Snapshot[];
  cache_pools?: Pool[];
  frontier_metrics?: Snapshot;
  history: Snapshot[];
}
export interface Distribution {
  samples: number;
  p05: number | null;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  max: number | null;
}
export interface DeliveryGroup extends Snapshot {
  started: number;
  tier: string | null;
  active: number;
  failed: number;
  cancelled: number;
  recent_streams?: number;
  recent_unaligned?: number;
  recent_short_spans?: number;
  output_tail_us?: Distribution;
  rejected?: number;
  abandoned?: number;
  completed_streams: number;
  completed_buffered: number;
  ttft_us: Distribution;
  max_output_gap_us: Distribution;
  output_tokens_per_second: Distribution;
}
export interface Delivery {
  groups: DeliveryGroup[];
  window_seconds: number;
  max_samples_per_tier: number;
}
export const PollInterval = createContext(5000);

export async function read<T>(
  path: string,
  signal: AbortSignal,
  optional = false,
): Promise<T> {
  const response = await fetch(
    path === "metrics" ? "/metrics" : "/admin/v1/" + path,
    {
      signal: AbortSignal.any([signal, AbortSignal.timeout(9000)]),
      cache: "no-store",
      redirect: "error",
    },
  );
  if (optional && response.status === 404) return null as T;
  if (!response.ok)
    throw new Error(path.split("?")[0] + " · HTTP " + response.status);
  const data = await response.text();
  if (path === "metrics") return data as T;
  // A 64-bit incarnation or ticket must survive JS number conversion.
  try {
    return JSON.parse(
      data,
      (_key: string, v: unknown, ctx?: { source?: string }) =>
        typeof v === "number" && Number.isInteger(v) && !Number.isSafeInteger(v)
          ? (ctx?.source ?? "outside numeric range")
          : v,
    );
  } catch {
    throw new Error("Invalid JSON from " + path.split("?")[0]);
  }
}

export function useSnapshot<T>(
  path: string,
  enabled = true,
  optional = false,
  keepGroup?: string,
) {
  const interval = useContext(PollInterval);
  return useQuery<T>({
    queryKey: [path],
    queryFn: ({ signal }) => read<T>(path, signal, optional),
    enabled,
    meta: keepGroup ? { group: keepGroup } : undefined,
    // Avoid retaining potentially large and sensitive traces after the drawer closes.
    gcTime: path.includes("?") ? 0 : 60000,
    refetchInterval: interval || false,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: !!interval,
    placeholderData: keepGroup
      ? (prev, prevQuery) =>
          prevQuery?.meta?.group === keepGroup ? prev : undefined
      : undefined,
  });
}
