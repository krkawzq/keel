import type { Pool } from "./api";
import { num, pct } from "./format";
import { Meter } from "./inventory";

export function percentage(used: number, total: number) {
  if (!(total > 0)) return "—";
  if (used > 0 && used / total < 0.00005) return "<0.01%";
  if (used < total && used / total >= 0.99995) return ">99.99%";
  return pct(used, total);
}

export function Share({
  used,
  total,
  label,
  kind,
}: {
  used: number;
  total: number;
  label: string;
  kind?: number;
}) {
  const title = label + " · " + num(used) + " / " + num(total);
  return (
    <div
      className={"share" + (total > 0 && used >= total ? " at-limit" : "")}
      title={title}
    >
      {kind != null && <span>K{kind}</span>}
      {total > 0 ? <Meter label={label} used={used} total={total} /> : <i />}
      <b aria-label={title}>{percentage(used, total)}</b>
    </div>
  );
}

export function Slots({ pool }: { pool: Pool }) {
  return (
    <div className="kind-shares">
      {pool.occupancy.map((k) => (
        <Share
          key={k.kind}
          kind={k.kind}
          label={"K" + k.kind + " slots"}
          used={k.used}
          total={k.quota}
        />
      ))}
    </div>
  );
}
export function peakRatio(pool?: Pool) {
  let peak: number | undefined;
  for (const k of pool?.occupancy ?? []) {
    if (k.quota > 0) peak = Math.max(peak ?? 0, k.used / k.quota);
  }
  return peak;
}
