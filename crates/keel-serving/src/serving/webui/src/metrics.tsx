import { memo, useMemo, useState } from "react";
import { useSnapshot, type Telemetry } from "./api";
import { Description, Empty, Grid, Loading, Panel } from "./components";

function parse(input: string) {
  const rows = [];
  for (const line of input.split("\n")) {
    const lineData = line.match(
      /^([\w:]+)(?:\{(.*)\})?\s+([^\s]+)(?:\s+\d+)?$/,
    );
    if (!lineData) continue;
    const [, name, labels, value] = lineData;
    const source = labels?.match(/(?:^|,)source="((?:[^"\\]|\\.)*)"/)?.[1];
    rows.push({ name, source, labels, value });
  }
  return rows;
}

const metricGroups = [
  "runtime",
  "link",
  "transport",
  "kv",
  "engine",
  "router",
  "http",
  "observability",
] as const;

export const Metrics = memo(function Metrics() {
  const q = useSnapshot<string | null>("metrics", true, true);
  const status = useSnapshot<Telemetry | null>("observability", true, true);
  const [group, setGroup] = useState("");
  const parsed = useMemo(() => parse(q.data ?? ""), [q.data]);
  const counts = useMemo(() => {
    const map = new Map<string, number>();
    for (const g of metricGroups) {
      map.set(g, parsed.filter((s) => s.name.includes(g)).length);
    }
    return map;
  }, [parsed]);
  const series = useMemo(
    () => (group ? parsed.filter((s) => s.name.includes(group)) : parsed),
    [parsed, group],
  );
  return (
    <>
      <Panel
        title="Process metrics"
        note="Current Prometheus samples exposed by the master."
        tools={
          <select
            aria-label="Metric group"
            value={group}
            onChange={(e) => setGroup(e.target.value)}
          >
            <option value="">
              All series{parsed.length ? ` (${parsed.length})` : ""}
            </option>
            {metricGroups.map((g) => {
              const n = counts.get(g) ?? 0;
              return (
                <option key={g} value={g}>
                  {g} ({n})
                </option>
              );
            })}
          </select>
        }
      >
        <Loading query={q} />
        {q.data === null ? (
          <Empty>Metric samples are unavailable on this listener.</Empty>
        ) : (
          q.data !== undefined && (
            <Grid
              rows={series}
              cols={[
                ["Metric", "name"],
                ["Source", "source"],
                ["Labels", "labels"],
                ["Value", (r) => Number(r.value), (r) => r.value],
              ]}
            />
          )
        )}
      </Panel>
      <Panel title="Telemetry health">
        <Loading query={status} />
        {status.data ? (
          <Description data={status.data} />
        ) : (
          status.data === null && <Empty>Diagnostics unavailable.</Empty>
        )}
      </Panel>
    </>
  );
});
