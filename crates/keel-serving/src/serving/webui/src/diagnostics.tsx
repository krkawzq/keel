import { memo, useMemo, useState } from "react";
import { useSnapshot, type Entry, type Records, type Telemetry } from "./api";
import {
  Panel,
  Grid,
  Empty,
  Stats,
  RingGauge,
  Loading,
  Notice,
  Description,
  Pill,
} from "./components";
import { num, show, time, stamp, micros, pct, bytes, sum } from "./format";
import { Trace } from "./requests";
import { TimeSeriesChart } from "./chart";

type Bucket = Record<string, number>;
type Series = { points: Bucket[]; now_us: number; instance: string };
type Report = {
  group_overflow?: boolean;
  oldest_us: number;
  total: Bucket;
  unaligned: Record<string, number>;
  groups: {
    tier: string;
    surface: string;
    parser_code: string;
    frontier_source: string;
    output_length: string;
    stats: Bucket;
  }[];
};

const charts = [
  ["Traffic", "started", "Requests started / min", "var(--blue)"],
  ["Failures", "failed", "Failed requests / min", "var(--bad)"],
  [
    "P95 bound",
    "ttft_p95_upper_us",
    "TTFT P95 upper bound · ms",
    "var(--accent)",
  ],
  ["TTFT", "max_ttft_us", "Slowest first output · ms", "var(--orange)"],
  [
    "Output tail",
    "max_tail_us",
    "Longest silence at completion · ms",
    "var(--violet)",
  ],
  [
    "Generated",
    "generated_tokens",
    "Execution tokens at termination / min",
    "var(--teal)",
  ],
  ["Retries", "retries", "Retry requests / min", "var(--blue)"],
  ["Stalls", "stalls", "Stall incidents / min", "var(--bad)"],
] as const;

export const Trends = memo(function Trends() {
  const q = useSnapshot<Series | null>("series", true, true);
  const [window, setWindow] = useState(60);
  const [chart, setChart] = useState(0);
  const [, key, title, color] = charts[chart];

  const { rows, points, changes, totals } = useMemo(() => {
    const raw = (q.data?.points ?? []).filter(
      (p) => p.timestamp_us >= (q.data?.now_us ?? 0) - window * 60e6,
    );
    const divisor = key.endsWith("_us") ? 1000 : 1;
    const pts = raw.flatMap((r, i) => {
      const point = {
        at: r.timestamp_us / 1000,
        value: r[key] == null ? null : r[key] / divisor,
      };
      return i && r.timestamp_us - raw[i - 1].timestamp_us > 60e6
        ? [{ at: point.at - 60000, value: null }, point]
        : [point];
    });
    const rev = raw
      .filter((p) => p.revision > 0)
      .map((p) => ({
        at: p.timestamp_us / 1000,
        label: "r" + p.revision,
        color: "var(--orange)",
      }));
    const t = (field: string) => sum(raw, (r) => r[field]);
    return {
      rows: raw,
      points: pts,
      changes: rev,
      totals: {
        started: t("started"),
        failed: t("failed"),
        after_200: t("after_200"),
        measured: t("measured"),
        streams: t("streams"),
        retries: t("retries"),
        discarded_tokens: t("discarded_tokens"),
      },
    };
  }, [q.data, window, key]);

  const series = useMemo(
    () => [{ key: "value", name: title, color }],
    [title, color],
  );

  return (
    <>
      <Panel
        title="Master history"
        tools={
          <div className="tabs">
            {[15, 60, 360, 1440].map((w) => (
              <button
                type="button"
                key={w}
                aria-pressed={w === window}
                onClick={() => setWindow(w)}
              >
                {w < 60 ? w + " min" : w / 60 + " h"}
              </button>
            ))}
          </div>
        }
        note="One-minute buckets retained on the master. Gaps indicate missing observations. Edge buckets can be partial."
      >
        <Loading query={q} />
        {rows.length ? (
          <>
            <Stats
              items={[
                [
                  "Started",
                  num(totals.started),
                  rows.length +
                    (rows.length === 1
                      ? " observed minute"
                      : " observed minutes"),
                ],
                [
                  "Failed",
                  num(totals.failed),
                  num(totals.after_200) + " after HTTP 200",
                ],
                [
                  "TPS coverage",
                  pct(totals.measured, totals.streams),
                  num(totals.measured) +
                    " of " +
                    num(totals.streams) +
                    " successful streams",
                  <RingGauge
                    value={totals.measured}
                    max={totals.streams}
                    size={38}
                    tone="teal"
                  />,
                ],
                [
                  "Retries",
                  num(totals.retries),
                  num(totals.discarded_tokens) + " discarded tokens",
                ],
              ]}
            />
            <div className="diagnostic-tabs">
              {charts.map(([label], i) => (
                <button
                  type="button"
                  key={label}
                  aria-pressed={chart === i}
                  onClick={() => setChart(i)}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="diagnostic-heading">
              <b>{title}</b>
              <a href="#investigate?view=runtime/changes">
                {changes.length} {changes.length === 1 ? "minute" : "minutes"}{" "}
                with config changes →
              </a>
            </div>
            <div className="diagnostic-chart">
              <TimeSeriesChart
                data={points}
                series={series}
                xFormatter={time}
                yFormatter={num}
                tooltipLabelFormatter={stamp}
                tooltipValueFormatter={(v) => num(v)}
                markers={changes}
                yAxisWidth={64}
                ariaLabel={"Master history · " + title}
              />
            </div>
          </>
        ) : (
          q.data !== undefined && (
            <Empty>No recorded minutes available on this master.</Empty>
          )
        )}
      </Panel>
      <Breakdown cache={false} />
    </>
  );
});

export const Breakdown = memo(function Breakdown({
  cache,
}: {
  cache: boolean;
}) {
  const [minutes, select] = useState(15);
  const [tier, setTier] = useState("");
  const [tierDraft, setTierDraft] = useState("");
  const cutoff = Math.floor(Date.now() / 60000 - minutes) * 60000000;
  const endpoint = cache ? "cache/stats" : "requests/stats";
  const q = useSnapshot<Report | null>(
    endpoint +
      "?since_us=" +
      cutoff +
      (tier ? "&tier=" + encodeURIComponent(tier) : ""),
    true,
    true,
    endpoint + "?",
  );
  const d = q.data;
  const t = d?.total;
  const gridRows = useMemo(
    () => (d?.groups ?? []).map(({ stats, ...g }) => ({ ...g, ...stats })),
    [d?.groups],
  );
  return (
    <Panel
      title={cache ? "Cache effectiveness" : "Request quality"}
      note={
        "Retained HTTP summaries · earliest match " +
        stamp(Number(d?.oldest_us) / 1000)
      }
      tools={
        <div className="diagnostic-tabs">
          <select
            aria-label="Summary window"
            value={minutes}
            onChange={(e) => select(Number(e.target.value))}
          >
            {[5, 15, 30, 60].map((m) => (
              <option value={m} key={m}>
                {m} min
              </option>
            ))}
          </select>
          <input
            aria-label="Filter summary tier"
            maxLength={128}
            placeholder="Tier · Enter to apply"
            value={tierDraft}
            onChange={(e) => {
              setTierDraft(e.target.value);
              if (!e.target.value.trim() && tier) setTier("");
            }}
            onBlur={() => {
              const trimmed = tierDraft.trim();
              if (trimmed !== tier) setTier(trimmed);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") setTier(e.currentTarget.value.trim());
            }}
          />
        </div>
      }
    >
      <Loading query={q} />
      {d === null && <Empty>Summary reports unavailable on this master.</Empty>}
      {d && t && (
        <>
          <Stats
            items={
              cache
                ? [
                    [
                      "Physical reuse",
                      pct(t.physical_hit_tokens, t.prompt_tokens),
                      num(t.physical_hit_tokens) + " hit tokens",
                      <RingGauge
                        value={t.physical_hit_tokens}
                        max={t.prompt_tokens}
                        size={36}
                        tone="blue"
                      />,
                    ],
                    [
                      "Frontier reads",
                      num(t.frontier_reads),
                      "Selected for restore",
                    ],
                    [
                      "Frontier hits",
                      num(t.frontier_hits),
                      pct(t.frontier_hits, t.frontier_reads) + " of selected",
                      <RingGauge
                        value={t.frontier_hits}
                        max={t.frontier_reads}
                        size={36}
                        tone="teal"
                      />,
                    ],
                    ["Payload", bytes(t.frontier_bytes), "Frontier receipts"],
                  ]
                : [
                    [
                      "Parse rejections",
                      num(t.parse_rejections),
                      "Includes repeated attempts",
                    ],
                    [
                      "Recovered",
                      num(t.recovered),
                      pct(t.recovered, t.retry_requests) +
                        " of retried requests",
                      <RingGauge
                        value={t.recovered}
                        max={t.retry_requests}
                        size={36}
                      />,
                    ],
                    [
                      "TPS coverage",
                      pct(t.measured, t.streams),
                      num(t.measured) + " of " + num(t.streams) + " streams",
                      <RingGauge
                        value={t.measured}
                        max={t.streams}
                        size={36}
                        tone="teal"
                      />,
                    ],
                    [
                      "Rejected",
                      num(t.rejected),
                      num(t.cancelled) +
                        " cancelled · " +
                        num(t.abandoned) +
                        " abandoned",
                    ],
                  ]
            }
          />
          {d.group_overflow && (
            <Notice>Additional cohorts are combined in the other row.</Notice>
          )}
          {!cache && (
            <div className="diagnostic-tabs">
              {Object.entries(d.unaligned).map(([reason, n]) => (
                <Pill key={reason}>{reason + " · " + num(n)}</Pill>
              ))}
            </div>
          )}
          <Grid<Record<string, unknown>>
            rows={gridRows}
            updating={q.isPlaceholderData}
            cols={[
              ["Tier", "tier"],
              ["API", "surface"],
              ["Output tokens", "output_length"],
              ["Parser", "parser_code"],
              ["Frontier", "frontier_source"],
              ["Completed", "completed"],
              ["Failed", "failed"],
              ["Retried", "retry_requests"],
              ["Recovered", "recovered"],
              [
                "TPS coverage",
                "measured",
                (r) => pct(Number(r.measured), Number(r.streams)),
              ],
              [
                "Physical reuse",
                "physical_hit_tokens",
                (r) =>
                  pct(Number(r.physical_hit_tokens), Number(r.prompt_tokens)),
              ],
              ["Max TTFT", "max_ttft_us", (r) => micros(r.max_ttft_us)],
              ["Transfer time", "transfer_us", (r) => micros(r.transfer_us)],
              [
                "Transfer bytes",
                "transfer_bytes",
                (r) => bytes(r.transfer_bytes),
              ],
              [
                "Mean engine TPOT",
                "tpot_samples",
                (r) =>
                  r.tpot_samples
                    ? micros(Number(r.tpot_sum_us) / Number(r.tpot_samples))
                    : "—",
              ],
              [
                "Prefill MAE",
                "prediction_samples",
                (r) =>
                  r.prediction_samples
                    ? micros(
                        Number(r.prefill_absolute_error_us) /
                          Number(r.prediction_samples),
                      )
                    : "—",
              ],
              ["Predictions", "prediction_samples"],
              ["Model", "model"],
              ["Decode node", "decode_node"],
              ["Revision", "revision"],
            ]}
          />
        </>
      )}
    </Panel>
  );
});

const journals = [
  ["incidents/groups", "Incidents by request"],
  ["scheduler/decisions", "Scheduling decisions"],
  ["scheduler/rebalances", "Rebalances"],
  ["transfers", "KV transfers"],
  ["engines/steps", "Engine steps"],
  ["runtime/changes", "Configuration changes"],
] as const;

export const Investigate = memo(function Investigate({
  hash,
}: {
  hash: string;
}) {
  const view = new URLSearchParams(hash.split("?")[1]).get("view");
  const [path, title] = journals.find(([k]) => k === view) ?? journals[0];
  const [selection, set] = useState<Entry>();
  const [cursors, page] = useState<string[]>([]);
  const q = useSnapshot<Records | null>(
    path +
      "?limit=200" +
      (cursors.length ? "&cursor=" + encodeURIComponent(cursors.at(-1)!) : ""),
    true,
    true,
    path + "?",
  );
  const next = q.data?.next_cursor;
  return (
    <Panel
      title={title}
      note="Retained events on this master. Select a request to inspect its timeline. Candidate and step detail is sampled."
    >
      <div className="diagnostic-tabs">
        {journals.map(([k, v]) => (
          <a
            key={k}
            aria-current={k === path ? "page" : undefined}
            href={"#investigate?view=" + k}
          >
            {v}
          </a>
        ))}
      </div>
      <Loading query={q} />
      {q.data === null && <Empty>Journal unavailable on this master.</Empty>}
      {q.data && (
        <Grid
          rows={q.data.records}
          open={set}
          updating={q.isPlaceholderData}
          cols={[
            [
              "Time",
              "timestamp_us",
              (r) => {
                const text = stamp(r.timestamp_us / 1000);
                const idx = text.lastIndexOf(", ");
                return idx > 0 ? (
                  <>
                    <span className="nowrap">{text.slice(0, idx + 1)}</span>{" "}
                    <span className="nowrap">{text.slice(idx + 2)}</span>
                  </>
                ) : (
                  <span className="nowrap">{text}</span>
                );
              },
            ],
            ["Event", "event"],
            ["Source", "source"],
            ["Request", "request_id", (r) => r.request_id.slice(0, 10) || "—"],
            ["Stage", (r) => r.fields.stage ?? r.fields.kind ?? r.fields.mode],
            ["Replica", (r) => r.fields.replica],
            ["Tier", (r) => r.fields.tier],
            [
              "Reason",
              (r) =>
                r.fields.parser_code ??
                r.fields.reason ??
                r.fields.blocked_reason ??
                r.fields.error_code ??
                r.fields.field,
            ],
            [
              "Duration",
              (r) => r.fields.duration_us,
              (r) => micros(r.fields.duration_us),
            ],
            ["Events", (r) => r.fields.event_count],
            ["Revision", (r) => r.fields.revision],
            ["Before", (r) => r.fields.before ?? r.fields.from_tier],
            ["After", (r) => r.fields.after],
            ["Bytes", (r) => r.fields.bytes],
          ]}
        />
      )}
      <div className="diagnostic-tabs">
        {cursors.length > 0 && (
          <button type="button" onClick={() => page(cursors.slice(0, -1))}>
            Newer
          </button>
        )}
        {next && (
          <button type="button" onClick={() => page([...cursors, next])}>
            Older
          </button>
        )}
      </div>
      {selection && (
        <Trace row={selection} source="memory" close={() => set(undefined)} />
      )}
    </Panel>
  );
});

export const Health = memo(function Health() {
  const q = useSnapshot<Telemetry | null>("observability", true, true);
  const metrics = useSnapshot<string | null>("metrics", true, true);
  const d = q.data;
  const loss = d?.loss as Bucket | undefined;
  const rows = useMemo(
    () =>
      Object.entries((d?.retention ?? {}) as Record<string, Bucket>)
        .filter(([, v]) => typeof v === "object")
        .map(([name, v]) => ({ name, ...v })),
    [d?.retention],
  );
  const samples = useMemo(
    () =>
      (metrics.data ?? "").split("\n").flatMap((line) => {
        const match = line.match(
          /^keel_(observability|telemetry|history|otlp)_([\w]+)(?:\{([^}]*)\})?\s+([\d.e+-]+)$/,
        );
        return match
          ? [
              {
                stage: match[1],
                metric: match[2],
                source: match[3] ?? "master",
                value: Number(match[4]),
              },
            ]
          : [];
      }),
    [metrics.data],
  );
  return (
    <>
      <Loading query={q} />
      {d && (
        <>
          <Stats
            items={[
              ["Recorder drops", num(d.dropped), "Before indexing"],
              [
                "Output drops",
                num(d.output_dropped),
                stamp(Number(loss?.last_output_drop_us) / 1000),
              ],
              [
                "Terminal losses",
                num(loss?.terminals),
                "File and console queue",
              ],
              [
                "Writer errors",
                num(d.writer_errors),
                bytes(d.output_queue_bytes) + " queued",
              ],
            ]}
          />
          {!!(d.dropped || d.output_dropped || d.writer_errors) && (
            <Notice>
              Lifetime loss counters are nonzero. Check recent increments before
              treating this as a current fault.
            </Notice>
          )}
          <Panel
            title="Retention"
            note={
              "Active snapshot evictions " +
              num(d.evicted) +
              " · Journal evictions " +
              show((d.retention as Bucket)?.journal_evicted)
            }
          >
            <Grid<Record<string, unknown>>
              rows={rows}
              search={false}
              cols={[
                ["Store", "name"],
                ["Records", "records"],
                [
                  "Oldest receipt",
                  "oldest_us",
                  (r) => stamp(Number(r.oldest_us) / 1000),
                ],
                ["Budget used", "bytes", (r) => bytes(r.bytes)],
                ["Evictions", "evicted"],
              ]}
            />
          </Panel>
          <Panel
            title="Output pipeline"
            note="Cumulative times in microseconds. File time includes serialization."
          >
            <Description data={loss ?? {}} />
          </Panel>
        </>
      )}
      <Panel
        title="Exporters and peers"
        note="Reported by each process. Disabled or unavailable exporters may be absent."
      >
        <Loading query={metrics} />
        <Grid
          rows={samples}
          attention={(r) =>
            /dropped|errors|rejected|unconfirmed/.test(r.metric) && r.value > 0
          }
          cols={[
            ["Stage", "stage"],
            ["Source", "source"],
            ["Metric", "metric"],
            ["Value", "value"],
          ]}
        />
      </Panel>
    </>
  );
});
