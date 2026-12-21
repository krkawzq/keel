import { requestPreset } from "./routes";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  AlertTriangle,
  Check,
  ChevronsDownUp,
  ChevronsUpDown,
  Copy,
  ChevronRight,
  Search,
  SlidersHorizontal,
} from "lucide-react";
import { type Entry, type Records, type Telemetry, useSnapshot } from "./api";
import {
  CopyInline,
  Description,
  Drawer,
  Grid,
  Loading,
  Notice,
  Panel,
  Pill,
  StackedBar,
  Stats,
  Empty,
} from "./components";
import { micros, num, pct, show, stamp, whole } from "./format";

type Collection = "requests" | "logs" | "incidents";
export const idPattern = /^[0-9a-f]{32}$/i;
const level = (r: Entry) => <Pill>{r.level}</Pill>;
const line = (r: Entry) => (
  <>
    <b>{r.event}</b>
    <small>{show(r.fields.error_code ?? r.fields.stage)}</small>
  </>
);
const shortId = (r: Entry) =>
  r.request_id ? (
    <span className="id-cell">
      <code title={r.request_id}>{r.request_id.slice(0, 10) + "…"}</code>
      <CopyInline text={r.request_id} label="Copy request ID" />
    </span>
  ) : (
    <code>—</code>
  );
const when = (r: Entry) => stamp(r.timestamp_us / 1000);
const whenCell = (r: Entry) => {
  const text = when(r);
  const idx = text.lastIndexOf(", ");
  return idx > 0 ? (
    <>
      <span className="nowrap">{text.slice(0, idx + 1)}</span>{" "}
      <span className="nowrap">{text.slice(idx + 2)}</span>
    </>
  ) : (
    <span className="nowrap">{text}</span>
  );
};
const modeKey = (v: string) => (v === "history" ? "?source=history&" : "?");

const extraFilterNames = [
  "error_code",
  "parser_code",
  "http_status",
  "surface",
  "replica",
  "prefill_node",
  "decode_node",
  "runtime_revision",
  "min_ttft_us",
  "min_output_gap_us",
  "min_output_tail_us",
  "min_prompt_tokens",
  "retry",
  "frontier_hit",
] as const;

function eventKey(r: Entry) {
  return `${r.instance}\0${r.sequence}\0${r.event}\0${r.timestamp_us}`;
}

// The trace can contain retries and events from clocks on different hosts.
// Draw a duration only when the start, handoff and terminal boundaries are unique.
const TracePhases = memo(function TracePhases({
  records,
}: {
  records: Entry[];
}) {
  const computed = useMemo(() => {
    const events = [
      "request.started",
      "router.dispatched",
      "node.handoff_ready",
    ];
    const cuts = events.map((name) => records.filter((r) => r.event === name));
    cuts.push(
      records.filter((r) =>
        ["request.completed", "request.failed", "request.cancelled"].includes(
          r.event,
        ),
      ),
    );
    if (cuts.some((c) => c.length !== 1)) return null;
    const stamps = cuts.map((c) => c[0].timestamp_us);
    const span = stamps[3] - stamps[0];
    const durations = stamps.slice(1).map((t, i) => t - stamps[i]);
    if (span <= 0 || durations.some((n) => n < 0)) return null;
    return { cuts, span, durations };
  }, [records]);

  const [activePhase, setActivePhase] = useState<number | null>(null);
  if (!computed) return null;
  const { cuts, span, durations } = computed;
  const names = ["Before dispatch", "To handoff", "After handoff"];
  return (
    <div className="phases">
      <div aria-hidden="true">
        {durations.map((n, i) => (
          <i
            key={i}
            className={
              activePhase !== null && activePhase !== i ? "dim" : undefined
            }
            style={{ flex: Math.max(n / span, 0.015) }}
            title={`${names[i]}: ${micros(n)} (${pct(n, span)})`}
            onMouseEnter={() => setActivePhase(i)}
            onMouseLeave={() => setActivePhase(null)}
          />
        ))}
      </div>
      <ul>
        {durations.map((n, i) => (
          <li
            key={i}
            className={activePhase === i ? "active" : undefined}
            title={cuts[i][0].event + " → " + cuts[i + 1][0].event}
            onMouseEnter={() => setActivePhase(i)}
            onMouseLeave={() => setActivePhase(null)}
          >
            <small>
              {names[i]} <span>{pct(n, span)}</span>
            </small>
            <b>{micros(n)}</b>
          </li>
        ))}
      </ul>
    </div>
  );
});

export function Trace({
  row: selection,
  source,
  close,
}: {
  row: Entry | string;
  source: string;
  close: () => void;
}) {
  const id = typeof selection === "string" ? selection : selection.request_id;
  const ok = idPattern.test(id);
  const [pages, move] = useState<string[]>([]);
  const q = useSnapshot<Records>(
    "requests/" +
      encodeURIComponent(id) +
      modeKey(source) +
      "limit=1000" +
      (pages.length ? "&cursor=" + encodeURIComponent(pages.at(-1)!) : ""),
    ok,
    false,
    "trace:" + id + ":" + source,
  );
  const [copied, setCopied] = useState("");
  const copyTimer = useRef<number | undefined>(undefined);
  useEffect(() => {
    return () => {
      if (copyTimer.current !== undefined)
        window.clearTimeout(copyTimer.current);
    };
  }, []);

  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const records = q.data?.records ?? [];
  const row =
    q.data?.active ??
    (typeof selection === "string"
      ? ([...records]
          .reverse()
          .find((r) => r.component === "gateway" && r.fields.outcome != null) ??
        records.at(-1))
      : selection);
  const [term, filterEvents] = useState("");
  const [exceptions, setExceptions] = useState(false);

  const indexed = useMemo(
    () =>
      records.map((r) => ({
        r,
        text: [
          r.component,
          r.source,
          r.event,
          r.fields.error_code,
          r.fields.parser_code,
        ]
          .join(" ")
          .toLowerCase(),
      })),
    [records],
  );

  const normalizedTerm = term.trim().toLowerCase();
  const events = useMemo(() => {
    if (!exceptions && !normalizedTerm) return records;
    const out: Entry[] = [];
    for (const item of indexed) {
      if (exceptions && item.r.level !== "warn" && item.r.level !== "error")
        continue;
      if (normalizedTerm && !item.text.includes(normalizedTerm)) continue;
      out.push(item.r);
    }
    return out;
  }, [records, indexed, exceptions, normalizedTerm]);

  const codes = useMemo(
    () => [
      ...new Set(
        records
          .flatMap((r) => [r.fields.parser_code, r.fields.error_code])
          .filter((v): v is string => typeof v === "string" && !!v),
      ),
    ],
    [records],
  );

  const start = records[0]?.timestamp_us;
  const end = records.at(-1)?.timestamp_us ?? start;
  const width = Math.max(end - start, 1);
  const allExpanded =
    events.length > 0 && events.every((r) => expanded.has(eventKey(r)));

  return (
    <Drawer title={ok ? "Request trace" : "Event detail"} close={close}>
      {ok && (
        <div className="trace-id">
          <code>{id}</code>
          <button
            type="button"
            aria-label="Copy request ID"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(id);
                setCopied("Copied");
              } catch {
                setCopied("Select the ID to copy");
              }
              if (copyTimer.current !== undefined)
                window.clearTimeout(copyTimer.current);
              copyTimer.current = window.setTimeout(() => setCopied(""), 2000);
            }}
          >
            {copied === "Copied" ? <Check /> : <Copy />}
            {copied}
          </button>
        </div>
      )}
      {row && (
        <>
          {" "}
          <div className="stack">
            <Pill>{row.event}</Pill>
            {row.fields.outcome && <Pill>{show(row.fields.outcome)}</Pill>}
            <small>
              {when(row)} · {row.source} · {source}
            </small>
          </div>
          {ok && (
            <div className="trace-summary">
              <div>
                <small>Stage</small>
                <b>{show(row.fields.stage)}</b>
              </div>
              <div>
                <small>HTTP</small>
                <b>{show(row.fields.http_status)}</b>
              </div>
              <div>
                <small>TTFT</small>
                <b>{micros(row.fields.ttft_us)}</b>
              </div>
              <div>
                <small>Duration</small>
                <b>{micros(row.fields.total_us)}</b>
              </div>
              {row.fields.max_output_gap_us != null && (
                <div>
                  <small>Longest gap</small>
                  <b>{micros(row.fields.max_output_gap_us)}</b>
                </div>
              )}
              {row.fields.output_tail_us != null && (
                <div>
                  <small>Output tail</small>
                  <b>{micros(row.fields.output_tail_us)}</b>
                </div>
              )}
              {row.fields.error_code && (
                <strong className="danger">
                  {show(row.fields.error_code)}
                </strong>
              )}
            </div>
          )}
          {row.fields.http_status === 200 &&
            row.fields.outcome === "failed" && (
              <div className="gateway-failure">
                <AlertTriangle />
                The stream failed after HTTP 200. Check the last events for the
                error.
              </div>
            )}
          <details className="raw" open={!ok}>
            <summary>Record fields · {show(row.req_id)}</summary>
            <Description
              data={{
                req_id: row.req_id,
                component: row.component,
                instance: row.instance,
                sequence: row.sequence,
                ...row.fields,
              }}
            />
          </details>
        </>
      )}
      {ok && (
        <>
          <div className="diagnostic-tabs">
            {pages.length > 0 && (
              <button type="button" onClick={() => move(pages.slice(0, -1))}>
                Previous events
              </button>
            )}
            {q.data?.next_cursor && (
              <button
                type="button"
                onClick={() => move([...pages, q.data!.next_cursor!])}
              >
                Next events
              </button>
            )}
          </div>
          <h3>Timeline · {num(records.length)} records</h3>
          <p>
            Wall-clock offsets from the first observed event. Clocks may differ
            across hosts. Sampling and retention can leave gaps.
          </p>
          {q.data?.coverage?.missing_start && (
            <Notice>
              Start unavailable. This timeline may have expired or filtered
              events. Retained incidents and the terminal summary are included
              when available.
            </Notice>
          )}
          {q.data?.coverage && (
            <p>
              Execution evidence{" "}
              {q.data.coverage.has_execution ? "present" : "unavailable"} ·
              Detail sampling {show(q.data.coverage.sampled)}
            </p>
          )}
          <TracePhases records={records} />
          <Progress
            row={
              records.find(
                (r) =>
                  r.event.startsWith("request.") && r.fields.outcome != null,
              ) ?? row
            }
            records={records}
          />
          {codes.length > 0 && (
            <div className="faults">
              {codes.map((code) => (
                <button
                  type="button"
                  key={code}
                  aria-pressed={term === code}
                  onClick={() => {
                    filterEvents(term === code ? "" : code);
                    setExceptions(false);
                  }}
                >
                  {code}
                </button>
              ))}
            </div>
          )}
          <Loading query={q} />
          {q.data?.truncated && (
            <Notice>Partial trace. The query reached its record limit.</Notice>
          )}
          {q.data && !records.length && (
            <Empty>No matching events in {source}.</Empty>
          )}
          {records.length > 0 && (
            <div className="search trace-search">
              <label>
                <Search />
                <input
                  type="search"
                  aria-label="Filter trace"
                  value={term}
                  placeholder="Event, source or component"
                  onChange={(e) => filterEvents(e.target.value)}
                />
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={exceptions}
                  onChange={(e) => setExceptions(e.target.checked)}
                />
                Warnings and errors
              </label>
              <small>{num(events.length)} shown</small>
              {events.length > 1 && (
                <button
                  type="button"
                  className="trace-expand-toggle"
                  onClick={() =>
                    setExpanded(
                      allExpanded ? new Set() : new Set(events.map(eventKey)),
                    )
                  }
                >
                  {allExpanded ? <ChevronsDownUp /> : <ChevronsUpDown />}
                  {allExpanded ? "Collapse all" : "Expand all"}
                </button>
              )}
            </div>
          )}
          {records.length > 0 && events.length === 0 && (
            <Empty>No events match the current filters.</Empty>
          )}
          <ol
            className={"timeline" + (q.isPlaceholderData ? " is-updating" : "")}
          >
            {events.map((r, idx) => {
              const offset = r.timestamp_us - start;
              const prevEvent = idx > 0 ? events[idx - 1] : undefined;
              const stepDelta = prevEvent
                ? Math.max(0, r.timestamp_us - prevEvent.timestamp_us)
                : 0;
              const key = eventKey(r);
              const isOpen = expanded.has(key);
              const duration =
                typeof r.fields.duration_us === "number"
                  ? Math.min(offset, r.fields.duration_us)
                  : 0;
              const lvl =
                r.level === "error"
                  ? "level-error"
                  : r.level === "warn"
                    ? "level-warn"
                    : undefined;
              return (
                <li key={key} className={lvl}>
                  <details
                    open={isOpen}
                    onToggle={(e) => {
                      const open = e.currentTarget.open;
                      setExpanded((prev) => {
                        if (prev.has(key) === open) return prev;
                        const ids = new Set(prev);
                        if (open) ids.add(key);
                        else ids.delete(key);
                        return ids;
                      });
                    }}
                  >
                    <summary>
                      <span className="offset">
                        +{micros(offset)}
                        {stepDelta > 0 && (
                          <small
                            className="step-delta"
                            title="Delta from previous shown event"
                          >
                            Δ{micros(stepDelta)}
                          </small>
                        )}
                      </span>
                      <span>
                        <b>{r.event}</b>
                        <small>
                          {r.source} · {r.component}
                        </small>
                      </span>
                      <Pill>{r.level}</Pill>
                      <span className="track">
                        {duration > 0 && (
                          <b
                            style={{
                              left: (100 * (offset - duration)) / width + "%",
                              width: (100 * duration) / width + "%",
                            }}
                          />
                        )}
                        <i style={{ left: (100 * offset) / width + "%" }} />
                      </span>
                    </summary>
                    {isOpen && (
                      <Description
                        data={{
                          time: when(r),
                          timestamp_us: r.timestamp_us,
                          instance: r.instance,
                          sequence: r.sequence,
                          req_id: r.req_id,
                          ...r.fields,
                        }}
                      />
                    )}
                  </details>
                </li>
              );
            })}
          </ol>
        </>
      )}
    </Drawer>
  );
}

const names = {
  requests: "Requests",
  logs: "System and request logs",
  incidents: "Incidents",
};
const notes = {
  requests: "Inspect gateway outcomes and follow a request across components.",
  logs: "Search structured events from reporting processes.",
  incidents: "Warnings, errors and slow requests retained by the master.",
};

function Explorer({
  view,
  telemetry,
  hash,
}: {
  hash: string;
  view: Collection;
  telemetry: Telemetry;
}) {
  const requests = view === "requests";
  const [preset, setPreset] = useState(() =>
    requestPreset(requests ? hash : ""),
  );
  const [mode, setMode] = useState(preset.mode);
  const since = Number(preset.filter.get("since_us")) / 1000;
  const formatLocalDatetime = (ms: number) =>
    new Date(ms - new Date(ms).getTimezoneOffset() * 60000)
      .toISOString()
      .slice(0, 23);
  const localSince = since ? formatLocalDatetime(since) : "";
  const formRef = useRef<HTMLFormElement>(null);
  const [quickMinutes, setQuickMinutes] = useState<number | null>(null);
  const [selection, setSelection] = useState<Entry>();
  const [filter, setFilter] = useState(preset.filter.toString());
  const [issue, setIssue] = useState("");
  const [cursors, setCursors] = useState<string[]>([]);
  const before = cursors.at(-1);
  const active = mode === "active";
  const history = mode === "history";
  const params = new URLSearchParams(filter);
  if (active) params.set("active", "true");
  if (history) params.set("source", "history");
  if (before) params.set(before.includes(".") ? "cursor" : "before_us", before);
  params.set("limit", "200");
  const q = useSnapshot<Records>(
    view + "?" + params.toString(),
    !history || telemetry.history_enabled,
    false,
    view + ":" + mode,
  );
  const rows = q.data?.records ?? [];
  const time = Date.now() * 1000;
  const threshold = Number(telemetry.stalled_request_ms ?? 30000);
  const stalled = (r: Entry) =>
    Math.max(0, time - Number(r.fields.last_progress_us ?? r.timestamp_us));
  const older = q.data?.next_cursor ?? rows.at(-1)?.timestamp_us?.toString();

  const pageOutcomeMix = useMemo(() => {
    if (!requests || active || !rows.length) return null;
    const counts = {
      success: 0,
      failed: 0,
      cancelled: 0,
      rejected: 0,
      abandoned: 0,
    };
    for (const r of rows) {
      const o = String(r.fields.outcome ?? "");
      if (o in counts) counts[o as keyof typeof counts]++;
    }
    const segs = [
      { label: "Success", value: counts.success, color: "var(--teal)" },
      { label: "Cancelled", value: counts.cancelled, color: "var(--orange)" },
      { label: "Failed", value: counts.failed, color: "var(--bad)" },
      { label: "Rejected", value: counts.rejected, color: "var(--violet)" },
      { label: "Abandoned", value: counts.abandoned, color: "var(--muted)" },
    ];
    return segs.some((s) => s.value > 0) ? segs : null;
  }, [requests, active, rows]);

  const activeExtraCount = useMemo(() => {
    const p = new URLSearchParams(filter);
    return extraFilterNames.filter((k) => p.has(k)).length;
  }, [filter]);

  const change = (v: string) => {
    if (requests && location.hash.includes("?"))
      window.history.replaceState(null, "", "#requests");
    setPreset(requestPreset(""));
    setMode(v);
    setCursors([]);
    setFilter("");
    setIssue("");
    setQuickMinutes(null);
  };

  function applySincePreset(minutes: number) {
    const form = formRef.current;
    if (!form) return;
    const sinceInput = form.elements.namedItem("since_us");
    if (sinceInput instanceof HTMLInputElement) {
      sinceInput.value = formatLocalDatetime(Date.now() - minutes * 60000);
    }
    setQuickMinutes(minutes);
    submit(form);
  }

  function submit(form: HTMLFormElement) {
    const input = new URLSearchParams();
    for (const [k, v] of new FormData(form)) {
      const value = String(v).trim();
      if (!value) continue;
      if (k === "request_id" && !idPattern.test(value)) {
        setIssue("Enter all 32 hexadecimal digits of the Keel request ID.");
        const field = form.elements.namedItem("request_id");
        if (field instanceof HTMLElement) field.focus();
        return;
      }
      if (k === "stall") {
        input.set("stalled_for_us", String(Math.round(Number(value) * 1e6)));
      } else
        input.set(
          k,
          k === "since_us" ? String(Date.parse(value) * 1000) : value,
        );
    }
    setIssue("");
    setFilter(input.toString());
    setCursors([]);
    if (filter === input.toString() && !before) void q.refetch();
  }

  return (
    <>
      <Stats
        items={[
          ["Active requests", num(telemetry.active), "Observed at the master"],
          ["Retained", num(telemetry.retained), "In memory"],
          ["Received", num(telemetry.received), "Telemetry records"],
          [
            "Recorder / output drops",
            <span
              className={
                telemetry.dropped || telemetry.output_dropped ? "danger" : ""
              }
            >
              {num(telemetry.dropped)} / {num(telemetry.output_dropped)}
            </span>,
            telemetry.level +
              " · " +
              num(telemetry.sample_ratio * 100) +
              "% sampled",
          ],
        ]}
      />
      <Panel
        title={names[view]}
        note={notes[view]}
        tools={
          <div className="tabs">
            {requests && (
              <button
                type="button"
                aria-pressed={active}
                onClick={() => {
                  if (!active) change("active");
                }}
              >
                Active
              </button>
            )}
            <button
              type="button"
              aria-pressed={mode === "memory"}
              onClick={() => {
                if (mode !== "memory") change("memory");
              }}
            >
              Recent
            </button>
            <button
              type="button"
              title={
                telemetry.history_enabled
                  ? "Master history"
                  : "History is disabled on this master"
              }
              disabled={!telemetry.history_enabled}
              aria-pressed={history}
              onClick={() => {
                if (!history) change("history");
              }}
            >
              History
            </button>
          </div>
        }
      >
        <form
          ref={formRef}
          key={mode + preset.filter.toString()}
          className="filter"
          onSubmit={(e) => {
            e.preventDefault();
            submit(e.currentTarget);
          }}
          onReset={() => change(mode)}
        >
          <label>
            Request ID
            <input
              name="request_id"
              aria-label="Request ID"
              aria-invalid={issue ? true : undefined}
              placeholder="Keel request ID"
              autoComplete="off"
            />
          </label>
          <label>
            Model
            <input
              name="model"
              aria-label="Model"
              placeholder="Model"
              maxLength={128}
            />
          </label>
          <label>
            Tier
            <input
              defaultValue={preset.filter.get("tier") ?? ""}
              name="tier"
              aria-label="Tier"
              placeholder="Tier"
              maxLength={128}
            />
          </label>
          <label>
            Stage
            <input
              name="stage"
              aria-label="Stage"
              placeholder="Stage"
              maxLength={128}
            />
          </label>
          {active && (
            <>
              <label>
                Node
                <input
                  defaultValue={preset.filter.get("node") ?? ""}
                  name="node"
                  placeholder="Node"
                  aria-label="Node"
                  maxLength={128}
                />
              </label>
              <label>
                Stalled for (seconds)
                <input
                  name="stall"
                  type="number"
                  min="0"
                  max="31536000"
                  step="0.001"
                  placeholder="Stalled for (s)"
                  aria-label="Stalled for (seconds)"
                />
              </label>
            </>
          )}
          {!requests && (
            <>
              <label>
                Component
                <input
                  name="component"
                  aria-label="Component"
                  placeholder="Component"
                  maxLength={128}
                />
              </label>
              <label>
                Event
                <input
                  name="event"
                  aria-label="Event"
                  placeholder="Event"
                  maxLength={128}
                />
              </label>
              <label>
                Level
                <select name="level" aria-label="Level">
                  <option value="">All levels</option>
                  {["trace", "debug", "info", "warn", "error"].map((x) => (
                    <option key={x}>{x}</option>
                  ))}
                </select>
              </label>
            </>
          )}
          {requests && !active && (
            <label>
              Outcome
              <select
                defaultValue={preset.filter.get("outcome") ?? ""}
                name="outcome"
                aria-label="Outcome"
              >
                <option value="">All outcomes</option>
                {[
                  "success",
                  "failed",
                  "cancelled",
                  "rejected",
                  "abandoned",
                ].map((x) => (
                  <option key={x}>{x}</option>
                ))}
              </select>
            </label>
          )}
          <div className="since-field">
            <span className="since-head">
              <label htmlFor="keel-since-input">Since</label>
              <span
                className="since-presets"
                role="group"
                aria-label="Quick time range"
              >
                {[5, 15, 60].map((m) => (
                  <button
                    key={m}
                    type="button"
                    aria-pressed={quickMinutes === m}
                    onClick={() => applySincePreset(m)}
                  >
                    {m < 60 ? m + "m" : "1h"}
                  </button>
                ))}
              </span>
            </span>
            <input
              id="keel-since-input"
              type="datetime-local"
              step="0.001"
              defaultValue={localSince}
              aria-label="Since"
              name="since_us"
              onChange={() => setQuickMinutes(null)}
            />
          </div>
          <details className="extra-filters">
            <summary>
              More filters
              {activeExtraCount > 0 && (
                <span className="filter-badge">{activeExtraCount}</span>
              )}
            </summary>
            <div className="diagnostic-tabs">
              {[
                "error_code",
                "parser_code",
                "http_status",
                "surface",
                "replica",
                "prefill_node",
                "decode_node",
                "runtime_revision",
                "min_ttft_us",
                "min_output_gap_us",
                "min_output_tail_us",
                "min_prompt_tokens",
              ].map((name) => (
                <label key={name}>
                  {name.replaceAll("_", " ")}
                  <input
                    name={name}
                    maxLength={128}
                    placeholder={name.endsWith("_us") ? "µs" : name}
                  />
                </label>
              ))}
              {["retry", "frontier_hit"].map((k) => (
                <label key={k}>
                  {k.replaceAll("_", " ")}
                  <select name={k}>
                    <option value="">Any</option>
                    <option>true</option>
                    <option>false</option>
                  </select>
                </label>
              ))}
            </div>
          </details>
          <button type="submit" className="primary">
            <SlidersHorizontal />
            Filter
          </button>
          <button type="reset">Clear</button>
        </form>
        {issue && <Notice>{issue}</Notice>}
        {history && !telemetry.history_enabled ? (
          <Notice>
            History is disabled. Choose Recent for in-memory records.
          </Notice>
        ) : (
          <>
            <Loading query={q} />
            {q.data && (
              <>
                {pageOutcomeMix && (
                  <div className="panel-strip">
                    <StackedBar
                      segments={pageOutcomeMix}
                      ariaLabel="Loaded request mix"
                    />
                  </div>
                )}
                {requests ? (
                  <Grid
                    key={mode + filter + before}
                    rows={rows}
                    open={setSelection}
                    updating={q.isPlaceholderData}
                    attention={
                      active
                        ? (r) =>
                            r.fields.visible_stalled ||
                            (threshold > 0 && stalled(r) >= threshold * 1000)
                        : (r) =>
                            ["failed", "abandoned", "rejected"].includes(
                              String(r.fields.outcome),
                            )
                    }
                    attentionLabel={
                      active ? "Stalled or silent" : "Unsuccessful"
                    }
                    cols={[
                      [
                        active ? "Started" : "Finished",
                        "timestamp_us",
                        whenCell,
                      ],
                      ["Request ID", "request_id", shortId],
                      [
                        "Model",
                        (r) => r.fields.model,
                        (r) => (
                          <>
                            {show(r.fields.model)}
                            <small>{show(r.fields.tier)}</small>
                          </>
                        ),
                      ],
                      [
                        active ? "Stage" : "Outcome",
                        (r) => r.fields[active ? "stage" : "outcome"],
                        (r) => (
                          <>
                            <Pill>
                              {show(r.fields[active ? "stage" : "outcome"])}
                            </Pill>
                            {!active &&
                              r.fields.outcome === "failed" &&
                              r.fields.http_status === 200 && (
                                <small className="danger">
                                  Stream interrupted
                                </small>
                              )}
                          </>
                        ),
                      ],
                      ...(active
                        ? []
                        : [
                            ["HTTP", (r: Entry) => r.fields.http_status] as [
                              string,
                              (r: Entry) => unknown,
                            ],
                          ]),
                      [
                        "TTFT",
                        (r) => r.fields.ttft_us,
                        (r) => micros(r.fields.ttft_us),
                      ],
                      [
                        "Delivery t/s",
                        (r) => r.fields.delivery_tps,
                        (r) => whole(r.fields.delivery_tps),
                      ],
                      [
                        "Parser",
                        (r) => r.fields.parser_code ?? r.fields.hold_reason,
                      ],
                      ["Retries", (r) => r.fields.retries],
                      ["Engine tokens", (r) => r.fields.generated_tokens],
                      ["Withheld", (r) => r.fields.withheld_tokens],
                      [
                        active ? "Visible silence" : "Output tail",
                        (r) => r.fields.output_tail_us,
                        (r) =>
                          micros(
                            active
                              ? r.fields.last_visible_write_us
                                ? Math.max(
                                    0,
                                    time -
                                      Number(r.fields.last_visible_write_us),
                                  )
                                : null
                              : r.fields.output_tail_us,
                          ),
                      ],
                      [
                        active ? "Age" : "Duration",
                        (r) =>
                          active
                            ? Math.max(0, time - r.timestamp_us)
                            : r.fields.total_us,
                        (r) =>
                          micros(
                            active
                              ? Math.max(0, time - r.timestamp_us)
                              : r.fields.total_us,
                          ),
                      ],
                      [
                        active ? "Since progress" : "Error",
                        (r) => (active ? stalled(r) : r.fields.error_code),
                        (r) =>
                          active
                            ? micros(stalled(r))
                            : show(r.fields.error_code),
                      ],
                    ]}
                  />
                ) : (
                  <Grid
                    key={mode + filter + before}
                    rows={rows}
                    open={setSelection}
                    updating={q.isPlaceholderData}
                    cols={[
                      ["Time", "timestamp_us", whenCell],
                      ["Level", "level", level],
                      ["Source", "source"],
                      ["Component", "component"],
                      ["Event", "event", line],
                      ["Request ID", "request_id", shortId],
                    ]}
                  />
                )}
              </>
            )}
            {(before || q.data?.truncated) && (
              <footer>
                {before && (
                  <button
                    type="button"
                    onClick={() => setCursors((c) => c.slice(0, -1))}
                  >
                    <ArrowLeft /> Newer
                  </button>
                )}
                {q.data?.truncated && (
                  <>
                    {q.data.next_cursor
                      ? "More records available"
                      : "Partial results · Older skips ties at the cutoff"}
                    {older && (
                      <button
                        type="button"
                        onClick={() => setCursors([...cursors, older])}
                      >
                        Older <ChevronRight />
                      </button>
                    )}
                  </>
                )}
              </footer>
            )}
          </>
        )}
      </Panel>
      {selection && (
        <Trace
          row={
            active
              ? (rows.find((r) => r.request_id === selection.request_id) ??
                selection)
              : selection
          }
          source={history ? "history" : "memory"}
          close={() => setSelection(undefined)}
        />
      )}
    </>
  );
}

export const Requests = memo(function Requests({
  view,
  hash,
}: {
  view: Collection;
  hash: string;
}) {
  const q = useSnapshot<Telemetry | null>("observability", true, true);
  return (
    <>
      <Loading query={q} />
      {q.data?.enabled ? (
        <Explorer key={view} view={view} hash={hash} telemetry={q.data} />
      ) : (
        q.data !== undefined && (
          <Empty>
            {q.data === null
              ? "Request diagnostics are unavailable on this listener."
              : "The master has disabled request recording."}
          </Empty>
        )
      )}
    </>
  );
});

const Progress = memo(function Progress({
  row,
  records,
}: {
  row?: Entry;
  records: Entry[];
}) {
  if (!row) return null;
  const f = row.fields;
  const clocks = [
    ["Engine", "last_engine_progress_us"],
    ["Generated", "last_generated_token_us"],
    ["Parser", "last_parser_progress_us"],
    ["Published", "last_publish_us"],
    ["Visible write", "last_visible_write_us"],
    ["Socket", "last_socket_progress_us"],
  ];
  const epochs = useMemo(
    () =>
      records.filter(
        (r) =>
          r.event === "router.dispatched" ||
          r.event === "stream.parse_rejected" ||
          r.event === "stream.retry_requested" ||
          r.event === "engine.retry_accepted",
      ),
    [records],
  );
  const timings = [
    "preprocess_us",
    "vision_us",
    "prefill_queue_us",
    "predicted_prefill_us",
    "prefill_elapsed_us",
    "kv_load_us",
    "prefill_ticket_us",
    "prefill_wait_us",
    "transfer_us",
    "handoff_wall_us",
    "decode_prepare_us",
    "first_sample_us",
    "generation_tpot_us",
    "retry_cost_us",
    "output_tail_us",
  ];
  return (
    <>
      {clocks.some(([, k]) => f[k] != null) && (
        <>
          <h3>Progress clocks</h3>
          <div className="progress-clocks">
            {clocks.map(([label, k]) => (
              <div key={k}>
                <small>{label}</small>
                <b>{stamp(Number(f[k]) / 1000)}</b>
              </div>
            ))}
          </div>
          <div className="drawer-strip">
            <StackedBar
              ariaLabel="Token pipeline progress"
              segments={[
                {
                  label: "Parsed",
                  value: Number(f.parsed_tokens ?? 0),
                  color: "var(--teal)",
                },
                {
                  label: "Withheld",
                  value: Number(f.withheld_tokens ?? 0),
                  color: "var(--orange)",
                },
                {
                  label: "In flight",
                  value: Math.max(
                    0,
                    Number(f.generated_tokens ?? 0) -
                      Number(f.parsed_tokens ?? 0) -
                      Number(f.withheld_tokens ?? 0),
                  ),
                  color: "var(--blue)",
                },
              ]}
            />
          </div>
          <p>
            {num(f.generated_tokens)} generated · {num(f.parsed_tokens)} parsed
            · {num(f.withheld_tokens)} held · {num(f.pending_output_bytes)}{" "}
            bytes pending
          </p>
        </>
      )}
      {timings.some((k) => f[k] != null) && (
        <details open className="raw">
          <summary>
            Measured and predicted stages · intervals may overlap
          </summary>
          <div className="progress-clocks">
            {timings
              .filter((k) => f[k] != null)
              .map((k) => (
                <div key={k}>
                  <small>{k.replace(/_us$/, "").replaceAll("_", " ")}</small>
                  <b>{micros(f[k])}</b>
                </div>
              ))}
          </div>
        </details>
      )}
      {epochs.length > 1 && (
        <details open className="raw">
          <summary>Dispatches and output attempts</summary>
          {epochs.map((r) => (
            <p key={r.instance + "-" + r.sequence}>
              {when(r)} · {r.event} ·{" "}
              {r.fields.attempt != null
                ? "attempt " + r.fields.attempt
                : "epoch " + show(r.fields.output_epoch)}{" "}
              ·{" "}
              {show(
                r.fields.parser_code ??
                  r.fields.replica ??
                  r.fields.discarded_tokens,
              )}
            </p>
          ))}
        </details>
      )}
    </>
  );
});
