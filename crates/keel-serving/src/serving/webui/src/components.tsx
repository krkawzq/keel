import {
  memo,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  getPaginationRowModel,
  useReactTable,
  type CellContext,
  type ColumnDef,
  type SortingState,
} from "@tanstack/react-table";
import {
  Rows4,
  ArrowUpDown,
  ArrowUp,
  ArrowDown,
  ChevronLeft,
  ChevronRight,
  Search,
  Copy,
  Check,
  Download,
  X,
  AlertCircle,
  Inbox,
} from "lucide-react";
import { num, pct, show, millis, micros, bytes, stamp } from "./format";
import type { Snapshot } from "./api";

type Content = { children: ReactNode };

export function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="notice" role="alert">
      <AlertCircle size={16} />
      {children}
    </div>
  );
}

export const Empty = memo(function Empty({ children }: Content) {
  return (
    <div className="empty">
      <Inbox size={24} />
      {children}
    </div>
  );
});

export function Loading({
  query,
}: {
  query: {
    isPending: boolean;
    error: Error | null;
    data: unknown;
    isPlaceholderData?: boolean;
  };
}) {
  return query.error ? (
    <Notice>
      {query.error.message}
      {query.data != null && " · Showing the last successful snapshot"}
    </Notice>
  ) : query.isPending ? (
    <div className="waiting" role="status">
      <div className="skeleton-stack" aria-hidden="true">
        <span className="skeleton-line wide" />
        <span className="skeleton-line" />
        <span className="skeleton-line short" />
      </div>
      <span>Loading snapshot…</span>
    </div>
  ) : null;
}

export const Pill = memo(function Pill({
  children,
  tone,
}: {
  children: ReactNode;
  tone?: string;
}) {
  const v = String(children);
  const kind =
    tone ??
    (/error|fail|quarantin|timedout|lost|unhealthy|abandoned/i.test(v)
      ? "bad"
      : /suspect|reject|cancel|warn|block|drain|degraded|paused|recover/i.test(
            v,
          )
        ? "warn"
        : /^(ready|active|success|succeeded|healthy|connected|enabled|clear)$/i.test(
              v,
            )
          ? "good"
          : "neutral");
  return <span className={"pill " + kind}>{children}</span>;
});

export function Panel({
  title,
  note,
  tools,
  children,
}: {
  title: string;
  note?: ReactNode;
  tools?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <header className="panel-title">
        <div>
          <h2>{title}</h2>
          {note && <p>{note}</p>}
        </div>
        {tools}
      </header>
      {children}
    </section>
  );
}

export function severityTone(ratio: number, invert = false) {
  if (!Number.isFinite(ratio)) return "neutral";
  if (invert) {
    if (ratio >= 0.999) return "good";
    if (ratio >= 0.5) return "warn";
    return "bad";
  }
  if (ratio >= 0.9) return "bad";
  if (ratio >= 0.75) return "warn";
  return "good";
}

export const RingGauge = memo(function RingGauge({
  value,
  max = 100,
  size = 40,
  stroke = 4,
  tone,
  label,
}: {
  value: number | null | undefined;
  max?: number;
  size?: number;
  stroke?: number;
  tone?: "good" | "warn" | "bad" | "blue" | "violet" | "teal" | "neutral";
  label?: string;
}) {
  const valid = typeof value === "number" && Number.isFinite(value) && max > 0;
  const ratio = valid ? Math.min(1, Math.max(0, value / max)) : 0;
  const r = (size - stroke) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ * (1 - ratio);
  const resolved = tone ?? (valid ? severityTone(ratio, true) : "neutral");
  return (
    <svg
      className={"ring-gauge tone-" + resolved}
      width={size}
      height={size}
      style={{ width: size, height: size }}
      viewBox={`0 0 ${size} ${size}`}
      aria-hidden={label ? undefined : true}
      role={label ? "img" : undefined}
      aria-label={label}
    >
      <circle
        className="ring-track"
        cx={size / 2}
        cy={size / 2}
        r={r}
        strokeWidth={stroke}
      />
      <circle
        className="ring-fill"
        cx={size / 2}
        cy={size / 2}
        r={r}
        strokeWidth={stroke}
        strokeDasharray={circ}
        strokeDashoffset={offset}
        transform={`rotate(-90 ${size / 2} ${size / 2})`}
      />
    </svg>
  );
});

export interface BarSegment {
  label: string;
  value: number;
  color: string;
}

export const StackedBar = memo(function StackedBar({
  segments,
  compact = false,
  ariaLabel = "Breakdown",
}: {
  segments: readonly BarSegment[];
  compact?: boolean;
  ariaLabel?: string;
}) {
  const [hover, setHover] = useState<string | null>(null);
  const total = segments.reduce((acc, s) => acc + Math.max(0, s.value), 0);
  if (!(total > 0)) return null;
  const active = segments.filter((s) => s.value > 0);
  return (
    <div className={"stacked-bar" + (compact ? " compact" : "")}>
      <div className="stacked-track" role="img" aria-label={ariaLabel}>
        {active.map((s) => {
          const share = (100 * s.value) / total;
          const dim = hover !== null && hover !== s.label;
          return (
            <span
              key={s.label}
              className={"stacked-seg" + (dim ? " dim" : "")}
              style={{
                width: Math.max(share, 0.8) + "%",
                background: s.color,
              }}
              title={`${s.label}: ${num(s.value)} (${pct(s.value, total)})`}
              onMouseEnter={() => setHover(s.label)}
              onMouseLeave={() => setHover(null)}
            />
          );
        })}
      </div>
      {!compact && (
        <div className="stacked-legend">
          {active.map((s) => (
            <span
              key={s.label}
              className={hover === s.label ? "active" : ""}
              onMouseEnter={() => setHover(s.label)}
              onMouseLeave={() => setHover(null)}
            >
              <i style={{ background: s.color }} />
              {s.label} <b>{pct(s.value, total)}</b>
              <small>({num(s.value)})</small>
            </span>
          ))}
        </div>
      )}
    </div>
  );
});

export const DeltaBadge = memo(function DeltaBadge({
  current,
  previous,
  invert = false,
}: {
  current?: number | null;
  previous?: number | null;
  invert?: boolean;
}) {
  if (
    typeof current !== "number" ||
    typeof previous !== "number" ||
    !Number.isFinite(current) ||
    !Number.isFinite(previous) ||
    previous === 0
  )
    return null;
  const diff = ((current - previous) / Math.abs(previous)) * 100;
  if (Math.abs(diff) < 0.5) return null;
  const up = diff > 0;
  const tone = up ? (invert ? "bad" : "good") : invert ? "good" : "warn";
  const capped = Math.abs(diff) >= 999 ? ">999%" : num(Math.abs(diff)) + "%";
  return (
    <span
      className={"delta-badge " + tone}
      title={`Change vs previous sample: ${up ? "+" : "−"}${capped}`}
    >
      {up ? "▲" : "▼"} {capped}
    </span>
  );
});

export const CopyInline = memo(function CopyInline({
  text,
  label = "Copy",
}: {
  text: string;
  label?: string;
}) {
  const [done, setDone] = useState(false);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    return () => {
      if (timer.current !== undefined) window.clearTimeout(timer.current);
    };
  }, []);
  return (
    <button
      type="button"
      className={"copy-inline" + (done ? " copied" : "")}
      aria-label={label}
      title={done ? "Copied" : label}
      onClick={async (e) => {
        e.stopPropagation();
        try {
          await navigator.clipboard.writeText(text);
          setDone(true);
          if (timer.current !== undefined) window.clearTimeout(timer.current);
          timer.current = window.setTimeout(() => setDone(false), 1800);
        } catch {
          /* Clipboard unavailable */
        }
      }}
    >
      {done ? <Check /> : <Copy />}
    </button>
  );
});

export const Stats = memo(function Stats({
  items,
}: {
  items: [string, ReactNode, ReactNode, ReactNode?][];
}) {
  return (
    <div className="stats">
      {items.map(([name, value, note, visual]) => (
        <div className="stat" key={name}>
          <span>{name}</span>
          {visual ? (
            <div className="stat-value">
              <strong>{value}</strong>
              {visual}
            </div>
          ) : (
            <strong>{value}</strong>
          )}
          <small>{note}</small>
        </div>
      ))}
    </div>
  );
});

export const Gauge = memo(function Gauge({
  value,
  total,
  invert = false,
  animated = false,
  showPercent = true,
  label,
}: {
  value: number;
  total: number;
  invert?: boolean;
  animated?: boolean;
  showPercent?: boolean;
  label?: string;
}) {
  const safeTotal = total > 0 ? total : 0;
  const ratio =
    safeTotal > 0 ? Math.min(1, Math.max(0, (value || 0) / safeTotal)) : 0;
  const tone = safeTotal > 0 ? severityTone(ratio, invert) : "neutral";
  const percentText = safeTotal > 0 ? pct(value || 0, safeTotal) : "—";
  return (
    <div
      className={"gauge tone-" + tone}
      title={
        (label ? label + " · " : "") +
        num(value) +
        " / " +
        num(total) +
        (safeTotal > 0 ? " (" + percentText + ")" : "")
      }
    >
      <div
        className={"gauge-track" + (animated ? " flow-stripe" : "")}
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={safeTotal || 1}
        aria-valuenow={Math.min(value || 0, safeTotal || 1)}
      >
        <i style={{ transform: `scaleX(${ratio})` }} />
      </div>
      <span className="gauge-nums">
        {num(value)} / {num(total)}
      </span>
      {showPercent && safeTotal > 0 && (
        <b className="gauge-pct">{percentText}</b>
      )}
    </div>
  );
});

export function Description({ data }: { data: Snapshot }) {
  const [field, setField] = useState("");
  const deferredField = useDeferredValue(field);
  const [feedback, report] = useState("");
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    return () => {
      if (timer.current !== undefined) window.clearTimeout(timer.current);
    };
  }, []);

  const keysCount = Object.keys(data).length;
  const normalized = deferredField.trim().toLowerCase();
  const normalizedKey = normalized.replaceAll(" ", "_");
  const entries = useMemo(
    () =>
      normalized
        ? Object.entries(data).filter(
            ([k, v]) =>
              k.toLowerCase().includes(normalizedKey) ||
              (v != null &&
                typeof v !== "object" &&
                String(v).toLowerCase().includes(normalized)),
          )
        : Object.entries(data),
    [data, normalized, normalizedKey],
  );

  return (
    <>
      {keysCount > 8 && (
        <div className="search field-search">
          <label>
            <Search />
            <input
              aria-label="Find field"
              type="search"
              placeholder="Find field"
              value={field}
              onChange={(e) => setField(e.target.value)}
            />
          </label>
          <button
            type="button"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(
                  JSON.stringify(data, null, 2),
                );
                report("Copied");
              } catch {
                report("Copy unavailable");
              }
              if (timer.current !== undefined)
                window.clearTimeout(timer.current);
              timer.current = window.setTimeout(() => report(""), 2000);
            }}
          >
            {feedback === "Copied" ? <Check /> : <Copy />}
            {feedback || "Copy JSON"}
          </button>
        </div>
      )}
      {!entries.length && (
        <Empty>
          No matching fields
          {field && (
            <button
              type="button"
              className="empty-reset"
              onClick={() => setField("")}
            >
              Clear search
            </button>
          )}
        </Empty>
      )}
      <dl>
        {entries.map(([key, v]) => (
          <div key={key}>
            <dt>{key.replaceAll("_", " ")}</dt>
            <dd>
              {v && typeof v === "object" ? (
                <details>
                  <summary>
                    {Array.isArray(v) ? v.length + " entries" : "Details"}
                  </summary>
                  <pre>{JSON.stringify(v, null, 2)}</pre>
                </details>
              ) : (
                show(v)
              )}
            </dd>
          </div>
        ))}
      </dl>
    </>
  );
}

export function Drawer({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          e.preventDefault();
          close();
        }
      }}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="drawer">
        <header>
          <h2>{title}</h2>
          <button type="button" aria-label="Close details" onClick={close}>
            <X />
          </button>
        </header>
        {children}
      </div>
    </dialog>
  );
}

type Column<T> = [
  string,
  string | ((row: T) => unknown),
  ((row: T) => ReactNode)?,
];

function cell(field: string, value: unknown) {
  if (field.endsWith("_bytes")) return bytes(value);
  if (field.endsWith("_us")) return micros(value);
  if (field.endsWith("_ms"))
    return /^(created|deadline|timestamp|retired_at)_ms$/.test(field)
      ? stamp(value)
      : millis(value);
  return num(value);
}

const searchIndexCache = new WeakMap<object, string>();
function searchableText(row: Snapshot): string {
  let cached = searchIndexCache.get(row);
  if (cached === undefined) {
    cached = JSON.stringify(row).toLowerCase();
    searchIndexCache.set(row, cached);
  }
  return cached;
}

function csvCell(value: unknown) {
  const text =
    value == null
      ? ""
      : typeof value === "object"
        ? JSON.stringify(value)
        : String(value);
  return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}

function downloadCsv<T extends Snapshot>(rows: T[], cols: Column<T>[]) {
  const header = cols.map(([label]) => csvCell(label)).join(",");
  const lines = rows.map((row) =>
    cols
      .map(([, key]) => csvCell(typeof key === "string" ? row[key] : key(row)))
      .join(","),
  );
  const blob = new Blob([[header, ...lines].join("\r\n")], {
    type: "text/csv;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "keel-snapshot.csv";
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function Grid<T extends Snapshot>({
  rows,
  cols,
  open,
  empty = "No matching records",
  search = true,
  attention,
  attentionLabel = "Needs attention",
  updating = false,
}: {
  attentionLabel?: string;
  rows: T[];
  cols: Column<T>[];
  open?: (row: T) => void;
  empty?: string;
  search?: boolean;
  attention?: (row: T) => unknown;
  updating?: boolean;
}) {
  const [query, setQuery] = useState("");
  const deferredQuery = useDeferredValue(query);
  const [only, setOnly] = useState(false);
  const [detail, setDetail] = useState<T>();
  const [sorting, setSorting] = useState<SortingState>([]);
  const viewport = useRef<HTMLDivElement>(null);
  const [dense, setDense] = useState(false);
  const [pagination, setPage] = useState({ pageIndex: 0, pageSize: 50 });

  const activeQuery = rows.length > 200 ? deferredQuery : query;
  const filter = activeQuery.trim().toLowerCase();
  const attentionRef = useRef(attention);
  attentionRef.current = attention;

  const data = useMemo(() => {
    if (!only && !filter) return rows;
    const check = attentionRef.current;
    return rows.filter(
      (row) =>
        (!only || check?.(row)) &&
        (!filter || searchableText(row).includes(filter)),
    );
  }, [rows, filter, only]);

  const colsRef = useRef(cols);
  colsRef.current = cols;
  const colSignature = cols.map((c) => c[0]).join("\0");

  const columns = useMemo<ColumnDef<T, unknown>[]>(
    () =>
      colsRef.current.map(([label], index) => ({
        id: label,
        header: label,
        accessorFn: (row: T) => {
          const key = colsRef.current[index]?.[1];
          return typeof key === "string" ? row[key] : key?.(row);
        },
        cell: (c: CellContext<T, unknown>) => {
          const def = colsRef.current[index];
          if (!def) return null;
          const [, key, render] = def;
          return render
            ? render(c.row.original)
            : cell(typeof key === "string" ? key : "", c.getValue());
        },
      })),
    [colSignature],
  );

  const table = useReactTable({
    data,
    columns,
    state: { sorting, pagination },
    onSortingChange: setSorting,
    onPaginationChange: setPage,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getPaginationRowModel: getPaginationRowModel(),
    autoResetPageIndex: false,
  });

  const pages = table.getPageCount();
  useEffect(() => {
    if (viewport.current) viewport.current.scrollTop = 0;
  }, [pagination.pageIndex, pagination.pageSize, filter, only, sorting]);

  useEffect(
    () =>
      setPage((p) =>
        p.pageIndex >= pages && p.pageIndex > 0
          ? { ...p, pageIndex: Math.max(0, pages - 1) }
          : p,
      ),
    [pages],
  );

  const more = table.getCanNextPage();
  const activate = open ?? setDetail;
  const pageStart = data.length
    ? pagination.pageIndex * pagination.pageSize + 1
    : 0;
  const pageEnd = Math.min(
    data.length,
    (pagination.pageIndex + 1) * pagination.pageSize,
  );
  const filtering = query !== activeQuery;

  return (
    <>
      {(search || attention) && (
        <div className="search">
          {search && (
            <label>
              <Search />
              <input
                type="search"
                aria-label="Search rows"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setPage((p) =>
                    p.pageIndex === 0 ? p : { ...p, pageIndex: 0 },
                  );
                }}
                placeholder="Search rows…"
              />
            </label>
          )}
          {attention && (
            <label>
              <input
                type="checkbox"
                checked={only}
                onChange={(e) => {
                  setOnly(e.target.checked);
                  setPage((p) =>
                    p.pageIndex === 0 ? p : { ...p, pageIndex: 0 },
                  );
                }}
              />
              {attentionLabel}
            </label>
          )}
          <small>
            {num(data.length)}
            {data.length !== rows.length ? " / " + num(rows.length) : ""}{" "}
            records
          </small>
          {data.length > 0 && (
            <button
              type="button"
              className="density grid-export"
              aria-label="Export CSV"
              title="Export visible rows as CSV"
              onClick={() =>
                downloadCsv(
                  table.getSortedRowModel().rows.map((r) => r.original),
                  colsRef.current,
                )
              }
            >
              <Download />
            </button>
          )}
          {rows.length > 10 && (
            <>
              <button
                type="button"
                className="density"
                aria-pressed={dense}
                aria-label="Compact rows"
                title="Compact rows"
                onClick={() => setDense((v) => !v)}
              >
                <Rows4 />
              </button>
              {rows.length > 25 && (
                <select
                  aria-label="Rows per page"
                  value={pagination.pageSize}
                  onChange={(e) =>
                    setPage({ pageSize: Number(e.target.value), pageIndex: 0 })
                  }
                >
                  {[25, 50, 100, 200].map((n) => (
                    <option key={n} value={n}>
                      {n} / page
                    </option>
                  ))}
                </select>
              )}
            </>
          )}
        </div>
      )}
      {data.length ? (
        <div
          ref={viewport}
          className={
            "table-wrap grid-rows" +
            (dense ? " dense" : "") +
            (updating || filtering ? " is-updating" : "")
          }
        >
          <table>
            <thead>
              {table.getHeaderGroups().map((group) => (
                <tr key={group.id}>
                  {group.headers.map((h) => {
                    const order = h.column.getIsSorted();
                    const Icon =
                      order === "asc"
                        ? ArrowUp
                        : order === "desc"
                          ? ArrowDown
                          : ArrowUpDown;
                    return (
                      <th
                        key={h.id}
                        aria-sort={
                          order === "asc"
                            ? "ascending"
                            : order === "desc"
                              ? "descending"
                              : "none"
                        }
                      >
                        <button
                          type="button"
                          onClick={h.column.getToggleSortingHandler()}
                        >
                          {h.id}
                          <Icon />
                        </button>
                      </th>
                    );
                  })}
                  <th />
                </tr>
              ))}
            </thead>
            <tbody>
              {table.getRowModel().rows.map((row) => (
                <tr
                  key={row.id}
                  tabIndex={0}
                  onClick={() => {
                    if (!window.getSelection()?.toString())
                      activate(row.original);
                  }}
                  onKeyDown={(e) => {
                    if (
                      e.target === e.currentTarget &&
                      (e.key === "Enter" || e.key === " ")
                    ) {
                      e.preventDefault();
                      activate(row.original);
                    }
                  }}
                >
                  {row.getVisibleCells().map((c) => (
                    <td key={c.id}>
                      {flexRender(c.column.columnDef.cell, c.getContext())}
                    </td>
                  ))}
                  <td>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        activate(row.original);
                      }}
                      aria-label={"Inspect row " + (row.index + 1)}
                    >
                      <ChevronRight />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty>
          {empty}
          {rows.length > 0 && (query || only) && (
            <button
              type="button"
              className="empty-reset"
              onClick={() => {
                setQuery("");
                setOnly(false);
                setPage((p) =>
                  p.pageIndex === 0 ? p : { ...p, pageIndex: 0 },
                );
              }}
            >
              Reset table filters
            </button>
          )}
        </Empty>
      )}
      {pages > 1 && (
        <footer className="grid-pager">
          <small className="pager-range">
            {num(pageStart)}–{num(pageEnd)} of {num(data.length)}
          </small>
          <button
            type="button"
            onClick={() => table.previousPage()}
            disabled={!table.getCanPreviousPage()}
          >
            <ChevronLeft /> Previous
          </button>{" "}
          <span>
            {pagination.pageIndex + 1} / {pages}
          </span>{" "}
          <button
            type="button"
            onClick={() => table.nextPage()}
            disabled={!more}
          >
            Next <ChevronRight />
          </button>
        </footer>
      )}
      {detail && (
        <Drawer
          title={show(
            typeof cols[0][1] === "string" ? detail[cols[0][1]] : cols[0][0],
          )}
          close={() => setDetail(undefined)}
        >
          <Description data={detail} />
        </Drawer>
      )}
    </>
  );
}
