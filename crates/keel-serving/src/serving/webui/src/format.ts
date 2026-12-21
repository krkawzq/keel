export const none = "—";
const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const integer = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const short = new Intl.NumberFormat("en-US", {
  notation: "compact",
  maximumFractionDigits: 1,
});
const date = new Intl.DateTimeFormat("en-US", {
  hourCycle: "h23",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
});
const full = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  hourCycle: "h23",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  fractionalSecondDigits: 3,
});
export const time = (value: number) =>
  Number.isFinite(value) ? date.format(value) : none;
export const stamp = (value: unknown) =>
  typeof value === "number" && value > 0 && value <= 8.64e15
    ? full.format(value)
    : none;
export const show = (v: unknown) =>
  v == null || v === ""
    ? none
    : typeof v === "object"
      ? JSON.stringify(v)
      : String(v);
export const num = (v: unknown) =>
  typeof v === "number" && Number.isFinite(v) ? number.format(v) : show(v);
export const whole = (v: unknown) =>
  typeof v === "number" && Number.isFinite(v)
    ? integer.format(Math.round(v) + 0)
    : show(v);
export const compact = (v: unknown) =>
  typeof v === "number" ? short.format(v) : none;
export const pct = (n: number, d: number) =>
  d > 0 ? num((100 * n) / d) + "%" : none;
export const millis = (v: unknown) =>
  typeof v === "number"
    ? v >= 1000
      ? num(v / 1000) + " s"
      : v > 0 && v < 1
        ? num(v * 1000) + " µs"
        : num(v) + " ms"
    : none;
export const micros = (v: unknown) =>
  typeof v === "number" ? millis(v / 1000) : none;
export function bytes(v: unknown) {
  if (typeof v !== "number") return none;
  const i = Math.min(5, Math.floor(Math.log(Math.max(1, v)) / Math.log(1024)));
  return num(v / 1024 ** i) + " " + ["B", "KiB", "MiB", "GiB", "TiB", "PiB"][i];
}
export function sum<T>(rows: T[], value: (row: T) => number) {
  return rows.reduce((s, r) => s + (Number(value(r)) || 0), 0);
}
export function stored(key: string) {
  try {
    return localStorage.getItem("keel-webui-" + key);
  } catch {
    return null;
  }
}
export function save(key: string, v: string) {
  try {
    localStorage.setItem("keel-webui-" + key, v);
  } catch {
    /* Storage may be disabled. */
  }
}
