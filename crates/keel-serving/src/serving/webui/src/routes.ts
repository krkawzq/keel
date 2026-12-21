type RequestFilter = {
  active?: boolean;
  tier?: string | null;
  node?: number;
  outcome?: "failed";
  errorCode?: string | null;
  since?: number;
};
export function requestsLink({
  active,
  tier,
  node,
  outcome,
  errorCode,
  since,
}: RequestFilter) {
  const params = new URLSearchParams();
  if (active) params.set("active", "true");
  if (tier) params.set("tier", tier);
  if (node != null) params.set("node", String(node));
  if (outcome) params.set("outcome", outcome);
  if (errorCode) params.set("error_code", errorCode);
  if (since) params.set("since_us", String(since * 1000));
  return "#requests" + (params.size ? "?" + params : "");
}
export function requestPreset(hash: string) {
  const input = new URLSearchParams(hash.slice("#requests?".length));
  const active = input.get("active") === "true";
  const filter = new URLSearchParams();
  const tier = input.get("tier"),
    node = input.get("node"),
    errorCode = input.get("error_code"),
    since = input.get("since_us");
  if (tier && new TextEncoder().encode(tier).length <= 128)
    filter.set("tier", tier);
  if (active && node && /^\d+$/.test(node)) filter.set("node", node);
  if (!active && input.get("outcome") === "failed")
    filter.set("outcome", "failed");
  if (!active && errorCode && new TextEncoder().encode(errorCode).length <= 128)
    filter.set("error_code", errorCode);
  if (since && /^\d{1,16}$/.test(since) && Number.isSafeInteger(Number(since)))
    filter.set("since_us", since);
  return { mode: active ? "active" : "memory", filter };
}
