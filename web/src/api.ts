export type Sample = {
  step: number;
  updates: number;
  loss: number | null;
  tokens: number;
  valid_tokens: number;
  lr: number;
  grad_norm: number | null;
  grad_buckets?: number;
  grad_buckets_in_backward?: number;
  graph_replays?: number;
  eager_microbatches?: number;
  loss_scale: number;
  skipped: boolean;
  step_seconds: number;
  tokens_per_second: number;
  validation_loss?: number;
  perplexity?: number;
  payload_bytes: number;
  rank: number;
  restart_count?: number;
  allocated?: number;
  reserved?: number;
  peak_allocated?: number;
  peak_reserved?: number;
  estimated_peak?: number;
  memory_error_fraction?: number;
  inactive_split_ratio?: number;
  gpu_util_pct?: number;
  power_w?: number;
  temperature_c?: number;
  data_seconds: number;
  pp_wait_fraction: number;
  pp_stream_wait_fraction?: number;
  pp_peak_buffers?: number;
  pp_simulated_idle?: number;
  time: number;
};
export type Run = {
  name: string;
  status: string;
  created: number;
  target_steps?: number;
  precision?: string;
  model: {
    layers?: number;
    context?: number;
    heads?: number;
    kv_heads?: number;
    dim?: number;
  };
  parallel: {
    dp?: number;
    tp?: number;
    pp?: number;
    zero?: number;
    sequence?: boolean;
    schedule?: string;
  };
  last: Sample | null;
  parameters?: number;
  estimated_peak?: number;
  revision?: string;
  source_sha256?: string;
  managed: boolean;
  job_state?: string;
  profile?: string;
};
export type TraceActivity = {
  events: number;
  active_us: number;
  sum_us: number;
  span_us: number;
};
export type TraceSummary = {
  cpu_ops: TraceActivity;
  regions: Record<string, TraceActivity>;
  devices: Array<{
    device: number | null;
    activity: TraceActivity;
    compute: TraceActivity;
    nccl: TraceActivity;
    copy: TraceActivity;
    memset: TraceActivity;
    compute_nccl_overlap_us: number;
    nccl_overlap_fraction: number | null;
  }>;
};
export type Details = Run & {
  trace?: TraceSummary | null;
  batch?: number;
  mode?: string;
  device?: string;
  topology?: Array<{ d: number; p: number; t: number }>;
  stage_estimates?: number[];
  checkpoints: Array<{ tag: string; shards: number; bytes: number }>;
  gpus: Array<{
    name: string;
    index: number;
    vram: number;
    capability: number[];
  }>;
};
export type Schedule = {
  simulated: true;
  idle: number;
  buffers: number[];
  ticks: Array<
    Array<{ stage: number; micro: number; backward: boolean } | null>
  >;
};

export async function request<T>(
  url: string,
  token: string,
  body?: object,
  signal?: AbortSignal,
): Promise<T> {
  const headers: Record<string, string> = {};
  if (token) headers.Authorization = "Bearer " + token;
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch("/api/" + url, {
    headers,
    method: body ? "POST" : "GET",
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => null);
    if (response.status === 401)
      throw new Error("Enter a valid access token using the key button.");
    throw new Error(
      typeof problem?.detail === "string"
        ? problem.detail
        : "Request failed (" + response.status + ").",
    );
  }
  return response.json() as Promise<T>;
}
export const number = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
}).format;
export const compact = (n?: number) =>
  !n
    ? "—"
    : new Intl.NumberFormat("en-US", {
        notation: "compact",
        maximumFractionDigits: 2,
      }).format(n);
export const fixed = (n?: number | null, k = 3) =>
  n == null || !Number.isFinite(n) ? "—" : n.toFixed(k);
export const memory = (n?: number) => {
  if (n == null || !Number.isFinite(n)) return "—";
  const power = Math.min(
    4,
    Math.max(0, Math.floor(Math.log2(Math.max(n, 1)) / 10)),
  );
  return (
    fixed(n / 1024 ** power, power > 0 ? 2 : 0) +
    " " +
    ["B", "KiB", "MiB", "GiB", "TiB"][power]
  );
};
export const duration = (ms: number) =>
  ms < 1000 ? number(ms) + " ms" : fixed(ms / 1000, 2) + " s";
export const world = (r: Run) =>
  (r.parallel.dp ?? 1) * (r.parallel.tp ?? 1) * (r.parallel.pp ?? 1);
