import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowRight,
  Box,
  Check,
  ChevronDown,
  CircuitBoard,
  Clock3,
  Cpu,
  Database,
  Download,
  GitCommitHorizontal,
  Grid2X2,
  HardDrive,
  KeyRound,
  Layers3,
  Menu,
  Network,
  Play,
  Plus,
  RefreshCw,
  Search,
  Square,
  X,
} from "lucide-react";
import {
  compact,
  duration,
  fixed,
  memory,
  number,
  request,
  world,
  type Details,
  type Run,
  type Sample,
} from "./api";
import { LinePanel, navy, orange, Spark, teal } from "./Charts";
import Profile from "./Profile";
import Simulator from "./Simulator";
import "@fontsource-variable/inter/wght.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "./style.css";

type Archive = {
  runs: Array<{
    details: Details;
    workers: Array<{ rows: Sample[]; trace: Details["trace"] }>;
  }>;
  icon: string;
  licenses: string;
};
const embedded = document.getElementById("titantrain-report")?.textContent;
const archive: Archive | null = embedded ? JSON.parse(embedded) : null;

function Status({ state }: { state: string }) {
  return (
    <span className={"badge " + state}>
      <i />
      {state.replaceAll("_", " ")}
    </span>
  );
}

function Topology({ run }: { run: Details }) {
  const p = run.parallel;
  return (
    <>
      <div className="detail-grid">
        <section className="panel">
          <div className="panel-head">
            <h3>
              <Network size={17} />
              Process mesh
            </h3>
            <small>{world(run)} ranks</small>
          </div>
          <div className="matrix">
            {[
              ["Data", p.dp],
              ["Tensor", p.tp],
              ["Pipeline", p.pp],
            ].map(([label, n], i) => (
              <React.Fragment key={label}>
                {i !== 0 && <span>×</span>}
                <div>
                  <strong>{n}</strong>
                  {label}
                </div>
              </React.Fragment>
            ))}
          </div>
          <dl className="detail-list">
            <dt>Sequence parallel</dt>
            <dd>{p.sequence ? "On" : "Off"}</dd>
            <dt>Sharding stage</dt>
            <dd>{p.zero ?? "—"}</dd>
            <dt>Schedule</dt>
            <dd>{p.schedule?.toUpperCase()}</dd>
          </dl>
        </section>
        <section className="panel">
          <div className="panel-head">
            <h3>
              <Cpu size={17} />
              Decoder
            </h3>
            <small>{compact(run.parameters)} parameters</small>
          </div>
          <dl className="detail-list">
            {[
              ["Layers", run.model.layers],
              ["Model width", run.model.dim],
              ["Attention heads", run.model.heads],
              ["Key / value heads", run.model.kv_heads],
              ["Context length", run.model.context],
              ["Global batch", run.batch],
              ["Estimated peak", memory(run.estimated_peak)],
            ].map(([a, b]) => (
              <React.Fragment key={a}>
                <dt>{a}</dt>
                <dd>{b ?? "—"}</dd>
              </React.Fragment>
            ))}
          </dl>
        </section>
      </div>
      <section className="panel">
        <div className="panel-head">
          <h3>
            <Layers3 size={17} />
            Rank placement
          </h3>
          <small>Zero-based coordinates</small>
        </div>
        <div className="scroll">
          <table className="records">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Data</th>
                <th>Tensor</th>
                <th>Pipeline</th>
              </tr>
            </thead>
            <tbody>
              {run.topology?.map((c, i) => (
                <tr key={i}>
                  <td>{i}</td>
                  <td>{c.d}</td>
                  <td>{c.t}</td>
                  <td>{c.p}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="panel">
        <div className="panel-head">
          <h3>
            <CircuitBoard size={17} />
            Visible GPUs on rank 0
          </h3>
        </div>
        {run.gpus.length ? (
          <div className="scroll">
            <table className="records">
              <thead>
                <tr>
                  <th>Device</th>
                  <th>Name</th>
                  <th>VRAM</th>
                  <th>Compute capability</th>
                </tr>
              </thead>
              <tbody>
                {run.gpus.map((g) => (
                  <tr key={g.index}>
                    <td>{g.index}</td>
                    <td>{g.name}</td>
                    <td>{memory(g.vram)}</td>
                    <td>{g.capability.join(".")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="empty-row">
            No GPU was reported by the training runtime.
          </p>
        )}
      </section>
    </>
  );
}

function Checkpoints({ run }: { run: Details }) {
  return (
    <section className="panel">
      <div className="panel-head">
        <h3>
          <Database size={17} />
          Published checkpoints
        </h3>
        <small>{run.checkpoints.length} retained</small>
      </div>
      {run.checkpoints.length ? (
        <div className="scroll">
          <table className="records">
            <thead>
              <tr>
                <th>Step</th>
                <th>Generation</th>
                <th>Rank shards</th>
                <th>Total size</th>
              </tr>
            </thead>
            <tbody>
              {run.checkpoints.map((c) => (
                <tr key={c.tag}>
                  <td>{Number(c.tag.split("-")[1])}</td>
                  <td>{c.tag}</td>
                  <td>{c.shards}</td>
                  <td>{memory(c.bytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="empty-row">
          {archive
            ? "No checkpoint metadata is included in this report."
            : "No checkpoint manifest has been published for this run."}
        </p>
      )}
    </section>
  );
}

function History({ rows, limit = 200 }: { rows: Sample[]; limit?: number }) {
  return (
    <section className="panel history">
      <div className="panel-head">
        <h3>Recent steps</h3>
        <small>Newest first</small>
      </div>
      <div className="scroll">
        <table className="records">
          <thead>
            <tr>
              <th>Step</th>
              <th>Loss</th>
              <th>Tokens/s</th>
              <th>Learning rate</th>
              <th>Grad norm</th>
              <th>Step time</th>
              <th>Update</th>
            </tr>
          </thead>
          <tbody>
            {rows
              .slice(-limit)
              .reverse()
              .map((r, i) => (
                <tr key={r.step + "-" + i}>
                  <td>{number(r.step)}</td>
                  <td>{fixed(r.loss, 4)}</td>
                  <td>{number(r.tokens_per_second)}</td>
                  <td>{r.lr.toExponential(2)}</td>
                  <td>{fixed(r.grad_norm, 4)}</td>
                  <td>{duration(r.step_seconds * 1000)}</td>
                  <td>
                    {r.skipped ? (
                      <span className="skip">Skipped</span>
                    ) : (
                      <span className="applied">
                        <Check size={14} /> Applied
                      </span>
                    )}
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Overview({ rows }: { rows: Sample[] }) {
  const [range, setRange] = useState(0);
  const visible = rows.slice(-range);
  const last = rows.at(-1);
  if (!last)
    return (
      <div className="panel empty-row">
        Waiting for the first step to finish.
      </div>
    );
  const validation = visible.some((r) => r.validation_loss != null);
  const cards: Array<[string, string, keyof Sample, string]> = [
    ["Training loss", fixed(last.loss, 4), "loss", orange],
    ["Tokens / sec", number(last.tokens_per_second), "tokens_per_second", teal],
    ["Step time", duration(last.step_seconds * 1000), "step_seconds", navy],
    last.peak_allocated
      ? [
          "Peak GPU memory",
          memory(last.peak_allocated),
          "peak_allocated",
          "#8355b3",
        ]
      : ["Gradient norm", fixed(last.grad_norm, 4), "grad_norm", "#8355b3"],
  ];
  return (
    <>
      <div className="metrics-grid">
        {cards.map(([label, value, key, color]) => (
          <div key={key} className="metric">
            <div>
              <small>{label}</small>
              <strong>{value}</strong>
            </div>
            <Spark
              values={visible.slice(-32).flatMap((r) => {
                const v = r[key];
                return typeof v === "number" ? [v] : [];
              })}
              color={color}
            />
          </div>
        ))}
      </div>
      <div className="body-head">
        <h2>Training dynamics</h2>
        <label className="select-range">
          <Clock3 size={14} />
          <select
            aria-label="Step range"
            value={range}
            onChange={(e) => setRange(+e.target.value)}
          >
            <option value={0}>All loaded steps</option>
            <option value={100}>Last 100 steps</option>
            <option value={25}>Last 25 steps</option>
          </select>
          <ChevronDown size={14} />
        </label>
      </div>
      <div className="chart-grid">
        <LinePanel
          title="Loss"
          rows={visible}
          series={[
            { field: "loss", name: "Training", color: orange },
            ...(validation
              ? [
                  {
                    field: "validation_loss" as const,
                    name: "Validation",
                    color: navy,
                    dashed: true,
                  },
                ]
              : []),
          ]}
        />
        <LinePanel
          title="Throughput"
          rows={visible}
          series={[
            { field: "tokens_per_second", name: "Tokens / sec", color: teal },
          ]}
          integer
        />
      </div>
      <History rows={rows} limit={5} />
    </>
  );
}

function Resources({
  run,
  rows,
  rank,
}: {
  run: Details;
  rows: Sample[];
  rank: number;
}) {
  const last = rows.at(-1);
  if (!last)
    return (
      <div className="panel empty-row">
        Waiting for rank {rank} to report a step.
      </div>
    );
  const stage = run.topology?.[rank]?.p;
  const estimate =
    last.estimated_peak ??
    (stage != null ? run.stage_estimates?.[stage] : undefined) ??
    (run.parallel.pp === 1 ? run.estimated_peak : undefined);
  const percent = (value?: number) =>
    value == null ? "—" : fixed(100 * value, 2) + "%";
  const gpu = last.peak_allocated != null;
  const activity: [string, string][] = [
    ["Input loading", duration(last.data_seconds * 1000)],
    ["Communication payload", memory(last.payload_bytes)],
    ["Host receive wait", percent(last.pp_wait_fraction)],
    ["Peak live buffers", number(last.pp_peak_buffers ?? 0)],
    ["Simulated idle slots", percent(last.pp_simulated_idle)],
    [
      "Worker restarts",
      last.restart_count == null ? "—" : number(last.restart_count),
    ],
  ];
  if (last.pp_stream_wait_fraction != null) {
    activity.splice(3, 0, [
      "GPU stream receive wait",
      percent(last.pp_stream_wait_fraction),
    ]);
  }
  if (last.grad_buckets_in_backward != null && last.grad_buckets != null) {
    activity.push([
      "Buckets launched during backward",
      number(last.grad_buckets_in_backward) + " / " + number(last.grad_buckets),
    ]);
  }
  if (last.graph_replays != null && last.eager_microbatches != null) {
    activity.push([
      "Microbatches replayed",
      number(last.graph_replays) +
        " / " +
        number(last.graph_replays + last.eager_microbatches),
    ]);
  }
  const capacity: [string, string][] = [
    ["Stage estimate", memory(estimate)],
    ["Measured GPU peak", memory(last.peak_allocated)],
    ["Signed estimate error", percent(last.memory_error_fraction)],
    ["Peak reserved", memory(last.peak_reserved)],
    ["Inactive split ratio", percent(last.inactive_split_ratio)],
    [
      "GPU utilization",
      last.gpu_util_pct == null ? "—" : number(last.gpu_util_pct) + "%",
    ],
  ];
  const stats = (entries: [string, string][]) => (
    <dl className="detail-list">
      {entries.map(([label, value]) => (
        <React.Fragment key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </React.Fragment>
      ))}
    </dl>
  );
  return (
    <>
      <div className="detail-grid">
        <section className="panel">
          <div className="panel-head">
            <h3>
              <Network size={17} />
              Worker activity
            </h3>
            <small>
              Rank {rank} · Step {number(last.step)}
            </small>
          </div>
          {stats(activity)}
        </section>
        <section className="panel">
          <div className="panel-head">
            <h3>
              <CircuitBoard size={17} />
              Memory and device
            </h3>
            <small>{gpu ? "CUDA allocator" : "No GPU metrics"}</small>
          </div>
          {stats(capacity)}
        </section>
      </div>
      <div className="chart-grid">
        {world(run) > 1 || rows.some((r) => r.payload_bytes > 0) ? (
          <LinePanel
            title="Communication"
            rows={rows}
            series={[{ field: "payload_bytes", name: "Payload", color: navy }]}
            bytes
          />
        ) : (
          <LinePanel
            title="Step time"
            rows={rows}
            series={[
              {
                field: "step_seconds",
                name: "Duration in seconds",
                color: navy,
              },
            ]}
          />
        )}
        {gpu ? (
          <LinePanel
            title="GPU memory"
            rows={rows}
            series={[
              { field: "peak_allocated", name: "Peak allocated", color: teal },
              {
                field: "estimated_peak",
                name: "Estimate",
                color: orange,
                dashed: true,
              },
            ]}
            bytes
          />
        ) : (
          <LinePanel
            title="Input pipeline"
            rows={rows}
            series={[
              {
                field: "data_seconds",
                name: "Load time in seconds",
                color: teal,
              },
            ]}
          />
        )}
      </div>
      <p className="measure-note">
        Payload counts logical tensor bytes submitted by this rank. Receive wait
        measures host time. Simulated idle slots assume equal operation
        durations. Positive memory error means the estimate exceeded the
        measured peak.
      </p>
      {run.trace && <Profile trace={run.trace} rank={rank} />}
    </>
  );
}

function download(name: string, rows: Sample[]) {
  // Local live logs can include text, nested metadata and extra callback fields.
  // Keep the CSV rectangular and restrict it to scalar measurements.
  const columns = new Set<keyof Sample>();
  for (const row of rows) {
    for (const [key, value] of Object.entries(row)) {
      if (
        /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(key) &&
        (value == null || typeof value === "boolean" || Number.isFinite(value))
      ) {
        columns.add(key as keyof Sample);
      }
    }
  }
  const keys = Array.from(columns);
  const csv = [
    keys.join(","),
    ...rows.map((r) =>
      keys
        .map((k) => {
          const v = r[k];
          return typeof v === "boolean" || Number.isFinite(v) ? v : "";
        })
        .join(","),
    ),
  ].join("\n");
  saveFile(name + "-metrics.csv", csv, "text/csv");
}

function saveFile(name: string, text: string, type: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 500);
}

function RunView({
  run,
  rows,
  rank,
  onRank,
  onStop,
  onResume,
}: {
  run: Details;
  rows: Sample[];
  rank: number;
  onRank: (rank: number) => void;
  onStop: () => void;
  onResume: () => void;
}) {
  const [tab, setTab] = useState("Overview");
  const last = rows.at(-1) ?? run.last;
  const pct = run.target_steps
    ? Math.min(100, ((last?.step ?? 0) / run.target_steps) * 100)
    : 0;
  return (
    <main className="run-view">
      <div className="run-heading">
        <div className="min-w-0">
          <div className="heading">
            <h1>{run.name}</h1>
            <Status state={run.status} />
          </div>
          <div className="subline">
            <span>
              <Box size={14} />
              {compact(run.parameters)} params
            </span>
            <span>
              <Network size={14} />
              {world(run)} {world(run) === 1 ? "worker" : "workers"}
            </span>
            <span>{run.precision?.toUpperCase() ?? "—"}</span>
            {(run.revision || run.source_sha256) && (
              <span
                className="mono"
                title={[
                  run.revision && `Revision ${run.revision}`,
                  run.source_sha256 && `Source SHA-256 ${run.source_sha256}`,
                ]
                  .filter(Boolean)
                  .join("\n")}
              >
                <GitCommitHorizontal size={15} />
                {run.revision && run.revision !== "unknown"
                  ? run.revision.slice(0, 7)
                  : `src ${run.source_sha256?.slice(0, 7) ?? "unknown"}`}
              </span>
            )}
          </div>
        </div>
        <div className="actions">
          {world(run) > 1 && (
            <label className="select-range">
              <Network size={14} />
              <select
                aria-label="Worker rank"
                value={rank}
                onChange={(e) => onRank(Number(e.target.value))}
              >
                {run.topology?.map((_, i) => (
                  <option key={i} value={i}>
                    Rank {i}
                  </option>
                ))}
              </select>
              <ChevronDown size={14} />
            </label>
          )}
          {run.managed && run.job_state === "running" && (
            <button onClick={onStop}>
              <Square size={13} />
              Stop
            </button>
          )}
          {run.managed &&
            ["failed", "interrupted"].includes(run.job_state ?? "") && (
              <button onClick={onResume}>
                <Play size={14} />
                Resume
              </button>
            )}
          <button
            disabled={!rows.length}
            onClick={() =>
              download(run.name + (world(run) > 1 ? "-rank-" + rank : ""), rows)
            }
            title="Download the loaded steps"
          >
            <Download size={15} />
            Export CSV
          </button>
        </div>
      </div>
      <div className="progress-row">
        <span>
          Step <b>{number(last?.step ?? 0)}</b> /{" "}
          {run.target_steps ? number(run.target_steps) : "—"}
        </span>
        <progress max={100} value={pct} />
        <span className="mono">{fixed(pct, 1)}%</span>
        <span className="token-count">
          <b>{number(last?.tokens ?? 0)}</b> tokens processed
        </span>
      </div>
      <nav className="tabs" aria-label="Run details">
        {["Overview", "Resources", "Topology", "Checkpoints", "Steps"].map(
          (t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              aria-current={tab === t ? "page" : undefined}
            >
              {t}
              {t === "Checkpoints" && <em>{run.checkpoints.length}</em>}
            </button>
          ),
        )}
      </nav>
      {tab === "Overview" && <Overview rows={rows} />}
      {tab === "Resources" && <Resources run={run} rank={rank} rows={rows} />}
      {tab === "Topology" && <Topology run={run} />}
      {tab === "Checkpoints" && <Checkpoints run={run} />}
      {tab === "Steps" && <History rows={rows} limit={rows.length} />}
    </main>
  );
}

function App() {
  const [screen, setScreen] = useState<"runs" | "simulator">(
    !archive && location.hash === "#simulator" ? "simulator" : "runs",
  );
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState(
    location.hash.startsWith("#run/") ? location.hash.slice(5) : "",
  );
  const [details, setDetails] = useState<Details>();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [rank, setRank] = useState(0);
  const selectRank = (next: number) => {
    if (next !== rank) {
      setRank(next);
      setSamples([]);
    }
  };
  const [token, setToken] = useState("");
  const [draft, setDraft] = useState("");
  const [profiles, setProfiles] = useState<string[]>([]);
  const [profile, setProfile] = useState("");
  const [dialog, setDialog] = useState<
    "launch" | "access" | "stop" | "resume" | null
  >(null);
  const [error, setError] = useState("");
  const [actionError, setActionError] = useState("");
  const [query, setQuery] = useState("");
  const [nonce, setNonce] = useState(0);
  const [updated, setUpdated] = useState<Date>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const choose = (name: string) => {
    if (name !== selected) selectRank(0);
    setSelected(name);
    setOpen(false);
    setScreen("runs");
    history.replaceState(null, "", "#run/" + name);
  };
  const showSimulator = () => {
    setScreen("simulator");
    setOpen(false);
    history.replaceState(null, "", "#simulator");
  };
  useEffect(() => {
    if (archive) {
      const record =
        archive.runs.find((item) => item.details.name === selected) ??
        archive.runs[0];
      const index = rank < record.workers.length ? rank : 0;
      const worker = record.workers[index];
      setRank(index);
      setSelected(record.details.name);
      setRuns(archive.runs.map((item) => item.details));
      setSamples(worker.rows);
      setDetails({
        ...record.details,
        trace: worker.trace,
        last: worker.rows.at(-1) ?? null,
      });
      return;
    }
    const controller = new AbortController();
    const signal = controller.signal;
    let timer: number;
    async function refresh() {
      try {
        const [list, options] = await Promise.all([
          request<Run[]>("runs", token, undefined, signal),
          request<string[]>("profiles", token, undefined, signal),
        ]);
        if (signal.aborted) return;
        setRuns(list);
        setProfiles(options);
        const current = list.find((r) => r.name === selected) ?? list[0];
        if (current && screen === "runs") {
          if (selected !== current.name || rank >= world(current)) {
            setRank(0);
            setSamples([]);
            setSelected(current.name);
            return;
          }
          const url = "runs/" + encodeURIComponent(current.name);
          const [info, points] = await Promise.all([
            request<Details>(url + "?rank=" + rank, token, undefined, signal),
            request<Sample[]>(
              url + "/metrics?limit=5000&rank=" + rank,
              token,
              undefined,
              signal,
            ),
          ]);
          if (signal.aborted) return;
          setDetails(info);
          setSamples(points);
        } else if (!current) {
          setDetails(undefined);
          setSamples([]);
        }
        setError("");
        setUpdated(new Date());
      } catch (err) {
        if (!signal.aborted) setError((err as Error).message);
      } finally {
        if (!signal.aborted) timer = window.setTimeout(refresh, 5000);
      }
    }
    void refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [token, selected, nonce, screen, rank]);
  async function action() {
    setBusy(true);
    setActionError("");
    try {
      if (dialog === "access") {
        setToken(draft.trim());
        setDraft("");
        setDetails(undefined);
        setSamples([]);
        setRuns([]);
      }
      if (dialog === "launch" || dialog === "resume") {
        const body =
          dialog === "resume"
            ? { profile: details?.profile, resume: selected }
            : { profile };
        const result = await request<{ name: string }>("jobs", token, body);
        choose(result.name);
      }
      if (dialog === "stop")
        await request(
          "jobs/" + encodeURIComponent(selected) + "/stop",
          token,
          {},
        );
      setDialog(null);
      setNonce((n) => n + 1);
    } catch (err) {
      setActionError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        setDialog(null);
      }
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  const filtered = runs.filter((r) =>
    r.name.toLowerCase().includes(query.toLowerCase()),
  );
  const show = (what: typeof dialog) => {
    setActionError("");
    setProfile(profiles[0] ?? "");
    setDialog(what);
  };
  return (
    <>
      <header className={archive ? "report-header" : undefined}>
        <button
          className="hamburger"
          aria-label="Toggle runs"
          onClick={() => {
            setScreen("runs");
            setOpen(!open);
          }}
        >
          <Menu size={21} />
        </button>
        <div className="brand">
          <img src={archive?.icon ?? "/mark.svg"} alt="" />
          TitanTrain
        </div>
        {archive ? (
          <div className="toolbar">
            <span className="offline-label">Offline report</span>
            <button
              className="licenses"
              aria-label="Download software licenses"
              title="Download software licenses"
              onClick={() =>
                saveFile(
                  "TitanTrain-licenses.txt",
                  archive.licenses,
                  "text/plain",
                )
              }
            >
              <Download size={15} />
              <span>Licenses</span>
            </button>
          </div>
        ) : (
          <>
            <nav aria-label="Workspace">
              <button
                onClick={() => choose(selected)}
                aria-current={screen === "runs" ? "page" : undefined}
              >
                <Activity size={16} />
                Runs
              </button>
              <button
                onClick={showSimulator}
                aria-current={screen === "simulator" ? "page" : undefined}
              >
                <Grid2X2 size={15} />
                Pipeline simulator
              </button>
            </nav>
            <div className="toolbar">
              <span className="sync">
                <i className={error ? "down" : ""} />
                {error
                  ? "Disconnected"
                  : updated
                    ? "Synced " + updated.toLocaleTimeString()
                    : "Connecting"}
              </span>
              <button
                aria-label="Refresh metrics"
                title="Refresh metrics"
                onClick={() => setNonce((n) => n + 1)}
              >
                <RefreshCw size={16} />
              </button>
              <button
                aria-label="Access token"
                title="Access token"
                onClick={() => show("access")}
              >
                <KeyRound size={17} />
              </button>
            </div>
          </>
        )}
      </header>
      {error && (
        <div className="alert" role="alert">
          {error}
        </div>
      )}
      {screen === "runs" ? (
        <div className="shell">
          {open && (
            <div className="scrim mobile" onClick={() => setOpen(false)} />
          )}
          <aside className={open ? "open" : ""}>
            <div className="side-head">
              <h3>
                Training runs <em>{runs.length}</em>
              </h3>
              {profiles.length > 0 && (
                <button
                  className="primary square"
                  aria-label="Launch run"
                  onClick={() => show("launch")}
                >
                  <Plus size={17} />
                </button>
              )}
            </div>
            <label className="search">
              <Search size={15} />
              <input
                placeholder="Find a run"
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <div className="run-list">
              {filtered.map((r) => (
                <button
                  key={r.name}
                  onClick={() => choose(r.name)}
                  className={r.name === selected ? "chosen" : ""}
                >
                  <span className="run-name">
                    <i className={r.status} />
                    <span>{r.name}</span>
                  </span>
                  <small>
                    {compact(r.parameters)} ·{" "}
                    {r.precision?.toUpperCase() ?? "—"} · {r.last?.step ?? 0}{" "}
                    steps
                  </small>
                </button>
              ))}
              {!filtered.length && (
                <p>{query ? "No matching runs" : "No recorded runs"}</p>
              )}
            </div>
            <div className="storage">
              <HardDrive size={15} />
              {archive
                ? "Recorded metrics"
                : profiles.length
                  ? "Managed workspace"
                  : "Read-only workspace"}
            </div>
          </aside>
          {details && details.name === selected ? (
            <RunView
              key={selected}
              run={details}
              rows={samples}
              rank={rank}
              onRank={selectRank}
              onResume={() => show("resume")}
              onStop={() => show("stop")}
            />
          ) : (
            <main className="empty">
              <Activity size={34} />
              <h2>
                {runs.length
                  ? "Loading training metrics"
                  : "Training runs will appear here"}
              </h2>
              {!runs.length && (
                <>
                  <p>
                    Start a run in this workspace to track loss, throughput and
                    checkpoints.
                  </p>
                  {profiles.length > 0 ? (
                    <button className="primary" onClick={() => show("launch")}>
                      Launch a run <Plus size={16} />
                    </button>
                  ) : (
                    <code>titantrain train -c configs/debug.toml</code>
                  )}
                  {!archive && (
                    <button onClick={showSimulator}>
                      Explore pipeline schedules <ArrowRight size={15} />
                    </button>
                  )}
                </>
              )}
            </main>
          )}
        </div>
      ) : (
        <Simulator token={token} />
      )}
      {dialog && (
        <div className="scrim">
          <form
            className="dialog panel"
            role="dialog"
            aria-modal="true"
            onSubmit={(e) => {
              e.preventDefault();
              void action();
            }}
          >
            <div className="heading">
              <h2>
                {
                  {
                    access: "Workspace access",
                    launch: "Launch a run",
                    stop: "Stop training?",
                    resume: "Resume training?",
                  }[dialog]
                }
              </h2>
              <button
                type="button"
                aria-label="Close"
                onClick={() => setDialog(null)}
              >
                <X size={16} />
              </button>
            </div>
            {dialog === "access" && (
              <>
                <label>
                  Access token
                  <input
                    type="password"
                    autoFocus
                    value={draft}
                    onChange={(e) => setDraft(e.target.value)}
                    autoComplete="off"
                  />
                </label>
                <p>
                  The token stays in this tab until reload. Submit an empty
                  field to clear it.
                </p>
              </>
            )}
            {dialog === "launch" && (
              <label>
                Training profile
                <select
                  autoFocus
                  value={profile}
                  onChange={(e) => setProfile(e.target.value)}
                >
                  {profiles.map((p) => (
                    <option key={p}>{p}</option>
                  ))}
                </select>
              </label>
            )}
            {dialog === "stop" && (
              <p>
                {selected} will save a checkpoint and stop after the current
                step.
              </p>
            )}
            {dialog === "resume" && (
              <p>
                {selected} will restart from its most recent intact checkpoint.
              </p>
            )}
            {actionError && <p role="alert">{actionError}</p>}
            <button type="submit" disabled={busy} className="primary">
              {busy
                ? "Working…"
                : {
                    access: "Apply",
                    launch: "Start training",
                    stop: "Save and stop",
                    resume: "Resume",
                  }[dialog]}
            </button>
          </form>
        </div>
      )}
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
