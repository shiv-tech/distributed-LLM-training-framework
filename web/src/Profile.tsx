import { Activity, Timer } from "lucide-react";
import { fixed, number, type TraceSummary } from "./api";

const time = (us: number) => {
  if (us >= 1_000_000) return fixed(us / 1_000_000, 2) + " s";
  return us < 1000 ? fixed(us, 1) + " µs" : fixed(us / 1000, 2) + " ms";
};

const labels: Record<string, string> = {
  input: "Input",
  forward: "Forward",
  backward: "Backward",
  cuda_graph: "CUDA Graph replay",
  synchronize: "Gradient sync",
  optimizer: "Optimizer",
  validation: "Validation",
};

export default function Profile({
  trace,
  rank,
}: {
  trace: TraceSummary;
  rank: number;
}) {
  const rows = Object.entries(labels).filter(([key]) => trace.regions[key]);
  const longest = Math.max(
    1,
    ...rows.map(([key]) => trace.regions[key].active_us),
  );
  return (
    <>
      <div className="detail-grid">
        <section className="panel">
          <div className="panel-head">
            <h3>
              <Timer size={17} />
              Profiled regions
            </h3>
            <small>Rank {rank}</small>
          </div>
          <div className="profile-body">
            {rows.map(([key, label]) => {
              const activity = trace.regions[key];
              return (
                <div
                  key={key}
                  className="profile-row"
                  title={number(activity.events) + " calls"}
                >
                  <span>{label}</span>
                  <div className="profile-bar" aria-hidden="true">
                    <i
                      style={{
                        width: (100 * activity.active_us) / longest + "%",
                      }}
                    />
                  </div>
                  <code>{time(activity.active_us)}</code>
                </div>
              );
            })}
            <p>
              {number(trace.cpu_ops.events)} CPU operator events covered{" "}
              {time(trace.cpu_ops.active_us)} of a {time(trace.cpu_ops.span_us)}{" "}
              span.
            </p>
          </div>
        </section>
        {trace.devices.length === 0 && (
          <section className="panel">
            <div className="panel-head">
              <h3>
                <Activity size={17} />
                CPU operator time
              </h3>
            </div>
            <dl className="detail-list">
              <dt>Operator events</dt>
              <dd>{number(trace.cpu_ops.events)}</dd>
              <dt>Summed durations</dt>
              <dd>{time(trace.cpu_ops.sum_us)}</dd>
              <dt>Active time</dt>
              <dd>{time(trace.cpu_ops.active_us)}</dd>
              <dt>Event span</dt>
              <dd>{time(trace.cpu_ops.span_us)}</dd>
            </dl>
          </section>
        )}
        {trace.devices.map((d, index) => (
          <section className="panel" key={index}>
            <div className="panel-head">
              <h3>
                <Activity size={17} />
                GPU activity
              </h3>
              <small>
                {d.device == null ? "Device unknown" : "Device " + d.device}
              </small>
            </div>
            <dl className="detail-list">
              <dt>Compute kernels</dt>
              <dd>{number(d.compute.events)}</dd>
              <dt>Compute time</dt>
              <dd>{time(d.compute.active_us)}</dd>
              <dt>Memory copies</dt>
              <dd>{time(d.copy.active_us)}</dd>
              <dt>NCCL time</dt>
              <dd>{d.nccl.events ? time(d.nccl.active_us) : "—"}</dd>
              <dt>NCCL overlap with compute</dt>
              <dd>
                {d.nccl_overlap_fraction == null
                  ? "—"
                  : fixed(d.nccl_overlap_fraction * 100, 1) + "%"}
              </dd>
              <dt>Active time</dt>
              <dd>{time(d.activity.active_us)}</dd>
            </dl>
          </section>
        ))}
      </div>
      <p className="measure-note">
        The profile covers the captured window. Active time counts overlapping
        events once within each category. Host regions can overlap. GPU activity
        counts events recorded for this rank only.
      </p>
    </>
  );
}
