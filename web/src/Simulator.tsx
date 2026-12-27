import { useEffect, useState } from "react";
import { ArrowDownLeft, ArrowUpRight, Grid2X2, Info } from "lucide-react";
import { fixed, request, type Schedule } from "./api";

export default function Simulator({ token }: { token: string }) {
  const [stages, setStages] = useState(4);
  const [batches, setBatches] = useState(8);
  const [chunks, setChunks] = useState(2);
  const [algorithm, setAlgorithm] = useState("1f1b");
  const [data, setData] = useState<Schedule>();
  const [error, setError] = useState("");
  const virtual = algorithm === "interleaved" ? chunks : 1;
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    const params = new URLSearchParams({
      pp: String(stages),
      microbatches: String(batches),
      chunks: String(virtual),
      algorithm,
    });
    request<Schedule>("schedule?" + params, token, undefined, controller.signal)
      .then(setData)
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [token, stages, batches, algorithm, virtual]);
  return (
    <main className="simulator">
      <div className="kicker">
        <Grid2X2 size={14} /> EXECUTION PLANNING
      </div>
      <div className="heading">
        <h1>Pipeline simulator</h1>
        <span className="sim-badge">Simulation</span>
      </div>
      <p>
        Compare pipeline schedules with one unit of time per forward or backward
        operation.
      </p>
      <section className="panel sim-settings">
        <label>
          Schedule
          <select
            aria-label="Schedule"
            value={algorithm}
            onChange={(e) => setAlgorithm(e.target.value)}
          >
            <option value="gpipe">GPipe</option>
            <option value="1f1b">1F1B</option>
            <option value="interleaved">Interleaved 1F1B</option>
          </select>
        </label>
        <label>
          Physical stages <b>{stages}</b>
          <input
            type="range"
            min={2}
            max={12}
            value={stages}
            onChange={(e) => setStages(+e.target.value)}
          />
        </label>
        <label>
          Microbatches <b>{batches}</b>
          <input
            type="range"
            min={1}
            max={48}
            value={batches}
            onChange={(e) => setBatches(+e.target.value)}
          />
        </label>
        <label>
          Chunks per stage
          <select
            aria-label="Chunks per stage"
            value={virtual}
            disabled={algorithm !== "interleaved"}
            onChange={(e) => setChunks(+e.target.value)}
          >
            {algorithm !== "interleaved" ? (
              <option>1</option>
            ) : (
              [2, 3, 4].map((n) => <option key={n}>{n}</option>)
            )}
          </select>
        </label>
      </section>
      {error && <p role="alert">{error}</p>}
      {data && (
        <>
          <div className="sim-summary">
            {[
              ["Schedule length", data.ticks.length + " ticks"],
              ["Idle slots", fixed(100 * data.idle, 1) + "%"],
              ["Stage utilization", fixed(100 * (1 - data.idle), 1) + "%"],
              ["Peak live buffers", Math.max(...data.buffers)],
            ].map(([label, value]) => (
              <div className="panel" key={label}>
                <small>{label}</small>
                <strong>{value}</strong>
              </div>
            ))}
          </div>
          <section className="panel timeline">
            <div className="panel-head">
              <h3>Stage activity</h3>
              <div className="legend">
                <span>
                  <ArrowUpRight size={15} color="#087f88" />
                  Forward
                </span>
                <span>
                  <ArrowDownLeft size={15} color="#ec572c" />
                  Backward
                </span>
                <span>
                  <i />
                  Idle
                </span>
              </div>
            </div>
            <div className="timeline-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Tick</th>
                    {data.ticks.map((_, i) => (
                      <th key={i}>{i}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.buffers.map((_, r) => (
                    <tr key={r}>
                      <th>Stage {r}</th>
                      {data.ticks.map((tick, i) => {
                        const cell = tick[r];
                        return (
                          <td
                            key={i}
                            className={
                              cell
                                ? cell.backward
                                  ? "backward"
                                  : "forward"
                                : "idle"
                            }
                            title={
                              cell
                                ? "Logical stage " +
                                  cell.stage +
                                  ", microbatch " +
                                  cell.micro
                                : "Idle"
                            }
                          >
                            {cell
                              ? (cell.backward ? "B" : "F") + cell.micro
                              : ""}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="explain">
              <Info size={16} /> Each cell shows the direction and microbatch
              number. This simulation excludes compute imbalance and network
              delays.
            </p>
          </section>
        </>
      )}
    </main>
  );
}
