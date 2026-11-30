import { useEffect, useState } from "react";
type Metrics = Record<string, number>;
type Summary = Record<
  string,
  Record<string, Record<string, Record<string, Metrics>>>
>;
export function Evaluation7() {
  const [summary, setSummary] = useState<Summary>();
  const [suite, setSuite] = useState("all");
  const [seed, setSeed] = useState("mean");
  useEffect(() => {
    fetch("/api/evaluation/v7")
      .then((r) => r.json())
      .then((r) => setSummary(r.summary))
      .catch(() => {});
  }, []);
  if (!summary) return null;
  const rows = Object.entries(summary[suite]).flatMap(([arm, modes]) =>
    Object.entries(modes).map(([mode, seeds]) => {
      const values = seed === "mean" ? Object.values(seeds) : [seeds[seed]];
      const mean = (key: string) =>
        values.reduce((sum, m) => sum + m[key], 0) / values.length;
      return { arm, mode, mean };
    }),
  );
  return (
    <details className="training evaluation">
      <summary>V7 · three-seed comparison and close approaches</summary>
      <p>
        602,112 steps per seed. Same actions, readiness gate, easy-case
        rehearsal and rewards; training overrides differ. Final checkpoints on
        the same 113 regression cases. Means are across seeds 42, 43 and 44;
        inspect individual seeds for variability.
      </p>
      <label>
        V7 evaluation suite{" "}
        <select value={suite} onChange={(e) => setSuite(e.target.value)}>
          <option value="all">All 113 cases</option>
          <option value="existing">Existing 73 cases</option>
          <option value="stress">Stress 40 cases</option>
        </select>
      </label>
      <label>
        Evaluation seed{" "}
        <select value={seed} onChange={(e) => setSeed(e.target.value)}>
          <option value="mean">Three-seed mean</option>
          {[42, 43, 44].map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </label>
      <div className="evaluation-table">
        <table>
          <thead>
            <tr>
              <th>Training overrides</th>
              <th>Inference filter</th>
              <th>Arrivals</th>
              <th>Collisions</th>
              <th>Safe arrivals</th>
              <th>Timeouts</th>
              <th>Runs inside 30 m</th>
              <th>Non-collision runs inside 20 m</th>
              <th>Time inside 20 m</th>
              <th>Rule-flagged runs</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ arm, mode, mean }) => (
              <tr key={arm + mode}>
                <th>{arm === "raw" ? "Off · V7" : "On · baseline"}</th>
                <td>{mode === "raw" ? "Off" : "On"}</td>
                <td>
                  {mean("arrivals").toFixed(1)} / {mean("cases")}
                </td>
                <td className={mean("collisions") ? "evaluation-danger" : ""}>
                  {mean("collisions").toFixed(1)}
                </td>
                <td>{mean("safe_arrivals").toFixed(1)}</td>
                <td>{mean("timeouts").toFixed(1)}</td>
                <td>{mean("near_miss_runs").toFixed(1)}</td>
                <td>{mean("collision_free_margin_breaches").toFixed(1)}</td>
                <td>
                  {mean("seconds_inside_margin").toFixed(1)} s (
                  {(mean("fraction_time_inside_margin") * 100).toFixed(3)}%)
                </td>
                <td>{mean("rule_flagged_runs").toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Clearance is between hull boundaries or hull and obstacle, using swept
        motion. Inside 30 m marks proximity; inside 20 m breaches the margin;
        zero or negative clearance is collision. Proximity counts include
        collision runs; the separate 20 m column excludes them. Safe arrival
        requires maintaining 20 m throughout. Thresholds are research choices,
        not COLREG certification. Duration counts any close contact once per
        simulated second; full reports also retain per-contact entry counts and
        seconds.
      </p>
    </details>
  );
}
