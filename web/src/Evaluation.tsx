import { useEffect, useState } from "react";
type Metrics = {
  cases: number;
  arrivals: number;
  collisions: number;
  timeouts: number;
  safe_arrivals: number;
  rule_flagged_runs: number;
  interventions: number;
  infeasible_decisions: number;
};
type Report = {
  pending?: boolean;
  protocol?: string;
  summary?: Record<string, Record<string, Metrics>>;
};
export function Evaluation({ version = "v5" }: { version?: "v5" | "v6" }) {
  const [report, Report] = useState<Report>(),
    [suite, Suite] = useState("existing");
  useEffect(() => {
    let active = true;
    fetch(`/api/evaluation/${version}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((r) => {
        if (active && r) Report(r);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [version]);
  if (!report?.summary) return null;
  const rows = Object.entries(report.summary[suite] || {});
  return (
    <details className="training evaluation">
      <summary>
        Paired evaluation · {version === "v6" ? "V5 vs V6" : "V1–V5"} · raw and
        filtered
      </summary>
      <p>
        Final checkpoints on identical scenario configurations and deadlines.
        {version === "v6"
          ? " V5 trained with the filter; V6 trained without overrides. Both used seed 42 and 602,112 steps. Their action spaces and training supervision differ, so this is not a single-factor ablation."
          : " V5 trained with the filter enabled; its raw result removes that protection. One training seed per version, with different architectures and training budgets."}
      </p>
      <label className="select-field">
        Evaluation suite
        <select value={suite} onChange={(e) => Suite(e.target.value)}>
          <option value="existing">Existing 73 cases</option>
          <option value="stress">Stress suite · 40 cases</option>
          <option value="canonical">Canonical encounters · 13 cases</option>
        </select>
      </label>
      <div className="evaluation-table">
        <table>
          <thead>
            <tr>
              <th>Policy</th>
              <th>Filter</th>
              <th>Arrived</th>
              <th>Collisions</th>
              <th>Safe arrivals</th>
              <th>Timeouts</th>
              <th>Executed-rule flags (runs)</th>
              <th>Interventions / infeasible</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([key, m]) => {
              const [version, mode] = key.split("_");
              return (
                <tr key={key}>
                  <th>{version.toUpperCase()}</th>
                  <td>{mode === "raw" ? "Off" : "On"}</td>
                  <td>
                    {m.arrivals}/{m.cases}
                  </td>
                  <td className={m.collisions ? "evaluation-danger" : ""}>
                    {m.collisions}
                  </td>
                  <td>
                    {m.safe_arrivals}/{m.cases}
                  </td>
                  <td>{m.timeouts}</td>
                  <td>{m.rule_flagged_runs}</td>
                  <td>
                    {m.interventions.toLocaleString()} /{" "}
                    {m.infeasible_decisions.toLocaleString()}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>
        Safe arrival means reaching the goal without breaching the 20 m
        hull-clearance margin. Rule flags are shared command/forecast
        diagnostics, not certification of COLREG compliance. Interventions and
        infeasible decisions are counted per control decision. These previously
        inspected cases are regression tests, not a new holdout.
      </p>
    </details>
  );
}
