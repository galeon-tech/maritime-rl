import { useEffect, useState } from "react";
export const versionLabel = (v: string) =>
  ({
    v7: "V7 · raw training · seed 42",
    v7s43: "V7 · raw training · seed 43",
    v7s44: "V7 · raw training · seed 44",
    v7f42: "V7 · filtered training · seed 42",
    v7f43: "V7 · filtered training · seed 43",
    v7f44: "V7 · filtered training · seed 44",
  })[v] || v.toUpperCase();
export type Checkpoint = {
  id: string;
  steps: number;
  label: string;
  version: string;
};
type Transition = {
  step: number;
  to_stage: number;
  label: string;
  reason: string;
};
type Episode = {
  episode: number;
  steps: number;
  total_reward: number;
  reached: boolean;
  collision: boolean;
  sample: string | null;
};
export function Training({
  checkpoints,
  selected,
  onCheckpoint,
  onSample,
  busy,
  onWatch,
  version,
  onVersion,
}: {
  checkpoints: Checkpoint[];
  selected: string;
  onCheckpoint: (id: string) => void;
  onSample: (id: number) => void;
  busy: boolean;
  onWatch: (
    kind: "checkpoints" | "episodes" | "suite" | "versions",
    samples: number[],
  ) => void;
  version: string;
  onVersion: (version: string) => void;
}) {
  const [episodes, E] = useState<Episode[]>([]),
    [sample, S] = useState(""),
    [error, Err] = useState(""),
    [transitions, Transitions] = useState<Transition[]>([]);
  useEffect(() => {
    let active = true;
    E([]);
    S("");
    Err("");
    Transitions([]);
    fetch(`/api/training/${version}`)
      .then((r) => {
        if (!r.ok) throw Error("Training history unavailable");
        return r.json();
      })
      .then((d) => {
        if (!active) return;
        E(d.episodes);
        Transitions(d.curriculum_transitions || []);
        const first = d.episodes.find((e: Episode) => e.sample);
        if (first) S(String(first.episode));
      })
      .catch((e) => {
        if (active) Err(String(e));
      });
    return () => {
      active = false;
    };
  }, [version]);
  const history = checkpoints.filter(
    (c) => c.version === version && c.id !== "original",
  );
  const bins = episodes
    .filter((_, i) => i % 50 === 0 || i === episodes.length - 1)
    .map((e) => {
      const window = episodes.slice(Math.max(0, e.episode - 99), e.episode + 1);
      return {
        steps: e.steps,
        reward: window.reduce((s, e) => s + e.total_reward, 0) / window.length,
        success: window.filter((e) => e.reached).length / window.length,
        collision: window.filter((e) => e.collision).length / window.length,
      };
    });
  const xmax = Math.max(1, ...bins.map((b) => b.steps)),
    lo = Math.min(0, ...bins.map((b) => b.reward)),
    hi = Math.max(1, ...bins.map((b) => b.reward));
  const line = (key: "reward" | "success" | "collision") =>
    bins
      .map(
        (b) =>
          `${40 + (b.steps / xmax) * 620},${key === "reward" ? 125 - ((b.reward - lo) / (hi - lo)) * 100 : 125 - b[key] * 100}`,
      )
      .join(" ");
  const visibleTransitions = transitions.filter((t) => t.step <= xmax);
  const markers = () =>
    visibleTransitions.map((t) => (
      <g
        key={t.step}
        aria-label={`Difficulty stage ${t.to_stage} at ${t.step.toLocaleString()} steps: ${t.label}, ${t.reason.replaceAll("_", " ")}`}
      >
        <title>{`Stage ${t.to_stage}: ${t.label} · ${t.step.toLocaleString()} steps · ${t.reason.replaceAll("_", " ")}`}</title>
        <line
          x1={40 + (t.step / xmax) * 620}
          x2={40 + (t.step / xmax) * 620}
          y1="20"
          y2="125"
          stroke="#97651e"
          strokeDasharray="4 3"
          opacity=".8"
        />
        <text
          x={43 + (t.step / xmax) * 620}
          y="16"
          fill="#97651e"
          style={{ fontSize: 11 }}
        >{`S${t.to_stage}`}</text>
      </g>
    ));
  return (
    <details className="training" open>
      <summary>
        Learning history · {episodes.length.toLocaleString()} completed episodes
      </summary>
      <p>
        {versionLabel(version)}
        {version.startsWith("v7") ? "." : " training run, seed 42."} Rewards
        differ between versions; compare arrival and collision rates, not return
        magnitudes. Curves show rolling means over up to 100 actual training
        episodes. Replay checkpoints on the same scenario to compare behaviour.
        V5 training curves include safety-filter interventions; they do not
        measure the unfiltered policy. V6 training executes proposed actions
        without overrides. V7 retains easier scenarios and advances only after
        readiness thresholds are met; filtered-training baselines are labelled
        separately.
      </p>
      {error && <p role="alert">{error}</p>}
      <label className="select-field">
        Training version
        <select
          value={version}
          disabled={busy}
          onChange={(e) => onVersion(e.target.value)}
        >
          <option value="v1">V1 · original generator</option>
          <option value="v2">V2 · expanded generator</option>
          <option value="v3">V3 · revised rewards + curriculum</option>
          <option value="v4">V4 · sustained traffic + COLREG rewards</option>
          <option value="v5">V5 · aligned rules + safety filter</option>
          <option value="v6">V6 · exact holds + unfiltered training</option>
          {["v7", "v7s43", "v7s44", "v7f42", "v7f43", "v7f44"].map((v) => (
            <option key={v} value={v}>
              {versionLabel(v)}
            </option>
          ))}
        </select>
      </label>
      <div className="movie-actions">
        <button
          disabled={busy || !checkpoints.some((c) => c.version === "v2")}
          onClick={() => onWatch("versions", [])}
        >
          Compare policy learning movies
        </button>
        <button
          disabled={busy || !history.length}
          onClick={() => onWatch("suite", [])}
        >
          Watch learning · rotating scenarios
        </button>
        <button
          disabled={busy || !history.length}
          onClick={() => onWatch("checkpoints", [])}
        >
          Watch learning · same scenario
        </button>
        <button
          disabled={busy || !episodes.some((e) => e.sample)}
          onClick={() =>
            onWatch(
              "episodes",
              episodes.filter((e) => e.sample).map((e) => e.episode),
            )
          }
        >
          Watch actual training episodes
        </button>
      </div>
      <p>
        V5, V6, V7 and cross-version checkpoint movies use scenario-specific
        deadlines and the selected safety-filter setting. Individual V1–V4
        movies retain the original protocol. Version comparison: checkpoints are
        ordered by training steps (V7 uses seed 42 representatives; other seeds
        are individually selectable), alternating available versions at matching
        steps. Denser snapshots and longer runs appear where available. Rotating
        scenarios: one encounter per checkpoint, cycling through canonical and
        sustained-traffic examples. Outcomes across different scenes are not a
        learning metric. Same scenario: evaluate each saved policy from
        untrained to final on your configured encounter. Actual training: play
        the sampled exploratory episodes on their original, changing scenarios.
        Movies autoplay at 30×; adjust speed below the map.
      </p>
      <div className="training-charts">
        <div>
          <strong>Training return</strong>
          <svg
            viewBox="0 0 700 155"
            role="img"
            aria-label="Training return over collected steps"
          >
            <path d="M40 20 V125 H660" stroke="#a1b8bf" fill="none" />
            {markers()}
            <polyline
              points={line("reward")}
              stroke="#168477"
              fill="none"
              strokeWidth="2"
            />
            <text x="0" y="28">
              {hi.toFixed(0)}
            </text>
            <text x="0" y="125">
              {lo.toFixed(0)}
            </text>
            <text x="40" y="148">
              0 steps
            </text>
            <text x="560" y="148">
              {xmax.toLocaleString()}
            </text>
          </svg>
        </div>
        <div>
          <strong>Arrival rate (green) · collision rate (red)</strong>
          <svg
            viewBox="0 0 700 155"
            role="img"
            aria-label="Training arrival and collision rates"
          >
            <path d="M40 20 V125 H660" stroke="#a1b8bf" fill="none" />
            {markers()}
            <polyline
              points={line("success")}
              stroke="#168477"
              fill="none"
              strokeWidth="2"
            />
            <polyline
              points={line("collision")}
              stroke="#bb5a40"
              fill="none"
              strokeWidth="2"
            />
            <text x="0" y="28">
              100%
            </text>
            <text x="0" y="125">
              0%
            </text>
            <text x="40" y="148">
              0 steps
            </text>
            <text x="560" y="148">
              {xmax.toLocaleString()}
            </text>
          </svg>
        </div>
      </div>
      {visibleTransitions.length > 0 && (
        <div className="curriculum-legend">
          <p>
            Dashed lines mark difficulty increases for new episodes. Rolling
            curves mix stages; easier cases remain in V4–V7.
          </p>
          <ul>
            {visibleTransitions.map((t) => (
              <li key={t.step}>
                <strong>
                  S{t.to_stage} · {t.step.toLocaleString()} steps:
                </strong>{" "}
                {t.label} (
                {t.reason === "residence_deadline"
                  ? "stage deadline; readiness threshold not met"
                  : t.reason.replaceAll("_", " ")}
                )
              </li>
            ))}
          </ul>
        </div>
      )}
      {history.length > 0 && (
        <label className="select-field">
          Checkpoint progression
          <input
            aria-label="Training checkpoint progression"
            type="range"
            min="0"
            max={history.length - 1}
            value={Math.max(
              0,
              history.findIndex((c) => c.id === selected),
            )}
            disabled={busy}
            onChange={(e) => onCheckpoint(history[Number(e.target.value)].id)}
          />
          <span>
            {checkpoints.find((c) => c.id === selected)?.label} · select a
            checkpoint, then run or compare below.
          </span>
        </label>
      )}
      <label className="select-field">
        Sampled actual training episode
        <select
          aria-label="Sampled actual training episode"
          value={sample}
          onChange={(e) => S(e.target.value)}
        >
          {episodes
            .filter((e) => e.sample)
            .map((e) => (
              <option key={e.episode} value={e.episode}>
                Episode {e.episode} · step {e.steps.toLocaleString()} ·{" "}
                {e.collision
                  ? "collision"
                  : e.reached
                    ? "arrived"
                    : "timed out"}{" "}
                · return {e.total_reward.toFixed(1)}
              </option>
            ))}
        </select>
      </label>
      <button
        disabled={busy || !sample}
        onClick={() => onSample(Number(sample))}
      >
        Replay actual training episode
      </button>
      <p>
        These are recorded exploratory actions, not checkpoint evaluations. All
        completed episode summaries are logged; trajectories are sampled once
        per recording interval. The original run has no intermediate history.
      </p>
    </details>
  );
}
