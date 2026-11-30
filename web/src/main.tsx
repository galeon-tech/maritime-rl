import { Evaluation7 } from "./Evaluation7";
import { Evaluation } from "./Evaluation";
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { Training, versionLabel, type Checkpoint } from "./Training";
import type {
  VesselState,
  ScenarioConfig,
  ReplayFrame,
  ReplayRun,
} from "./types";
import { NavigationMap } from "./NavigationMap";
import { runLabel, deg, planners } from "./labels";
const names: Record<string, string> = {
  secondary_head_on: "Secondary head-on contact",
  stand_on_obstruction: "Stand-on + exclusion zone",
  traffic_turn: "Unexpected traffic turn",
  multi_crossing: "Multi-vessel crossing",
  multi_head_on: "Head-on + crossing traffic",
  head_on: "Head-on encounter",
  crossing_give_way: "Crossing · give way",
  crossing_stand_on: "Crossing · stand on",
  overtaking: "Overtaking a vessel",
  being_overtaken: "Being overtaken",
  static_obstacle: "Stationary obstruction",
  exclusion: "Exclusion zone",
  clear: "Open-water transit",
};
const descriptions: Record<string, string> = {
  secondary_head_on:
    "T1 is distant; T2 creates the head-on encounter. Tests whether all contacts influence decisions.",
  stand_on_obstruction:
    "Stand-on traffic with a polygon in the direct path. Tests safety checks before holding course.",
  traffic_turn:
    "T1 starts stationary and moves west at 20 seconds. The planner does not know the future manoeuvre.",
  multi_crossing:
    "Three targets: crossing traffic and an approaching vessel. Each contact has a persistent encounter role; arbitration remains experimental.",
  multi_head_on:
    "Two targets approach from different directions. Multi-vessel rule arbitration is experimental.",
  head_on:
    "Reciprocal courses. Inspect the starboard manoeuvre and passing clearance.",
  crossing_give_way:
    "A vessel approaches from starboard. Inspect whether ownship gives way and passes astern.",
  crossing_stand_on:
    "Ownship initially stands on. The target does not yield, testing escalation.",
  overtaking:
    "Ownship approaches a slower vessel from behind and must keep clear.",
  being_overtaken:
    "A faster target approaches without yielding. Inspect the response timing.",
  static_obstacle: "A stationary obstacle blocks the direct route.",
  exclusion:
    "A polygon blocks the direct route. Simple baselines do not avoid polygons.",
  clear: "No nearby traffic. Check route following and arrival.",
};
const pick = (v: VesselState) => ({
  x: v.x,
  y: v.y,
  heading: v.heading,
  speed: v.speed,
  radius: v.radius,
});
function Field({
  label,
  value,
  change,
  min,
  max,
  step = 0.1,
}: {
  label: string;
  value: number;
  change: (n: number) => void;
  min: number;
  max: number;
  step?: number;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <input
        type="number"
        required
        value={Number(value.toFixed(4))}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          if (e.target.value !== "" && Number.isFinite(e.target.valueAsNumber))
            change(e.target.valueAsNumber);
        }}
      />
    </label>
  );
}
function App() {
  const [experiments, Experiments] = useState(false);
  const [protocol, Protocol] = useState("v5"),
    [shield, Shield] = useState(true);
  const [checkpoints, CP] = useState<Checkpoint[]>([]),
    [checkpoint, SetCP] = useState("original"),
    [version, Version] = useState("v1"),
    [comparisons, Comparisons] = useState<ReplayRun[]>([]);
  const [film, Film] = useState<{ run: ReplayRun; label: string }[]>([]),
    [filmIndex, FilmIndex] = useState(0),
    [filmActive, FilmActive] = useState(false),
    [filmStatus, FilmStatus] = useState("");
  const [templates, T] = useState<Record<string, ScenarioConfig>>({}),
    [defaults, D] = useState<Record<string, number>>({}),
    [config, Cfg] = useState<ScenarioConfig>(),
    [model, M] = useState<Record<string, number>>({}),
    [scenario, S] = useState("head_on"),
    [planner, P] = useState("sampling"),
    [margin, Margin] = useState(20),
    [cruise, Cruise] = useState(3);
  const [r, Rset] = useState<ReplayRun>(),
    [i, I] = useState(0),
    [playing, Play] = useState(false),
    [rate, Rate] = useState(5),
    [busy, Busy] = useState(false),
    [error, ErrorSet] = useState(""),
    [runKey, Key] = useState("");
  useEffect(() => {
    if (/^(v5|v6|v7(?:s43|s44|f42|f43|f44)?)-/.test(checkpoint)) Protocol("v5");
  }, [checkpoint]);
  const request = {
    protocol,
    shield,
    scenario,
    planner,
    checkpoint,
    extras: config?.extras.map(pick),
    vessels: config
      ? {
          own: pick(config.own),
          target: pick(config.target),
          goal: pick(config.goal),
        }
      : {},
    model,
    margin,
    cruise_speed: cruise,
  };
  useEffect(() => {
    fetch("/api/templates")
      .then((r) => {
        if (!r.ok) throw Error("Unable to load scenarios");
        return r.json();
      })
      .then((d) => {
        CP(d.checkpoints || []);
        const latest = (d.checkpoints || [])
          .filter((c: Checkpoint) =>
            ["v4", "v5", "v6", "v7"].includes(c.version),
          )
          .sort(
            (a: Checkpoint, b: Checkpoint) =>
              b.version.localeCompare(a.version) || b.steps - a.steps,
          )[0];
        if (latest) {
          Version(latest.version);
          SetCP(latest.id);
        }
        T(d.scenarios);
        Cfg(d.scenarios.head_on);
        M(d.model);
        D(d.model);
      })
      .catch((e) => ErrorSet(String(e)));
  }, []);
  useEffect(() => {
    if (!playing || !r) return;
    const timer = window.setInterval(
      () =>
        I((n) => {
          if (n >= r.trace.length) {
            Play(false);
            return n;
          }
          return n + 1;
        }),
      1000 / rate,
    );
    return () => clearInterval(timer);
  }, [playing, rate, r]);
  useEffect(() => {
    if (!filmActive || !r || i < r.trace.length) return;
    const timer = window.setTimeout(() => {
      if (filmIndex + 1 >= film.length) {
        FilmActive(false);
        Play(false);
        return;
      }
      const next = filmIndex + 1;
      FilmIndex(next);
      Rset(film[next].run);
      I(0);
      Play(true);
    }, 1200);
    return () => clearTimeout(timer);
  }, [filmActive, r, i, filmIndex, film]);
  async function watchLearning(
    kind: "checkpoints" | "episodes" | "suite" | "versions",
    samples: number[],
  ) {
    if (!config) return;
    Busy(true);
    Play(false);
    FilmActive(false);
    ErrorSet("");
    Film([]);
    Comparisons([]);
    const scenes = Object.keys(templates).filter(
      (k) => !k.startsWith("eval-") && !k.startsWith("stress-"),
    );
    const entries =
      kind !== "episodes"
        ? checkpoints
            .filter(
              (c) =>
                (c.id !== "original" ||
                  (kind === "versions" &&
                    !checkpoints.some(
                      (other) =>
                        other.version === "v1" && other.id !== "original",
                    ))) &&
                (kind === "versions" || c.version === version) &&
                (kind !== "versions" ||
                  !c.version.startsWith("v7") ||
                  ["v7", "v7f42"].includes(c.version)),
            )
            .sort(
              (a, b) => a.steps - b.steps || a.version.localeCompare(b.version),
            )
            .map((c, index) => {
              const scene =
                kind === "suite" ? scenes[index % scenes.length] : scenario;
              return {
                id: c.id,
                scene,
                label: `${versionLabel(c.version)} · ${c.steps.toLocaleString()} training steps · ${names[scene] || scene}`,
              };
            })
        : samples.map((id) => ({
            id: String(id),
            scene: scenario,
            label: `Actual training episode ${id}`,
          }));
    const loaded: { run: ReplayRun; label: string }[] = [];
    try {
      for (const [index, entry] of entries.entries()) {
        FilmStatus(
          `Preparing learning movie ${index + 1} / ${entries.length}…`,
        );
        const movieProtocol =
          kind === "versions" ||
          /^(v5|v6|v7(?:s43|s44|f42|f43|f44)?)-/.test(entry.id)
            ? "v5"
            : "legacy";
        const response = await fetch(
          kind !== "episodes"
            ? "/api/run"
            : `/api/training/episodes/${entry.id}/${version}`,
          kind !== "episodes"
            ? {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(
                  kind === "suite"
                    ? {
                        scenario: entry.scene,
                        protocol: movieProtocol,
                        shield,
                        planner: "ppo",
                        checkpoint: entry.id,
                        model: defaults,
                        margin: 20,
                        cruise_speed: 3,
                      }
                    : {
                        ...request,
                        protocol: movieProtocol,
                        shield,
                        planner: "ppo",
                        checkpoint: entry.id,
                      },
                ),
              }
            : undefined,
        );
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Replay failed");
        loaded.push({ run: data, label: entry.label });
      }
      if (loaded.length) {
        Film(loaded);
        FilmIndex(0);
        Rset(loaded[0].run);
        I(0);
        Rate(30);
        FilmActive(true);
        Play(true);
        Key("");
      }
    } catch (e) {
      ErrorSet(String(e));
    } finally {
      Busy(false);
      FilmStatus("");
    }
  }
  function filmJump(index: number) {
    FilmIndex(index);
    Rset(film[index].run);
    I(0);
    FilmActive(true);
    Play(true);
  }
  async function execute(
    e: React.FormEvent,
    compare = false,
    compareVersions = false,
  ) {
    e.preventDefault();
    if (!config) return;
    Film([]);
    FilmActive(false);
    Busy(true);
    ErrorSet("");
    Play(false);
    const key = JSON.stringify({
      ...request,
      compare_versions: compareVersions,
    });
    try {
      const response = await fetch(compare ? "/api/compare" : "/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: key,
      });
      const data = await response.json();
      if (!response.ok) throw Error(data.error || "Simulation failed");
      Comparisons(compare ? data.runs : []);
      Rset(compare ? data.runs[1] : data);
      Key(JSON.stringify(request));
      I(0);
    } catch (e) {
      ErrorSet(e instanceof Error ? e.message : String(e));
    } finally {
      Busy(false);
    }
  }
  async function loadSample(id: number) {
    Film([]);
    FilmActive(false);
    Busy(true);
    Play(false);
    ErrorSet("");
    try {
      const response = await fetch(`/api/training/episodes/${id}/${version}`);
      const data = await response.json();
      if (!response.ok) throw Error(data.error);
      Rset(data);
      Comparisons([]);
      I(0);
      Key("");
    } catch (e) {
      ErrorSet(String(e));
    } finally {
      Busy(false);
    }
  }
  function choose(name: string) {
    S(name);
    Cfg(structuredClone(templates[name]));
  }
  function vessel(
    who: "own" | "target" | "goal",
    key: keyof VesselState,
    value: number,
  ) {
    Cfg((c) => (c ? { ...c, [who]: { ...c[who], [key]: value } } : c));
  }
  const f: ReplayFrame | undefined = r
    ? i
      ? r.trace[i - 1]
      : {
          time: 0,
          own: r.initial,
          target: r.initial_target,
          targets: r.initial_targets,
          role: "Awaiting first decision",
          course: r.initial.heading,
          speed: r.initial.speed,
          infeasible: false,
          clearance_m: NaN,
          projection: [],
        }
    : undefined;
  const jump = (n: number) => {
    FilmActive(false);
    Play(false);
    I(n);
  };
  return (
    <>
      <header>
        <a className="brand" href="/">
          GALEON <span>/</span> <b>Maritime RL Lab</b>
        </a>
        <span className="research">RESEARCH PREVIEW · 0.1</span>
      </header>
      <div className="intro">
        <div>
          <div className="eyebrow">AUTONOMOUS SURFACE VESSELS</div>
          <h1>Train a navigation agent.</h1>
          <p>
            Replay PPO checkpoints, compare policies and inspect their
            decisions.
          </p>
        </div>
        <div className="engine">
          ● Python engine <small>Local simulation · 2D</small>
        </div>
      </div>
      <main>
        <form className="configuration" onSubmit={execute}>
          <details className="config-drawer">
            <summary>Scenario and vessel configuration</summary>
            <div className="section-title">
              <span>01</span>
              <h2>Configure</h2>
            </div>
            <fieldset disabled={busy || !config}>
              <label className="select-field">
                Scenario
                <select
                  value={scenario}
                  onChange={(e) => choose(e.target.value)}
                >
                  {Object.keys(templates).map((k) => (
                    <option key={k} value={k}>
                      {names[k] || k}
                    </option>
                  ))}
                </select>
              </label>
              <p className="hint">{descriptions[scenario]}</p>
              <label className="select-field">
                Planner
                <select value={planner} onChange={(e) => P(e.target.value)}>
                  {Object.entries(planners)
                    .filter(([k]) => k !== "ppo" || checkpoints.length > 0)
                    .map(([k, v]) => (
                      <option key={k} value={k}>
                        {v}
                      </option>
                    ))}
                </select>
              </label>
              {checkpoints.length > 0 && (
                <label className="select-field">
                  PPO checkpoint
                  <select
                    value={checkpoint}
                    onChange={(e) => SetCP(e.target.value)}
                  >
                    {checkpoints
                      .filter((c) => experiments || c.version === "v7")
                      .map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.label}
                        </option>
                      ))}
                  </select>
                </label>
              )}
              <div className="two">
                <Field
                  label="Cruise speed · m/s"
                  value={cruise}
                  min={0.1}
                  max={model.max_speed || 12}
                  change={Cruise}
                />
                <Field
                  label="Clearance · m"
                  value={margin}
                  min={0}
                  max={100}
                  step={1}
                  change={Margin}
                />
              </div>
              {config &&
                (["own", "target"] as const).map((who) => (
                  <details key={who} open={who === "own"}>
                    <summary>
                      {who === "own" ? "Own vessel" : "Target vessel"}
                    </summary>
                    <div className="two">
                      <Field
                        label="East · m"
                        value={config[who].x}
                        min={-2000}
                        max={2000}
                        step={1}
                        change={(n) => vessel(who, "x", n)}
                      />
                      <Field
                        label="North · m"
                        value={config[who].y}
                        min={-2000}
                        max={2000}
                        step={1}
                        change={(n) => vessel(who, "y", n)}
                      />
                      <Field
                        label="Heading · °"
                        value={deg(config[who].heading)}
                        min={0}
                        max={360}
                        change={(n) =>
                          vessel(who, "heading", (n * Math.PI) / 180)
                        }
                      />
                      <Field
                        label="Initial speed · m/s"
                        value={config[who].speed}
                        min={0}
                        max={who === "own" ? model.max_speed : 12}
                        change={(n) => vessel(who, "speed", n)}
                      />
                      <Field
                        label="Hull disk radius · m"
                        value={config[who].radius}
                        min={0.5}
                        max={30}
                        change={(n) => vessel(who, "radius", n)}
                      />
                    </div>
                  </details>
                ))}
              {config?.extras.map((v, j) => (
                <details key={j}>
                  <summary>Additional contact T{j + 2}</summary>
                  <div className="two">
                    {(["x", "y", "heading", "speed", "radius"] as const).map(
                      (key) => (
                        <Field
                          key={key}
                          label={
                            {
                              x: "East · m",
                              y: "North · m",
                              heading: "Heading · °",
                              speed: "Speed · m/s",
                              radius: "Hull radius · m",
                            }[key]
                          }
                          value={key === "heading" ? deg(v[key]) : v[key]}
                          min={
                            key === "x" || key === "y"
                              ? -2000
                              : key === "radius"
                                ? 0.5
                                : 0
                          }
                          max={
                            key === "x" || key === "y"
                              ? 2000
                              : key === "heading"
                                ? 360
                                : key === "speed"
                                  ? 12
                                  : 30
                          }
                          change={(n) =>
                            Cfg((c) =>
                              c
                                ? {
                                    ...c,
                                    extras: c.extras.map((v, k) =>
                                      k === j
                                        ? {
                                            ...v,
                                            [key]:
                                              key === "heading"
                                                ? (n * Math.PI) / 180
                                                : n,
                                          }
                                        : v,
                                    ),
                                  }
                                : c,
                            )
                          }
                        />
                      ),
                    )}
                  </div>
                </details>
              ))}
              <details>
                <summary>Motion response</summary>
                <p className="hint">
                  Assumed limits, not a calibrated motor or mass model.
                </p>
                <div className="two">
                  {Object.entries({
                    max_speed: ["Max speed · m/s", 0.5, 12],
                    acceleration: ["Acceleration · m/s²", 0.02, 2],
                    deceleration: ["Deceleration · m/s²", 0.02, 2],
                    max_steering: ["Max steering · rad", 0.05, 1],
                    steering_rate: ["Steering rate · rad/s", 0.01, 0.5],
                    yaw_gain: ["Yaw gain", 0.005, 0.2],
                    yaw_time: ["Yaw response · s", 1, 10],
                  }).map(([key, [label, min, max]]) => (
                    <Field
                      key={key}
                      label={String(label)}
                      value={model[key] || 0}
                      min={Number(min)}
                      max={Number(max)}
                      step={0.001}
                      change={(n) => M((m) => ({ ...m, [key]: n }))}
                    />
                  ))}
                </div>
              </details>
              {config && (
                <details>
                  <summary>Destination</summary>
                  <div className="two">
                    <Field
                      label="Goal east · m"
                      value={config.goal.x}
                      min={-2000}
                      max={2000}
                      step={1}
                      change={(n) => vessel("goal", "x", n)}
                    />
                    <Field
                      label="Goal north · m"
                      value={config.goal.y}
                      min={-2000}
                      max={2000}
                      step={1}
                      change={(n) => vessel("goal", "y", n)}
                    />
                  </div>
                </details>
              )}
              <label className="select-field">
                Evaluation protocol
                <select
                  value={protocol}
                  onChange={(e) => Protocol(e.target.value)}
                >
                  <option
                    value="legacy"
                    disabled={/^(v5|v6|v7(?:s43|s44|f42|f43|f44)?)-/.test(
                      checkpoint,
                    )}
                  >
                    Original · fixed 300 seconds
                  </option>
                  <option value="v5">
                    Shared · scenario-specific deadline
                  </option>
                </select>
              </label>
              {protocol === "v5" && (
                <>
                  <label>
                    <input
                      type="checkbox"
                      checked={shield}
                      onChange={(e) => Shield(e.target.checked)}
                    />{" "}
                    Apply action safety filter
                  </label>
                  <p className="hint">
                    V5 trained with this filter; V6 trained without overrides.
                    Disable it to inspect the learned policy alone. V1–V4 retain
                    their original observation/time scaling; all policies use
                    the same scenario deadline. Filter failures remain visible.
                  </p>
                </>
              )}
              <button className="run" type="submit">
                {busy ? "Simulating…" : "Run simulation"} <span>→</span>
              </button>
              <button
                type="button"
                className="run"
                disabled={!checkpoints.length}
                onClick={(e) => execute(e, true)}
              >
                Compare sampling vs PPO
              </button>
              {experiments && (
                <button
                  type="button"
                  className="run"
                  disabled={!checkpoints.some((c) => c.version === "v2")}
                  onClick={(e) => execute(e, true, true)}
                >
                  Compare sampling / V1 / V2 / V3 / V4
                  {protocol === "v5" ? " / V5 / V6 / V7" : ""}
                </button>
              )}
              <p className="hint">
                PPO uses default dynamics, 3 m/s cruise and a 20 m margin.
                Scenario and contact edits apply to both methods.
              </p>
              <button
                className="restore"
                type="button"
                onClick={() => {
                  choose(scenario);
                  M({ ...defaults });
                  Cruise(3);
                  Margin(20);
                }}
              >
                Restore scenario defaults
              </button>
            </fieldset>
            {error && (
              <div role="alert" className="error">
                {error}
              </div>
            )}
            <p className="footnote">
              Perfect observations. Single-outboard approximation. No wind,
              waves or current.
            </p>
          </details>
        </form>
        <section className="workspace">
          <div className="workspace-heading">
            <div className="section-title">
              <span>02</span>
              <h2>
                {r
                  ? names[r.scenario] ||
                    (r.source ? "Actual training episode" : r.scenario)
                  : "Encounter workspace"}
              </h2>
            </div>
            <span className="pill">
              {r ? planners[r.planner] : "Ready to run"}
            </span>
          </div>
          {r?.mission_budget && (
            <div className="notice">
              Scenario deadline: {r.mission_budget.seconds}s · Safety filter{" "}
              {r.safety_filter?.enabled ? "enabled" : "disabled"} ·{" "}
              {r.safety_filter?.interventions} interventions ·{" "}
              {r.safety_filter?.infeasible_decisions} decisions without a
              feasible fallback
            </div>
          )}
          <label className="experiment-toggle">
            <input
              type="checkbox"
              checked={experiments}
              disabled={busy}
              onChange={(e) => {
                Experiments(e.target.checked);
                if (!e.target.checked) {
                  Version("v7");
                  const cp = checkpoints
                    .filter((c) => c.version === "v7")
                    .sort((a, b) => b.steps - a.steps)[0];
                  if (cp) SetCP(cp.id);
                }
              }}
            />{" "}
            Show research experiments
          </label>
          {experiments && (
            <>
              <Evaluation />
              <Evaluation version="v6" />
              <Evaluation7 />
            </>
          )}
          <Training
            experiments={experiments}
            checkpoints={checkpoints}
            selected={checkpoint}
            onCheckpoint={(id) => {
              SetCP(id);
              P("ppo");
            }}
            onSample={loadSample}
            busy={busy}
            onWatch={watchLearning}
            version={version}
            onVersion={(v) => {
              Version(v);
              const cp = checkpoints
                .filter((c) => c.version === v)
                .sort((a, b) => b.steps - a.steps)[0];
              if (cp) SetCP(cp.id);
            }}
          />
          {filmStatus && (
            <div className="notice" role="status">
              {filmStatus}
            </div>
          )}
          {film.length > 0 && (
            <div className="learning-movie">
              <strong>
                Learning movie · {filmIndex + 1} / {film.length}
              </strong>
              <p>
                {film[filmIndex].label} ·{" "}
                {i < r!.trace.length
                  ? "replaying"
                  : r!.collision
                    ? "Collision"
                    : r!.reached
                      ? "Arrived"
                      : "Timed out"}
              </p>
              <progress
                aria-label="Learning movie progress"
                value={filmIndex + 1}
                max={film.length}
              />
              <div>
                <button
                  disabled={busy || filmIndex === 0}
                  onClick={() => filmJump(filmIndex - 1)}
                >
                  Previous episode
                </button>
                <button
                  disabled={busy}
                  onClick={() => {
                    FilmActive(!filmActive);
                    Play(!filmActive);
                  }}
                >
                  {filmActive ? "Pause movie" : "Resume movie"}
                </button>
                <button
                  disabled={busy || filmIndex === film.length - 1}
                  onClick={() => filmJump(filmIndex + 1)}
                >
                  Next episode
                </button>
                <button disabled={busy} onClick={() => filmJump(0)}>
                  Restart movie
                </button>
              </div>
              <p>
                Every saved checkpoint or sampled episode, in order. Learning
                can regress; no outcomes are cherry-picked. Use playback speed
                below to fast-forward.
              </p>
            </div>
          )}
          {r &&
            !film.length &&
            !r.source &&
            JSON.stringify(request) !== runKey && (
              <div className="notice">
                Configuration changed. The view still shows the previous run.
                Run again to apply changes.
              </div>
            )}
          {!r || !f ? (
            <div className="empty">
              <div className="compass">
                N<br />↑
              </div>
              <h2>Your next manoeuvre starts here.</h2>
              <p>
                Choose an encounter and run the Python simulation.
                <br />
                Inspect trajectories, separation and rule checks.
              </p>
              <span>
                {Object.keys(templates).length} scenarios ·{" "}
                {checkpoints.length ? 4 : 3} planners · Editable vessel response
              </span>
            </div>
          ) : (
            <>
              {r.source && (
                <div className="notice">
                  Actual exploratory training episode {r.episode} · return{" "}
                  {r.total_reward?.toFixed(2)}. Recorded actions; not a
                  deterministic checkpoint replay.
                </div>
              )}
              {comparisons.length > 0 && (
                <div className="comparison-results">
                  {comparisons.map((c) => (
                    <button
                      key={c.checkpoint || c.planner}
                      onClick={() => {
                        Rset(c);
                        I(0);
                        Play(false);
                      }}
                      aria-pressed={
                        r.planner === c.planner && r.checkpoint === c.checkpoint
                      }
                    >
                      <strong>{runLabel(c)}</strong>
                      <span>
                        {c.collision
                          ? "Collision"
                          : c.reached
                            ? "Arrived"
                            : "Timed out"}{" "}
                        · {c.elapsed_s}s
                      </span>
                      <span>
                        Clearance {c.minimum_clearance_m.toFixed(2)} m{" "}
                        {c.margin_violation ? "· margin breach" : ""}
                      </span>
                    </button>
                  ))}
                </div>
              )}
              <NavigationMap
                r={r}
                f={f}
                learning={
                  r.planner === "ppo"
                    ? `${r.checkpoint?.startsWith("v7") ? versionLabel(r.checkpoint.split("-")[0]) : r.checkpoint?.startsWith("v6-") ? "V6" : r.checkpoint?.startsWith("v5-") ? "V5" : r.checkpoint?.startsWith("v4-") ? "V4" : r.checkpoint?.startsWith("v3-") ? "V3" : r.checkpoint?.startsWith("v2-") ? "V2" : r.source ? versionLabel(r.training_version || "v1") : "V1"} · N = ${(r.source ? (f.training_steps ?? r.training_start_step) : checkpoints.find((c) => c.id === r.checkpoint)?.steps)?.toLocaleString() ?? "unavailable"} training steps${r.source ? ` · episode ${r.episode}` : ""}`
                    : undefined
                }
                comparison={comparisons.find(
                  (c) =>
                    c.planner !== r.planner || c.checkpoint !== r.checkpoint,
                )}
              />
              <div className="playback">
                <button
                  className="play"
                  onClick={() => {
                    if (i === r.trace.length) I(0);
                    if (film.length) FilmActive(!playing);
                    Play(!playing);
                  }}
                >
                  {playing ? "Pause" : "Play"}
                </button>
                <button
                  aria-label="Previous second"
                  onClick={() => jump(Math.max(0, i - 1))}
                >
                  −1s
                </button>
                <button
                  aria-label="Next second"
                  onClick={() => jump(Math.min(r.trace.length, i + 1))}
                >
                  +1s
                </button>
                <input
                  aria-label="Replay time"
                  type="range"
                  min={0}
                  max={r.trace.length}
                  value={i}
                  onChange={(e) => jump(Number(e.target.value))}
                />
                <span className="time">
                  {i} / {r.elapsed_s}s
                </span>
                <select
                  aria-label="Playback speed"
                  value={rate}
                  onChange={(e) => Rate(Number(e.target.value))}
                >
                  {[1, 5, 15, 30, 60, 120].map((n) => (
                    <option key={n} value={n}>
                      {n}×
                    </option>
                  ))}
                </select>
              </div>
              <div className="events">
                <button
                  onClick={() =>
                    jump(
                      r.trace.reduce(
                        (best, f, j) =>
                          f.clearance_m < r.trace[best].clearance_m ? j : best,
                        0,
                      ) + 1,
                    )
                  }
                >
                  ↳ Minimum clearance
                </button>
                <button
                  disabled={!r.trace.some((f) => f.infeasible)}
                  onClick={() =>
                    jump(r.trace.findIndex((f) => f.infeasible) + 1)
                  }
                >
                  ↳ First infeasible decision
                </button>
                <button onClick={() => jump(0)}>Reset replay</button>
                {r.run_id && (
                  <a
                    href={`/api/runs/${r.run_id}.json`}
                    download={`navigation-${r.run_id}.json`}
                  >
                    Download saved run
                  </a>
                )}
              </div>
              <div className="events">
                <label>
                  Recorded events{" "}
                  <select
                    aria-label="Jump to recorded event"
                    value=""
                    onChange={(e) => jump(Number(e.target.value))}
                  >
                    <option value="">
                      {r.events.length} events · {r.near_miss_entries} near-miss
                      entries
                    </option>
                    {r.events.map((event, j) => (
                      <option key={j} value={event.time}>
                        {event.time}s · {event.kind.replaceAll("_", " ")}{" "}
                        {event.contact || ""}
                        {event.clearance_m === undefined
                          ? ""
                          : ` · ${event.clearance_m.toFixed(1)} m`}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              {f.decision && (
                <details className="decision">
                  <summary>
                    Decision: {f.decision.reason.replaceAll("_", " ")} · focus{" "}
                    {f.decision.focus_contact || "none"}
                  </summary>
                  <p>
                    Recorded at the last replan. Encounter labels are heuristic,
                    not a compliance verdict.
                  </p>
                  {f.decision.contacts.map((c) => (
                    <p key={c.contact}>
                      {c.contact}: {c.role.replaceAll("_", " ")} · CPA in{" "}
                      {c.tcpa_s.toFixed(1)} s{c.risk ? " · predicted risk" : ""}
                      {c.escalation ? " · escalation" : ""}
                    </p>
                  ))}
                </details>
              )}

              {f.infeasible && (
                <div className="error">
                  No feasible action found. Showing the controller’s fallback;
                  safety is not guaranteed.
                </div>
              )}
              <div className="results">
                <div>
                  <div className="section-title">
                    <span>03</span>
                    <h2>Run outcome</h2>
                  </div>
                  <strong className={r.collision ? "bad" : "outcome"}>
                    {r.collision
                      ? "Hull collision"
                      : r.reached
                        ? "Destination reached"
                        : "Time limit reached"}
                  </strong>
                  <p>
                    Minimum clearance{" "}
                    <b>{r.minimum_clearance_m.toFixed(2)} m</b> / margin{" "}
                    {r.margin_m} m
                  </p>
                  <p className={r.margin_violation ? "bad" : ""}>
                    {r.margin_violation
                      ? "Clearance margin breached"
                      : "Clearance margin maintained"}{" "}
                    · {r.infeasible_replans} infeasible replans
                  </p>
                </div>
                <div>
                  <h2>Rule checks</h2>
                  <p>{r.monitor_scope}</p>
                  {Object.entries(r.rule_checks).map(([k, v]) => (
                    <div className="check" key={k}>
                      <span className={v ? "good" : "bad"}>
                        {v ? "✓" : "✕"}
                      </span>
                      {k.replaceAll("_", " ")}
                    </div>
                  ))}
                  {!Object.keys(r.rule_checks).length && (
                    <p>
                      No applicable monitor results. This is not a compliance
                      pass.
                    </p>
                  )}
                </div>
              </div>
              <p className="footnote">
                Dashed line: hold the current command for 40 seconds using the
                same Python model. Not the planner’s candidate tree. Hull disks
                are to scale; vessel markers are enlarged.
              </p>
            </>
          )}
        </section>
      </main>
      <footer>
        GALEON / OPEN RESEARCH{" "}
        <span>
          Simulation evidence only. Not operational validation or certified
          COLREG compliance.
        </span>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
