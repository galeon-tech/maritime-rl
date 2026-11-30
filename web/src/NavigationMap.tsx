import { useEffect, useState } from "react";
import type { VesselState, ReplayFrame, ReplayRun } from "./types";
import { runLabel, deg } from "./labels";
export function NavigationMap({
  r,
  f,
  comparison,
  learning,
}: {
  r: ReplayRun;
  f: ReplayFrame;
  comparison?: ReplayRun;
  learning?: string;
}) {
  const [zoom, Z] = useState(1),
    [all, A] = useState(false);
  useEffect(() => {
    Z(1);
  }, [r]);
  const points = [
    r.initial,
    r.goal,
    ...(comparison?.trace.map((f) => f.own) || []),
    ...r.trace.map((f) => f.own),
    ...r.polygons.flat().map((p) => ({ x: p[0], y: p[1] })),
  ];
  if (all)
    points.push(
      ...(r.initial_targets || [r.initial_target]),
      ...r.trace.flatMap((f) => f.targets || [f.target]),
    );
  const minx = Math.min(...points.map((p) => p.x)) - 60,
    maxx = Math.max(...points.map((p) => p.x)) + 60,
    miny = Math.min(...points.map((p) => p.y)) - 60,
    maxy = Math.max(...points.map((p) => p.y)) + 60;
  const scale = Math.min(1080 / (maxx - minx), 440 / (maxy - miny)) * zoom;
  const x = (n: number) => 600 + (n - (minx + maxx) / 2) * scale,
    y = (n: number) => 260 - (n - (miny + maxy) / 2) * scale;
  const path = (p: number[][]) =>
    p.map(([a, b]) => `${x(a)},${y(b)}`).join(" ");
  const crashed = f.clearance_m <= 0 || (r.collision && f.time >= r.elapsed_s);
  const arrived = !crashed && r.reached && f.time >= r.elapsed_s;
  const close = Number.isFinite(f.clearance_m) && f.clearance_m < r.margin_m;
  const warningColor = crashed
    ? "#ff5555"
    : arrived
      ? "#4aef89"
      : close
        ? "#ffc04d"
        : "#64dfca";
  const boat = (v: VesselState, color: string, label: string) => (
    <g>
      <circle
        cx={x(v.x)}
        cy={y(v.y)}
        r={v.radius * scale}
        fill="none"
        stroke={color}
      />
      <g transform={`translate(${x(v.x)} ${y(v.y)}) rotate(${deg(v.heading)})`}>
        <path
          d="M0 -15 Q8 -9 8 1 L7 13 Q0 16 -7 13 L-8 1 Q-8 -9 0 -15 Z"
          fill={color}
          stroke="#102c38"
          strokeWidth="1.5"
        />
        <rect x="-4" y="-2" width="8" height="9" rx="2" fill="#163b49" />
        <path d="M-4 -5 H4 M-3 10 H3" stroke="#163b49" strokeWidth="1.5" />
      </g>
      <text
        x={x(v.x) + (label === "OWN" ? -12 : 12)}
        y={y(v.y) - 12}
        textAnchor={label === "OWN" ? "end" : "start"}
        fill={color}
      >
        {label}
      </text>
    </g>
  );
  return (
    <div className="map">
      <div className="map-bar">
        <div>
          <button onClick={() => A(!all)}>
            {all ? "Fit route" : "Fit all tracks"}
          </button>
          <button
            aria-label="Zoom out"
            onClick={() => Z(Math.max(0.5, zoom / 1.3))}
          >
            −
          </button>
          <button
            aria-label="Zoom in"
            onClick={() => Z(Math.min(5, zoom * 1.3))}
          >
            +
          </button>
          <button onClick={() => Z(1)}>Reset view</button>
        </div>
      </div>
      <div
        className={`safety-status ${crashed ? "collision" : arrived ? "arrival" : close ? "too-close" : ""}`}
        role="status"
      >
        {crashed
          ? "✕ COLLISION"
          : arrived
            ? "✓ GOAL REACHED"
            : close
              ? "⚠ CLEARANCE MARGIN BREACHED"
              : "Clearance monitor"}
        {Number.isFinite(f.clearance_m) &&
          ` · ${f.clearance_m.toFixed(2)} m hull clearance / ${r.margin_m} m margin`}
      </div>
      <div className="map-telemetry">
        <div>
          <small>ENCOUNTER</small>
          <strong>{f.role.replaceAll("_", " ")}</strong>
        </div>
        <div>
          <small>ACTUAL SPEED / SETPOINT</small>
          <strong>
            {f.own.speed.toFixed(2)} / {f.speed.toFixed(2)} m/s
          </strong>
        </div>
        <div>
          <small>HEADING / COURSE SETPOINT</small>
          <strong>
            {deg(f.own.heading).toFixed(1)}° / {deg(f.course).toFixed(1)}°
          </strong>
        </div>
        <div>
          <small>STEP MIN. CLEARANCE</small>
          <strong>
            {Number.isFinite(f.clearance_m) ? f.clearance_m.toFixed(2) : "—"} m
          </strong>
        </div>
        <div>
          <small>PROPULSION: ACCEL. COMMAND</small>
          <strong>{f.acceleration_command?.toFixed(2) ?? "—"} m/s²</strong>
        </div>
        <div>
          <small>STEERING: COMMAND / ACTUAL</small>
          <strong>
            {f.steering_command === undefined
              ? "—"
              : ((f.steering_command * 180) / Math.PI).toFixed(1)}
            ° / {((f.own.steering * 180) / Math.PI).toFixed(1)}°
          </strong>
        </div>
        <small className="telemetry-note">
          Speed response and steering are rate-limited. Acceleration command is
          not measured motor power.
        </small>
      </div>
      <svg
        viewBox="0 0 1200 520"
        role="img"
        aria-label={`North-up vessel positions at ${f.time} seconds`}
      >
        <defs>
          <pattern
            id="grid"
            width="40"
            height="40"
            patternUnits="userSpaceOnUse"
          >
            <path
              d="M40 0 H0 V40"
              fill="none"
              stroke="#234553"
              strokeWidth=".6"
            />
          </pattern>
        </defs>
        <rect width="1200" height="520" fill="url(#grid)" />
        <text x="22" y="32" className="axis">
          N ↑
        </text>
        <text x="1080" y="495" className="axis">
          EAST →
        </text>
        {comparison && (
          <polyline
            points={path([
              [comparison.initial.x, comparison.initial.y],
              ...comparison.trace
                .slice(0, f.time)
                .map((s) => [s.own.x, s.own.y]),
            ])}
            fill="none"
            stroke="#c3a0ff"
            strokeWidth="2.5"
          />
        )}
        {r.polygons.map((p, i) => (
          <polygon key={i} points={path(p)} fill="#ed98773a" stroke="#f5a782" />
        ))}
        <polyline
          points={path([
            [r.initial.x, r.initial.y],
            [r.goal.x, r.goal.y],
          ])}
          fill="none"
          stroke="#7895a4"
          strokeDasharray="3 7"
        />
        <polyline
          points={path([
            [r.initial.x, r.initial.y],
            ...r.trace.slice(0, f.time).map((s) => [s.own.x, s.own.y]),
          ])}
          fill="none"
          stroke="#64dfca"
          strokeWidth="2.5"
        />
        <polyline
          points={path([
            [r.initial_target.x, r.initial_target.y],
            ...r.trace.slice(0, f.time).map((s) => [s.target.x, s.target.y]),
          ])}
          fill="none"
          stroke="#ffbe83"
          strokeWidth="2"
        />
        {(r.initial_targets || []).slice(1).map((v, j) => (
          <polyline
            key={j}
            points={path([
              [v.x, v.y],
              ...r.trace.slice(0, f.time).map((s) => {
                const t = s.targets![j + 1];
                return [t.x, t.y];
              }),
            ])}
            fill="none"
            stroke="#ffbe83"
            strokeWidth="1.5"
          />
        ))}
        <polyline
          points={path(f.projection)}
          fill="none"
          stroke="#64dfca"
          strokeDasharray="6 5"
          opacity=".65"
        />
        <circle
          cx={x(f.own.x)}
          cy={y(f.own.y)}
          r={(f.own.radius + r.margin_m) * scale}
          fill="#64dfca0b"
          stroke="#64dfca77"
          strokeDasharray="3 4"
        />
        {boat(f.own, warningColor, "OWN")}
        {(crashed || arrived || close) && (
          <circle
            cx={x(f.own.x)}
            cy={y(f.own.y)}
            r={Math.max(22, (f.own.radius + r.margin_m) * scale)}
            fill="none"
            stroke={warningColor}
            strokeWidth="3"
          />
        )}
        {crashed && (
          <text
            x={x(f.own.x) + 24}
            y={y(f.own.y) - 20}
            fill="#ff5555"
            fontSize="30"
            fontWeight="bold"
          >
            ✕
          </text>
        )}
        {arrived && (
          <text
            x={x(f.own.x) + 24}
            y={y(f.own.y) - 20}
            fill="#4aef89"
            style={{ fontSize: 30, fontWeight: "bold" }}
          >
            ✓
          </text>
        )}
        {(f.targets || [f.target]).map((v, j) => (
          <g key={j}>{boat(v, "#ffbe83", `T${j + 1}`)}</g>
        ))}
        <circle
          cx={x(r.goal.x)}
          cy={y(r.goal.y)}
          r="6"
          fill="none"
          stroke="#e4f0f2"
        />
        <text x={x(r.goal.x) + 12} y={y(r.goal.y) + 4} fill="#e4f0f2">
          GOAL
        </text>
        <line
          x1="25"
          y1="485"
          x2={25 + 50 * scale}
          y2="485"
          stroke="#91adbb"
          strokeWidth="2"
        />
        <text x="25" y="473" className="axis">
          50 m
        </text>
        {learning && (
          <g aria-label={learning} pointerEvents="none">
            <rect
              x="760"
              y="16"
              width="424"
              height="76"
              rx="10"
              fill="#0b2430"
              fillOpacity="0.95"
              stroke="#42616e"
            />
            <text
              x="1164"
              y="48"
              textAnchor="end"
              fill="#e5f2f4"
              fontSize="25"
              fontWeight="700"
            >
              {learning.match(/N = .*? training steps/)?.[0] || learning}
            </text>
            <text x="1164" y="74" textAnchor="end" fill="#9eb9c3" fontSize="14">
              {r.source
                ? `Recorded training · episode ${r.episode}`
                : "Policy checkpoint · training steps collected"}
            </text>
          </g>
        )}
      </svg>
      <div className="map-legend">
        <span className="teal">▲ {runLabel(r) || r.planner}</span>
        {comparison && (
          <span style={{ color: "#c3a0ff" }}>
            — {runLabel(comparison)} comparison
          </span>
        )}
        <span className="amber">▲ Target</span>
        <span>— Travelled path</span>
        <span>┄ Ownship projection · current command held for 40 s</span>
      </div>
    </div>
  );
}
