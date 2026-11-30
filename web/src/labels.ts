import type { ReplayRun } from "./types";
export const planners: Record<string, string> = {
  ppo: "PPO · learned policy",
  sampling: "Trajectory sampling",
  cpa: "Simple CPA policy",
  waypoint: "Waypoint baseline",
};
export const runLabel = (r: ReplayRun) =>
  r.planner === "ppo"
    ? `PPO · ${r.checkpoint?.startsWith("v5-") ? "V5" : r.checkpoint?.startsWith("v4-") ? "V4" : r.checkpoint?.startsWith("v3-") ? "V3" : r.checkpoint?.startsWith("v2-") ? "V2" : r.training_version?.toUpperCase() || "V1"}`
    : planners[r.planner];
export const deg = (a: number) => ((a * 180) / Math.PI + 360) % 360;
