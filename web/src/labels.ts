import type { ReplayRun } from "./types";
export const planners: Record<string, string> = {
  ppo: "PPO · learned policy",
  sampling: "Trajectory sampling",
  cpa: "Simple CPA policy",
  waypoint: "Waypoint baseline",
};
export const runLabel = (r: ReplayRun) => planners[r.planner];
export const deg = (a: number) => ((a * 180) / Math.PI + 360) % 360;
