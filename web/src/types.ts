export type VesselState = {
  x: number;
  y: number;
  heading: number;
  speed: number;
  radius: number;
  steering: number;
};
export type ScenarioConfig = {
  own: VesselState;
  target: VesselState;
  goal: VesselState;
  polygons: number[][][];
  extras: VesselState[];
};
export type ReplayFrame = {
  training_steps?: number;
  decision?: {
    reason: string;
    focus_contact: string | null;
    contacts: {
      contact: string;
      role: string;
      tcpa_s: number;
      risk: boolean;
      escalation: boolean;
    }[];
  };
  nearest_contact?: string;
  targets?: VesselState[];
  steering_command?: number;
  acceleration_command?: number;
  time: number;
  own: VesselState;
  target: VesselState;
  role: string;
  course: number;
  speed: number;
  infeasible: boolean;
  clearance_m: number;
  projection: number[][];
};
export type ReplayRun = {
  evaluation_protocol?: string;
  mission_budget?: { seconds: number };
  safety_filter?: {
    interventions: number;
    infeasible_decisions: number;
    enabled: boolean;
  };
  training_version?: string;
  training_start_step?: number;
  training_steps?: number;
  source?: string;
  episode?: number;
  total_reward?: number;
  checkpoint?: string;
  run_id?: string;
  events: {
    time: number;
    kind: string;
    contact: string | null;
    clearance_m?: number;
  }[];
  near_miss_entries: number;
  initial_targets?: VesselState[];
  scenario: string;
  planner: string;
  initial: VesselState;
  initial_target: VesselState;
  goal: VesselState;
  polygons: number[][][];
  trace: ReplayFrame[];
  margin_m: number;
  reached: boolean;
  collision: boolean;
  elapsed_s: number;
  minimum_clearance_m: number;
  margin_violation: boolean;
  infeasible_replans: number;
  rule_checks: Record<string, boolean>;
  monitor_scope: string;
};
