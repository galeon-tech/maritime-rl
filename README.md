# Reinforcement Learning for Maritime Navigation

Train and evaluate a vessel-navigation policy in a 2D simulator. The agent chooses
course and speed while avoiding traffic and exclusion zones. A model-based safety
filter can check and replace its commands.

The project includes a [Gymnasium](https://gymnasium.farama.org/) environment, a synthetic scenario generator,
PPO training, planner baselines, paired evaluation and a React replay interface.

[![Navigation policy learning replay](docs/media/learning-demo.jpg)](docs/media/learning-demo.mp4)

[Watch the screen recording](docs/media/learning-demo.mp4) · Recorded from the React UI.

Watch checkpoint progression and recorded training episodes in the React UI.
See [experiment results and reproduction](docs/experiments.md).

## Run the demo

Requires Python 3.12 and Node.js 20.19+ or 22.12+ for the tested setup.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-rl.lock
pip install -e . --no-deps
npm --prefix web ci
npm --prefix web run build
python tools/demo.py install
python -m maritime.server
```

Open [localhost:4324](http://127.0.0.1:4324). Select a scenario, policy and filter
setting, then run or compare. The learning movie replays checkpoints or recorded
exploratory episodes. Training charts mark curriculum changes.

The bundled demo contains selected checkpoints and evaluation summaries. Full
training outputs are written to `results/rl/` and take precedence when present.
The server runs locally; the browser renders results from the Python engine.

The original non-learning planners can run with the Python standard library:

```sh
python3 -m maritime.cli --scenario head_on --trace --output /tmp/head-on.json
```

## Simulation

| Component | Current model |
| --- | --- |
| World | 2D coordinates in metres; x east, y north |
| Ownship | Position, heading, forward speed, yaw rate, steering angle and hull radius |
| Motion | Bounded acceleration/deceleration, steering rate limits and first-order yaw response |
| Control | Course and speed setpoints every 2 s; physics updates every 1 s |
| Traffic | Constant motion, scripted multi-leg manoeuvres, or simple cooperative/delayed responses |
| Geometry | Enclosing hull disks and static exclusion polygons; swept collision checks between samples |
| Outcomes | Arrival, hull collision, clearance-margin breach, or mission deadline |

Commands and motion are separate: changing the course setpoint does not instantly
rotate the vessel. The model has no pivoting at zero forward speed. Acceleration
command is not calibrated motor power or thrust.

Scenario JSON sets initial states, goals, contacts, polygons and traffic scripts.
Motion parameters are editable in the UI for non-learning planners. Trained
policies use their original dynamics and a 20 m clearance margin.

## Synthetic scenarios

Each episode is generated from a recorded seed. Variability includes:

- Up to eight traffic vessels, with different sizes, speeds, positions and headings.
- Head-on, shallow-angle crossing, overtaking and arbitrary bearing combinations.
- Encounters distributed along the route, including traffic that arrives later.
- Gradual course/speed changes, stops, cooperative responses and delayed reactions.
- Route length, initial ownship speed/heading, map rotation and exclusion geometry.

All contacts exist from the start. Later encounters come from their initial
positions and motion; vessels do not spawn in view. The current generator creates
at most one exclusion polygon, although the observation supports two.

Initial separation and static route geometry are checked. Dynamic solvability is
not guaranteed: some traffic combinations can leave no safe action.

Training progresses from clear routes to one contact, then obstacles and denser
manoeuvring traffic. V7 advances only when recent outcomes meet readiness
thresholds and retains 40% easier episodes. There is no forced promotion deadline.

## Learning

The current environment is **V7**, using [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) and a two-layer,
128-unit MLP. Earlier V1–V6 policies remain available for comparison.

**Observation: 205 values.** Features are normalised and mostly expressed relative
to ownship:

| Input | Values |
| --- | ---: |
| Ownship, goal, previous command and elapsed mission time | 10 |
| Eight contact slots: relative position/velocity, heading, radius, CPA and presence | 80 |
| Two quadrilateral exclusion zones and presence flags | 18 |
| Persistent encounter roles, initial course/speed, age and escalation | 88 |
| Mission budget and previous filter intervention | 2 |
| Previous rule/clearance penalty flags | 7 |

**Action: 105 joint categorical commands.** Sixteen course offsets include fine
±2° and ±5° corrections, combined with five speed setpoints or hold-current-speed.
Eight additional actions hold the exact course and speed recorded for a contact's
encounter duty; an inactive slot holds current motion. One action points toward
the goal at 3 m/s. These choices fix V5's inability to represent its ±3° stand-on
tolerance after small heading errors.

**Training:** four environments, 512 decisions per environment per rollout,
256-sample minibatches, 10 update epochs and discount factor 0.995. One training
step means one environment decision; the global counter increases by four per
vector step. V7 trains raw actions with readiness-gated progression and easy-case
rehearsal: 60% current difficulty, 20% clear navigation and 20% other earlier
stages (40% clear at stage 1). There is no forced promotion deadline.
Three seeds (42–44) receive 602,112 steps each. Matched filtered-training
baselines use the same settings, changing only training overrides.

```sh
python -m maritime.v7.experiment run --steps 602112 --output results/rl/my-v7-run
python -m maritime.server --v7-root results/rl/my-v7-run
```

Use a new output directory. Each run saves checkpoints, episode summaries and
sampled trajectories. CPU simulation and safety forecasts dominate runtime;
training uses four worker processes per run, with two runs scheduled concurrently.
Raw training retains safety rewards but skips replacement-command search.

## Rewards and penalties

| Term | Shared V5–V7 reward |
| --- | --- |
| Route progress | `30 × change in remaining route length / initial route length`; bounded per step by distance travelled |
| Arrival | +50 |
| Collision | −500 and episode termination |
| Mission deadline | −50 and episode termination |
| Time | −0.01 per simulated second |
| Clearance below 20 m | Negative normalised clearance deficit each second |
| Rule/forecast violation | −5 when a flag becomes active, then −0.2 per decision while active |
| Safety-filter intervention | 0 with overrides disabled; −1 per intervention with the filter enabled |

Rule/forecast penalties apply to the policy's proposed command, including when
the filter replaces it. Progress, clearance and terminal rewards use the resulting
executed trajectory. Proposed and executed violations are logged separately.

Deadlines depend on static route length and initial traffic, rather than a fixed
300 s for every scenario:

```text
max(120, 1.8 × route_length / reference_speed + 30 + min(180, 20 × nearby_contacts))
```

The reference speed is at most 3 m/s; nearby contacts start within 1 km. Budgets are rounded up to an even second and
fixed before the run. Each policy receives the same budget for a given case.
An external training cutoff is distinct from failing the mission deadline.

## Safety filter and encounter rules

Before applying a command, the filter forecasts 90 s of actuator-limited ownship
motion against constant-velocity traffic. It checks hull clearance, polygons and
scoped head-on, crossing, overtaking and stand-on obligations. Encounter duties
persist until vessels are opening and clear; stand-on escalation also considers
whether a modelled escape remains feasible.

If the command fails, the filter searches alternatives. If none passes, it
executes the best predicted-clearance fallback and records an infeasible decision.
That flag is a failure, not a safety guarantee.

Rewards, filtering and V5–V7 evaluation share these predicates. They are experimental
approximations of selected encounter rules, **not independent COLREG validation**.
The 20 m margin and timing/angle thresholds are research parameters, not statutory
limits. [IMO's COLREG overview](https://www.imo.org/en/ourwork/safety/pages/preventing-collisions.aspx)
provides the regulatory context.

## Evaluation

All comparisons use the same **113 scenarios: 73 existing cases and 40 stress
cases**, with shared deadlines and both raw and filtered inference. Stress cases
include dense, sustained, manoeuvring and reactive traffic.

V7 compares three seeds per training method. Its unfiltered policies average
74.7 arrivals and 22 collisions; with the inference filter, 88.7 arrivals and
0.7 collisions. More training has not established a consistently better policy.
See [results and reproduction](docs/experiments.md) for the full comparisons.

We measure arrivals, collisions, timeouts, rule flags, filter interventions and
close approaches. A *safe arrival* maintains at least 20 m hull clearance
throughout. We separately report non-collision passes inside that margin and
time spent close to traffic or obstacles. Neither metric certifies safety.

These are inspected regression cases, not fresh holdouts. Historical versions
have different training budgets and architectures; V7's paired experiment changes
only training overrides. Reactive traffic can follow different paths in response
to each policy.

## Gaps and assumptions

- **Perfect state:** every contact's position, heading, speed and size are known.
  There are no missed detections, false positives, occlusions, stale tracks or
  uncertain measurements. We do not assume that AIS alone supplies this state.
- **No perception pipeline:** a real system would need detection, association,
  tracking and fusion of camera/radar/AIS observations, including uncertainty,
  before producing a representation for the navigation policy.
- **Reduced physics:** no calibrated hydrodynamics, sway, reverse thrust, wind,
  current or waves. Traffic motion does not use a full vessel dynamics model.
- **Limited scene representation:** eight ordered contact slots and two
  quadrilateral polygons. More traffic and variable-size maps need a different
  encoder or explicit selection strategy.
- **Limited rule scope:** no full treatment of visibility, vessel status, narrow
  channels, traffic separation, lights/signals or every multi-vessel conflict.
- **Simulation evidence only:** neither policy nor filter is an operational
  autopilot or a safety-certified controller.

## Next steps

1. Add uncertain tracks, missed detections, latency and dropout. Represent position
   and velocity uncertainty explicitly instead of adding noise to perfect states.
2. Replace fixed contact slots with a masked set/attention encoder; compare against
   the current MLP on unchanged test cases.
3. Calibrate ownship and traffic dynamics; add current, wind and wave disturbances.
4. Speed up forecast calculations and test CPU scaling before larger training runs.
5. Evaluate multiple training seeds, fresh holdouts and adversarial encounters;
   examine failed missions and interventions, not just mean reward.
6. Connect a perception/tracking pipeline and validate with recorded sensor data.

## Code map

| Location | Responsibility |
| --- | --- |
| `maritime/core.py`, `routing.py`, `traffic.py` | Dynamics, geometry, static routing and traffic motion |
| `maritime/v6/` | Shared exact-hold actions and preserved V6 training |
| `maritime/v7/` | Readiness gating, rehearsal, paired seeds and close-approach evaluation |
| `maritime/v5/` | Preserved V5 environment and shared safety checks, filter and mission budgets |
| `maritime/rl/` | Generators, curriculum, history, checkpoint catalog and older experiment contracts |
| `maritime/planner.py`, `benchmark.py` | Non-learning baselines, scenario runner and legacy checks |
| `maritime/server.py`, `recording.py` | Local API and replay artifacts |
| `web/src/` | React controls, map rendering, learning history and comparison table |
| `tests/` | Physics, scenario generation, environment, filtering and replay checks |
| `artifacts/` | Compact public demo; full local runs live in `results/rl/` |

Versioned environments preserve checkpoint semantics; they are not independent
products. Use the V7 experiment command above for the current paired training
workflow. `python -m maritime.rl` exposes single-run V6 training and evaluation.

`tools/demo.py` handles packaging and installation. Generated runs stay in ignored `results/`;
only the curated `artifacts/` bundle is intended for distribution.

```sh
python -m unittest discover -s tests
npm --prefix web run build
```

## License

[MIT](LICENSE). Applies to project code and bundled project-generated artifacts.
Dependencies retain their own licenses.
