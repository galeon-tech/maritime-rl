# Experiments and reproduction

## Versions

| Version | Main change | Training steps | Observation/action contract |
| --- | --- | ---: | --- |
| V1 | Initial generator and PPO baseline | 200,704 | 108 values; clipped continuous course/speed actions |
| V2 | More varied synthetic scenarios | 200,704 | Same as V1 |
| V3 | Revised progress reward and fixed curriculum | 602,112 | Same as V1 |
| V4 | Sustained traffic, manoeuvres and adaptive curriculum | 602,112 | Same as V1 |
| V5 | Persistent encounters, aligned penalties, filter and scenario deadlines | 602,112 | 205 values; categorical course/speed actions |
| V6 | Exact encounter holds, fine course corrections; no training overrides | 602,112 | 205 values; 105 joint categorical actions |
| V7 | Readiness-only progression, easy-case rehearsal, matched raw/filtered training | 602,112 per seed | Same as V6 |

V1–V4 use two 64-unit hidden layers. V5 uses two 128-unit layers. Original V1–V6 runs use
seed 42; V7 uses seeds 42–44. V5 has a saved 200,704-step checkpoint for equal-budget inspection; the
main comparison uses each version's final checkpoint, without test-based selection.

The original V1 movie is an instrumented rerun. Its sampled exploratory episodes
are distinct from deterministic checkpoint evaluation. Full local histories take
precedence over the smaller bundled demo.

## V5 comparison

All 1,130 runs completed. Each cell below is **arrivals / collisions**; the remaining
cases timed out. Every version uses the same cases and scenario-specific deadlines.

| Policy | Existing 73, raw | Existing 73, filtered | Stress 40, raw | Stress 40, filtered |
| --- | ---: | ---: | ---: | ---: |
| V1 | 62 / 10 | 67 / 0 | 24 / 13 | 26 / 0 |
| V2 | 25 / 4 | 28 / 0 | 6 / 6 | 5 / 0 |
| V3 | 64 / 6 | 67 / 0 | 24 / 11 | 20 / 0 |
| V4 | 61 / 11 | 67 / 0 | 26 / 6 | 21 / 0 |
| V5 | 63 / 2 | 64 / 0 | 23 / 6 | 22 / 0 |

V5 improves unfiltered collision counts on existing cases, but does not dominate
the earlier policies. V1 and V3 with filtering complete more existing cases; V1
with filtering completes more stress cases. V5 and V4 have the same number of
unfiltered stress collisions, while V5 has fewer arrivals and more timeouts.

V5's filtered results have zero collisions, but include **27 timeouts**, three
stress cases with clearance-margin breaches, and **41 infeasible filter decisions**
across three stress cases. Its minimum stress clearance is 12.68 m, below the
20 m target. These are retained failures.

| V5 metric | Existing, raw | Existing, filtered | Stress, raw | Stress, filtered |
| --- | ---: | ---: | ---: | ---: |
| Arrivals maintaining the 20 m margin | 58 | 64 | 18 | 21 |
| Runs with executed rule/forecast flags | 46 | 0 | 39 | 3 |
| Filter interventions | 0 | 1,186 | 0 | 1,719 |
| Infeasible filter decisions | 0 | 0 | 0 | 41 |

Filtering remains important. Raw V5 still collides in eight cases and triggers
rule/forecast flags in 85. The filter's constant-velocity traffic prediction and
finite action search do not guarantee clearance against manoeuvring traffic.

V5 trained for 92.8 minutes in four sequential CPU environments, recording 4,216
completed episodes. Difficulty increased at steps 32,768, 98,304, 173,328 and
300,876. The first two transitions hit residence deadlines; the latter two met
the training readiness thresholds. Training outcomes include filter interventions.

The UI exposes the full summary. The bundled [report](../artifacts/evaluation/v5.json)
records case, source and checkpoint hashes. This is a single-seed comparison of
different experiment versions, not a controlled estimate of PPO or filter quality.

## Reproduce V5

Install the dependencies from the README. Outputs must use fresh paths.

```sh
python -m maritime.v5.train --steps 602112 --seed 42 --output results/rl/my-v5-run
python -m maritime.v5.evaluate \
  --checkpoint results/rl/my-v5-run/policy.zip \
  --cases artifacts/evaluation/existing-cases.json artifacts/evaluation/stress-cases.json \
  --output results/rl/my-v5-comparison/report.json --include-legacy --workers 2
```

Open that run and its matching report with:

```sh
python -m maritime.server --v5-run results/rl/my-v5-run --comparison results/rl/my-v5-comparison/report.json
```

The UI hides reports whose V5 checkpoint hash does not match the selected run.

The evaluator saves per-case metrics, compressed full trajectories, source hashes,
case hashes and checkpoint hashes. It caches runs only when scenario, policy,
filter setting and source fingerprint match. No failed or infeasible run is removed.

Historical training commands remain available. These write separate runs; the
main paired comparison uses the bundled baseline weights:

```sh
python -m maritime.rl.train --steps 200704 --seed 42 --history --output results/rl/retrained-v1
python -m maritime.rl.train --generator v2 --steps 200704 --seed 42 --history --output results/rl/retrained-v2
python -m maritime.rl.train --generator v2 --v3 --steps 602112 --seed 42 --history --output results/rl/retrained-v3
python -m maritime.rl.train --v4 --steps 602112 --seed 42 --history --output results/rl/retrained-v4
```

Historical V1–V4 reports used a 300 s limit. Those scores are not directly comparable
to the new scenario-specific protocol. The paired comparison reruns all policies.
Older policies retain their original time-feature scaling, which extends beyond
their original training range after 300 s.


## V6: unfiltered training and representable actions

V6 retains V5's 205-value observation, dynamics, generator, adaptive curriculum,
mission deadlines and safety reward coefficients. It changes two things:

- A joint 105-action space adds ±2°/±5° course corrections, eight exact per-contact
  encounter-holding commands and a direct-goal course command. Empty encounter
  slots hold current motion. The policy can represent the stand-on tolerance and
  arbitrary recorded encounter speeds.
- Training executes the proposed command without safety overrides. Collision,
  clearance and forecast-based encounter penalties remain. The expensive search
  for a replacement command is skipped; forecast computation is still required.

The final comparison evaluates V5 and V6 both raw and filtered on the same 73
existing and 40 stress cases, with identical deadlines. It uses final checkpoints,
602,112 steps and seed 42 for each. V6 uses four parallel environments; V5 ran
four environments sequentially. The action representation and supervision both
changed, so this does not isolate their individual effects.

```sh
python -m maritime.v6.train --steps 602112 --seed 42 --workers 4 --output results/rl/my-v6-run
python -m maritime.v6.evaluate \
  --checkpoint results/rl/my-v6-run/policy.zip \
  --cases artifacts/evaluation/existing-cases.json artifacts/evaluation/stress-cases.json \
  --output results/rl/my-v6-comparison/report.json --workers 4
python -m maritime.server --v6-run results/rl/my-v6-run --comparison-v6 results/rl/my-v6-comparison/report.json
```

The React interface preserves V1–V5 and adds V6 checkpoints, actual training
episodes, curriculum boundaries, rotating-scenario movies and a separate paired
V5/V6 results table. The V5 filter and scenario-specific protocol are shared.

### V6 result

Both policies were evaluated on the same 113 cases (452 runs including raw and
filtered modes). Counts below use the final checkpoint, not a selected best snapshot.

| Suite | Policy | Arrivals | Collisions | Timeouts | Runs with rule flags |
|---|---|---:|---:|---:|---:|
| Existing (73) | V5 raw | 63 | 2 | 8 | 46 |
| Existing (73) | V5 filtered | 64 | 0 | 9 | 0 |
| Existing (73) | V6 raw | 20 | 6 | 47 | 45 |
| Existing (73) | V6 filtered | 25 | 0 | 48 | 1 |
| Stress (40) | V5 raw | 23 | 6 | 11 | 39 |
| Stress (40) | V5 filtered | 22 | 0 | 18 | 3 |
| Stress (40) | V6 raw | 4 | 4 | 32 | 30 |
| Stress (40) | V6 filtered | 1 | 0 | 39 | 1 |

V6 regressed: unfiltered arrivals fell from 86 to 24 out of 113, and collisions
increased from eight to ten. Filtering removed collisions in this suite but did
not recover mission completion (26 arrivals, 87 timeouts). Fewer flagged stress
runs do not establish better navigation when most missions time out. The action
space fix makes compliant commands available; it does not ensure PPO learns them.

Training took 473.7 seconds (7.9 minutes), versus V5's recorded 92.8 minutes.
Parallel workers and removal of replacement-action search both changed, so this
is not an isolated filter-cost measurement. All 4,032 completed V6 training
episodes had zero intervention reward. All curriculum increases reached their
residence deadlines without meeting readiness thresholds. This is evidence to
revisit exploration and curriculum pacing before another run, not proof of a
specific failure cause. One seed cannot establish a general advantage of either
training approach. V5 and all earlier models remain available.

## V7: readiness gating and rehearsal

Three fresh seeds (42, 43, 44), 602,112 steps each, with matched raw and
filtered-training arms. Both use V6's 105 actions, 205 observations, unchanged
reward coefficients and PPO settings. Promotion requires the existing readiness
thresholds; residence deadlines no longer force advancement. At nonzero stages,
60% of episodes use the current stage, 20% clear navigation and 20% another
earlier stage (40% clear when the current stage is 1).

The final checkpoints are evaluated on the same 73 existing and 40 stress cases,
each with and without the inference filter: 1,356 runs. Training overrides are
the only arm setting that differs; resulting curriculum progress and sampled
training scenarios can differ. These are regression suites, not fresh holdouts.

Close-approach diagnostics use swept hull-to-hull or hull-to-obstacle clearance.
We record runs and contact entries inside 30 m, breaches inside 20 m, and time
inside each zone. Duration counts any contact once per simulated second.
Non-collision margin breaches are reported separately so collision totals do
not conceal dangerous passes. These thresholds are research choices.

```sh
python -m maritime.v7.experiment run --steps 602112 --output results/rl/my-v7-run
python -m maritime.server --v7-root results/rl/my-v7-run
```

All seeds and both training arms are selectable in the learning movie. The
default uses seed 42, chosen before evaluation. The
cross-version movie uses seed 42 representatives to limit length; select other
seeds individually. Previous models remain available.

### V7 final results

Means across three seeds, each evaluated on 113 identical cases.

| Training overrides | Inference filter | Arrivals | Collisions | Non-collision runs below 20 m | Safe arrivals |
|---|---|---:|---:|---:|---:|
| Off (V7) | Off | 74.7 | 22.0 | 23.3 | 55.0 |
| Off (V7) | On | 88.7 | 0.7 | 2.7 | 86.3 |
| On (matched baseline) | Off | 72.7 | 27.0 | 37.3 | 38.7 |
| On (matched baseline) | On | 88.0 | 0.7 | 3.3 | 85.7 |

Per-seed raw-training arrivals (42, 43, 44): 93, 68, 63. These are final checkpoints, not selected winners. Three seeds and inspected regression cases do not establish general safety.

Empty-water retention probe: 20 fixed cases, raw inference, no checkpoint selection.

| Training overrides | Seed | Arrivals at 200,704 steps | Arrivals at 602,112 steps |
|---|---:|---:|---:|
| raw | 42 | 20/20 | 20/20 |
| raw | 43 | 20/20 | 20/20 |
| raw | 44 | 20/20 | 20/20 |
| filtered | 42 | 20/20 | 20/20 |
| filtered | 43 | 20/20 | 20/20 |
| filtered | 44 | 20/20 | 20/20 |
