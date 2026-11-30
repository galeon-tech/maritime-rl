# Demo artifacts

Synthetic simulation data and project-trained PPO weights, covered by the root
MIT license. No external training datasets are included.

- `rl/`: V1–V4 final models, fixed-step V5/V6 checkpoints and all six V7 runs.
- `evaluation/`: frozen scenarios and paired evaluation summaries.
- `manifest.json`: file sizes and SHA-256 checksums, including nested manifests.

Install with `python tools/demo.py install`. Existing local runs are preserved.
Full runs in `results/rl/` take precedence over the compact demo.

To reproduce the bundle from completed local experiments:

```sh
python tools/demo.py package --output /tmp/maritime-demo
```

The output must be a new directory. Packaging verifies model hashes against the
reports and selects fixed training steps, not successful episodes. Full evaluation
traces stay local; see [experiment reproduction](../docs/experiments.md).
