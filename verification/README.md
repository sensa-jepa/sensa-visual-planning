# Verification protocol

The four environments use the [published evaluation tasks](https://huggingface.co/datasets/jepa-world-models/h-jepa/tree/cc05cb8d2aaf9aec0d5364d073c6369ff760b60b/eval_trajs) and the [pinned H-JEPA simulator](https://github.com/kevinghst/H-JEPA/tree/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7). The [editable experimental interface](../CLIENT.md) connects a researcher-controlled simulator to SenSa. The [original study](../episodes.csv) reached 600 goals in 600 closed-loop episodes. The [new Push-T replication](#push-t-reset-verification) reached 150 goals in 150 additional episodes. The two samples are reported separately.

<details>
<summary>Check both series locally</summary>

After cloning the repository, run these checks with Python 3.11 or later. They read the included episode records and need only the standard library.

```sh
python -I -B verification/verify_hosted.py
python -I -B verification/check_pusht.py
```

The [episode data](../episodes.csv) identify each trial by environment, base seed (42–44) and task index (0–49). The planner seeds its random stream with the sum of the base seed and the task index. Import the termination column as text to preserve leading zeros.

1. For each row, find the first 1 in the termination sequence. Its one-based position is the first successful step.
2. Count the nonempty replay entries and compare them with the original first successful steps.
3. Divide the first successful step by the sequence length to recover the fraction of the action budget used.

The [offline reader](../index.html) also calculates these totals. Open it from a downloaded copy of the repository. The command `python verification/figure.py` recreates the figure with Matplotlib.

</details>

## Push-T reset verification

[GitHub Actions · 150/150](https://github.com/sensa-jepa/sensa-visual-planning/actions/runs/51397506823/job/158807893040) · [Episode records](pusht_replay.csv) · [Input manifest](pusht_manifest.json)

SenSa reached **150/150 goals** in one complete replication. A GitHub-hosted simulator independently scored the recorded actions from the same initial conditions and reproduced **150/150**. The private controller ran during capture. GitHub ran the public simulator during verification.

| Measurement | Result |
|---|---:|
| Goals reached with live feedback | 150/150 |
| Goals reached under recorded actions | 150/150 |
| Matching first success and full termination sequence | 150/150 |
| Matching RGB sequences across all 90 steps | 150/150 |

This replication uses the same controller commitment and task file as the study. It covers task indices 0–49 once for each planning seed (42, 43 and 44). The evaluator records all 90 steps per episode, including actions after first success.

Gym draws native variation seeds at reset. The [recorder](reset_trace.py) captures them without changing the draw. The [checker](check_pusht.py) restores each draw and verifies all 13,500 actions, termination flags and RGB frame digests. A different draw can change an episode even when the planning seed and task index are identical.

<details>
<summary>Compare every row with the GitHub Actions log</summary>

The [workflow at the evaluated revision](../.github/workflows/pusht.yml) verifies the input digest before simulation. While GitHub retains the logs, run the following from the repository root with GitHub CLI and Python.

```sh
gh run view 51397506823 --repo sensa-jepa/sensa-visual-planning --log > pusht.log
python -I -B verification/check_pusht.py --log pusht.log
```

The check compares 150 ordered records and the SHA-256 digest of the result table. The digest is `1875b5076eb60b3e785a7306d41225b5337e0f7d3776301d94fef06e378886f9`.

</details>

The [earlier reset study](records/reset/pusht_replay.csv) has its own [input manifest](records/reset/pusht_manifest.json) and [workflow](records/reset/pusht.yml). Each study uses a complete panel.

## Original series replay

The original study recorded actions before native Push-T variation seeds were logged. Its fixed-action replay therefore uses a substitute reset seed for Push-T. The table below describes that replay only.

A [GitHub-hosted Ubuntu runner](https://github.com/sensa-jepa/sensa-visual-planning/actions/runs/51349297911) replayed the 600 recorded episodes on CPU. The [workflow at the evaluated commit](records/series.yml) processed the 12 groups in order. Each group consists of 50 tasks for one environment and one planning seed. Each task ran through its full action budget once.

| Environment | Episodes | Goals | Same first step | Same as local | Identical RGB | Actions | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Visual AntMaze | 150 | 150 | 150 | 150 | 0 | 52,500 | 2,926.92 |
| Push-T | 150 | 147 | 147 | 150 | 133 | 13,500 | 61.22 |
| FourRoom Distractors | 150 | 150 | 150 | 150 | 150 | 31,500 | 192.24 |
| OGBench Cube | 150 | 150 | 150 | 150 | 0 | 4,500 | 722.07 |
| **All four** | 600 | 597 | 597 | 600 | 283 | 102,000 | 3,902.46 |

The [episode file](hosted.csv) gives the first successful step in the original run, the local replay and the hosted replay. An empty step means the simulator did not register a success within the budget.

- **Same first step** counts hosted successes at the original controller's first successful step.
- **Same as local** requires the hosted and local replays to reach the goal at the same step or both to finish without reaching it.
- **Identical RGB** requires agreement with the complete original post-action image sequence. One differing byte is sufficient to break agreement. This check is stricter than task success.
- **Time** sums elapsed time inside the simulator evaluation, including environment initialization, recorded actions and observation checks. It excludes package installation and downloads. The controller does not run during replay.

### Check the hosted results

From the repository root, use Python 3.11 or later. No controller, simulator package or account is required to recount the CSV.

```sh
python -I -B verification/verify_hosted.py
```

The [checker](verify_hosted.py) matches each episode identifier against the [published records](../episodes.csv), recalculates the first successful step from the termination sequence and verifies all 600 comparisons. The recorded RGB comparison is a simulator output. Its input frames remain private.

The SHA-256 digest of `hosted.csv` with LF line endings is `9824d265a8368baabb41ceaa4934b1c697bb13f44783be50cb11bb4ef3ec30c4`. Compare it with the GitHub [job summary](https://github.com/sensa-jepa/sensa-visual-planning/actions/runs/51349297911/job/158640472909). While GitHub retains the logs, an authenticated GitHub CLI can retrieve the original records for an additional check.

```sh
gh run view 51349297911 --repo sensa-jepa/sensa-visual-planning --log > replay.log
python -I -B verification/verify_hosted.py --log replay.log
```

This second command reconstructs the CSV from all `SIM_OUTCOME` lines and compares the bytes and totals with the runner's `SIM_COMPLETE` summary. The [input manifest](series.json) identifies the archived action and initialization data by digest. The [hosted replay code](series.py) verifies the archive, the task roster and the output fields. Only the operator can supply the private sequences for a new full replay. The [four reference animations](../README.md#simulator-footage) illustrate the first task in each environment.

## Does the simulator reach the goal under the recorded commands?

[Public simulator check](../.github/workflows/replay.yml) runs on a GitHub-hosted machine. It uses task index 0 and base seed 42 from the published series in each environment. These are four of the 600 episodes in [episodes.csv](../episodes.csv). This maintainer workflow is independent of researcher sessions.

1. The workflow loads the pinned H-JEPA source and verifies the settings and task archive against [protocol.json](protocol.json).
2. The operator supplies one fixed action sequence per environment through a GitHub Actions secret. Its SHA-256 digest is public in [published.json](published.json), alongside the Gym generator states recorded before the original reset. Each sequence consists of row-major little-endian 32-bit floating-point commands. The checker rejects a different digest, an invalid length, nonfinite values and commands outside the permitted range.
3. [The evaluator](judge.py) applies the commands to the simulator. It records termination after every step and compares the first success with the simulator's own return value. It checks the full action budget, including steps after the first success.
4. The summary reports the observed first success, agreement with the reference step, and a comparison of the RGB frames after every action. The frame check computes SHA-256 over the concatenated hexadecimal SHA-256 digests of the individual RGB frames in chronological order. A single byte difference changes this comparison.

A matching first step can coexist with different RGB frames. Rendering, simulation and reset variation can affect the latter. GitHub has access to the command sequences while scoring them. The controller runs privately. The controller digest identifies the operator's declared software configuration. The simulator replay establishes the effect of those commands, while the origin of the commands remains an operator declaration.

### Simulator initialization

The evaluator restores the recorded Gym generator states before reset. For Push-T, it supplies the documented seed 42 only when the variation seed is missing, for the original series. The newer Push-T check restores the native draws. In the full series, the three Push-T misses were (base seed, task) (42, 10), (43, 17) and (44, 47). Their original first successes were steps 20, 71 and 26. The initial RGB images matched locally and the first post-action images differed. The original variation draws were not recorded. An identical initial image alone cannot establish identical simulator state.

Visual AntMaze samples actions while settling the initial state. The planner seed alone does not specify those samples.

### Inspect a run

Open the [four reference episodes](https://github.com/sensa-jepa/sensa-visual-planning/actions/runs/51357661578) and inspect the job summary. The field **replay first** gives the simulator's first success. **RGB frames match** compares the complete RGB sequence with the original recording. A setup error yields no measurement.

### Run the checker locally

The CSV checks work directly from public data. A local simulator replay of the reference sample also requires the corresponding command file from the operator. With those commands, use a fresh Python 3.13 environment on Linux. For MuJoCo, install Mesa with OSMesa support. From the repository root, use the following commands for Push-T.

```sh
bash verification/setup.sh pusht
python -I -B verification/test_judge.py
ACTION_WITNESS="$(base64 -w0 commands.f32)" python -I -B verification/replay.py pusht --hjepa H-JEPA --data eval_trajs
```

The local checker uses a loopback connection. For new experiments see [Researcher access](../CLIENT.md).
