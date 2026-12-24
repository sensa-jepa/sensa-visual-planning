# Run an experiment with SenSa

Start with the [official H-JEPA evaluator](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/planning_eval.py). You run and edit the simulator, scoring code and recording tools on your own machine. SenSa returns one action per observation. Your program keeps the task outcomes and all recordings.

**Live access.** Sign in with [GitHub CLI](https://cli.github.com/) using a GitHub account that can comment on this repository. The client requests a session automatically. No invitation, manual approval or incoming port is required. You can also [verify the published results](verification/README.md#check-the-hosted-results) offline once you have downloaded the records.

## 1. Prepare an editable evaluator

Use a fresh Linux environment with Git, GitHub CLI, Python 3.13 and TLS-PSK support. The following example uses Ubuntu with CPU rendering.

```bash
git clone https://github.com/sensa-jepa/sensa-visual-planning.git
cd sensa-visual-planning
python3.13 -m venv .venv
source .venv/bin/activate
python -c 'import ssl; assert ssl.HAS_PSK'
sudo apt-get update
sudo apt-get install -y libosmesa6 libgl1 libgl1-mesa-dri libegl1 libegl-mesa0
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
bash verification/setup.sh pusht
python -m pip install imageio-ffmpeg==0.6.0 'Pillow>=10.1' 'cryptography>=46' websockets==16.0 scikit-learn==1.7.2
python -I -B research.py prepare
```

Live sessions use the scikit-learn version that wrote the AntMaze scaler. For historical GitHub replays, use the separate environment described in [Verification](verification/README.md).

Open **`research/planning_eval.py`**. The original checkout stays in `H-JEPA/`. Review `research/upstream.diff` to see the initial changes. [The preparation script](research.py) checks the source digest, defers the model-loading import, preserves task indices in subsets, sets the simulator random stream, connects the SenSa policy and records the final observation. Preparation refuses to overwrite an existing working directory. Use `--work` to maintain separate versions.

For another environment, run `python -I -B verification/fetch.py cube --data eval_trajs` once, substituting the identifier below. The evaluator checks the selected task file against the [pinned manifest](verification/protocol.json).

| Environment | Identifier | Action budget | Action coordinates |
|---|---|---:|---:|
| Visual AntMaze | `ant` | 350 | 8 |
| Push-T | `pusht` | 90 | 2 |
| FourRoom Distractors | `fourroom` | 210 | 2 |
| OGBench Cube | `cube` | 30 | 5 |

## 2. Run your version

Run `gh auth login --hostname github.com` once if you are signed out. Keep the terminal open while the controller is busy.

```bash
python -I -B research.py run --game pusht --tasks 5 --repetitions 2 --out trial-001
```

This example selects five distinct tasks and two distinct planning seeds, for ten episodes. Each task uses every selected seed. Choose 1–50 tasks and 1–3 repetitions. To specify exact pairs, replace the two count options with one or more `--pair SEED TASK` options, for example `--pair 42 0 --pair 44 12`. Each pair must be unique. Indices run from 0 to 49 and base seeds from 42 to 44. The controller checks the **150-episode maximum per model and session** independently. Choose a new output directory for each experiment.

**Independent planning seeds.** By default the planning seed is the base seed plus the task index, so it can give clues to the task. Add `--blind` to draw a fresh independent 64-bit planning seed for each episode. Task indices remain local in both modes. The images can still identify familiar tasks. This option tests sensitivity to the seed on the same public panel. The recorded seeds are reused by `--restore`.

**What is public?** The [client](verification/access.py) posts a temporary comment to the [session queue](https://github.com/sensa-jepa/sensa-visual-planning/issues/3) with your account name, environment and a one-time public key. It reads an encrypted reply and attempts to remove its comment automatically. Public notifications or copies may remain. Keep credentials and private data out of the thread.

**What goes to SenSa?** The [session](verification/session.py) sends the episode count and one planning seed per episode, then streams observations over an encrypted connection through a [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/). SenSa returns bounded actions and controller timings. Your evaluator code and recordings stay local.

**Availability.** This experimental service handles one session at a time. The queue waits for up to one hour. Active sessions allow 90 seconds of inactivity and up to 90 minutes in total. If the controller or relay is unavailable, retry later with a fresh output directory. An interrupted run cannot resume in the middle of an episode.

## 3. Inspect the results

Open **`trial-001/index.html`** locally. Playback speed is for display. Timing measurements use the live experiment.

| Output | Contents |
|---|---|
| MP4 and animated WebP | One recording per episode with current image, target, step counter and first success |
| `success.svg` and `latency.svg` | Cumulative goal attainment and median response time by action step |
| `episodes.csv` | Task, seed, success, first successful step, budget, evaluator time and recording |
| `actions.csv` | Action coordinates, controller time and round-trip time for every step |
| `summary.json` | Goal counts and median, 95th and 99th percentile latency |
| `panel.json` and `experiment.json` | Selected pairs, declared controller digest, upstream revision, evaluator, runner, settings and input digests |
| `goals-*.json` | Native termination flags at every step and the first successful action |
| `variations-*.json` | Native Gym subspace seeds for each Push-T reset |
| `seed-*/` | Metrics and per-task records from H-JEPA |

The controller receives the current and goal RGB images plus the 27 permitted sensor coordinates for Visual AntMaze. The simulator determines success locally. Controller times are reported by the service. Round trips are measured by the client and include communication. The controller digest is an operator declaration. The researcher can independently inspect the simulator, actions and scoring.

Save your edited evaluator, configuration and environment details with the results. The diff created during preparation describes the starting point. Record your subsequent changes separately. Changing the simulator, goal signal or budget changes how the results should be interpreted.

## Repeat a recorded initialization

Use a fresh editable evaluator created with this release. Keep all files in the original result directory unchanged. Run the same task twice with independent calls to the controller.

```bash
python -I -B research.py run --game ant --pair 43 7 --out trial-first
python -I -B verification/reproduction.py trial-first
python -I -B research.py run --game ant --restore trial-first --out trial-repeat
```

The original run records the simulator's generator states before the first reset. Visual AntMaze uses the action space while settling the start and goal. Push-T also records the variation draws. The second run restores the saved initialization on your computer. The controller receives fresh observations and returns new actions on every step. The same procedure works with the other environment identifiers. To restore a subset, repeat `--pair SEED TASK` for the recorded pairs you want. Keep the same task file, settings, evaluator and helper code.

Read `comparison.json` for the number of matching first successes, action vectors and MP4 files. Video bytes can vary between encoders. `receipt.json` lists SHA-256 digests of the local run files. It detects changes relative to the receipt. Anyone with write access to the folder could replace the receipt. Keep a separate copy of its digest when sharing results.

## Verify your session offline

After a completed run, use the same environment and the original, unedited simulator checkout. Both commands run locally without a service connection.

```bash
python -I -B verification/reproduction.py trial-001
python -I -B verification/recheck.py trial-001
```

The first command checks the local file inventory and the [service signature](verification/evidence.py). The service signs the session request including a fresh nonce, its declared controller digest, and the hashes of the observation stream and replies. The verifier compares every action and controller time in the CSV to the signed replies in `responses.bin`. The signature identifies the service key. The executable running on the operator's machine remains an operator declaration.

The second command applies the signed actions to the public simulator. The simulator recomputes native goal flags and the first successful action using the saved generator states and, for Push-T, the recorded reset draws. It then compares the reconstructed input stream against the signed digest. A different renderer or compression library can change that digest even if the outcome agrees. The local videos, scores and round-trip times belong to the researcher. Keep the entire folder and a separate copy of the SHA-256 digest of `receipt.json` when sharing results. These checks cover new live sessions. The published study records have their own [verification procedure](verification/README.md).
