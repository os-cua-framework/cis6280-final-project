# Running the Planning-track evaluation on a Windows PC with an NVIDIA GPU

The numbers in the README were produced with this setup (RTX 5070, Ryzen 7 9800X3D, 8 workers). The code
was developed on an Apple M5; this page says how to set up the Windows machine and what to check first.

## Why this machine

The frozen policy is sensitive to how the scene is rendered. The course rendered its frames on NVIDIA
hardware with 4x anti-aliasing. Apple's renderer anti-aliases edges slightly differently, which moves
the policy's input by about 0.057 (RMS, latent / z_std), more than the 0.04 noise it was trained with.
On the Mac the course's own baseline planner scores 1.271 on the first 48 validation scenes (sampler
seed 0), against 1.583 / 1.417 / 1.562 in the course's published reports for the same scenes
(seeds 0 / 2 / 3). So the Mac is used for development only, and the numbers that go into the report
have to come from a machine that renders like the course's. Step 1 checks that.

## Rules that must hold (from the course's grading post)

- Run the official `assignment/training/planning/evaluate.py`. Do not change the scenes, seeds,
  horizon, target count or metric. `sweep.py` below only calls it.
- Do not modify the frozen world model, the policy or `goals.npz`.
- No test-time shortcuts: no simulator inside the agent, no reading simulator state, no rebuilding
  the scene from the seed, no hard-coding by scene.
- Keep every JSON that `evaluate.py` writes and the exact command behind each number
  (`sweep.py` appends it to `commands.txt` next to the reports).

## Setup (native Windows, PowerShell)

Use native Windows Python first, not WSL: on Windows MuJoCo renders through the NVIDIA OpenGL driver.
Clone to a short path; report file names are long.

```powershell
git clone -b planner https://github.com/os-cua-framework/cis6280-final-project C:\cis6280
cd C:\cis6280
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements-worldmodel-lock.txt
# PyPI's Windows wheel of torch is CPU-only. Replace it with the CUDA build of the same
# version (2.14.0) using the install command from pytorch.org for this GPU.
.venv\Scripts\pip install -e . --no-deps
.venv\Scripts\python scripts\fetch_assets.py
.venv\Scripts\python assignment\planning\fetch_data.py
```

The repository is private; cloning needs the owner's GitHub login on this machine.
`evaluate.py` picks the device and the rendering backend by platform: EGL and CUDA on Linux,
the default OpenGL context and CUDA on Windows, CGL and MPS on a Mac.

## Step 1: does it render like the course's machine?

```powershell
.venv\Scripts\python assignment\planning\check_render.py
```

It prints the `OpenGL renderer` line, the pixel differences against the course's frames, the policy input
shift and a verdict. If the renderer matches, the shift is well below 0.02: the RTX 5070 gives 0.0066 with
no pixel off by more than 8. For comparison, the Mac prints `OpenGL renderer: Apple M5`, 0.79% of pixels
off by more than 8, and a shift of 0.057. If the renderer line names anything other than the NVIDIA card
(for example `GDI Generic`), the run is not using the GPU for rendering; stop there.

## Step 2: the unit tests

```powershell
.venv\Scripts\python -W ignore -m unittest tests.test_tracking tests.test_gated tests.test_planner tests.test_assignment
```

37 tests pass.

## Step 3: the baseline, for speed and for the score

```powershell
.venv\Scripts\python assignment\planning\sweep.py run baseline --scenes 48 --workers 8
```

Every episode is a separate process that shares the GPU; start with one worker per physical CPU
core (at most about 12) and adjust. The run prints a progress line about once a minute with
`agent_s`, `seconds` and `eta_minutes`, and at the end a table that puts the result next to the
course's published baseline on the same scenes. Interrupted runs resume: run the same command again.

On the RTX 5070 with 8 workers the baseline scores 1.417 on these 48 scenes (the published reports give
1.42 to 1.58 for them, depending on the sampler seed) and 1.533 on the first 150. One episode finishes
about every 24 s (each runs for about 3 minutes, `agent_s` about 180 s, sharing the GPU with the other
seven), so 48 scenes take about 19 minutes. The same config run twice gives different outcomes per
scene, so 48 scenes only resolve differences of about 0.3 boxes; compare planners on 150 scenes or more.

## Step 4 (optional): a Linux container on the same machine

If Docker with the NVIDIA runtime is preferred: the container needs the graphics part of the driver
for EGL (`NVIDIA_DRIVER_CAPABILITIES=all`, `MUJOCO_GL=egl`), Python 3.12 and the same requirements.
Run `check_render.py` there too and report it separately; rendering under WSL/Docker may or may not
go through the NVIDIA driver, and the check is the way to tell.

## The planners in this branch

`sweep.py` knows them by name (`VARIANTS` at its top); `name:{json}` overrides single options.

| name | what it is |
|---|---|
| `baseline` | the course's `GoalPlanningAgent`, 16 candidates |
| `track` | the reported planner (`tracking.py`): decoded reference, replay, camera registration; `decode` 64, `attempts` 0 |
| `track-blind` | `track` without the camera registration |
| `servo-only` | the course planner with `track`'s camera registration and no decoding (`registered.py`); registration frames come from the subgoal frames |
| `one-sample` | the course's one-sample policy (`--kind df`), no subgoals |
| `gated`, `prompted`, `replay`, `lead`, `carry`, `regrasp` | earlier planners on top of the baseline (`gated.py`); none beat it |
| `full` and its ablations | the first phase-tracking planner (`planner.py`); not better than the baseline |

```powershell
.venv\Scripts\python assignment\planning\sweep.py run track --scenes 150 --workers 8
.venv\Scripts\python assignment\planning\sweep.py report track baseline --scenes 150
.venv\Scripts\python assignment\planning\sweep.py run track --scenes 300 --seeds 0 2 3 --workers 8 --out results
```

The last line is the official run (900 episodes, about 40 minutes for `track`).

## Ablations on the held-out validation scenes

The ablations of the report use validation scenes 151 to 300, which never informed a design choice, with
sampler seeds 0, 2, 3 and the reported configuration, so that the full planner and the course planner on
exactly these episodes come from the official runs. Scene 151 of the validation split is seed 101647.

```powershell
python assignment\planning\sweep.py run servo-only track track-blind "track:{\"decode\":1}" "track:{\"decode\":4}" "track:{\"decode\":16}" "track:{\"ahead\":0}" --start-seed 101647 --scenes 150 --seeds 0 --workers 8 --trace --out outputs/ablation
```

The same command with `--seeds 2 3` (and without `track`, whose seeds 2 and 3 are in the official run) gives
the other two seeds.

## Scenes outside the validation set

The course grades on held-out scenes that it posts after the code freeze. To rehearse that, make subgoal
frames for scenes we never used (here the first 100 scenes of the `test` split from seed 200000 on) and
run both planners on them with sampler seeds 0, 2, 3. `make_goals.py` is the course's `goals.py` with the
rendering backend chosen by platform. These scenes are for checking only; nothing is tuned on them.

```powershell
python assignment\planning\make_goals.py --out dataset/goals/scripted-test100-every80 --split test --start-seed 200000 --scenes 100
python assignment\planning\sweep.py run track --scenes 100 --seeds 0 2 3 --workers 8 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal
python assignment\planning\sweep.py run baseline --scenes 100 --seeds 0 2 3 --workers 8 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal
python assignment\planning\sweep.py report track baseline --scenes 100 --seeds 0 2 3 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal
```

`track` takes about 15 minutes, the course planner about 2 hours.

## Where the results go

Reports land in `outputs\sweep\<kind>-<code hash>\` (ignored by git), next to a `commands.txt` with the
exact `evaluate.py` command of every run. The evaluation PC pushes them with `git add -f` to the branch
`windows-results`, never to `planner`; the reports used in the write-up are copied from there into
`results/` on `planner`, byte for byte. A Windows checkout has other code hashes in the folder names than
a Mac or Linux checkout (line endings).
