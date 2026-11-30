# Reproducing the Planning-track runs on a Windows PC with an NVIDIA GPU

This is the brief for a session working on the Windows machine (RTX 5070). The development so far
happened on an Apple M5; this page says what to set up, what to check first, and what to report back.

## Why this machine

The frozen policy is sensitive to how the scene is rendered. The course rendered its frames on NVIDIA
hardware with 4x anti-aliasing. Apple's renderer anti-aliases edges slightly differently, which moves
the policy's input by about 0.057 (RMS, latent / z_std), more than the 0.04 noise it was trained with.
On the Mac the course's own baseline planner scores 1.271 on the first 48 validation scenes (sampler
seed 0), against 1.583 / 1.417 / 1.562 in the course's published reports for the same scenes
(seeds 0 / 2 / 3). So the Mac is used for development only, and the numbers that go into the report
have to come from a machine that renders like the course's. The first job here is to find out
whether this one does.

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

Report the whole output: the `OpenGL renderer` line, the pixel differences, the policy input shift
and the verdict. Expected if the renderer matches: a shift well below 0.02. For comparison, the Mac
prints `OpenGL renderer: Apple M5`, 0.79% of pixels off by more than 8, and a shift of 0.057.
If the renderer line names anything other than the NVIDIA card (for example `GDI Generic`), the run
is not using the GPU for rendering; say so instead of going on.

## Step 2: the unit tests

```powershell
.venv\Scripts\python -W ignore -m unittest tests.test_gated tests.test_planner tests.test_assignment
```

30 tests pass on the Mac.

## Step 3: the baseline, for speed and for the score

```powershell
.venv\Scripts\python assignment\planning\sweep.py run baseline --scenes 48 --workers 8
```

Every episode is a separate process that shares the GPU; start with one worker per physical CPU
core (at most about 12) and adjust. The run prints a progress line about once a minute with
`agent_s`, `seconds` and `eta_minutes`, and at the end a table that puts the result next to the
course's published baseline on the same scenes. Report the table, the worker count, and the
per-episode `agent_s` and `seconds`. Interrupted runs resume: run the same command again.

What we want to learn: whether the baseline here comes out near the published 1.4–1.6 for these
scenes rather than the Mac's 1.27, and how long 900 episodes (300 scenes x seeds 0, 2, 3) would take.

## Step 4 (optional): a Linux container on the same machine

If Docker with the NVIDIA runtime is preferred: the container needs the graphics part of the driver
for EGL (`NVIDIA_DRIVER_CAPABILITIES=all`, `MUJOCO_GL=egl`), Python 3.12 and the same requirements.
Run `check_render.py` there too and report it separately; rendering under WSL/Docker may or may not
go through the NVIDIA driver, and the check is the way to tell.

## The planners in this branch

`sweep.py` knows them by name (`VARIANTS` at its top):

| name | what it is |
|---|---|
| `baseline` | the course's `GoalPlanningAgent`, 16 candidates |
| `gated` | baseline candidates and cost; the subgoal schedule is driven by what the camera shows (`progress.py`, `gated.py`) |
| `prompted` | `gated` plus candidates sampled from the frozen policy conditioned on reference latents, only on the way to the next box |
| `full` and its ablations | the earlier phase-tracking planner (`planner.py`); not better than the baseline |

Results on the Mac, first 48 scenes, seed 0: baseline 1.271, `gated` 1.250. Nothing has beaten the
baseline yet; `prompted` is being tested. Do not start long runs of these here before step 1 and
step 3 are reported.

## Sending results back

Reports land in `outputs\sweep\<kind>-<code hash>\` (ignored by git). Hand that folder back to the
owner, or, if they agree, commit it with `git add -f` to a separate branch and push it.
