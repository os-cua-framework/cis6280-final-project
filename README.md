# CIS 6280 final project, Planning track: following the reference run with the frozen models

This branch (`planner`) holds our work. `main` is the course's code, untouched; the course's own README
follows below, unchanged.

**Result.** Official evaluation, 300 validation scenes x sampler seeds 0, 2, 3 (900 episodes):
**2.311 mean boxes**, against 1.41 for the course's planner and 1.27 for a single policy sample.
Our planner needs 9.8 s per episode, 0.055 times the course planner's 178.5 s on the same GPU (the limit
is 3 times). The reports are in [`results/`](results/README.md).

**Grading.** Since the course's announcement of 2026-11-30 the Performance score is computed on 100
held-out scenes, not on the validation scenes: full marks for 0.30 boxes above the course planner's score
on those scenes. The code is frozen on 2026-12-14, the course posts the held-out command and subgoal
frames on 2026-12-15, and the held-out reports are due on 2026-12-17.

**Rehearsal on unseen scenes.** On 100 scenes we never used (the `test` split from seed 200000, subgoal
frames made with the course's `goals.py`), x sampler seeds 0, 2, 3: **2.227** for our planner against
**1.367** for the course's planner run on the same machine, a difference of +0.86 (95% interval +0.71 to
+1.00), where +0.30 gives full marks. Details in [`results/README.md`](results/README.md#rehearsal-of-the-held-out-evaluation-rehearsal-test100).

The report is not written yet (due 2026-12-14).

## What the planner does

The code is [`assignment/training/planning/tracking.py`](assignment/training/planning/tracking.py)
(`evaluate.py --kind track`). The world model, the policy and `goals.npz` are frozen and unchanged.

The course's planner samples 16 action chunks from the policy at every decision and executes the one whose
predicted latent is closest to the current subgoal frame. After a box is placed, the policy tends to stay
above the tower: none of its 16 samples goes for the next box, so no choice among them helps. Four
planners that only changed the subgoal schedule or the candidates did not beat it (table below).

The reported planner uses the frozen models differently:

1. **Decode.** The subgoal frames of an episode show a reference run of the same scene every 80 steps.
   Conditioned on subgoal frame m instead of the current camera frame, the frozen policy outputs what the
   reference did in the 80 steps after that frame. We draw 64 samples per frame and keep the one whose
   world-model prediction lands closest to frame m+1.
2. **Replay.** The chosen chunks are chained and executed.
3. **Register.** Replayed blindly, the chain drifts and fails. Before every grasp and every release, the
   wrist is moved until the hand's position in the two camera views equals its position in the reference
   frame. This is a scripted controller driven by the camera; it moves the wrist only.

The planner reads no simulator state, uses the episode seed only to seed its own random numbers, and has
nothing specific to a scene.

## Results

All numbers are from the official `evaluate.py`, run on a Windows PC with an RTX 5070 that renders like the
course's machine. The report files and the command behind each one are in `results/`.

**Official** (300 scenes x seeds 0, 2, 3; code `e4cf081`; config `decode` 64, `attempts` 0)

| | seed 0 | seed 2 | seed 3 | mean | `agent_s` per episode |
|---|---|---|---|---|---|
| ours | 2.383 | 2.263 | 2.287 | **2.311** | 9.8 s |
| course planner (published) | | | | 1.41 | 178.5 s on our GPU |

Episodes with 0 / 1 / 2 / 3 / 4 boxes: 30 / 153 / 329 / 283 / 105. A box fell to the ground in 9.7% of the
episodes (course planner: 1.3% on 150 scenes).

**What each part is worth** (150 scenes, seed 0; code `c9a606b`, 16 decoding samples, up to two regrasps)

| config | mean boxes |
|---|---|
| full | 2.073 |
| no camera registration (`register` 0) | 0.887 |
| one decoding sample per frame, no selection (`decode` 1) | 0.907 |
| 4 decoding samples (`decode` 4) | 1.493 |
| no second registration right before a grasp (`ahead` 0) | 1.967 |
| no regrasp after a missed grasp (`attempts` 0) | 2.127 |
| course planner | 1.533 |

Regrasping does not help, so the reported config leaves it out.

**Score against compute** (150 scenes, seed 0; code `e4cf081`, `attempts` 0). `decode` is the number of
samples decoded per reference frame.

| `decode` | mean boxes | `agent_s` per episode | times the course planner | episodes with a ground fall |
|---|---|---|---|---|
| 16 | 2.127 | 6.7 s | 0.04 | 4.7% |
| 64 (reported) | 2.353 | 10.5 s | 0.06 | 7.3% |
| 256 | 2.407 | 38.8 s | 0.22 | 16.7% |
| 1024 | 2.287 | 181.8 s | 1.02 | 14.7% |
| course planner | 1.533 | 178.5 s | 1 | 1.3% |

From 16 to 64 the gain is +0.227 (paired 95% interval +0.04 to +0.41). Above 64 the differences are within
noise (256 against 64: +0.053; 1024 against 64: -0.067).

**Planners that did not beat the course planner** (first 48 scenes, seed 0; course planner 1.417 there)

| planner | mean boxes |
|---|---|
| `gated`: subgoal schedule driven by what the camera shows (`gated.py`, `progress.py`) | 1.354, later version 1.458 |
| `prompted`: `gated` plus candidates sampled from the policy conditioned on reference frames | 1.104 |
| `replay`: `gated` plus a replayed move to the next box after each placement | 1.208 |
| `carry`: `replay` plus replayed moves to the first box and to the tower | 1.208 |

An earlier phase-tracking planner (`planner.py`) reached about 1.0 on 32 scenes in a development run on
Colab; its reports were not kept.

## Where things are

| path | what |
|---|---|
| `assignment/training/planning/tracking.py` | the reported planner |
| `assignment/training/planning/progress.py` | reads box events (a box left the table, the tower grew) from the camera frames |
| `assignment/training/planning/gated.py`, `planner.py` | the earlier planners, kept as negative results |
| `assignment/training/planning/evaluate.py` | the official evaluator with our changes (listed in `results/README.md`) |
| `assignment/planning/sweep.py` | runs named variants through `evaluate.py` and compares them with the published baseline |
| `assignment/planning/make_goals.py` | subgoal frames for scenes outside the validation set (the course's `goals.py`), to rehearse the held-out evaluation |
| `assignment/planning/check_render.py` | tells whether a machine renders like the course's |
| `assignment/planning/fetch_data.py` | downloads the frozen models, the subgoal frames and the published baseline reports |
| `assignment/planning/REPRODUCE.md` | setup on a Windows PC with an NVIDIA GPU |
| `assignment/planning/colab_planner.ipynb` | a Colab notebook with the same code (generated by `build_colab.py`) |
| `tests/test_tracking.py`, `test_gated.py`, `test_planner.py` | unit tests |
| `results/` | the official reports, under `results/experiments/` the reports behind the tables above, under `results/rehearsal-test100/` the run on 100 unseen scenes |
| branch `windows-results` | raw outputs of the evaluation PC: traces, videos, logs |

## Running it

Setup on Windows with an NVIDIA GPU is in [`assignment/planning/REPRODUCE.md`](assignment/planning/REPRODUCE.md);
the reported numbers come from that setup. The frozen policy is sensitive to the renderer: on a Mac the
code runs, but the course planner scores lower there, so Mac numbers are for development only.

```bash
python assignment/planning/fetch_data.py          # models, subgoal frames, published baseline reports
python -W ignore -m unittest tests.test_tracking tests.test_gated tests.test_planner tests.test_assignment
python assignment/planning/sweep.py run track --scenes 48 --workers 8      # about 3 minutes
python assignment/planning/sweep.py report track baseline --scenes 48
python assignment/planning/sweep.py run track --scenes 300 --seeds 0 2 3 --out results   # the official run
```

To rehearse the held-out evaluation on scenes outside the validation set, make their subgoal frames with
the course's `goals.py` and run both planners on them (about 2.5 hours, nearly all for the course planner):

```bash
python assignment/planning/make_goals.py --out dataset/goals/scripted-test100-every80 --split test --start-seed 200000 --scenes 100
python assignment/planning/sweep.py run track baseline --scenes 100 --seeds 0 2 3 --workers 8 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal
```

## Points for the report

- The camera servo is a scripted controller and has to be reported as one.
- `evaluate.py` was changed (new agent kinds, `--resume`, backend and device chosen by platform). Scenes,
  seeds, horizon, target count and metric are untouched.
- The method works by following the reference run that the subgoal frames show. It uses none of the
  shortcuts the grading post lists (a simulator in the agent, simulator state, rebuilding the scene from
  the seed, hard-coding by scene), but whether it fits the intent of the track should be checked with the
  course staff.
- Known failures: a box placed off-centre topples the tower (stacking a box on another succeeds in about
  two thirds of the attempts), and a box that is pushed over counts as taken, after which the hand carries
  nothing.

---

# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
