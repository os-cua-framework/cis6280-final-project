# Official evaluation

Reports written by `assignment/training/planning/evaluate.py` for the runs reported in the write-up. The files
are stored byte for byte as written on the evaluation machine (Windows line endings; see `.gitattributes`).
Both runs: 300 validation scenes, sampler seeds 0, 2, 3 (900 episodes), target count 4, horizon 1795, planner
`--kind track` (`assignment/training/planning/tracking.py`), on Windows with an NVIDIA GeForce RTX 5070 and
8 workers. That machine renders like the course's (`assignment/planning/check_render.py`: policy input shift 0.0066).
The baseline planner's `agent_s` on the same GPU is 178.5 s per episode (150 scenes, seed 0, 8 workers).

## Reported run: `track-935edd5e`

| | |
|---|---|
| Code | commit `e4cf081` (the `code` field of every report; working tree clean) |
| Config | `{"candidates":16,"generate":16,"execute":1,"tau":0.25,"decode":64,"attempts":0}` |
| Mean boxes | **2.311** (seed 0: 2.383, seed 2: 2.263, seed 3: 2.287) |
| Episodes with 0 / 1 / 2 / 3 / 4 boxes | 30 / 153 / 329 / 283 / 105 |
| Episodes in which a box fell to the ground | 9.7% |
| `agent_s` per episode | 9.81 s mean, 16.7 s at most; it includes decoding the reference, which runs in the first `step()` |
| Ratio to the baseline planner's `agent_s` | 0.055 |

The command is in `track-935edd5e/commands.txt`. SHA-256 of the three reports:

```
6047e8778fa06ce3e9fd30dcb6d481e7aeaadce7b7e0fc6be807888ea37468c1  ...seed100000-n300-h1795.json
92ed40f8277bff413c0aa77dce1e6fded7c6db3c83061052448c1d860916364c  ...seed100000-n300-h1795.sample2.json
538e57be49cfd3dc6123d76e2262f88b08c86545def5f70e520be4c906538658  ...seed100000-n300-h1795.sample3.json
```

## Rehearsal of the held-out evaluation: `rehearsal-test100/`

The course computes Performance on 100 held-out scenes that it posts after the code freeze, as our score
minus the course planner's score on the same scenes. To check that the planner holds up on scenes we never
used, both planners were run on 100 other scenes: the first 100 scenes of the `test` split from seed 200000
on (200008 to 201180), sampler seeds 0, 2, 3. Their subgoal frames were made with the course's `goals.py`
(`assignment/planning/make_goals.py`; `goals.json` and `goals-preview.png` here, `goals.npz` 34,379,244 bytes,
SHA-256 `bad169302747686b3747e9b5ef1f6054a7ba97cc89edb38fba184ab00a200fec`). Nothing was tuned on these
scenes. Code `2b330f9` (agent code identical to `e4cf081`, hence the same folder hash), same Windows machine,
8 workers, the two runs back to back with nothing else running.

| | mean boxes (seed 0 / 2 / 3) | 0 / 1 / 2 / 3 / 4 boxes | ground falls | `agent_s` |
|---|---|---|---|---|
| `track` (reported config) | **2.227** (2.260 / 2.220 / 2.200) | 8 / 50 / 137 / 76 / 29 | 12.0% | 12.5 s |
| course planner | **1.367** (1.330 / 1.310 / 1.460) | 39 / 139 / 98 / 21 / 3 | 4.3% | 184.5 s |

Difference +0.860 boxes (paired bootstrap over the 300 episodes: +0.71 to +1.00; over the 100 scenes:
+0.68 to +1.04); `track` scores higher in 79 scenes, the same in 10, lower in 11. `agent_s` ratio 0.068.
On the validation scenes the difference to the course's published baseline is +0.90, so it did not shrink.
By the course's formula this would be 20/20 (full from +0.30).

`agent_s` is higher than in the validation run (12.5 s vs 9.8 s) because each sampler seed has 100 episodes
instead of 300: at the start of every seed the 8 workers decode at the same time on the one GPU, and those
episodes take 14 to 16 s. The validation run's first 100 episodes per seed average 11.6 s. Total time per
episode is the same (20.0 s vs 20.7 s); the rest is time moving between rendering and the agent, which share
the GPU. Expect about 12 s on the held-out run, which also has 100 scenes per seed.

`report.txt` is the output of `sweep.py report`; the commands are in each folder's `commands.txt`. SHA-256:

```
0f5a3d53e817342858c20fa41de31b71f9b7694a0369009dff2ec035ccfef697  track-935edd5e/...n100-h1795.json
05f120495ad6deefe9bdcc20bbf0f0b2b2df6c41379cfe9cd0c1bffa63804e1a  track-935edd5e/...n100-h1795.sample2.json
a4bba71a3e49625ed78268d9037ada771c6ae16dac6655f66241927099d2fc91  track-935edd5e/...n100-h1795.sample3.json
1da5bf500d3463238da176498b2c4f1ba49c1a8450f0397953ab7470303ff3d6  goal-9ed5bc44/...n100-h1795.json
adf6fa6de7b3a8d1a9a9dd1f91673e6acfbacc8f43d7d3270c2b677f37956fac  goal-9ed5bc44/...n100-h1795.sample2.json
c0c74e0cb36f1147844704c5b1055911a1e9d184d688d85d0b3aad42adca3cdc  goal-9ed5bc44/...n100-h1795.sample3.json
```

## Ablations and compute curve on held-out validation scenes: `ablation-heldout/`

Experiments A and B of the write-up. All runs use validation scenes 151 to 300 (`--start-seed 101647 --scenes 150`),
which never informed a design choice, sampler seeds 0, 2, 3, the reported configuration with one setting changed,
and the same Windows machine with 8 workers, one run at a time (2026-12-13). Code `d8aa008` and `9f8845a`; the two
commits differ only in `registered.py`, so `tracking.py` and `agent.py` are those of the official run (same folder
hash `track-935edd5e`). The course planner and the one-sample policy on these scenes are the course's published
episodes (1.344 and 1.247 mean boxes), not reruns.

| variant (`sweep.py` name) | mean boxes, 3 seeds (seed 0 / 2 / 3) | `agent_s` |
|---|---|---|
| `track`, the reported planner | **2.287** (2.413 / 2.227 / 2.220), all 450 episodes identical to the official run | 12.9 s |
| `track-blind`, decoding without registration | 1.124 (1.140 / 1.147 / 1.087) | 13.3 s |
| `servo-only`, registration without decoding (`--kind servo`, `registered.py`) | 1.209 (1.240 / 1.167 / 1.220) | 184.7 s |
| `track:{"decode":1}` | 0.936 (1.093 / 0.807 / 0.907) | 5.0 s |
| `track:{"decode":4}` | 1.569 (1.607 / 1.653 / 1.447) | 5.2 s |
| `track:{"decode":16}` | 2.127 (2.180 / 2.113 / 2.087) | 6.6 s |
| `track:{"decode":256}` | 2.362 (2.353 / 2.487 / 2.247) | 45.5 s |
| `track:{"decode":512}` | 2.282 (2.273 / 2.300 / 2.273) | 96.5 s |
| `track:{"ahead":0}`, no second registration before a grasp | 2.200 (2.140 / 2.333 / 2.127) | 13.0 s |
| `track:{"attempts":2}`, up to two regrasps | 2.253 (2.340 / 2.213 / 2.207) | 13.0 s |

The folders hold the reports, the episode caches (`partial.jsonl`) and `commands.txt`. `trace/` holds the
per-decision traces of the reported planner and of `servo-only` (written with `sweep.py --trace`); the traces of
the other variants, the logs of the run queue, and the 512 px frames and planner logs of single episodes
(`assignment/planning/render_cases.py`, folder `outputs/cases`) are on branch `windows-results`.
`rehearsal-test100/df-9ed5bc44/` adds the one-sample policy on the 100 test scenes.

## Earlier run, superseded: `track-2d614c85`

Commit `c9a606b`, config `{"candidates":16,"generate":16,"execute":1,"tau":0.25,"decode":16}` (16 decoding
samples per frame, up to two regrasps). Mean boxes 2.037 (2.080 / 2.040 / 1.990); 72 / 215 / 314 / 206 / 93
episodes with 0 to 4 boxes. Its reports give an `agent_s` of 0.79 s, which leaves the decoding out: at that
commit the reference was decoded in `reset()`, which `evaluate.py` does not time. Kept for the record; the
ablations on 150 scenes then showed that more decoding samples help and that regrasping does not.

```
34458ba932c8714cd6e1ae9185d93edf7db69b4df8bea73bf6874ada47711466  ...seed100000-n300-h1795.json
534515a2e9d8e8ee08668b70d8b68e133657230fb7d7639498bb6c287ef8382a  ...seed100000-n300-h1795.sample2.json
ccb9443cc9b69ee8e81f5ccebe98bb2125391c6cb61510da31221feb9c5f3b8b  ...seed100000-n300-h1795.sample3.json
```

## Experiments: `experiments/`

The `evaluate.py` reports behind the ablations, the compute curve and the earlier planners, copied byte for
byte from the branch `windows-results` (`outputs/sweep/`), each folder with a `commands.txt` that holds the
exact command of every run. Same machine, 8 workers, sampler seed 0. Folder names are
`<kind>-<hash of the agent code on the Windows checkout>`; the commit is the `code` field of each report.

| folder | commit | scenes | config (besides candidates 16, generate 16, execute 1, tau 0.25) | mean boxes | `agent_s` |
|---|---|---|---|---|---|
| `goal-9ed5bc44` | `838e3f6` | 48 | course planner | 1.417 | 181.3 |
| `goal-9ed5bc44` | `71e4a9f` | 150 | course planner | 1.533 | 178.5 |
| `event-57cb91d1` | `838e3f6` | 48 | `gated` | 1.354 | 180.9 |
| `event-467f211b` | `54703eb` | 48 | `gated`, placement counted once the hand lets go | 1.458 | 181.3 |
| `event-467f211b` | `54703eb` | 48 | `prompted` (`prompt` 8) | 1.104 | 199.7 |
| `event-3ef43048` | `d3f8fb6` | 48 | `replay` | 1.208 | 169.9 |
| `event-fd1f802b` | `71e4a9f` | 48 | `carry` (`replay`, `lead`, `carry`) | 1.208 | 143.6 |
| `track-317527b0` | `deeef39` | 150 | track, `decode` 16, registration needs both views | 1.900 | 0.8 * |
| `track-2d614c85` | `c9a606b` | 150 | track, `decode` 16 | 2.073 | 0.8 * |
| `track-2d614c85` | `c9a606b` | 150 | `register` 0 | 0.887 | 0.7 * |
| `track-2d614c85` | `c9a606b` | 150 | `ahead` 0 | 1.967 | 0.8 * |
| `track-2d614c85` | `c9a606b` | 150 | `attempts` 0 | 2.127 | 0.8 * |
| `track-2d614c85` | `c9a606b` | 150 | `decode` 1 | 0.907 | 0.8 * |
| `track-2d614c85` | `c9a606b` | 150 | `decode` 4 | 1.493 | 0.8 * |
| `track-2d614c85` | `c9a606b` | 150 | `decode` 64 | 2.300 | 0.8 * |
| `track-935edd5e` | `e4cf081` | 150 | `attempts` 0, `decode` 16 | 2.127 | 6.7 |
| `track-935edd5e` | `e4cf081` | 150 | `attempts` 0, `decode` 64 | 2.353 | 10.5 |
| `track-935edd5e` | `e4cf081` | 150 | `attempts` 0, `decode` 256 | 2.407 | 38.8 |
| `track-935edd5e` | `e4cf081` | 150 | `attempts` 0, `decode` 1024 | 2.287 | 181.8 |

\* Before commit `fe26f99` the reference was decoded in `reset()`, which `evaluate.py` does not time, so
these `agent_s` values leave the decoding out. Use the `e4cf081` rows for compute.

Traces, videos and run logs of these runs stay on `windows-results`.

## To disclose in the write-up

Changes to `evaluate.py` relative to the course's version (scenes, seeds, horizon, target count and metric are
untouched): new agent kinds (`phase`, `event`, `track`); `--resume`, a per-episode cache so that an interrupted run
continues; the rendering backend and the device are chosen by platform (EGL and CUDA on Linux as before, the
default OpenGL context and CUDA on Windows, CGL and MPS on a Mac).

Scripted controller: the camera servo that moves the wrist until the hand's image position matches the
reference frame's. (With `attempts` above 0 there is also a scripted finger reset before a grasp is replayed
again; the reported run has `attempts` 0.) The planner uses no simulator state, the episode seed only to seed
its own random numbers, and nothing specific to a scene. It works by following the reference run that the
subgoal frames show: the frozen policy, conditioned on those frames, decodes the reference's actions.
