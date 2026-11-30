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
