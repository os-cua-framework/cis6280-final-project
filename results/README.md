# Official evaluation

Reports written by `assignment/training/planning/evaluate.py` for the runs reported in the write-up. The files
are stored byte for byte as written on the evaluation machine (Windows line endings; see `.gitattributes`).

| | |
|---|---|
| Planner | reference tracking, `--kind track` (`assignment/training/planning/tracking.py`) |
| Code | commit `c9a606b` (the `code` field of every report; working tree clean) |
| Scenes and seeds | 300 validation scenes, sampler seeds 0, 2, 3 (900 episodes), target count 4, horizon 1795 |
| Machine | Windows, NVIDIA GeForce RTX 5070, 8 workers; renders like the course's machine (`assignment/planning/check_render.py`: policy input shift 0.0066) |
| Mean boxes | **2.037** (seed 0: 2.080, seed 2: 2.040, seed 3: 1.990) |
| Episodes with 0 / 1 / 2 / 3 / 4 boxes | 72 / 215 / 314 / 206 / 93 |
| `agent_s` per episode | 0.79 s as written in these reports. At this commit the reference was decoded in `reset()`, which `evaluate.py` does not time, so this figure leaves the decoding out. From the wall-clock time (8 workers), the whole episode including decoding and the simulator took about 14 s of worker time. Later commits decode in the first `step()`, so that `agent_s` includes it. |
| Baseline planner's `agent_s` on the same GPU | 178.5 s (150 scenes, seed 0, 8 workers). Even counting the whole 14 s, the ratio is below 0.1 |

The command is in `track-2d614c85/commands.txt`. SHA-256 of the three reports:

```
34458ba932c8714cd6e1ae9185d93edf7db69b4df8bea73bf6874ada47711466  ...seed100000-n300-h1795.json
534515a2e9d8e8ee08668b70d8b68e133657230fb7d7639498bb6c287ef8382a  ...seed100000-n300-h1795.sample2.json
ccb9443cc9b69ee8e81f5ccebe98bb2125391c6cb61510da31221feb9c5f3b8b  ...seed100000-n300-h1795.sample3.json
```

Changes to `evaluate.py` relative to the course's version (scenes, seeds, horizon, target count and metric are
untouched): new agent kinds (`phase`, `event`, `track`); `--resume`, a per-episode cache so that an interrupted run
continues; the rendering backend and the device are chosen by platform (EGL and CUDA on Linux as before, the
default OpenGL context and CUDA on Windows, CGL and MPS on a Mac).

Scripted controllers used by the planner, to be reported in the write-up: the camera servo that moves the wrist
until the hand's image position matches the reference frame's, and the finger reset before a grasp is replayed
again. The planner uses no simulator state, no episode seed beyond seeding its own random numbers, and nothing
specific to a scene.
