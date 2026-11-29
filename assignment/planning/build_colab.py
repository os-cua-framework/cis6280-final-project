"""Regenerate colab_planner.ipynb from the planner sources in this repository.

The notebook is self-contained: two %%writefile cells carry planner.py and evaluate.py, so it
runs on Colab from the public course snapshot without access to this repository. Run this
script after editing either file:

    python assignment/planning/build_colab.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EMBED = ['assignment/training/planning/planner.py', 'assignment/training/planning/evaluate.py']

INTRO = '''# Planning track: reference-paced latent MPC

Switch the runtime to a GPU (**Runtime → Change runtime type → GPU**), set `MODE` in the first code cell, then **Runtime → Run all**.

| `MODE` | What runs |
|---|---|
| `"smoke"` | Our planner on 2 scenes with videos. Checks that everything works. |
| `"dev"` | Every variant in `DEV_VARIANTS` on the first `DEV_SCENES` validation scenes with sampler seed 0, in the listed order. |
| `"official"` | `OFFICIAL_VARIANT` on all 300 validation scenes with sampler seeds 0, 2 and 3 (the graded benchmark), plus the baseline planner on `BASELINE_TIMING_SCENES` scenes to measure its `agent_s` on the same GPU. |

Every run goes through the official `evaluate.py` with `--resume`: finished episodes are cached per (agent code, config, scene, seed). If Colab disconnects, run all cells again and it continues. Raising `DEV_SCENES` later, or switching to `"official"`, reuses every episode that was already run with the same code and config, so development runs of the final configuration are not wasted. Results go to Google Drive (`MyDrive/cis6280-final-project/results`) when `USE_DRIVE` is on.
'''

SETTINGS = '''MODE = "dev"          # "smoke" | "dev" | "official"
DEV_SCENES = 60       # dev mode: the first N validation scenes, sampler seed 0
DEV_VARIANTS = ["full", "baseline", "no-clock", "no-idle", "no-keep"]  # run in this order; names from VARIANTS
OFFICIAL_VARIANT = "full"
BASELINE_TIMING_SCENES = 100  # official mode: baseline scenes (seed 0) used for the agent_s reference
WORKERS = None        # episodes in parallel; None = one per CPU core
USE_DRIVE = True      # keep results on Google Drive so an interrupted run can resume

# name: (kind, agent keyword arguments) as passed to evaluate.py --kind / --configs
FULL = {"candidates": 32, "generate": 16, "execute": 1, "track": "phase", "clock": 1.0, "slack": 1.5, "keep": 4, "idle": 20}
VARIANTS = {
    "baseline": ("goal", {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}),
    "full": ("phase", FULL),
    # ablations: one change each
    "no-clock": ("phase", {**FULL, "clock": 0.0}),          # the schedule can freeze when the agent falls behind
    "no-idle": ("phase", {**FULL, "idle": 0}),              # no scripted recovery when the hand stops moving
    "no-keep": ("phase", {**FULL, "keep": 0}),              # no plan carried over between steps
    "threshold": ("phase", {**FULL, "track": "threshold"}), # the baseline's subgoal rule with our candidates
    "clock-only": ("phase", {**FULL, "track": "clock"}),    # subgoals on a fixed clock, no matching
    # extras to try
    "dense": ("phase", {**FULL, "dense": 1.0}),             # time-aligned cost at intermediate rollout steps too
    "drift": ("phase", {**FULL, "drifts": 32}),             # wrist-offset candidates while behind schedule
    "refine": ("phase", {**FULL, "refine": 1}),             # one refinement round in the policy's noise space
    "exec2": ("phase", {**FULL, "execute": 2}),             # replan every second block
    # compute curve
    "n8": ("phase", {**FULL, "candidates": 8}),
    "n16": ("phase", {**FULL, "candidates": 16}),
    "n64": ("phase", {**FULL, "candidates": 64}),
}
'''

INSTALL = '''import os, subprocess, sys
os.environ["MUJOCO_GL"] = "egl"
os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["HF_HUB_DISABLE_XET"] = "1"

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    print("installing system libraries", flush=True)
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    subprocess.check_call(["apt-get", "update", "-qq"], env=env)
    subprocess.check_call(
        ["apt-get", "install", "-y", "-qq", "libegl1", "libgl1", "libgles2", "libglib2.0-0", "ffmpeg"], env=env)

def missing(module):
    try:
        __import__(module)
        return False
    except Exception:
        return True

packages = [spec for module, spec in (("mujoco", "mujoco>=3.3,<4"), ("imageio_ffmpeg", "imageio[ffmpeg]>=2.30"),
                                      ("huggingface_hub", "huggingface_hub>=0.26"), ("matplotlib", "matplotlib"))
            if missing(module)]
if packages:
    print("installing", ", ".join(packages), flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *packages])

import torch
if not torch.cuda.is_available():
    raise RuntimeError("No GPU is visible. In Colab: Runtime → Change runtime type → GPU, then Runtime → Run all.")
print("cuda", torch.cuda.get_device_name(0), "| cpu cores", os.cpu_count(), flush=True)
'''

CODE = '''import tarfile
from pathlib import Path

# Base code: the course's public snapshot (commit 9540172, includes the hand assets). The next two
# cells write our planner.py and evaluate.py on top of it. If a Colab secret GH_TOKEN with access
# to the private repository exists, clone that instead, so reports record the exact commit.
REPO, BRANCH = "__REPO__", "__BRANCH__"
BASE = Path("/content") if Path("/content").exists() else Path.cwd()
MARKER = Path("assignment") / "training" / "planning" / "agent.py"

token = None
try:
    from google.colab import userdata
    token = userdata.get("GH_TOKEN")
except Exception:
    pass

ROOT = next((d for d in (BASE / "cis6280-final-project", BASE / "world-model-gym") if (d / MARKER).exists()), None)
if ROOT is None and token:
    ROOT = BASE / "cis6280-final-project"
    subprocess.check_call(["git", "clone", "-q", "--branch", BRANCH, f"https://{token}@github.com/{REPO}.git", str(ROOT)])
    subprocess.check_call(["git", "remote", "set-url", "origin", f"https://github.com/{REPO}.git"], cwd=ROOT)
if ROOT is None:
    from huggingface_hub import hf_hub_download
    print("downloading the course code snapshot", flush=True)
    archive = hf_hub_download("YongYong/cis6280-stack-world-models-v2", "code/world-model-gym.tar", repo_type="model")
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(BASE, filter="data")
        except TypeError:
            tar.extractall(BASE)
    ROOT = BASE / "world-model-gym"
if not (ROOT / MARKER).exists():
    raise FileNotFoundError(f"no code at {ROOT}")
os.chdir(ROOT)
if not (ROOT / "assets" / "sharpa" / "wave_01" / "right_sharpa_wave" / "right_sharpa_wave.xml").exists():
    print("downloading hand assets", flush=True)
    subprocess.check_call([sys.executable, "scripts/fetch_assets.py"])
print("code at", ROOT, "(git checkout)" if (ROOT / ".git").exists() else "(course snapshot)", flush=True)
'''

WEIGHTS = '''from huggingface_hub import hf_hub_download

MODELS, DATA = "YongYong/cis6280-stack-world-models-v2", "YongYong/cis6280-stack-datasets-v2"
WM = hf_hub_download(MODELS, "jepa/smwm-c3/model.pt", local_dir="checkpoints")
POLICY = hf_hub_download(MODELS, "policy/df-smwm-c1-sigma04/policy.pt", local_dir="checkpoints")
GOALS = hf_hub_download(DATA, "goals/scripted-val300-every80/goals.npz", repo_type="dataset", local_dir="dataset")
WM, POLICY, GOALS = (os.path.relpath(p, ROOT) for p in (WM, POLICY, GOALS))
print(WM, POLICY, GOALS, sep="\\n")

OUT = ROOT / "results"
if USE_DRIVE and IN_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT = Path("/content/drive/MyDrive/cis6280-final-project/results")
    except Exception as error:
        print("Google Drive is not mounted; results stay on this machine:", error)
OUT.mkdir(parents=True, exist_ok=True)
print("results in", OUT)
'''

RUN = '''import hashlib, json, shlex

WORKERS = WORKERS or os.cpu_count()
PLANNING = Path("assignment") / "training" / "planning"


def tag(config):
    return "_".join(f"{k}{v}" for k, v in sorted(config.items()))


def folder(kind):
    # OUT/<kind>-<hash of the agent code>: after a code change nothing resumes from stale episodes.
    files = [PLANNING / "agent.py"] + ([PLANNING / "planner.py"] if kind == "phase" else [])
    digest = hashlib.sha1(b"".join((ROOT / f).read_bytes() for f in files)).hexdigest()[:8]
    return OUT / f"{kind}-{digest}"


def evaluate(variant, scenes, seeds, videos=0, trace=False):
    # One run of the official evaluator for a named variant; reports go to folder(kind).
    kind, config = VARIANTS[variant]
    out = folder(kind)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    env.pop("PLANNER_TRACE_DIR", None)
    if trace and kind == "phase":
        env["PLANNER_TRACE_DIR"] = str(out / "trace" / tag(config))
    cmd = [sys.executable, "-m", "assignment.training.planning.evaluate", POLICY, "--world-model", WM,
           "--kind", kind, "--goals", GOALS, "--scenes", str(scenes), "--target-count", "4", "--horizon", "1795",
           "--sample-seeds", *map(str, seeds), "--configs", json.dumps(config, separators=(",", ":")),
           "--gpus", "0", "--workers", str(WORKERS), "--videos", str(videos), "--out-dir", str(out), "--resume"]
    line = shlex.join(["python", *cmd[1:]])
    print(f"=== {variant}: {line}", flush=True)
    with open(out / "commands.txt", "a") as f:
        f.write(line + "\\n")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for text in proc.stdout:
        print(text, end="", flush=True)
    if proc.wait():
        raise RuntimeError(f"evaluate.py exited with code {proc.returncode}")


if MODE == "smoke":
    PLAN = [("full", 2, [0])]
elif MODE == "dev":
    PLAN = [(variant, DEV_SCENES, [0]) for variant in DEV_VARIANTS]
elif MODE == "official":
    PLAN = [(OFFICIAL_VARIANT, 300, [0, 2, 3]), ("baseline", BASELINE_TIMING_SCENES, [0])]
else:
    raise ValueError(MODE)
for variant, scenes, seeds in PLAN:
    evaluate(variant, scenes, seeds, videos=0 if MODE == "official" else 4, trace=MODE != "official")
'''

REPORT = '''import glob
import numpy as np

PUBLISHED = {"one sample, no goal (published)": 1.27, "baseline planner (published)": 1.41}


def load(variant, scenes, seeds):
    # Episodes {(scene, sample seed): record} of the finished reports for this variant and scene count.
    kind, config = VARIANTS[variant]
    found = {}
    for path in sorted(glob.glob(str(folder(kind) / "*.json"))):
        report = json.load(open(path))
        if report.get("config") == config and len(report["episodes"]) == scenes and report["sample_seed"] in seeds:
            found.update({(e["scene_seed"], report["sample_seed"]): e for e in report["episodes"]})
    return found


def paired(eps, ref):
    both = sorted(set(eps) & set(ref))
    diff = np.array([eps[k]["max_placed"] - ref[k]["max_placed"] for k in both])
    boot = np.random.default_rng(0).choice(diff, (5000, len(diff))).mean(1)
    return len(both), diff.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def trace_summary(variant):
    kind, config = VARIANTS[variant]
    files = glob.glob(str(folder(kind) / "trace" / tag(config) / "*.npy")) if kind == "phase" else []
    if not files:
        return None
    rows = np.concatenate([np.load(f) for f in files])  # phase, raw_phase, path_distance, behind, best, median, choice, surprise
    planned = rows[~np.isnan(rows[:, 4])]
    starts = sum(int(np.sum((t[1:, 6] == 3) & (t[:-1, 6] != 3))) for t in map(np.load, files))
    return (f"{variant}: {len(files)} traced episodes; behind schedule on {rows[:, 3].mean():.0%} of blocks; "
            f"{starts / len(files):.1f} idle recoveries per episode ({np.mean(rows[:, 6] == 3):.0%} of blocks); planned chunks came from "
            f"a fresh sample {np.mean(planned[:, 6] == 0):.0%}, the kept plan {np.mean(planned[:, 6] == 1):.0%}, "
            f"a drifted copy {np.mean(planned[:, 6] == 2):.0%}")


def summarize():
    runs = {variant: load(variant, scenes, seeds) for variant, scenes, seeds in PLAN}
    runs = {variant: eps for variant, eps in runs.items() if eps}
    if not runs:
        print("no finished reports yet under", OUT)
        return
    base, full = runs.get("baseline"), runs.get("full")
    print("| variant | episodes | ≥1 | ≥2 | ≥3 | 4 | mean boxes | P(≥2\\\\|≥1) | P(≥3\\\\|≥2) | goal progress | agent_s | × baseline | vs baseline (95% CI) | vs full (95% CI) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for variant, eps in runs.items():
        placed = np.array([e["max_placed"] for e in eps.values()])
        rate = lambda k: (placed >= k).mean()  # noqa: E731
        cond = lambda k: rate(k + 1) / rate(k) if rate(k) else float("nan")  # noqa: E731
        progress = np.median([e["goal_index"] / max(e["goals"] - 1, 1) for e in eps.values()])
        cells = [variant, str(len(eps)), *(f"{rate(k):.1%}" for k in (1, 2, 3, 4)), f"**{placed.mean():.3f}**",
                 f"{cond(1):.1%}", f"{cond(2):.1%}", f"{progress:.2f}", f"{np.mean([e['agent_s'] for e in eps.values()]):.1f}"]
        both = sorted(set(eps) & set(base)) if base else []
        if both and eps is not base:
            ratio = np.mean([eps[k]["agent_s"] for k in both]) / np.mean([base[k]["agent_s"] for k in both])
            n, mean, low, high = paired(eps, base)
            cells += [f"{ratio:.2f}" + (" OVER 3x" if ratio > 3 else ""), f"{mean:+.3f} ({low:+.3f} to {high:+.3f}), n={n}"]
        else:
            cells += ["", ""]
        if full and eps is not full and set(eps) & set(full):
            n, mean, low, high = paired(eps, full)
            cells.append(f"{mean:+.3f} ({low:+.3f} to {high:+.3f}), n={n}")
        else:
            cells.append("")
        print("| " + " | ".join(cells) + " |")
    print()
    for label, value in PUBLISHED.items():
        print(f"{label}: {value}")
    if MODE == "official" and OFFICIAL_VARIANT in runs and len(runs[OFFICIAL_VARIANT]) == 900:
        mean = np.mean([e["max_placed"] for e in runs[OFFICIAL_VARIANT].values()])
        print(f"Performance = {int(np.clip(round(10 + 10 * (mean - 1.41) / 0.3), 0, 20))}/20 if the agent_s ratio is within 3x")
    print("goal progress = median of final goal_index / (goals - 1): how far along the subgoals the planner got.")
    print("Confidence intervals are paired bootstraps over the episodes both variants ran.")
    for variant in runs:
        line = trace_summary(variant)
        if line:
            print(line)
    seconds = np.mean([e["seconds"] for eps in runs.values() for e in eps.values()])
    print(f"average {seconds:.0f} s per episode per worker; 900 episodes at this rate with {WORKERS} workers take about "
          f"{900 * seconds / WORKERS / 3600:.1f} h")


summarize()
'''

VIDEOS = '''from IPython.display import Video, display

kind, config = VARIANTS[PLAN[0][0]]
videos = sorted(p for p in (folder(kind) / "videos").glob("*.mp4") if f".{tag(config)}." in p.name)[:2]
for path in videos:
    print(path.name)
    display(Video(str(path), embed=True, width=384))
if not videos:
    print("no videos for this mode (the official run records none)")
'''

ARCHIVE = '''import shutil

archive = shutil.make_archive(str(BASE / "cis6280-results"), "zip", OUT)
print("all reports zipped at", archive)
print("Keep the *.json reports of the official run with the code: the bonus requires them.")
'''


def code(source):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=source.strip('\n').splitlines(keepends=True))


def markdown(source):
    return dict(cell_type='markdown', metadata={}, source=source.strip('\n').splitlines(keepends=True))


def main(repo='os-cua-framework/cis6280-final-project', branch='planner'):
    cells = [markdown(INTRO), code(SETTINGS), code(INSTALL), code(CODE.replace('__REPO__', repo).replace('__BRANCH__', branch)),
             markdown('## Planner code\n\nThese two cells are the files `planner.py` and `evaluate.py` from the repository. '
                      'Edit them here to try a change, then run the cells below again.')]
    cells += [code(f'%%writefile {path}\n{(ROOT/path).read_text()}') for path in EMBED]
    cells += [markdown('## Weights, subgoals and output folder'), code(WEIGHTS),
              markdown('## Run'), code(RUN),
              markdown('## Results'), code(REPORT), code(VIDEOS), code(ARCHIVE)]
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata=dict(accelerator='GPU', colab=dict(gpuType='T4', provenance=[]),
                                  kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                  language_info=dict(name='python', pygments_lexer='ipython3')))
    out = ROOT/'assignment'/'planning'/'colab_planner.ipynb'
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n')
    print(f'wrote {out.relative_to(ROOT)} ({len(cells)} cells)')


if __name__ == '__main__':
    main()
