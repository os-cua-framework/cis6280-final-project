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

INTRO = '''# Planning track: phase-tracking planner

Switch the runtime to a GPU (**Runtime → Change runtime type → GPU**), set `MODE` in the first code cell, then **Runtime → Run all**.

| `MODE` | What runs |
|---|---|
| `"smoke"` | Our planner on 2 scenes with videos. Checks that everything works. |
| `"dev"` | Baseline planner and our planner on the first `DEV_SCENES` validation scenes, sampler seed 0. |
| `"official"` | Our planner on all 300 validation scenes with sampler seeds 0, 2 and 3 (the graded benchmark), plus the baseline planner on `BASELINE_TIMING_SCENES` scenes to measure its `agent_s` on the same GPU. |

Every run goes through the official `evaluate.py` with `--resume`, so if Colab disconnects, run all cells again and it continues from the finished episodes. Results are written to Google Drive (`MyDrive/cis6280-final-project/results`) when `USE_DRIVE` is on. Each result folder is named after a hash of the agent code, so episodes from an older version of the planner are never reused.
'''

SETTINGS = '''MODE = "dev"          # "smoke" | "dev" | "official"
DEV_SCENES = 40
WORKERS = None        # episodes in parallel; None = one per CPU core
USE_DRIVE = True      # keep results on Google Drive so an interrupted run can resume
RUN_BASELINE = True   # also run the baseline planner: its agent_s on this GPU is the compute reference
BASELINE_TIMING_SCENES = 100  # official mode: baseline scenes (seed 0) used only for the agent_s reference

# (kind, agent keyword arguments) as passed to evaluate.py --kind / --configs
BASELINE = ("goal", {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25})
OURS = ("phase", {"candidates": 64, "generate": 16, "execute": 1, "track": "phase", "lookahead": 1.0})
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


def folder(name, kind):
    # OUT/name/<kind>-<hash of the agent code>: after a code change nothing resumes from stale episodes.
    files = [PLANNING / "agent.py"] + ([PLANNING / "planner.py"] if kind == "phase" else [])
    digest = hashlib.sha1(b"".join((ROOT / f).read_bytes() for f in files)).hexdigest()[:8]
    return OUT / name / f"{kind}-{digest}"


def evaluate(kind, config, scenes, seeds, name, videos=0, trace=False):
    # One run of the official evaluator; reports go to folder(name, kind).
    out = folder(name, kind)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    env.pop("PLANNER_TRACE_DIR", None)
    if trace:
        env["PLANNER_TRACE_DIR"] = str(out / "trace" / tag(config))
    cmd = [sys.executable, "-m", "assignment.training.planning.evaluate", POLICY, "--world-model", WM,
           "--kind", kind, "--goals", GOALS, "--scenes", str(scenes), "--target-count", "4", "--horizon", "1795",
           "--sample-seeds", *map(str, seeds), "--configs", json.dumps(config, separators=(",", ":")),
           "--gpus", "0", "--workers", str(WORKERS), "--videos", str(videos), "--out-dir", str(out), "--resume"]
    line = shlex.join(["python", *cmd[1:]])
    print(line, flush=True)
    with open(out / "commands.txt", "a") as f:
        f.write(line + "\\n")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for text in proc.stdout:
        print(text, end="", flush=True)
    if proc.wait():
        raise RuntimeError(f"evaluate.py exited with code {proc.returncode}")


if MODE == "smoke":
    evaluate(*OURS, scenes=2, seeds=[0], name="smoke", videos=2, trace=True)
elif MODE == "dev":
    evaluate(*OURS, scenes=DEV_SCENES, seeds=[0], name="dev", videos=4, trace=True)
    if RUN_BASELINE:
        evaluate(*BASELINE, scenes=DEV_SCENES, seeds=[0], name="dev", videos=4)
elif MODE == "official":
    evaluate(*OURS, scenes=300, seeds=[0, 2, 3], name="official")
    if RUN_BASELINE:
        evaluate(*BASELINE, scenes=BASELINE_TIMING_SCENES, seeds=[0], name="official")
else:
    raise ValueError(MODE)
'''

REPORT = '''import glob
import numpy as np

PUBLISHED = {"one sample, no goal (published)": 1.27, "baseline planner (published)": 1.41}


def episodes(reports):
    return {(e["scene_seed"], r["sample_seed"]): e for r in reports for e in r["episodes"]}


def summarize(name):
    runs = {}
    for kind in dict.fromkeys((BASELINE[0], OURS[0])):
        for path in sorted(glob.glob(str(folder(name, kind) / "*.json"))):
            report = json.load(open(path))
            runs.setdefault((report["kind"], json.dumps(report["config"], sort_keys=True)), []).append(report)
    if not runs:
        print("no reports yet under", OUT / name)
        return
    base = runs.get((BASELINE[0], json.dumps(BASELINE[1], sort_keys=True)))
    ref = episodes(base) if base else {}
    print("| kind | config | seeds | episodes | ≥1 | ≥2 | ≥3 | 4 | grasp | mean boxes | goal progress | agent_s | s/episode |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    notes = []
    for (kind, config), reports in runs.items():
        eps = episodes(reports)
        placed = np.array([e["max_placed"] for e in eps.values()])
        progress = np.median([e["goal_index"] / max(e["goals"] - 1, 1) for e in eps.values()])
        print(f"| {kind} | `{config}` | {sorted({r['sample_seed'] for r in reports})} | {len(eps)} | "
              + " | ".join(f"{(placed >= k).mean():.1%}" for k in (1, 2, 3, 4))
              + f" | {np.mean([e['grasp_steps'] > 0 for e in eps.values()]):.1%} | **{placed.mean():.3f}** | {progress:.2f} | "
              f"{np.mean([e['agent_s'] for e in eps.values()]):.1f} | {np.mean([e['seconds'] for e in eps.values()]):.0f} |")
        both = sorted(set(eps) & set(ref))
        if reports is not base and both:
            diff = np.array([eps[k]["max_placed"] - ref[k]["max_placed"] for k in both])
            boot = np.random.default_rng(0).choice(diff, (5000, len(diff))).mean(1)
            ratio = np.mean([eps[k]["agent_s"] for k in both]) / np.mean([ref[k]["agent_s"] for k in both])
            notes.append(f"{kind} vs baseline on the {len(both)} episodes both ran: mean boxes {diff.mean():+.3f} "
                         f"(95% bootstrap CI {np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f}); "
                         f"agent_s ratio {ratio:.2f}x" + ("" if ratio <= 3 else "  <-- OVER THE 3x LIMIT"))
        if name == "official" and reports is not base and len(eps) == 900:
            points = int(np.clip(round(10 + 10 * (placed.mean() - 1.41) / 0.3), 0, 20))
            notes.append(f"{kind}: Performance = {points}/20 if the agent_s ratio is within 3x")
    print()
    for label, value in PUBLISHED.items():
        print(f"{label}: {value}")
    for note in notes:
        print(note)
    print("goal progress = median of final goal_index / (goals - 1), i.e. how far along the subgoals the planner got.")


summarize(MODE)
'''

VIDEOS = '''from IPython.display import Video, display

videos = sorted((folder(MODE, OURS[0]) / "videos").glob("*.mp4"))[:2]
for path in videos:
    print(path.name)
    display(Video(str(path), embed=True, width=384))
if not videos:
    print("no videos for this mode (the official run records none)")
'''

ARCHIVE = '''import shutil

archive = shutil.make_archive(str(BASE / "cis6280-results"), "zip", OUT)
print("all reports zipped at", archive)
print("Keep the *.json reports under results/official with the code: the bonus requires them.")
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
