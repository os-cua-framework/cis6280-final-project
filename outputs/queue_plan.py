"""The agreed run queue (items 1-11 from the Mac session), as units of (item, variant, seeds), in run order.

Shared by relaunch_queue.py (which runs what is unfinished) and autopush.py (which writes README_queue.md).
A (variant, sampler seed) is finished when evaluate.py's report JSON for it exists; an interrupted one
resumes from its .partial.jsonl because every command has --resume (sweep.py adds it).
"""
import json
from pathlib import Path
import sys

ROOT = Path(r'C:\cis6280')
OUT = ROOT/'outputs'
PY = str(ROOT/'.venv'/'Scripts'/'python.exe')
SWEEP = 'assignment/planning/sweep.py'
for p in (str(ROOT), str(ROOT/'assignment'/'planning')):
    if p not in sys.path:
        sys.path.insert(0, p)

VAL_GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'
TEST_GOALS = 'dataset/goals/scripted-test100-every80/goals.npz'
# scene sets: (command-line arguments, split, start seed, scenes, goals)
HELD = (['--start-seed', '101647', '--scenes', '150'], 'val', 101647, 150, VAL_GOALS)
TEST100 = (['--scenes', '100', '--split', 'test', '--start-seed', '200000', '--goals', TEST_GOALS], 'test', 200000, 100,
           TEST_GOALS)
TIMING24 = (['--start-seed', '101647', '--scenes', '24'], 'val', 101647, 24, VAL_GOALS)

ABL = ['track-blind', 'track:{"decode":1}', 'track:{"decode":4}', 'track:{"decode":16}', 'track:{"ahead":0}',
       'servo-only']


def units(item, variants, scenes, seeds, out, trace=False, workers=8):
    return [dict(item=item, variant=v, scenes=scenes, seeds=list(seeds), out=out, trace=trace, workers=workers)
            for v in variants]


PLAN = [  # revised order from the user (Dec 13): no remeasurement of the course's published baselines
    *units('1', ['track', *ABL, 'baseline'], HELD, [0], 'outputs/ablation', trace=True),  # baseline: same-night time reference
    dict(item='2', render=True),
    *units('3', ABL, HELD, [2, 3], 'outputs/ablation', trace=True),
    *units('5a', ['track:{"attempts":2}'], HELD, [0, 2, 3], 'outputs/ablation', trace=True),
    *units('5b', ['track'], HELD, [2, 3], 'outputs/ablation', trace=True),
    *units('10', ['track'], HELD, [0, 2, 3], 'outputs/timing-w8'),
    *units('11', ['track:{"decode":16}'], HELD, [0, 2, 3], 'outputs/timing-w8'),
    *units('8', ['track:{"decode":256}', 'track:{"decode":1024}'], HELD, [0, 2, 3], 'outputs/ablation'),
    *units('9', ['track', 'baseline', 'servo-only', 'track:{"decode":16}', 'track:{"decode":256}',
                 'track:{"decode":1024}'], TIMING24, [0], 'outputs/timing-w1', workers=1),
    *units('4', ['one-sample'], TEST100, [0, 2, 3], 'outputs/rehearsal'),
]


def command(unit, seeds):
    args, *_ = unit['scenes']
    cmd = [PY, SWEEP, 'run', unit['variant'], *args, '--seeds', *map(str, seeds), '--workers', str(unit['workers'])]
    if unit['trace']:
        cmd.append('--trace')
    return cmd+['--out', unit['out']]


def report_path(unit, seed):
    """evaluate.py's report JSON of this unit and sampler seed, or None if it is not written yet."""
    import sweep
    kind, config = sweep.variant(unit['variant'])
    _, split, start, scenes, goals = unit['scenes']
    folder = sweep.folder(ROOT/unit['out'], kind)
    name = f'*.{kind}.{sweep.tag(config)}.{split}-t4.*.{Path(goals).parent.name}.seed{start}-n{scenes}-h1795'
    name += f'.sample{seed}.json' if seed else '.json'
    for path in sorted(folder.glob(name)):
        try:
            report = json.loads(path.read_text())
        except ValueError:
            continue
        if report.get('config') == config and report.get('sample_seed') == seed:
            return path
    return None


def cached(unit, seed):
    """How many of the unit's scenes are in its episode cache for this sampler seed."""
    import sweep
    kind, config = sweep.variant(unit['variant'])
    _, split, start, scenes, goals = unit['scenes']
    wanted = set(sweep.scene_order(scenes, split, start))
    found = set()
    for path in sweep.folder(ROOT/unit['out'], kind).glob(
            f'*.{kind}.{sweep.tag(config)}.{split}-t4.*.{Path(goals).parent.name}.h1795.sample{seed}.partial.jsonl'):
        for line in path.read_text().splitlines():
            try:
                found.add(json.loads(line)['scene_seed'])
            except (ValueError, KeyError):
                pass
    return len(found & wanted), scenes


def render_done():
    log = OUT/'render_cases.log'
    return log.exists() and any(line.startswith('exit=0') for line in log.read_text(encoding='utf-8').splitlines())
