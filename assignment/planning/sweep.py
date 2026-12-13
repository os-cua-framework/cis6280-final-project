"""Run named planner variants through the official evaluate.py and tabulate the results.

Run from the repository root:

  python assignment/planning/sweep.py run track --scenes 48 --trace --videos 4
  python assignment/planning/sweep.py run baseline --scenes 48
  python assignment/planning/sweep.py report track baseline --scenes 48
  python assignment/planning/sweep.py run 'track:{"decode":256}' --scenes 150            # a one-off config
  python assignment/planning/sweep.py run track --scenes 300 --seeds 0 2 3 --out results   # the validation benchmark
  python assignment/planning/sweep.py run track baseline --scenes 100 --seeds 0 2 3 --workers 8 --split test \
      --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal
                                                    # other scenes (make_goals.py), as in the held-out evaluation

Every run is the official evaluator with --resume, so finished episodes are cached per (agent code,
config, scene, sampler seed) and an interrupted or enlarged run only does the missing episodes.
Reports go to <out>/<kind>-<hash of the agent code>/ and the exact command to <that folder>/commands.txt.
The table compares each variant with the course's published baseline episodes on the same scenes and
sampler seeds (checkpoints/eval/planning-val300, downloaded from the course's model repository).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PLANNING = ROOT/'assignment'/'training'/'planning'
POLICY = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt'
WM = 'checkpoints/jepa/smwm-c3/model.pt'
GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'
PUBLISHED = 'checkpoints/eval/planning-val300/goal-candidates16-tau0.25.sample{}.json'

# name: (kind, agent keyword arguments) as passed to evaluate.py --kind / --configs
FULL = {'candidates': 32, 'generate': 16, 'execute': 1, 'track': 'phase', 'clock': 1.0, 'slack': 1.5, 'keep': 4, 'idle': 20}
VARIANTS = {
    'baseline': ('goal', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25}),
    'one-sample': ('df', {'generate': 16, 'execute': 1}),  # the course's one-sample policy, no subgoals
    # the reported planner: decoded reference + camera registration, 64 decoding samples, no regrasp
    'track': ('track', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25, 'decode': 64, 'attempts': 0}),
    'track-blind': ('track', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25, 'decode': 64, 'attempts': 0,
                              'register': 0}),  # no registration
    'servo-only': ('servo', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25}),  # baseline + registration, no decoding
    # earlier planners, none above the baseline (see README.md)
    'gated': ('event', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25}),  # baseline + event-gated schedule
    'prompted': ('event', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25, 'prompt': 8}),  # + reference-prompted candidates
    'replay': ('event', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25, 'replay': 1}),  # + decoded move to the next box
    'lead': ('event', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25, 'replay': 1, 'lead': 1}),  # + decoded move to the first box
    'carry': ('event', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25, 'replay': 1, 'lead': 1, 'carry': 1}),  # + decoded carry
    'regrasp': ('event', {'candidates': 16, 'generate': 16, 'execute': 1, 'tau': 0.25, 'replay': 1, 'lead': 1, 'carry': 1,
                          'regrasp': 1}),  # + return and reopen after a failed grasp
    'full': ('phase', FULL),
    # ablations: one change each
    'no-clock': ('phase', {**FULL, 'clock': 0.0}),           # the schedule can freeze when the agent falls behind
    'no-idle': ('phase', {**FULL, 'idle': 0}),               # no scripted recovery when the hand stops moving
    'no-keep': ('phase', {**FULL, 'keep': 0}),               # no plan carried over between steps
    'threshold': ('phase', {**FULL, 'track': 'threshold'}),  # the baseline's subgoal rule with our candidates
    'clock-only': ('phase', {**FULL, 'track': 'clock'}),     # subgoals on a fixed clock, no matching
    # extras
    'dense': ('phase', {**FULL, 'dense': 1.0}),              # time-aligned cost at intermediate rollout steps too
    'drift': ('phase', {**FULL, 'drifts': 32}),              # wrist-offset candidates while behind schedule
    'refine': ('phase', {**FULL, 'refine': 1}),              # one refinement round in the policy's noise space
    'exec2': ('phase', {**FULL, 'execute': 2}),              # replan every second block
    # compute curve
    'n8': ('phase', {**FULL, 'candidates': 8}),
    'n16': ('phase', {**FULL, 'candidates': 16}),
    'n64': ('phase', {**FULL, 'candidates': 64}),
}


def tag(config):
    return '_'.join(f'{k}{v}' for k, v in sorted(config.items()))


def variant(name):
    """A name from VARIANTS, or 'name:{json overrides of the full config}' for a one-off."""
    if ':' in name:
        base, extra = name.split(':', 1)
        kind, config = VARIANTS[base]
        return kind, {**config, **json.loads(extra)}
    return VARIANTS[name]


def folder(out, kind):
    """<out>/<kind>-<hash of the agent code>: after a code change nothing resumes from stale episodes."""
    extra = {'phase': ['planner.py'], 'event': ['gated.py', 'progress.py'], 'track': ['tracking.py', 'gated.py', 'progress.py'],
             'servo': ['registered.py', 'tracking.py', 'gated.py', 'progress.py']}
    files = [PLANNING/'agent.py']+[PLANNING/name for name in extra.get(kind, [])]
    return out/f"{kind}-{hashlib.sha1(b''.join(f.read_bytes() for f in files)).hexdigest()[:8]}"


def scene_order(count, split='val', start=100000):
    """The scenes evaluate.py runs for --split, --start-seed and --scenes."""
    from assignment.training.data.signals import scene_split
    seeds, seed = [], start
    while len(seeds) < count:
        if scene_split(seed) == split:
            seeds.append(seed)
        seed += 1
    return seeds


def run(name, args):
    kind, config = variant(name)
    out = folder(args.out, kind)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop('PLANNER_TRACE_DIR', None)
    if args.trace and kind != 'goal':
        env['PLANNER_TRACE_DIR'] = str(out/'trace'/tag(config))
    scenes = ['--scenes', str(args.scenes)]
    if (args.split, args.start_seed) != ('val', 100000):
        scenes = ['--split', args.split, '--start-seed', str(args.start_seed)]+scenes
    cmd = [sys.executable, '-W', 'ignore', '-m', 'assignment.training.planning.evaluate', POLICY, '--world-model', WM,
           '--kind', kind, '--goals', args.goals, *scenes, '--target-count', '4', '--horizon', '1795',
           '--sample-seeds', *map(str, args.seeds), '--configs', json.dumps(config, separators=(',', ':')),
           '--gpus', '0', '--workers', str(args.workers), '--videos', str(args.videos), '--out-dir', str(out), '--resume']
    line = shlex.join(['python', *cmd[3:]])
    print(f'=== {name}: {line}', flush=True)
    with open(out/'commands.txt', 'a') as f:
        f.write(line+'\n')
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def load(args, name):
    """Episodes {(scene, sampler seed): record} of a variant on the chosen scenes, from the finished
    reports and from the episode caches of unfinished runs."""
    kind, config = variant(name)
    found, where = {}, folder(args.out, kind)
    for path in sorted(where.glob(f'*.{kind}.{tag(config)}.{args.split}-t4.*.partial.jsonl')):
        sample = int(re.search(r'\.sample(\d+)\.partial\.jsonl$', path.name).group(1))
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                found[row['scene_seed'], sample] = row
            except (ValueError, KeyError):
                pass  # a line cut off by an interrupted run
    for path in sorted(where.glob('*.json')):
        report = json.loads(path.read_text())
        if report.get('config') == config:
            found.update({(e['scene_seed'], report['sample_seed']): e for e in report['episodes']})
    wanted = set(scene_order(args.scenes, args.split, args.start_seed))
    return {key: e for key, e in found.items() if key[0] in wanted and key[1] in args.seeds}


def published():
    episodes = {}
    for seed in (0, 2, 3):
        path = ROOT/PUBLISHED.format(seed)
        if path.exists():
            episodes.update({(e['scene_seed'], seed): e for e in json.loads(path.read_text())['episodes']})
    return episodes


def paired(eps, ref):
    both = sorted(set(eps) & set(ref))
    diff = np.array([eps[k]['max_placed']-ref[k]['max_placed'] for k in both])
    boot = np.random.default_rng(0).choice(diff, (5000, len(diff))).mean(1)
    return len(both), diff.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def report(args):
    reference = published()
    runs = {name: load(args, name) for name in args.variants}
    runs = {name: eps for name, eps in runs.items() if eps}
    if not runs:
        print('no finished episodes under', args.out)
        return
    base, first = runs.get('baseline', {}), next(iter(runs.values()))
    print('| variant | episodes | ≥1 | ≥2 | ≥3 | 4 | mean boxes | published baseline, same episodes | difference (95% CI) '
          f'| P(≥2\\|≥1) | P(≥3\\|≥2) | agent_s | × baseline | vs {next(iter(runs))} (95% CI) |')
    print('|'+'---|'*14)
    for name, eps in runs.items():
        placed = np.array([e['max_placed'] for e in eps.values()])
        rate = lambda k: (placed >= k).mean()  # noqa: E731
        cond = lambda k: rate(k+1)/rate(k) if rate(k) else float('nan')  # noqa: E731
        cells = [name, f'{len(eps)}/{args.scenes*len(args.seeds)}', *(f'{rate(k):.1%}' for k in (1, 2, 3, 4)), f'**{placed.mean():.3f}**']
        if set(eps) & set(reference):
            n, mean, low, high = paired(eps, reference)
            cells += [f"{np.mean([reference[k]['max_placed'] for k in eps if k in reference]):.3f}", f'{mean:+.3f} ({low:+.3f} to {high:+.3f})']
        else:
            cells += ['', '']
        cells += [f'{cond(1):.1%}', f'{cond(2):.1%}', f"{np.mean([e['agent_s'] for e in eps.values()]):.1f}"]
        both = sorted(set(eps) & set(base))
        if both and eps is not base:
            ratio = np.mean([eps[k]['agent_s'] for k in both])/np.mean([base[k]['agent_s'] for k in both])
            cells.append(f'{ratio:.2f} (n={len(both)})'+(' OVER 3x' if ratio > 3 else ''))
        else:
            cells.append('')
        if eps is not first and set(eps) & set(first):
            n, mean, low, high = paired(eps, first)
            cells.append(f'{mean:+.3f} ({low:+.3f} to {high:+.3f}), n={n}')
        else:
            cells.append('')
        print('| '+' | '.join(cells)+' |')
    print()
    if any(set(eps) & set(reference) for eps in runs.values()):
        print('Published: one sample, no goal 1.27; baseline planner 1.41 (300 validation scenes x seeds 0, 2, 3).')
        print('published baseline = the course\'s baseline run on the same scenes and sampler seeds (another machine, so not the')
        print('same random draws).')
    print('x baseline = agent_s ratio to the baseline run here on the same episodes; it only means something when both ran')
    print('with the same number of workers. Confidence intervals are paired bootstraps over shared episodes.')
    for name, eps in runs.items():
        if eps is not base and base and set(eps) == set(base) and len(eps) == args.scenes*len(args.seeds):
            delta = np.mean([e['max_placed'] for e in eps.values()])-np.mean([e['max_placed'] for e in base.values()])
            print(f'{name}: {delta:+.3f} boxes over the baseline run here. The course computes Performance from this difference on')
            print(f'  its held-out scenes, 10 + 10 x difference / 0.3 clipped to 0..20: here {int(np.clip(round(10+10*delta/.3), 0, 20))}/20'
                  ' if the agent_s ratio is within 3x.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('run', 'report'))
    p.add_argument('variants', nargs='+', help="names from VARIANTS, or name:'{\"key\": value}' to override settings")
    p.add_argument('--scenes', type=int, default=24, help='the first N scenes of the split')
    p.add_argument('--split', default='val', help='which scenes, as in evaluate.py; the benchmark uses val')
    p.add_argument('--start-seed', type=int, default=100000, help='scenes are taken from this seed on, as in evaluate.py')
    p.add_argument('--goals', default=GOALS, help='goals.npz of those scenes (make_goals.py writes one for other scenes)')
    p.add_argument('--seeds', type=int, nargs='+', default=[0], help='sampler seeds (the benchmark uses 0 2 3)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--videos', type=int, default=0)
    p.add_argument('--trace', action='store_true', help='save the planner\'s per-decision trace')
    p.add_argument('--out', type=Path, default=Path('outputs/sweep'))
    args = p.parse_args()
    args.out = (ROOT/args.out).resolve()
    sys.path.insert(0, str(ROOT))
    if args.command == 'run':
        for name in args.variants:
            run(name, args)
    report(args)


if __name__ == '__main__':
    main()
