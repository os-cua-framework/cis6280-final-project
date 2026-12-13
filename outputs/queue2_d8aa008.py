"""Items 5-9 from the Mac session, after items 1-4 (queue_d8aa008.py) are done. One GPU job at a time.

Only calls assignment/planning/sweep.py with the commands the Mac session gave. A failed item is logged
and the next one starts. Item 7 runs only if the cache already holds the 150 held-out baseline episodes
(scenes 151-300) for each of the sampler seeds 0, 2 and 3, so that only scenes 1-150 run.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\cis6280')
sys.path.insert(0, str(ROOT/'assignment'/'planning'))
sys.path.insert(0, str(ROOT/'outputs'))
from queue_d8aa008 import OUT, PY, SWEEP, now, snapshot  # noqa: E402

FIRST_PID = 22668  # the driver of items 1-4
HELD_OUT = ['--start-seed', '101647', '--scenes', '150']
TRACE = ['--workers', '8', '--trace', '--out', 'outputs/ablation']
ITEMS = [
    ('item5a', [PY, SWEEP, 'run', 'track:{"attempts":2}', *HELD_OUT, '--seeds', '0', '2', '3', *TRACE],
     OUT/'attempts2_s023_w8.log'),
    ('item5b', [PY, SWEEP, 'run', 'track', *HELD_OUT, '--seeds', '2', '3', *TRACE], OUT/'track_s23_w8.log'),
    ('item6', [PY, SWEEP, 'run', 'one-sample', '--scenes', '300', '--seeds', '0', '2', '3', '--workers', '8',
               '--out', 'outputs/ablation'], OUT/'onesample_val300_w8.log'),
    ('item7', [PY, SWEEP, 'run', 'baseline', '--scenes', '300', '--seeds', '0', '2', '3', '--workers', '8',
               '--out', 'outputs/ablation'], OUT/'baseline_val300_w8.log'),
    ('item10', [PY, SWEEP, 'run', 'track', '--scenes', '300', '--seeds', '0', '2', '3', '--workers', '8',
                '--out', 'outputs/timing-w8'], OUT/'timing_w8_track300.log'),
    ('item11', [PY, SWEEP, 'run', 'track:{"decode":16}', *HELD_OUT, '--seeds', '0', '2', '3', '--workers', '8',
                '--out', 'outputs/timing-w8'], OUT/'timing_w8_decode16.log'),
    ('item8', [PY, SWEEP, 'run', 'track:{"decode":256}', 'track:{"decode":1024}', *HELD_OUT, '--seeds', '0', '2', '3',
               '--workers', '8', '--out', 'outputs/ablation'], OUT/'decode_curve_s023_w8.log'),
    ('item9', [PY, SWEEP, 'run', 'track', 'baseline', 'servo-only', 'track:{"decode":16}', 'track:{"decode":256}',
               'track:{"decode":1024}', '--start-seed', '101647', '--scenes', '24', '--seeds', '0', '--workers', '1',
               '--out', 'outputs/timing-w1'], OUT/'timing_w1_24.log'),
]
STATUS = OUT/'queue2_d8aa008_status.log'


def say(line):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(f'[{now()}] {line}\n')


def alive(pid):
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
    return str(pid) in out


def first_queue_done():
    path = OUT/'queue_d8aa008_status.log'
    return path.exists() and 'queue done' in path.read_text(encoding='utf-8')


def held_out_baseline_cached():
    """{sampler seed: number of scenes 151-300 in the baseline cache of outputs/ablation}."""
    import sweep
    held = set(sweep.scene_order(300)[150:])
    folder = sweep.folder(ROOT/'outputs'/'ablation', 'goal')
    counts = {}
    for s in (0, 2, 3):
        found = set()
        for path in folder.glob(f'*.goal.*.val-t4.*.sample{s}.partial.jsonl'):
            for line in path.read_text().splitlines():
                try:
                    found.add(json.loads(line)['scene_seed'])
                except (ValueError, KeyError):
                    pass
        counts[s] = len(found & held)
    return counts


def main():
    say('waiting for items 1-4')
    while not first_queue_done():
        if not alive(FIRST_PID):
            say('the driver of items 1-4 is gone without "queue done"; going on with items 5-9')
            break
        time.sleep(60)
    say('items 5-9 started')
    for name, cmd, log in ITEMS:
        if name == 'item7':
            counts = held_out_baseline_cached()
            say(f'item7 resume check: cached held-out baseline episodes per sampler seed {counts}')
            if any(n != 150 for n in counts.values()):
                say('item7 skipped: the cache does not hold all 450 held-out episodes')
                continue
        snapshot(f'before {name}')
        say(f'{name} started: {log.name}')
        with open(log, 'w', encoding='utf-8') as f:
            head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                                  text=True).stdout.strip()
            f.write('=== '+subprocess.list2cmdline(['python', *cmd[1:]])+f'   (HEAD {head}, started {now()})\n')
            f.flush()
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            f.write(f'exit={code} finished {now()}\n')
        say(f'{name} finished, exit={code}')
    say('queue2 done')


if __name__ == '__main__':
    main()
