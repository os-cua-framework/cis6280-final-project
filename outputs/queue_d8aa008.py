"""Run queue at d8aa008 for the report (items 1-4 from the Mac session), one GPU job at a time.

Only calls assignment/planning/sweep.py and render_cases.py with the commands the Mac session gave.
A failed item is logged and the next one starts. Before each item: nvidia-smi, CPU and memory.
"""
import datetime as dt
import subprocess
from pathlib import Path

ROOT = Path(r'C:\cis6280')
OUT = ROOT/'outputs'
PY = str(ROOT/'.venv'/'Scripts'/'python.exe')
SWEEP = 'assignment/planning/sweep.py'
ABLATIONS = ['track-blind', 'track:{"decode":1}', 'track:{"decode":4}', 'track:{"decode":16}', 'track:{"ahead":0}',
             'servo-only', 'baseline']
HELD_OUT = ['--start-seed', '101647', '--scenes', '150']
ITEMS = [
    ('item1', [PY, SWEEP, 'run', 'track', *ABLATIONS, *HELD_OUT, '--seeds', '0', '--workers', '8', '--trace',
               '--out', 'outputs/ablation'], OUT/'ablation_s0_w8.log'),
    ('item2', [PY, 'assignment/planning/render_cases.py', '--out', 'outputs/cases'], OUT/'render_cases.log'),
    ('item3', [PY, SWEEP, 'run', *ABLATIONS, *HELD_OUT, '--seeds', '2', '3', '--workers', '8', '--trace',
               '--out', 'outputs/ablation'], OUT/'ablation_s23_w8.log'),
    ('item4', [PY, SWEEP, 'run', 'one-sample', '--scenes', '100', '--seeds', '0', '2', '3', '--split', 'test',
               '--start-seed', '200000', '--goals', 'dataset/goals/scripted-test100-every80/goals.npz',
               '--workers', '8', '--out', 'outputs/rehearsal'], OUT/'onesample_test100_w8.log'),
]
STATUS = OUT/'queue_d8aa008_status.log'


def now():
    return dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def say(line):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(f'[{now()}] {line}\n')


def snapshot(label):
    ps = ("$os=Get-CimInstance Win32_OperatingSystem; 'CPU load {0}%, free memory {1:N1} GB of {2:N1} GB, vmmem {3}' -f "
          "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average, ($os.FreePhysicalMemory/1MB), "
          "($os.TotalVisibleMemorySize/1MB), @(Get-Process vmmem* -ErrorAction SilentlyContinue).Count")
    load = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True).stdout.strip()
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout
    with open(OUT/'queue_d8aa008_snapshots.log', 'a', encoding='utf-8') as f:
        f.write(f'===== {label} at {now()} =====\n{load}\n{smi}\n')


def main():
    say('queue started at HEAD d8aa008')
    for name, cmd, log in ITEMS:
        snapshot(f'before {name}')
        say(f'{name} started: {log.name}')
        with open(log, 'w', encoding='utf-8') as f:
            f.write('=== '+subprocess.list2cmdline(['python', *cmd[1:]])+f'   (HEAD d8aa008, started {now()})\n')
            f.flush()
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            f.write(f'exit={code} finished {now()}\n')
        say(f'{name} finished, exit={code}')
    say('queue done')


if __name__ == '__main__':
    main()
