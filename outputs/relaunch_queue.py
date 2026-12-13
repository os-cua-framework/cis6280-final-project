"""Run everything still unfinished in the agreed queue (queue_plan.PLAN), one GPU job at a time.

Usage, from anywhere (PowerShell):  C:\\cis6280\\.venv\\Scripts\\python.exe C:\\cis6280\\outputs\\relaunch_queue.py
It starts itself detached (and autopush.py, if that is not running) and returns at once.

- Refuses to start if another queue driver is running.
- Waits until no sweep.py / evaluate / render_cases process is running, so it never overlaps a GPU job.
- Skips every (variant, sampler seed) whose report JSON exists; the rest run with the same commands and
  --out folders as before, so --resume skips the episodes already in .partial.jsonl.
- A failed unit is logged and the next one starts.
Status: outputs/relaunch_status.log; logs: outputs/relaunch_<item>_<n>.log; machine snapshots before each
unit: outputs/queue_d8aa008_snapshots.log.
"""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_plan as Q  # noqa: E402

STATUS = Q.OUT/'relaunch_status.log'
DRIVERS = ('queue_d8aa008.py', 'queue2_d8aa008.py', 'relaunch_queue.py --work')  # the launcher itself is not a driver
GPU_JOBS = ('assignment/planning/sweep.py', 'assignment\\planning\\sweep.py', 'assignment.training.planning.evaluate',
            'render_cases.py', 'multiprocessing.spawn')
DETACH = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW


def now():
    return dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def say(line):
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(f'[{now()}] {line}\n')


def processes():
    """[(pid, command line)] of python processes, from WMI."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        pid, _, cmd = line.partition('\t')
        if pid.strip().isdigit():
            rows.append((int(pid), cmd))
    return rows


def others(names, me):
    """Python processes matching names, other than this one and its venv launcher (the parent)."""
    skip = {me, __import__('os').getppid()}
    return [(pid, cmd) for pid, cmd in processes() if pid not in skip and any(n in cmd for n in names)]


def snapshot(label):
    ps = ("$os=Get-CimInstance Win32_OperatingSystem; 'CPU load {0}%, free memory {1:N1} GB of {2:N1} GB, vmmem {3}' -f "
          "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average, ($os.FreePhysicalMemory/1MB), "
          "($os.TotalVisibleMemorySize/1MB), @(Get-Process vmmem* -ErrorAction SilentlyContinue).Count")
    load = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True).stdout.strip()
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout
    with open(Q.OUT/'queue_d8aa008_snapshots.log', 'a', encoding='utf-8') as f:
        f.write(f'===== {label} at {now()} =====\n{load}\n{smi}\n')


def run(label, cmd, log):
    snapshot(f'before {label}')
    head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=Q.ROOT, capture_output=True, text=True).stdout.strip()
    say(f'{label} started: {log.name}')
    with open(log, 'w', encoding='utf-8') as f:
        f.write('=== '+subprocess.list2cmdline(['python', *cmd[1:]])+f'   (HEAD {head}, started {now()})\n')
        f.flush()
        code = subprocess.run(cmd, cwd=Q.ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f'exit={code} finished {now()}\n')
    say(f'{label} finished, exit={code}')


def next_log(item):
    n = 1
    while (Q.OUT/f'relaunch_{item}_{n}.log').exists():
        n += 1
    return Q.OUT/f'relaunch_{item}_{n}.log'


def work():
    me = __import__('os').getpid()
    if (found := others(DRIVERS, me)):
        say(f'not started: another queue driver is running {found}')
        return
    say('relaunch driver started')
    while (busy := others(GPU_JOBS, me)):
        say(f'waiting for running GPU jobs to end: {[pid for pid, _ in busy]}')
        while others(GPU_JOBS, me):
            time.sleep(30)
    for unit in Q.PLAN:
        if unit.get('render'):
            if Q.render_done():
                continue
            run('item2 render_cases', [Q.PY, 'assignment/planning/render_cases.py', '--out', 'outputs/cases'],
                Q.OUT/'render_cases.log')
            continue
        todo = [s for s in unit['seeds'] if Q.report_path(unit, s) is None]
        if not todo:
            continue
        resumed = {s: Q.cached(unit, s)[0] for s in todo}
        say(f'item{unit["item"]} {unit["variant"]} seeds {todo}: cached episodes before the run {resumed}')
        run(f'item{unit["item"]} {unit["variant"]} seeds {todo}', Q.command(unit, todo), next_log(unit['item']))
    say('relaunch queue done')


def main():
    if '--work' in sys.argv:
        work()
        return
    me = __import__('os').getpid()
    if (found := others(DRIVERS, me)):
        print('Another queue driver is running, not starting:', found)
        return
    if not others(('autopush.py',), me):
        a = subprocess.Popen([Q.PY, str(Q.OUT/'autopush.py')], cwd=Q.ROOT, creationflags=DETACH, close_fds=True)
        print('started autopush.py, pid', a.pid)
    p = subprocess.Popen([Q.PY, __file__, '--work'], cwd=Q.ROOT, creationflags=DETACH, close_fds=True)
    print('started the relaunch driver, pid', p.pid, '- status in', STATUS)


if __name__ == '__main__':
    main()
