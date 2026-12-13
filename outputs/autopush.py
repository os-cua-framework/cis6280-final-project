"""Copy the queue's results into the windows-results worktree (C:\\cisr) and commit and push them after every
finished variant. Runs detached in a loop; started by relaunch_queue.py, or on its own:
  C:\\cis6280\\.venv\\Scripts\\python.exe C:\\cis6280\\outputs\\autopush.py

Every 2 minutes it rewrites outputs/README_queue.md (queue state, restart state) and copies:
outputs/ablation, outputs/timing-w1, outputs/timing-w8, outputs/rehearsal/df-* (reports, partial.jsonl, traces,
commands.txt), the run logs, status logs and queue scripts. It commits only when a report JSON appeared, a status
log grew or the restart state changed, so there is one commit per finished variant and seed. outputs/cases is
pushed by hand. A file C:\\cisr\\.manual.lock pauses it.
"""
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_plan as Q  # noqa: E402

WT = Path(r'C:\cisr')
LOG = Q.OUT/'autopush.log'
IDENT = ['-c', 'user.name=XuweiDing', '-c', 'user.email=xuweiding04@outlook.com']
DIRS = ['outputs/ablation', 'outputs/timing-w1', 'outputs/timing-w8']
FILES = ['ablation_s0_w8.log', 'render_cases.log', 'relaunch_status.log', 'queue_d8aa008_status.log',
         'queue2_d8aa008_status.log', 'queue_d8aa008_snapshots.log', 'unittest_d8aa008.log',
         'unittest_registered_9f8845a.log', 'gpu_load_item1_servo.txt', 'gpu_load_item1_servo_gpu.csv',
         'gpu_load_item1_servo_cpu.csv', 'queue_plan.py', 'relaunch_queue.py', 'autopush.py', 'queue_d8aa008.py',
         'queue2_d8aa008.py', 'README_queue.md', 'queue_notes.md', 'autopush.log']
STATE_KEYS = ('RebootRequired', 'RebootPending', 'window', 'pause')


def now():
    return dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def say(line):
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(f'[{now()}] {line}\n')


def git(*args):
    return subprocess.run(['git', *IDENT, *args], cwd=WT, capture_output=True, text=True)


def restart_state():
    ps = r"""
$r = Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired'
$c = Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending'
$s = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\StateVariables' -ErrorAction SilentlyContinue
$u = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings' -ErrorAction SilentlyContinue
"$r`t$c`t$($s.SmartSchedulerPredictedStartTimePoint)`t$($s.SmartSchedulerPredictedEndTimePoint)`t$($u.PauseUpdatesExpiryTime)`t$($u.ActiveHoursStart)`t$($u.ActiveHoursEnd)"
"""
    out = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True).stdout.strip()
    r, c, start, end, pause, ah0, ah1 = (out.split('\t')+['']*7)[:7]

    def ms(x):
        try:
            return dt.datetime.fromtimestamp(int(x)/1000).strftime('%Y-%m-%d %H:%M')
        except ValueError:
            return '-'
    return dict(RebootRequired=r, RebootPending=c, window=f'{ms(start)} to {ms(end)}', pause=pause or 'not paused',
                active=f'{ah0}:00-{ah1}:00')


def stats(path):
    r = json.loads(path.read_text())
    e = r['episodes']
    mean = lambda k: sum(x[k] for x in e)/len(e)  # noqa: E731
    return f"{mean('max_placed'):.3f}", f"{mean('agent_s'):.2f}", f"{r.get('wall_s', '')}", r.get('code', '')[:7]


def readme(state):
    head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=Q.ROOT, capture_output=True, text=True).stdout.strip()
    rows, reports = [], []
    for unit in Q.PLAN:
        if unit.get('render'):
            rows.append(f"| 2 | render_cases.py --out outputs/cases | - | {'done' if Q.render_done() else 'pending'} | | | | |")
            continue
        for s in unit['seeds']:
            path = Q.report_path(unit, s)
            if path:
                reports.append(path)
                boxes, agent, wall, code = stats(path)
                rows.append(f"| {unit['item']} | `{unit['variant']}` | {s} | done | {boxes} | {agent} | {wall} | {code} |")
            else:
                k, n = Q.cached(unit, s)
                rows.append(f"| {unit['item']} | `{unit['variant']}` | {s} | {'running or interrupted' if k else 'pending'}"
                            f" ({k}/{n} episodes cached) | | | | |")
    notes = (Q.OUT/'queue_notes.md').read_text(encoding='utf-8') if (Q.OUT/'queue_notes.md').exists() else ''
    text = f"""# Windows run queue

**After a restart**, run this one command in PowerShell (it starts the queue detached and returns):

    C:\\cis6280\\.venv\\Scripts\\python.exe C:\\cis6280\\outputs\\relaunch_queue.py

It skips every finished variant and seed, and `--resume` skips finished episodes inside an unfinished one.
It refuses to start while another queue driver runs and waits for any running GPU job to end.

Updated {now()} by autopush.py. Code HEAD: {head}.
Windows restart: RebootRequired {state['RebootRequired']}, CBS RebootPending {state['RebootPending']},
predicted restart window {state['window']}, updates paused until {state['pause']}, active hours {state['active']}.

Order: 1 (without baseline), 2, 3 (six variants, seeds 2 3), 5a, 5b, 8 (decode 256 only), 4, 12 (decode 512, added 11:28). Dropped on Dec 13: items 6, 7, 9, 10, 11 and decode 1024.

| item | variant | seed | state | mean boxes | mean agent_s | wall_s | code |
|---|---|---|---|---|---|---|---|
""" + '\n'.join(rows) + '\n\n' + notes
    (Q.OUT/'README_queue.md').write_text(text, encoding='utf-8')
    return reports


def sync():
    for d in DIRS:
        src = Q.ROOT/d
        if src.exists():
            copy_tree(src, WT/d)
    for src in (Q.ROOT/'outputs'/'rehearsal').glob('df-*'):
        copy_tree(src, WT/'outputs'/'rehearsal'/src.name)
    for name in FILES + [p.name for p in Q.OUT.glob('relaunch_*.log')]:
        src = Q.OUT/name
        if src.exists():
            copy(src, WT/'outputs'/name)


def copy_tree(src, dst):
    for f in src.rglob('*'):
        if f.is_file():
            copy(f, dst/f.relative_to(src))


def copy(src, dst):
    if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    say('autopush started')
    last = None
    while True:
        try:
            if (WT/'.manual.lock').exists():
                time.sleep(120)
                continue
            state = restart_state()
            reports = readme(state)
            sizes = {p: (Q.OUT/p).stat().st_size for p in ('relaunch_status.log', 'queue_d8aa008_status.log')
                     if (Q.OUT/p).exists()}
            key = (tuple(sorted(map(str, reports))), tuple(sorted(sizes.items())), Q.render_done(),
                   tuple(state[k] for k in STATE_KEYS))
            if key != last:
                sync()
                git('add', '-f', 'outputs')
                if git('diff', '--cached', '--quiet').returncode:
                    new = sorted(set(map(str, reports)) - set(last[0] if last else ()))
                    names = [Path(p).parent.name+'/'+Path(p).name.split('.policy.')[1][:60] for p in new]
                    msg = (f'Windows queue {now()}: {len(new)} new report(s)' if new else f'Windows queue {now()}: status')
                    body = '\n'.join(names) or 'queue status, logs and partial episode caches'
                    c = git('commit', '-q', '-m', f'{msg}\n\n{body}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>')
                    if c.returncode == 0:
                        p = git('push', 'origin', 'windows-results')
                        rev = git('rev-parse', '--short', 'HEAD').stdout.strip()
                        say(f'committed {rev}; push exit {p.returncode} {p.stderr.strip().splitlines()[-1:] }')
                    else:
                        say(f'commit failed: {c.stderr.strip()[:300]}')
                last = key
        except Exception as e:  # noqa: BLE001 - keep looping
            say(f'cycle failed: {e!r}')
        time.sleep(120)


if __name__ == '__main__':
    main()
