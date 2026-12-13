# Windows run queue

**After a restart**, run this one command in PowerShell (it starts the queue detached and returns):

    C:\cis6280\.venv\Scripts\python.exe C:\cis6280\outputs\relaunch_queue.py

It skips every finished variant and seed, and `--resume` skips finished episodes inside an unfinished one.
It refuses to start while another queue driver runs and waits for any running GPU job to end.

Updated 2026-12-13 02:53:56 by autopush.py. Code HEAD: 9f8845a.
Windows restart: RebootRequired True, CBS RebootPending True,
predicted restart window 2026-12-13 07:39 to 2026-12-13 10:39, updates paused until 2026-12-20T07:47:35Z, active hours 5:00-23:00.

Order: 1, 2, 3 (six variants, seeds 2 3), 5a, 5b, 10, 11, 8, 9, 4 (items 6 and 7 dropped on Dec 13).

| item | variant | seed | state | mean boxes | mean agent_s | wall_s | code |
|---|---|---|---|---|---|---|---|
| 1 | `track` | 0 | done | 2.413 | 13.36 | 407.0 | d8aa008 |
| 1 | `track-blind` | 0 | done | 1.140 | 12.55 | 381.7 | d8aa008 |
| 1 | `track:{"decode":1}` | 0 | done | 1.093 | 5.46 | 229.2 | d8aa008 |
| 1 | `track:{"decode":4}` | 0 | done | 1.607 | 5.53 | 247.1 | 9f8845a |
| 1 | `track:{"decode":16}` | 0 | done | 2.180 | 6.77 | 266.4 | 9f8845a |
| 1 | `track:{"ahead":0}` | 0 | done | 2.140 | 12.41 | 382.1 | 9f8845a |
| 1 | `servo-only` | 0 | running or interrupted (17/150 episodes cached) | | | | |
| 1 | `baseline` | 0 | pending (0/150 episodes cached) | | | | |
| 2 | render_cases.py --out outputs/cases | - | pending | | | | |
| 3 | `track-blind` | 2 | pending (0/150 episodes cached) | | | | |
| 3 | `track-blind` | 3 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"decode":1}` | 2 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"decode":1}` | 3 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"decode":4}` | 2 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"decode":4}` | 3 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"decode":16}` | 2 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"decode":16}` | 3 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"ahead":0}` | 2 | pending (0/150 episodes cached) | | | | |
| 3 | `track:{"ahead":0}` | 3 | pending (0/150 episodes cached) | | | | |
| 3 | `servo-only` | 2 | pending (0/150 episodes cached) | | | | |
| 3 | `servo-only` | 3 | pending (0/150 episodes cached) | | | | |
| 5a | `track:{"attempts":2}` | 0 | pending (0/150 episodes cached) | | | | |
| 5a | `track:{"attempts":2}` | 2 | pending (0/150 episodes cached) | | | | |
| 5a | `track:{"attempts":2}` | 3 | pending (0/150 episodes cached) | | | | |
| 5b | `track` | 2 | pending (0/150 episodes cached) | | | | |
| 5b | `track` | 3 | pending (0/150 episodes cached) | | | | |
| 10 | `track` | 0 | pending (0/150 episodes cached) | | | | |
| 10 | `track` | 2 | pending (0/150 episodes cached) | | | | |
| 10 | `track` | 3 | pending (0/150 episodes cached) | | | | |
| 11 | `track:{"decode":16}` | 0 | pending (0/150 episodes cached) | | | | |
| 11 | `track:{"decode":16}` | 2 | pending (0/150 episodes cached) | | | | |
| 11 | `track:{"decode":16}` | 3 | pending (0/150 episodes cached) | | | | |
| 8 | `track:{"decode":256}` | 0 | pending (0/150 episodes cached) | | | | |
| 8 | `track:{"decode":256}` | 2 | pending (0/150 episodes cached) | | | | |
| 8 | `track:{"decode":256}` | 3 | pending (0/150 episodes cached) | | | | |
| 9 | `track` | 0 | pending (0/24 episodes cached) | | | | |
| 9 | `baseline` | 0 | pending (0/24 episodes cached) | | | | |
| 9 | `servo-only` | 0 | pending (0/24 episodes cached) | | | | |
| 9 | `track:{"decode":16}` | 0 | pending (0/24 episodes cached) | | | | |
| 9 | `track:{"decode":256}` | 0 | pending (0/24 episodes cached) | | | | |
| 4 | `one-sample` | 0 | pending (0/100 episodes cached) | | | | |
| 4 | `one-sample` | 2 | pending (0/100 episodes cached) | | | | |
| 4 | `one-sample` | 3 | pending (0/100 episodes cached) | | | | |

## Notes

- Windows settings changed by Claude on the user's own request (Dec 13), all in
  HKLM\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings (the key the Settings app writes; no elevation, policy or
  service change):
  - 02:47:35, "pause updates for a week": added PauseUpdatesStartTime, PauseFeatureUpdatesStartTime,
    PauseQualityUpdatesStartTime = 2026-12-13T07:47:35Z and PauseUpdatesExpiryTime, PauseFeatureUpdatesEndTime,
    PauseQualityUpdatesEndTime = 2026-12-20T07:47:35Z (none existed before). Undo: Settings > Windows Update >
    Resume updates.
  - 02:50:05, active hours: ActiveHoursStart 11 -> 5, ActiveHoursEnd 5 -> 23 (05:00-23:00). Undo: Settings >
    Windows Update > Advanced options > Active hours.
  - After both, UpdatePolicy\Settings shows PausedQualityStatus=1 and PausedFeatureStatus=1. The restart for the
    updates installed 02:03-02:34 (KB5143579 and others) is still pending (RebootRequired True).
- Item 1 ran from the first driver (queue_d8aa008.py, started 02:12 at d8aa008). Planner was pulled to 9f8845a at
  02:32 (servo-only fix in registered.py only); the "(HEAD d8aa008 ...)" header line of ablation_s0_w8.log is
  hard-coded and stale, the code field of each report JSON is the commit at the time the report was written.
- On Dec 13 ~02:50 the two old drivers (queue_d8aa008.py, queue2_d8aa008.py) were stopped without touching item 1's
  running sweep, and relaunch_queue.py took over with the revised order. ablation_s0_w8.log therefore has no
  final "exit=" line; item 1 is complete when servo-only and baseline have their report JSONs.
- Tracking code (tracking.py, agent.py, gated.py, progress.py) is identical at d8aa008 and 9f8845a.
