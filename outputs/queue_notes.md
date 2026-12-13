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
- Windows settings, 07:52: Windows had put active hours back to 11-5 by itself at about 07:51; Claude set them to
  5-23 again (the value the user approved at 02:50) and re-applies them if they revert until the queue ends.
