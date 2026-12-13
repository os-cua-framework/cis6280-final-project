## Notes

- Windows settings: nothing has been changed by Claude. Windows Update installed KB5143579 and other updates on
  Dec 13 between 02:03 and 02:34 and has a restart pending; pausing updates waits for the user's own yes.
- Item 1 ran from the first driver (queue_d8aa008.py, started 02:12 at d8aa008). Planner was pulled to 9f8845a at
  02:32 (servo-only fix in registered.py only); the "(HEAD d8aa008 ...)" header line of ablation_s0_w8.log is
  hard-coded and stale, the code field of each report JSON is the commit at the time the report was written.
- On Dec 13 ~02:50 the two old drivers (queue_d8aa008.py, queue2_d8aa008.py) were stopped without touching item 1's
  running sweep, and relaunch_queue.py took over with the revised order. ablation_s0_w8.log therefore has no
  final "exit=" line; item 1 is complete when servo-only and baseline have their report JSONs.
- Tracking code (tracking.py, agent.py, gated.py, progress.py) is identical at d8aa008 and 9f8845a.
