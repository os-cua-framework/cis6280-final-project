# Windows run logs (RTX 5070, native Windows, 8 workers)

Environment: Python 3.12.10, torch 2.14.0+cu130, MuJoCo 3.13.0, NVIDIA driver 610.88 (OpenGL 4.6).

| file | what | planner commit |
|---|---|---|
| unittest_838e3f6.log | tests.test_gated, test_planner, test_assignment (30 OK) | 838e3f6 |
| baseline48_w8.log | sweep.py run baseline --scenes 48 --workers 8 | 838e3f6 |
| gated48_w8.log | sweep.py run gated --scenes 48 --workers 8 --trace --videos 8 (folder event-57cb91d1) | 838e3f6 |
| report_gated_baseline48.txt | sweep.py report gated baseline --scenes 48 | 838e3f6 |
| baseline8_videos.log | sweep.py run baseline --scenes 8 --workers 8 --videos 8 --out outputs/sweep-videos | 838e3f6 |
| unittest_54703eb.log | same three test modules (30 OK) | 54703eb |
| gated2_48_w8.log | sweep.py run gated --scenes 48 --workers 8 --trace --videos 8 (folder event-467f211b) | 54703eb |
| prompted48_w8.log | sweep.py run prompted --scenes 48 --workers 8 --trace --videos 8 (folder event-467f211b) | 54703eb |
| report_prompted_gated_baseline48_54703eb.txt | sweep.py report prompted gated baseline --scenes 48 | 54703eb |
| report_gated_baseline48_54703eb.txt | sweep.py report gated baseline --scenes 48 (first 4 lines) | 54703eb |
| check_render_54703eb.txt | assignment/planning/check_render.py (same output as the first check on 838e3f6) | 54703eb |

The .log files are stdout+stderr of sweep.py with PYTHONIOENCODING=utf-8; the last line `exit=N` is the exit code.
| unittest_d3f8fb6.log | same three test modules (31 OK) | d3f8fb6 |
| replay48_w8.log | sweep.py run replay --scenes 48 --workers 8 --trace --videos 8 (folder event-3ef43048) | d3f8fb6 |
| report_replay_baseline48_d3f8fb6.txt | sweep.py report replay baseline --scenes 48 | d3f8fb6 |
| unittest_71e4a9f.log | same three test modules (31 OK) | 71e4a9f |
| carry48_w8.log | sweep.py run carry --scenes 48 --workers 8 --trace --videos 8 (folder event-fd1f802b) | 71e4a9f |
| report_carry_baseline48_71e4a9f.txt | sweep.py report carry baseline --scenes 48 | 71e4a9f |
| baseline150_w8.log | sweep.py run baseline --scenes 150 --workers 8 (48 resumed from cache, 102 new; folder goal-9ed5bc44) | 71e4a9f (agent.py unchanged since 838e3f6) |
| report_baseline150.txt | sweep.py report baseline --scenes 150 (first 3 lines) | 71e4a9f |
| unittest_deeef39.log | tests.test_tracking, test_gated, test_planner, test_assignment (37 OK) | deeef39 |
| track150_w8.log | sweep.py run track --scenes 150 --workers 8 --trace --videos 16 (folder track-317527b0) | deeef39 |
| report_track_baseline150_deeef39.txt | sweep.py report track baseline --scenes 150 | deeef39 |
| report_track_baseline48_deeef39.txt | sweep.py report track baseline --scenes 48 (first 4 lines) | deeef39 |
| unittest_c9a606b.log | tests.test_tracking, test_gated, test_planner, test_assignment (37 OK) | c9a606b |
| track2_150_w8.log | sweep.py run track --scenes 150 --workers 8 --trace --videos 16 (folder track-2d614c85) | c9a606b |
| report_track_baseline150_c9a606b.txt | sweep.py report track baseline --scenes 150 (first 4 lines) | c9a606b |
| report_track_baseline48_c9a606b.txt | sweep.py report track baseline --scenes 48 (first 4 lines) | c9a606b |
| official_track300x3_w8.log | OFFICIAL: sweep.py run track --scenes 300 --seeds 0 2 3 --workers 8 --out results (folder results/track-2d614c85) | c9a606b |
| report_official_track300x3_c9a606b.txt | OFFICIAL: sweep.py report track --scenes 300 --seeds 0 2 3 --out results | c9a606b |
| ablations150_w8.log | sweep.py run track:{register:0} / {ahead:0} / {attempts:0} / {decode:1} / {decode:4} / {decode:64} --scenes 150 --workers 8, one after another (folder track-2d614c85) | c9a606b |
| report_ablations150_c9a606b.txt | sweep.py report track and the six variants and baseline --scenes 150 (first 10 lines) | c9a606b |
| unittest_e4cf081.log | tests.test_tracking, test_gated, test_planner, test_assignment (37 OK) | e4cf081 |
| decode_a0_150_w8.log | sweep.py run track:{attempts:0,decode:64} then {attempts:0,decode:256} --scenes 150 --workers 8 (folder track-935edd5e) | e4cf081 |
| decode_a0_150_w8_part2.log | sweep.py run track:{attempts:0,decode:16} --scenes 150 --workers 8; the loop was stopped before decode 1024 on request, so there is no exit line | e4cf081 |
| official2_track_a0_d64_300x3_w8.log | OFFICIAL (final): sweep.py run track:{attempts:0,decode:64} --scenes 300 --seeds 0 2 3 --workers 8 --out results (folder results/track-935edd5e) | e4cf081 |
| report_official2_track_a0_d64_300x3_e4cf081.txt | OFFICIAL (final): sweep.py report track:{attempts:0,decode:64} --scenes 300 --seeds 0 2 3 --out results | e4cf081 |
| decode1024_a0_150_w8.log | sweep.py run track:{attempts:0,decode:1024} --scenes 150 --workers 8 (folder track-935edd5e) | e4cf081 |
| report_decode_curve150_e4cf081.txt | sweep.py report track:{attempts:0,decode:16/64/256/1024} baseline --scenes 150 (first 7 lines) | e4cf081 |

Held-out rehearsal at 2b330f9 (100 test-split scenes from seed 200000, made by make_goals.py; files outside this folder):

| file | command | commit |
|---|---|---|
| ../../dataset/goals/scripted-test100-every80/goals.json, preview.png | make_goals.py --out dataset/goals/scripted-test100-every80 --split test --start-seed 200000 --scenes 100 (goals.npz not pushed: 34379244 bytes, sha256 bad169302747686b3747e9b5ef1f6054a7ba97cc89edb38fba184ab00a200fec) | 2b330f9 |
| ../rehearsal_snapshots.log | nvidia-smi, CPU load and free memory right before each run | 2b330f9 |
| ../rehearsal_track.log | sweep.py run track --scenes 100 --seeds 0 2 3 --workers 8 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal (folder ../rehearsal/track-935edd5e); 11:41-11:55 on Dec 1 | 2b330f9 |
| ../rehearsal_baseline.log | sweep.py run baseline --scenes 100 --seeds 0 2 3 --workers 8 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal (folder ../rehearsal/goal-9ed5bc44); 11:55-13:57 on Dec 1, right after track | 2b330f9 |
| ../report_rehearsal_test100_2b330f9.txt | sweep.py report track baseline --scenes 100 --seeds 0 2 3 --split test --start-seed 200000 --goals dataset/goals/scripted-test100-every80/goals.npz --out outputs/rehearsal | 2b330f9 |
| ../rehearsal_run.cmd | the batch file that ran the two runs and the report one after another (started with Start-Process at 11:41) | 2b330f9 |
