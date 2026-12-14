# Registration statistics from the servo traces that tracking.py writes (sweep.py --trace). Each row is one agent
# decision (5 control steps): cursor (plan block), mode (0 replay, 1 servo, 2 regrasp), error (px), corrections,
# grasps, tries, share replayed. The error and correction count are updated at every registration point and kept
# until the next one.
#   A registration that corrects the wrist is a run of mode-1 rows: its error before is the first row's (measured
#   before the first correction) and its error after is that of the row where the replay resumes.
#   A registration that finds the hand already within tolerance leaves no mode-1 row: it shows as a replay row
#   whose correction count is 0 and whose error differs from the row before.
#   A registration that cannot see the hand in either view gives up at once with a nan error.
# Usage: python3 registration.py [trace folder ...]   (default: the reported configuration on validation scenes
# 151-300, results/ablation-heldout/track-935edd5e/trace/<tag>/, all seeds)
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "results")
TAG = "attempts0_candidates16_decode64_execute1_generate16_tau0.25"
DEFAULT = os.path.join(ROOT, "ablation-heldout", "track-935edd5e", "trace", TAG)
TOL, CAP = 0.7, 8


def changed(a, b):
    return not (a == b or (np.isnan(a) and np.isnan(b)))


def events(trace):
    """(error before, error after, corrections) of every registration in one episode's trace."""
    out, i, prev_err = [], 0, float("nan")
    while i < len(trace):
        mode, err, n = trace[i, 1], float(trace[i, 2]), int(trace[i, 3])
        if mode == 1:
            j = i
            while j < len(trace) and trace[j, 1] == 1:
                j += 1
            if j < len(trace):   # registrations cut off by the horizon have no final measurement
                out.append((err, float(trace[j, 2]), int(trace[j, 3])))
                prev_err = float(trace[j, 2])
                i = j + 1
            else:
                i = j
            continue
        if mode == 0 and n == 0 and changed(err, prev_err):
            out.append((err, err, 0))
        prev_err = err
        i += 1
    return out


def main():
    folders = sys.argv[1:] or [DEFAULT]
    files = sorted(f for d in folders for f in glob.glob(os.path.join(d, "*.npy")))
    assert files, folders
    ev = np.array([e for f in files for e in events(np.load(f))])
    seen = ~np.isnan(ev[:, 0])
    blind = int((~seen).sum())
    ev = ev[seen & ~np.isnan(ev[:, 1])]
    before, after, n = ev[:, 0], ev[:, 1], ev[:, 2]
    R = {"traces": [os.path.relpath(d, HERE) for d in folders], "episodes": len(files), "registrations": int(len(ev)),
         "hand_out_of_view": blind, "no_correction_needed": int((n == 0).sum()), "tolerance_px": TOL,
         "before_median": float(np.median(before)), "after_median": float(np.median(after)),
         "share_within_tolerance": float(np.mean(after < TOL)), "share_at_cap": float(np.mean(n >= CAP)),
         "corrections_median": float(np.median(n)), "corrections_mean": float(np.mean(n)),
         "before": before.tolist(), "after": after.tolist()}
    json.dump(R, open(os.path.join(HERE, "registration.json"), "w"))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
