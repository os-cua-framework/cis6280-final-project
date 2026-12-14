"""Every number in the report, computed from the evaluate.py reports (no episodes are run here).

Usage: python3 stats.py  ->  writes numbers.json next to this file.
Sources:
  ours (official)   results/track-935edd5e/*.json        (code e4cf081, 300 scenes x seeds 0 2 3)
  course baselines  checkpoints/eval/planning-val300/    (published by the course, same 300 x 3)
  ablations         results/experiments/track-2d614c85/  (code c9a606b, 150 scenes, seed 0)
  compute sweep     results/experiments/track-935edd5e/  (code e4cf081, 150 scenes, seed 0)
  baseline on GPU   results/experiments/goal-9ed5bc44/   (course planner on our RTX 5070)
  failed planners   results/experiments/event-*/         (48 scenes, seed 0)
  rehearsal         results/rehearsal-test100/           (100 unseen test scenes x seeds 0 2 3)
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
R = os.path.join(ROOT, "results")
EXP = os.path.join(R, "experiments")
PUB = os.path.join(ROOT, "checkpoints", "eval", "planning-val300")
B = 10000  # bootstrap resamples


def load(path):
    return json.load(open(path))


def files(folder, pattern):
    out = sorted(glob.glob(os.path.join(folder, pattern)))
    assert out, (folder, pattern)
    return out


def seed_of(d):
    return d["sample_seed"]


def summary(reports):
    """Mean boxes and the rest, over the episodes of the given reports (one per sampler seed)."""
    eps = [e for d in reports for e in d["episodes"]]
    m = np.array([e["max_placed"] for e in eps])
    out = {
        "episodes": len(eps),
        "mean_boxes": float(np.mean([np.mean([e["max_placed"] for e in d["episodes"]]) for d in reports])),
        "per_seed": {str(seed_of(d)): float(np.mean([e["max_placed"] for e in d["episodes"]])) for d in reports},
        "hist": [int((m == k).sum()) for k in range(5)],
        "reached": {f">={k}": float((m >= k).mean()) for k in range(1, 5)},
        "grasped": float(np.mean([e["grasp_steps"] > 0 for e in eps])),
        "ground_fall_episodes": float(np.mean([e["ground_falls"] > 0 for e in eps])),
        "agent_s": float(np.mean([e["agent_s"] for e in eps])),
        "agent_s_max": float(np.max([e["agent_s"] for e in eps])),
        "seconds": float(np.mean([e["seconds"] for e in eps])),
        "final_below_peak": float(np.mean([e["final_count"] < e["max_placed"] for e in eps])),
    }
    return out


def seed_stats(reports):
    """Mean and standard deviation (ddof 1) over sampler seeds of per-seed metrics: Mean boxes, the share of
    episodes with at least 2, 3 and 4 boxes (%), the share with a box on the ground (%), and agent_s."""
    rows = []
    for d in reports:
        m = np.array([e["max_placed"] for e in d["episodes"]])
        rows.append([m.mean(), 100*(m >= 2).mean(), 100*(m >= 3).mean(), 100*(m >= 4).mean(),
                     100*np.mean([e["ground_falls"] > 0 for e in d["episodes"]]),
                     np.mean([e["agent_s"] for e in d["episodes"]]),
                     np.mean([e["final_count"] for e in d["episodes"]])])
    rows = np.array(rows)
    names = ["mean_boxes", "ge2", "ge3", "ge4", "ground", "agent_s", "final_boxes"]
    sd = rows.std(0, ddof=1) if len(rows) > 1 else np.full(len(names), np.nan)
    return {n: {"mean": float(a), "sd": float(b)} for n, a, b in zip(names, rows.mean(0), sd)}


def paired(a_reports, b_reports, seed=0, key="max_placed"):
    """Paired difference a - b over matching (sampler seed, scene) episodes, with two bootstrap intervals:
    over episodes, and over scenes (all seeds of a scene resampled together)."""
    a = {(seed_of(d), e["scene_seed"]): e[key] for d in a_reports for e in d["episodes"]}
    b = {(seed_of(d), e["scene_seed"]): e[key] for d in b_reports for e in d["episodes"]}
    keys = sorted(set(a) & set(b))
    diff = np.array([a[k] - b[k] for k in keys], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (B, len(diff)))
    ep = np.percentile(diff[idx].mean(1), [2.5, 97.5])
    scenes = sorted({k[1] for k in keys})
    per_scene = np.array([np.mean([a[k] - b[k] for k in keys if k[1] == s]) for s in scenes])
    idx = rng.integers(0, len(per_scene), (B, len(per_scene)))
    sc = np.percentile(per_scene[idx].mean(1), [2.5, 97.5])
    return {"n": len(keys), "diff": float(diff.mean()), "ci_episode": [float(x) for x in ep],
            "ci_scene": [float(x) for x in sc], "better_scenes": int((per_scene > 0).sum()),
            "same_scenes": int((per_scene == 0).sum()), "worse_scenes": int((per_scene < 0).sum())}


def first_n(reports, n):
    """The same reports restricted to their first n scenes."""
    out = []
    for d in reports:
        d = dict(d)
        d["episodes"] = d["episodes"][:n]
        out.append(d)
    return out


def pick(folder, must, must_not=()):
    fs = [f for f in files(folder, "*.json") if all(m in os.path.basename(f) for m in must)
          and not any(m in os.path.basename(f) for m in must_not)]
    assert len(fs) == 1, (folder, must, fs)
    return [load(fs[0])]


def scenes_slice(reports, lo, hi):
    out = []
    for d in reports:
        d = dict(d)
        d["episodes"] = d["episodes"][lo:hi]
        out.append(d)
    return out


def main():
    N = {}
    ours = [load(f) for f in files(os.path.join(R, "track-935edd5e"), "*.json")]
    base = [load(f) for f in files(PUB, "goal-candidates16-tau0.25.sample*.json")]
    one = [load(f) for f in files(PUB, "one-sample.sample*.json")]
    for d in ours:
        assert d["code"].startswith("e4cf081") and d["config"]["decode"] == 64 and d["config"]["attempts"] == 0
        assert d["task"]["target_count"] == 4 and d["task"]["horizon"] == 1795 and len(d["episodes"]) == 300
    N["official"] = {"ours": summary(ours), "course_planner": summary(base), "one_sample": summary(one),
                     "ours_vs_course_planner": paired(ours, base), "ours_vs_one_sample": paired(ours, one),
                     "config": ours[0]["config"], "code": ours[0]["code"]}
    N["official"]["seed_stats"] = {"ours": seed_stats(ours), "course_planner": seed_stats(base), "one_sample": seed_stats(one)}
    # Scenes 151-300 were never used for any design choice (all development used the first 48-150 scenes).
    N["official"]["split"] = {
        "first150": paired(scenes_slice(ours, 0, 150), scenes_slice(base, 0, 150)),
        "last150": paired(scenes_slice(ours, 150, 300), scenes_slice(base, 150, 300)),
        "ours_first150": summary(scenes_slice(ours, 0, 150))["mean_boxes"],
        "ours_last150": summary(scenes_slice(ours, 150, 300))["mean_boxes"],
    }

    # The course planner on our GPU, first 150 scenes, seed 0: the compute reference.
    gpu = pick(os.path.join(EXP, "goal-9ed5bc44"), ["n150"])
    N["course_planner_our_gpu_150"] = summary(gpu)
    pub150 = [d for d in first_n(base, 150) if seed_of(d) == 0]
    N["course_planner_published_150_seed0"] = summary(pub150)
    base_agent_s = N["course_planner_our_gpu_150"]["agent_s"]
    N["official"]["compute_ratio"] = N["official"]["ours"]["agent_s"] / base_agent_s

    # Experiment A: ablations at c9a606b (decode 16, up to two regrasps), 150 scenes, seed 0.
    A = os.path.join(EXP, "track-2d614c85")
    full = pick(A, ["candidates16_decode16_execute1_generate16_tau0.25"], ["ahead0", "attempts0", "register0"])
    rows = {
        "full": full,
        "register0": pick(A, ["register0"]),
        "decode1": pick(A, ["decode1_"]),
        "decode4": pick(A, ["decode4_"]),
        "decode64": pick(A, ["decode64_"]),
        "ahead0": pick(A, ["ahead0"]),
        "attempts0": pick(A, ["attempts0"]),
        "both_views": pick(os.path.join(EXP, "track-317527b0"), ["n150"]),
        "course_planner": gpu,
    }
    N["ablation"] = {k: summary(v) for k, v in rows.items()}
    N["ablation_vs_full"] = {k: paired(v, full) for k, v in rows.items() if k != "full"}

    # Experiment B: decode sweep at e4cf081 (attempts 0), 150 scenes, seed 0.
    S = os.path.join(EXP, "track-935edd5e")
    sweep = {k: pick(S, [f"decode{k}_"]) for k in (16, 64, 256, 1024)}
    N["sweep"] = {str(k): summary(v) for k, v in sweep.items()}
    for k in N["sweep"]:
        N["sweep"][k]["ratio"] = N["sweep"][k]["agent_s"] / base_agent_s
    N["sweep_vs_64"] = {str(k): paired(v, sweep[64]) for k, v in sweep.items() if k != 64}
    rng = np.random.default_rng(1)
    for k, v in list(sweep.items()) + [("course", gpu)]:
        m = np.array([e["max_placed"] for e in v[0]["episodes"]], float)
        ci = np.percentile(m[rng.integers(0, len(m), (B, len(m)))].mean(1), [2.5, 97.5])
        (N["sweep"][str(k)] if k != "course" else N["course_planner_our_gpu_150"])["ci_mean"] = [float(x) for x in ci]
    N["sweep_vs_course_planner"] = {str(k): paired(v, gpu) for k, v in sweep.items()}
    N["ablation_vs_course_planner"] = {k: paired(v, gpu) for k, v in rows.items() if k != "course_planner"}

    # Earlier planners, first 48 scenes, seed 0, against the course planner on the same 48.
    g48 = pick(os.path.join(EXP, "goal-9ed5bc44"), ["n48"])
    failed = {
        "gated_v1": pick(os.path.join(EXP, "event-57cb91d1"), ["n48"]),
        "gated": pick(os.path.join(EXP, "event-467f211b"), ["tau0.25"], ["prompt8"]),
        "prompted": pick(os.path.join(EXP, "event-467f211b"), ["prompt8"]),
        "replay": pick(os.path.join(EXP, "event-3ef43048"), ["n48"]),
        "carry": pick(os.path.join(EXP, "event-fd1f802b"), ["n48"]),
    }
    N["failed"] = {k: summary(v) for k, v in failed.items()}
    N["failed"]["course_planner"] = summary(g48)
    N["failed_vs_course_planner"] = {k: paired(v, g48) for k, v in failed.items()}

    # Rehearsal on 100 unseen scenes (test split from seed 200000), seeds 0 2 3.
    T = os.path.join(R, "rehearsal-test100")
    rt = [load(f) for f in files(os.path.join(T, "track-935edd5e"), "*.json")]
    rg = [load(f) for f in files(os.path.join(T, "goal-9ed5bc44"), "*.json")]
    N["rehearsal"] = {"ours": summary(rt), "course_planner": summary(rg), "diff": paired(rt, rg)}
    N["rehearsal"]["seed_stats"] = {"ours": seed_stats(rt), "course_planner": seed_stats(rg)}
    N["rehearsal"]["ratio"] = N["rehearsal"]["ours"]["agent_s"] / N["rehearsal"]["course_planner"]["agent_s"]

    # Experiments A and B at the reported configuration on validation scenes 151-300, which never informed a
    # design choice, with seeds 0 2 3 (Windows runs of 2026-12-13, results/ablation-heldout/). The full planner's
    # episodes come from the official run and its reruns there check that episodes repeat. The course planner
    # and the one-sample policy on these scenes are the course's published episodes, as in the main table; the
    # course planner was also run once on our GPU (seed 0) as the same-night reference for planner time.
    H = os.path.join(R, "ablation-heldout")
    if os.path.isdir(H):
        held = scenes_slice(ours, 150, 300)
        held_base, held_one = scenes_slice(base, 150, 300), scenes_slice(one, 150, 300)
        assert all(d["episodes"][0]["scene_seed"] == 101647 for d in held+held_base+held_one)
        track = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "decode": 64, "attempts": 0}
        tag = lambda c: "_".join(f"{k}{v}" for k, v in sorted(c.items()))  # noqa: E731

        def runs(kind, config, scenes="seed101647-n150", split="val", where=H):
            fs = glob.glob(os.path.join(where, f"{kind}-*", f"*.{kind}.{tag(config)}.{split}-t4.*{scenes}-h1795*.json"))
            return sorted((load(f) for f in fs), key=seed_of)
        cells = {
            "full": held,
            "full_rerun": runs("track", track),
            "register0": runs("track", {**track, "register": 0}),
            "decode1": runs("track", {**track, "decode": 1}),
            "decode4": runs("track", {**track, "decode": 4}),
            "decode16": runs("track", {**track, "decode": 16}),
            "decode256": runs("track", {**track, "decode": 256}),
            "decode512": runs("track", {**track, "decode": 512}),
            "decode1024": runs("track", {**track, "decode": 1024}),
            "ahead0": runs("track", {**track, "ahead": 0}),
            "attempts2": runs("track", {**track, "attempts": 2}),
            "servo_only": runs("servo", {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}),
            "course_planner": held_base,
            "one_sample": held_one,
            "course_planner_our_gpu": runs("goal", {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}),
        }
        cells = {k: v for k, v in cells.items() if v}
        N["heldout"] = {k: {"seeds": [seed_of(d) for d in v], "summary": summary(v), "seed_stats": seed_stats(v)}
                        for k, v in cells.items()}
        if "full_rerun" in cells:   # episodes repeat? official run against its rerun, per seed
            same = {}
            for d in cells["full_rerun"]:
                off = {e["scene_seed"]: e["max_placed"] for h in held if seed_of(h) == seed_of(d) for e in h["episodes"]}
                same[str(seed_of(d))] = int(sum(off[e["scene_seed"]] == e["max_placed"] for e in d["episodes"]))
            N["heldout"]["rerun_same_episodes"] = same
        N["heldout_vs_course_planner"] = {k: paired(v, held_base) for k, v in cells.items()
                                          if k not in ("course_planner", "full_rerun")}
        N["heldout_vs_full"] = {k: paired(v, held) for k, v in cells.items() if k not in ("full", "full_rerun")}
        if "course_planner_our_gpu" in cells:   # planner time against the course planner measured the same night
            t0 = N["heldout"]["course_planner_our_gpu"]["summary"]["agent_s"]
            for k in cells:
                if k not in ("course_planner", "one_sample"):   # those times are from the course's machine
                    N["heldout"][k]["ratio"] = N["heldout"][k]["summary"]["agent_s"] / t0
        # Planner time measured without traces: 8 workers (results/timing-w8) and one worker (results/timing-w1).
        for name, sc in (("timing-w8", "seed101647-n150"), ("timing-w1", "seed101647-n24")):
            W = os.path.join(R, name)
            if os.path.isdir(W):
                t = {"decode64": runs("track", track, sc, where=W), "decode16": runs("track", {**track, "decode": 16}, sc, where=W),
                     "decode256": runs("track", {**track, "decode": 256}, sc, where=W),
                     "decode1024": runs("track", {**track, "decode": 1024}, sc, where=W),
                     "servo_only": runs("servo", {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}, sc, where=W),
                     "course_planner": runs("goal", {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}, sc, where=W)}
                N[name] = {k: {"seeds": [seed_of(d) for d in v], "agent_s": summary(v)["agent_s"],
                               "agent_s_per_seed": [float(np.mean([e["agent_s"] for e in d["episodes"]])) for d in v],
                               "mean_boxes": summary(v)["mean_boxes"]} for k, v in t.items() if v}
        T1 = os.path.join(R, "rehearsal-test100")
        to = [load(f) for f in glob.glob(os.path.join(T1, "df-*", "*.json"))]
        if to:
            N["rehearsal"]["one_sample"] = summary(to)
            N["rehearsal"]["seed_stats"]["one_sample"] = seed_stats(to)
        print("heldout", {k: (v["seeds"], round(v["seed_stats"]["mean_boxes"]["mean"], 3), round(v["summary"]["agent_s"], 1))
                          for k, v in N["heldout"].items() if isinstance(v, dict) and "seeds" in v})
        print("rerun same episodes", N["heldout"].get("rerun_same_episodes"), {k: N[k] for k in ("timing-w8", "timing-w1") if k in N})

    # Failure analysis on the official run: where episodes stop.
    eps = [e for d in ours for e in d["episodes"]]
    stage = {}
    for k in range(4):
        stage[f"reached_{k}"] = int(sum(e["max_placed"] >= k for e in eps))
        stage[f"reached_{k+1}"] = int(sum(e["max_placed"] >= k + 1 for e in eps))
    N["official"]["funnel"] = {f"p{k+1}_given_{k}": stage[f"reached_{k+1}"] / max(stage[f"reached_{k}"], 1) for k in range(4)}
    beps = [e for d in base for e in d["episodes"]]
    N["official"]["funnel_course_planner"] = {
        f"p{k+1}_given_{k}": sum(e["max_placed"] >= k + 1 for e in beps) / max(sum(e["max_placed"] >= k for e in beps), 1)
        for k in range(4)}
    N["official"]["first_placement_step_median"] = float(np.median([e["first_placement_step"] for e in eps if e["first_placement_step"] is not None and e["first_placement_step"] >= 0]))
    N["official"]["tower_fell_after_peak"] = float(np.mean([e["final_count"] < e["max_placed"] for e in eps]))
    N["official"]["course_tower_fell_after_peak"] = float(np.mean([e["final_count"] < e["max_placed"] for e in beps]))

    # Peak against end of episode. The metric counts the peak; final_count is the stack at the last step.
    N["official"]["final_vs_course_planner"] = paired(ours, base, key="final_count")
    # Which release first reached each stack height. The reference releases its four boxes around steps 300, 700,
    # 1100 and 1550, and no episode first reaches a height between steps 400-550, 850-950 or 1250-1450, so a step
    # tells the release. A height first reached by a later box than in the reference means that a box was lost
    # before and that the replay went on without it.
    def release(step):
        return 1 if step < 500 else 2 if step < 900 else 3 if step < 1350 else 4
    assert not any(400 <= st < 550 or 850 <= st < 950 or 1250 <= st < 1450 for e in eps for st in e["stage_steps"])
    later = np.array([any(release(st) > k for k, st in enumerate(e["stage_steps"], 1)) for e in eps])
    lost = np.array([e["final_count"] < e["max_placed"] for e in eps])
    raised = [sum(any(release(st) == r for st in e["stage_steps"]) for e in eps) / len(eps) for r in range(1, 5)]
    N["official"]["replay_after_loss"] = {
        "height_first_reached_by_later_box": float(later.mean()),
        "lost_after_peak": float(lost.mean()),
        "lost_after_peak_and_peak_by_later_box": float((later & lost).sum() / max(lost.sum(), 1)),
        "release_raises_stack": raised,
    }

    with open(os.path.join(HERE, "numbers.json"), "w") as f:
        json.dump(N, f, indent=1)
    o = N["official"]
    print("official", round(o["ours"]["mean_boxes"], 3), o["ours"]["per_seed"], "course", round(o["course_planner"]["mean_boxes"], 3),
          "one", round(o["one_sample"]["mean_boxes"], 3), "ratio", round(o["compute_ratio"], 3))
    print("paired vs course", o["ours_vs_course_planner"])
    print("split", o["split"])
    print("ablation", {k: round(v["mean_boxes"], 3) for k, v in N["ablation"].items()})
    print("abl vs full", {k: (round(v["diff"], 3), [round(x, 2) for x in v["ci_episode"]]) for k, v in N["ablation_vs_full"].items()})
    print("sweep", {k: (round(v["mean_boxes"], 3), round(v["agent_s"], 1), round(v["ratio"], 3), round(v["ground_fall_episodes"], 3)) for k, v in N["sweep"].items()})
    print("sweep vs 64", {k: (round(v["diff"], 3), [round(x, 2) for x in v["ci_episode"]]) for k, v in N["sweep_vs_64"].items()})
    print("failed", {k: round(v["mean_boxes"], 3) for k, v in N["failed"].items()})
    print("rehearsal", round(N["rehearsal"]["ours"]["mean_boxes"], 3), round(N["rehearsal"]["course_planner"]["mean_boxes"], 3), N["rehearsal"]["diff"])
    print("funnel", o["funnel"], o["funnel_course_planner"])
    print("hist", o["ours"]["hist"], o["course_planner"]["hist"], o["one_sample"]["hist"])
    print("reached", o["ours"]["reached"], o["course_planner"]["reached"], o["one_sample"]["reached"])
    print("ground", o["ours"]["ground_fall_episodes"], o["course_planner"]["ground_fall_episodes"], "fell after peak", o["tower_fell_after_peak"], o["course_tower_fell_after_peak"])
    print("course gpu150", N["course_planner_our_gpu_150"]["mean_boxes"], N["course_planner_our_gpu_150"]["agent_s"], "published150 s0", N["course_planner_published_150_seed0"]["mean_boxes"], N["course_planner_published_150_seed0"]["agent_s"])


if __name__ == "__main__":
    main()
