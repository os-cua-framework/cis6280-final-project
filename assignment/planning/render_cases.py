"""Sharp frames and planner internals of a few evaluated episodes, for the figures of the report.

Run from the repository root on the evaluation PC (about 15 minutes on the RTX 5070):

  python assignment/planning/render_cases.py --out outputs/cases

For every case (planner, scene, sampler seed) this
1. runs the episode exactly as evaluate.py does: same agent and configuration as the reports, same scene,
   same sampler seed, and the same 128 px frames for the agent;
2. records what the planner did: the executed actions, its state at every decision, and the candidates
   it sampled with their world-model distances (the 64 decoded samples per subgoal pair for track, the 16
   live-frame candidates per decision for the course planner);
3. replays the recorded actions in a fresh copy of the scene with a 512 px renderer and saves every
   decision's frame as a JPEG. The replay only renders. Nothing it produces reaches any agent.
It also renders the course's scripted reference run (as goals.py does) at 512 px for the same scenes, so
that the subgoal frames in the figures are sharp as well.

Nothing here changes the agents or the evaluation; the outputs are pictures and logs for the report.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

POLICY = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt'
WORLD_MODEL = 'checkpoints/jepa/smwm-c3/model.pt'
GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'
CONFIGS = {  # the configurations of the official reports
    'track': {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "decode": 64, "attempts": 0},
    'goal': {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25},
}
# (planner, scene seed, sampler seed). Chosen from the official reports before rendering: scene 100098 is
# a 4-box episode of track where the published course planner stacks none; 100038 another 4-box episode;
# 100060, 100069, 100145 and 100164 lose a box after their peak; 100152 knocks a box to the ground;
# 100087 is track's worst episode against the course planner; 100085 is the scene of the earlier figures.
CASES = [('track', s, 0) for s in (100098, 100038, 100060, 100069, 100145, 100164, 100152, 100087, 100085)] + \
        [('goal', s, 0) for s in (100098, 100085)]
HIRES = 512
WRIST = 3


def hires_env(seed, task):
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(**task), seed)
    env.reset(('init', seed))
    g = env.env.model.vis.global_
    g.offwidth, g.offheight = max(g.offwidth, HIRES), max(g.offheight, HIRES)
    env.env.resolution = HIRES
    return env


def save_jpeg(path, frame):
    import imageio.v2 as imageio
    imageio.imwrite(path, frame, quality=95)


def summarize_candidates(raw, a_std, a_mean):
    """Wrist path (cumulative wrist displacement after each block, raw units) and mean finger step per block
    of every sampled chunk: (k, blocks+1, 3) and (k, blocks)."""
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    x = np.clip(raw*a_std+a_mean, -1, 1).reshape(raw.shape[0], raw.shape[1], STRIDE, RAW_ACTION_DIM).sum(2)
    wrist = np.concatenate([np.zeros((x.shape[0], 1, WRIST)), np.cumsum(x[..., :WRIST], 1)], 1)
    return wrist.astype(np.float32), x[..., WRIST:].mean(-1).astype(np.float32)


def run_case(job):
    kind, seed, sample_seed, out = job
    import torch
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning import evaluate
    out = Path(out)/f'{kind}-{seed}-s{sample_seed}'
    (out/'hires').mkdir(parents=True, exist_ok=True)
    task = dict(target_count=4, horizon=1795, terminate_on_ground=False)
    agent = evaluate.make_agent(kind, POLICY, WORLD_MODEL, CONFIGS[kind])

    # Record every call of the policy sampler and of the world-model rollout (order is deterministic).
    samples, rollouts = [], []
    policy_sample, rollout = agent.policy.sample, agent.encoder.rollout

    def sample(*a, **k):
        x = policy_sample(*a, **k)
        samples.append(x.float().cpu().numpy())
        return x

    def roll(*a, **k):
        x = rollout(*a, **k)
        rollouts.append(x[:, -1].float().cpu().numpy())
        return x
    agent.policy.sample, agent.encoder.rollout = sample, roll

    episode_seed = seed + 1_000_000*sample_seed
    goal_frames, init_frame = evaluate.scene_goal_frames(GOALS, seed)
    agent.reset(goal_frames, init_frame, episode_seed)
    env = StackTaskEnv(TaskConfig(**task), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    actions, placed, count, ground, live, state, calls = [], [], [], [], [], [], []
    max_placed, info = 0, {}
    for step in range(task['horizon']):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            n = len(samples)
            block = agent.step(frame)
            live.append(frame)
            calls.append((n, len(samples)))  # sampler calls made during this decision
            s = dict(step=step, index=int(getattr(agent, 'index', -1)))
            if kind == 'track':
                s.update(cursor=int(getattr(agent, 'cursor', -1)), mode=int(getattr(agent, 'mode', -1)),
                         error=float(getattr(agent, 'error', float('nan'))), corrections=int(getattr(agent, 'count', 0)))
            else:
                d = agent.last_distance
                s.update(best=None if d is None else int(d.argmin()))
            state.append(s)
        actions.append(np.asarray(block[step % STRIDE], np.float32))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        placed.append(info['placed']), count.append(info.get('count', 0)), ground.append(info['ground'])
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            break
    env.close()
    agent.policy.sample, agent.encoder.rollout = policy_sample, rollout

    # Candidates and their world-model distances.
    a_std, a_mean = agent.a_std, agent.a_mean
    cand = {}
    if kind == 'track' and samples:
        with torch.no_grad():
            path = torch.cat([agent._encode(np.asarray(init_frame)[None]), agent.goals]).float().cpu().numpy()
        pairs = len(agent.goals)
        from assignment.training.planning.tracking import BATCH
        per_pair = -(-agent.decode//BATCH)  # sampler calls per subgoal pair (one while decode <= 256)
        wrist, fingers, cost = [], [], []
        for i in range(pairs):
            dec = np.concatenate(samples[i*per_pair:(i+1)*per_pair])
            ends = np.concatenate(rollouts[i*per_pair:(i+1)*per_pair])
            w, f = summarize_candidates(dec, a_std, a_mean)
            wrist.append(w), fingers.append(f)
            cost.append(((ends-path[i+1])**2).sum(-1))
        cand = dict(decode_wrist=np.stack(wrist), decode_fingers=np.stack(fingers), decode_cost=np.stack(cost),
                    decode_kept=np.stack(cost).argmin(1))
        if agent.plan is not None:
            cand.update(plan=agent.plan.astype(np.float32), reference_hand=agent.reference.astype(np.float32),
                        stops=np.array(sorted(agent.stops.items())), grasps=np.array(agent.grasps))
    elif kind == 'goal':
        wrist, fingers, best = [], [], []
        for (a, b), s in zip(calls, state):
            if b > a:
                w, f = summarize_candidates(samples[a], a_std, a_mean)
                wrist.append(w), fingers.append(f), best.append([s['step'], s['best'] if s['best'] is not None else -1])
        if wrist:
            cand = dict(live_wrist=np.stack(wrist), live_fingers=np.stack(fingers), live_best=np.array(best))
    np.savez_compressed(out/'log.npz', actions=np.stack(actions), placed=np.array(placed), count=np.array(count),
                        ground=np.array(ground), live=np.stack(live), **cand)
    (out/'state.json').write_text(json.dumps(state))

    # Replay the recorded actions with the 512 px renderer.
    env = hires_env(seed, task)
    same = True
    for step, a in enumerate(actions):
        if step % STRIDE == 0:
            save_jpeg(out/'hires'/f'{step//STRIDE:03d}.jpg', np.concatenate(list(env.env.render()), axis=1))
        _, _, _, _, info = env.step(a)
        same &= info['placed'] == placed[step]
    env.close()
    stage = [int(np.argmax(np.array(placed) >= k))+1 for k in range(1, max_placed+1)]
    summary = dict(kind=kind, scene=seed, sample_seed=sample_seed, config=CONFIGS[kind], code=evaluate.code_version(),
                   max_placed=int(max_placed), final_count=int(info.get('count', 0)), stage_steps=stage,
                   ground_falls=int(np.sum(ground)), replay_matches=bool(same))
    (out/'summary.json').write_text(json.dumps(summary, indent=1))
    return summary


def run_reference(job):
    seed, out = job
    from assignment.training.data.scripted import ScriptedStackPolicy
    out = Path(out)/f'reference-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    task = dict(target_count=4, horizon=1795, terminate_on_ground=False)
    env = hires_env(seed, task)
    policy = ScriptedStackPolicy(env.env, 'nominal', seed, recovery=True)
    save_jpeg(out/'init.jpg', np.concatenate(list(env.env.render()), axis=1))
    steps, k = [], 0
    with np.load(GOALS) as f:
        row = list(f['seeds']).index(seed)
        want = [int(s) for s in f['sub_steps'][row, :f['sub_count'][row]]]
    for step in range(task['horizon']):
        action, _ = policy.action(env.env, env.env.elapsed_steps)
        if action is None:
            break
        _, _, terminated, truncated, info = env.step(action)
        if step+1 in want:
            save_jpeg(out/f'sub_{want.index(step+1):02d}.jpg', np.concatenate(list(env.env.render()), axis=1))
            steps.append(step+1)
        if step+1 >= max(want) or terminated or truncated:
            break
    env.close()
    (out/'summary.json').write_text(json.dumps(dict(scene=seed, sub_steps=steps, expected=want), indent=1))
    return seed, len(steps), len(want)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('outputs/cases'))
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    os.chdir(ROOT)
    from assignment.training.planning import evaluate
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=evaluate.init_worker,
                             initargs=(ctx.Value('i', 0), [int(g) for g in args.gpus.split(',')])) as pool:
        refs = pool.map(run_reference, [(s, str(args.out)) for s in sorted({c[1] for c in CASES})])
        for r in refs:
            print('reference', r, flush=True)
        for r in pool.map(run_case, [(*c, str(args.out)) for c in CASES]):
            print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
