"""Phase-tracking test-time planner for the Planning track.

The released world model, policy and subgoal frames stay frozen; this module only changes how
candidate chunks are generated and scored at test time. The agent receives exactly what
GoalPlanningAgent receives (the subgoal frames, the first frame, the current frame and an
episode seed) and uses the seed for nothing but seeding the sampler.

Changes relative to GoalPlanningAgent, each of which can be switched off for ablations:

  track='phase'  GoalPlanningAgent advances an integer subgoal index only when the current
                 latent comes within tau of the active subgoal, so one subgoal that the policy
                 never visits closely freezes the goal for the rest of the episode. Here the
                 current latent is projected onto the nearby segments of the reference path
                 init -> g_0 -> ... -> g_{M-1}, which gives a continuous phase. Progress is
                 measured relative to neighbouring subgoals, so a subgoal can be skipped.
                 track='threshold' restores the baseline rule.
  lookahead      The world-model prediction h blocks ahead is scored against the reference at
                 phase + lookahead * h / 16 (subgoals are 16 blocks apart, so lookahead=1 asks the
                 candidate to keep the reference pace), linearly interpolated between the two
                 bracketing subgoals. The squared distance to the
                 interpolated point equals the same convex combination of the squared distances
                 to the two subgoals up to a candidate-independent constant, so this is a soft
                 blend of two real subgoals that slides smoothly as the phase advances.
  dense          Weight of the same time-aligned cost at intermediate rollout steps.
  commit         Keep the first `commit` blocks of the previously selected chunk fixed (clean
                 Diffusion Forcing prefix tokens at noise level 0) and resample only the rest.
  refine         CEM-style rounds: re-noise the best chunks to level `refine_t`, denoise, rescore.
  vote           Execute the medoid of the `vote` lowest-cost chunks instead of the argmin.
  amp            Run the policy sampler under autocast, as the world model already does.
  zscore         Measure latent distances per dimension in units of the training-set std.
  patience/temp  After `patience` blocks without phase progress, sample with noise scale `temp`.

With track='threshold', dense=0, commit=0, refine=0, vote=1, amp=0, zscore=0 and patience=0 the
agent reproduces GoalPlanningAgent exactly (tests/test_planner.py checks this).

Set the environment variable PLANNER_TRACE_DIR to write a per-step trace (TRACE_FIELDS) for every
episode; this is for development runs only.
"""
import contextlib
import os
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent

TRACE_ENV = 'PLANNER_TRACE_DIR'
TRACE_FIELDS = ('phase', 'raw_phase', 'path_distance', 'stalled', 'best_cost', 'median_cost')
INTERVAL = 16  # blocks between consecutive subgoal frames (80 control steps)


def project(path, x, lo, hi):
    """Closest point to each x on segments lo..hi (inclusive) of the polyline `path`.

    path: (M+1, D) points, segment s runs from path[s] to path[s+1]; x: (B, D).
    Returns the phase s + alpha in [lo, hi+1] and the squared distance to the closest point.
    """
    a, b = path[lo:hi+1], path[lo+1:hi+2]
    ab = b-a
    alpha = (((x[:, None]-a)*ab).sum(-1)/(ab.square().sum(-1)+1e-8)).clamp(0, 1)
    dist = (x[:, None]-a-alpha[..., None]*ab).square().sum(-1)
    best = dist.argmin(1)
    rows = torch.arange(len(x), device=x.device)
    return lo+best+alpha[rows, best], dist[rows, best]


class PhasePlanningAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', candidates=64, tau=.25, track='phase', lookahead=1., window=2,
                 rate=.5, pace=1.6, dense=0., commit=0, refine=0, refine_t=.5, refine_steps=4, vote=1, amp=1,
                 zscore=0, patience=0, temp=1.5, **kwargs):
        if track not in ('phase', 'threshold'):
            raise ValueError("track must be 'phase' or 'threshold'")
        self.track, self.lookahead, self.window = track, float(lookahead), int(window)
        self.rate, self.pace, self.dense = float(rate), float(pace), float(dense)
        self.commit, self.refine, self.refine_t, self.refine_steps = int(commit), int(refine), float(refine_t), int(refine_steps)
        self.vote, self.amp, self.patience, self.temp = int(vote), bool(amp), int(patience), float(temp)
        self.scale, self.trace, self.episode = 1., [], None
        super().__init__(policy_path, device, candidates, tau, **kwargs)
        if not 0 <= self.commit < self.generate:
            raise ValueError('need 0 <= commit < generate')
        if zscore:
            self.scale = 1/self.z_std

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self._write_trace()
        super().reset(goal_frames, init_frame, seed)
        self.phase, self.mark, self.stalled, self.blocks, self.plan = 0., 0., 0, 0, None
        self.trace, self.episode, self.path = [], seed, None
        if self.goals is not None:
            self.path = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals])*self.scale

    # ------------------------------------------------------------------ subgoal tracking

    def _track(self, z):
        """Update the phase from the current latent; returns the raw estimate and its path distance."""
        m = len(self.goals)
        if self.track == 'threshold':
            raw, dist = float(self.goal_index(z)), 0.
            self.phase = raw
        else:
            s = min(int(self.phase), m-1)
            raw, dist = (float(v) for v in project(self.path, (z*self.scale)[None], s, min(s+self.window, m-1)))
            # Monotone, at most `rate` intervals per block, and never further ahead of the clock than a
            # policy running `pace` times faster than the reference could be.
            cap = self.phase+self.rate
            if self.pace > 0:
                cap = min(cap, 1+self.pace*self.blocks/INTERVAL)
            self.phase = max(self.phase, min(raw, cap))
            self.index = min(max(round(min(self.phase+self.lookahead, m))-1, 0), m-1)
        self.blocks += 1
        if self.phase > self.mark+.25:
            self.mark, self.stalled = self.phase, 0
        else:
            self.stalled += 1
        return raw, dist

    def _target(self, h):
        """Reference latent that a prediction h blocks ahead is compared with."""
        if self.track == 'threshold':
            return self.path[self.index+1]
        m = len(self.goals)
        t = min(self.phase+self.lookahead*h/INTERVAL, m)
        i = min(int(t), m-1)
        return torch.lerp(self.path[i], self.path[i+1], t-i)

    # ------------------------------------------------------------------ candidates

    def _amp(self):
        return self._autocast() if self.amp else contextlib.nullcontext()

    def _sample(self, n, prefix=None, init=None, t0=1., steps=None, temperature=1.):
        """n chunks of `generate` blocks from the policy, in normalized action units.

        prefix: (p, A) clean blocks kept fixed as the first p tokens.
        init:   (n, generate, A) chunks to re-noise to level t0 before denoising (refinement).
        """
        policy, h = self.policy, self.generate
        pctx = [self.history[0]]*(policy.cfg.context-len(self.history))+self.history
        z = torch.stack(pctx)[None].expand(n, -1, -1)
        with self._amp():
            if prefix is None and init is None and temperature == 1.:
                return policy.sample(z, h, self.n_steps, self.lag, self.generator)
            eps = torch.randn(n, h, policy.cfg.action_dim, device=z.device, generator=self.generator)*temperature
            x = eps if init is None else (1-t0)*init+t0*eps
            p = 0 if prefix is None else min(len(prefix), h-1)
            if p:
                x[:, :p] = prefix[:p]
            steps = steps or self.n_steps
            for s in range(steps):
                t_now, t_next = t0*(1-s/steps), t0*(1-(s+1)/steps)
                t = torch.full((n, h), t_now, device=z.device)
                t[:, :p] = 0
                v = policy(z, x, t).float()
                x[:, p:] = x[:, p:]+(t_next-t_now)*v[:, p:]
            return x

    def _rollout(self, blocks):
        """World-model latents after each block of every chunk: (n, generate, D)."""
        n = len(blocks)
        # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
        # and the current frame with the n candidate chunks (same as GoalPlanningAgent).
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), blocks.size(1))
        return pred.float()

    def _cost(self, pred):
        horizon = pred.size(1)
        pred = pred*self.scale
        cost = (pred[:, -1]-self._target(horizon)).square().sum(-1)
        if self.dense > 0:
            mids = sorted({h for h in (horizon//4, horizon//2, 3*horizon//4) if 1 <= h < horizon})
            if mids:
                cost = cost+self.dense*torch.stack(
                    [(pred[:, h-1]-self._target(h)).square().sum(-1) for h in mids]).mean(0)
        return cost

    def _select(self, blocks, cost):
        if self.vote <= 1:
            return int(cost.argmin())
        top = cost.topk(min(self.vote, len(cost)), largest=False).indices
        head = blocks[top][:, :max(self.execute, 4)].flatten(1)
        return int(top[torch.cdist(head, head).square().sum(1).argmin()])

    def _plan(self):
        n = self.candidates
        stalled = self.patience > 0 and self.stalled >= self.patience
        prefix = self.plan[:self.commit] if self.commit and self.plan is not None and not stalled else None
        blocks = self._sample(n, prefix, temperature=self.temp if stalled else 1.)
        if n == 1 and not self.refine:
            return blocks[0]
        cost = self._cost(self._rollout(blocks))
        for _ in range(self.refine):
            k = max(1, n//8)
            elite = blocks[cost.topk(min(k, len(cost)), largest=False).indices]
            again = self._sample(n, prefix, elite.repeat(-(-n//len(elite)), 1, 1)[:n], self.refine_t, self.refine_steps)
            blocks, cost = torch.cat([blocks, again]), torch.cat([cost, self._cost(self._rollout(again))])
        self.last_distance = cost
        return blocks[self._select(blocks, cost)]

    # ------------------------------------------------------------------ control loop

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        raw, dist = self._track(z)
        best = median = float('nan')
        if not self.queue:
            self.last_distance = None
            chunk = self._plan()
            if self.last_distance is not None:
                best, median = float(self.last_distance.min()), float(self.last_distance.median())
            actions = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(actions.reshape(-1, STRIDE, RAW_ACTION_DIM))
            self.plan = chunk[self.execute:]  # what the selected chunk would do after the queued blocks
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        if os.environ.get(TRACE_ENV):
            self.trace.append((self.phase, raw, dist, self.stalled, best, median))
            if len(self.trace) % 20 == 0:
                self._write_trace(keep=True)
        return block

    def _write_trace(self, keep=False):
        out, trace = os.environ.get(TRACE_ENV), self.trace
        if not keep:
            self.trace = []
        if out and trace:
            Path(out).mkdir(parents=True, exist_ok=True)
            np.save(Path(out)/f'{self.episode}.npy', np.asarray(trace, np.float32))
