"""Reference-paced latent MPC with a policy prior (Planning track).

The released world model, policy and subgoal frames stay frozen; this module only changes how
candidate chunks are generated, scored and selected at test time. The agent receives exactly
what GoalPlanningAgent receives (the subgoal frames, the first frame, the current frame and an
episode seed) and uses the seed for nothing but seeding the sampler.

What the baseline does badly (seen in its released videos and reports): its subgoal index only
advances when the current latent comes within tau of the active subgoal, so after one missed
subgoal or one failed grasp the goal freezes, and the policy then idles for hundreds of steps.
This planner keeps the goal moving and gives the search something to select when the policy
proposes nothing useful:

  Subgoal schedule (track, window, rate, pace, clock, slack)
      track='phase' projects the current latent onto the nearby segments of the reference path
      init -> g_0 -> ... -> g_{M-1} and keeps a continuous, monotone phase, so a subgoal the
      policy never visits closely is skipped. The phase is also never allowed to fall more than
      `slack` subgoal intervals behind the clock (`clock` intervals per 16 blocks, the reference
      pace): after a failed attempt the schedule moves on to the next box instead of freezing.
      track='clock' uses the clock alone; track='threshold' is the baseline rule.
  Cost (lookahead, dense, zscore)
      The prediction h blocks ahead is compared with the reference at phase + lookahead*h/16,
      linearly interpolated between the two bracketing subgoals (equal, up to a constant, to the
      same convex combination of the squared distances to those two subgoals). `dense` adds the
      same time-aligned cost at intermediate rollout steps.
  Candidates (candidates, keep, top, gain, boost, refine)
      `candidates` fresh policy samples, plus the `keep` best chunks of the previous step shifted
      by the executed blocks and completed by the policy (their known blocks are clean Diffusion
      Forcing prefix tokens). The first of those is the plan being executed. While the agent is on
      schedule it stays the plan as long as it ranks within the best `top` fraction of all
      candidates and no candidate is cheaper by the relative `gain`: the world-model score is
      noisy, so one lucky sample should not displace a plan that is still competitive, and a
      policy that is resampled every block otherwise switches between modes and idles. While the
      agent is behind schedule the cheapest candidate is always taken and the number of fresh
      samples is multiplied by `boost`.
      `refine` adds CEM-style rounds in the policy's noise space (re-noise the best chunks to level
      refine_t, denoise, rescore), which keeps the candidates on the policy's distribution.
  Idle recovery (idle, still)
      A policy with one frame of context can settle into repeating a no-op, and then every sample
      it proposes is the same no-op, so there is nothing to select. If the wrist commands of the
      last `idle` blocks add up to less than `still` millimetres, the agent runs a short scripted
      recovery instead of planning: open the fingers to their initial pose, rise 10 cm above the
      initial height, and return above the initial position, from where every demonstration
      starts. It is computed by summing the agent's own past commands; no state is read. This is
      a scripted controller and must be reported as such.
  Off by default (drifts, explore)
      While behind schedule, `drifts` extra candidates add a constant random wrist offset of scale
      `explore` (raw action units) to policy chunks; one is used only if it beats every policy
      proposal by the relative `gain`. Searching in action space can exploit world-model errors.
  amp
      Runs the policy sampler under autocast like the world model, with a float32 fallback.

With track='threshold', keep=0, idle=0, amp=0 and the other options at their defaults the agent
reproduces GoalPlanningAgent exactly (tests/test_planner.py checks this).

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
TRACE_FIELDS = ('phase', 'raw_phase', 'path_distance', 'behind', 'best_cost', 'median_cost', 'choice', 'surprise')
FRESH, KEPT, DRIFT, RECOVERY = 0, 1, 2, 3  # `choice`: where the executed block came from
INTERVAL = 16  # blocks between consecutive subgoal frames (80 control steps)
WRIST = 3      # the first three raw action dimensions are the wrist XYZ target increments
WRIST_MM = 15.           # wrist travel per control step at raw action 1 (docs/SIMULATOR.md)
RECOVERY_OPEN = 2        # blocks spent opening the fingers before the wrist moves
RECOVERY_LIFT = 100.     # mm above the initial wrist height at which the wrist travels back
RECOVERY_SPEED = .8      # largest raw wrist command during recovery
RECOVERY_NEAR = 15.      # mm: close enough to the initial position
RECOVERY_BLOCKS = 30     # hard limit on the length of one recovery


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
    def __init__(self, policy_path, device='cuda', candidates=32, tau=.25, track='phase', lookahead=1., window=2,
                 rate=.5, pace=1.6, clock=1., slack=1.5, dense=0., keep=4, top=.25, gain=.3, boost=2, refine=0,
                 refine_t=.5, refine_steps=4, idle=20, still=20., drifts=0, explore=.25, amp=1, zscore=0,
                 **kwargs):
        if track not in ('phase', 'clock', 'threshold'):
            raise ValueError("track must be 'phase', 'clock' or 'threshold'")
        self.track, self.lookahead, self.window = track, float(lookahead), int(window)
        self.rate, self.pace, self.clock, self.slack = float(rate), float(pace), float(clock), float(slack)
        self.dense, self.keep, self.top, self.gain, self.boost = float(dense), int(keep), float(top), float(gain), int(boost)
        self.drifts, self.explore, self.idle, self.still = int(drifts), float(explore), int(idle), float(still)
        self.refine, self.refine_t, self.refine_steps, self.amp = int(refine), float(refine_t), int(refine_steps), bool(amp)
        self.scale, self.trace, self.episode = 1., [], None
        super().__init__(policy_path, device, candidates, tau, **kwargs)
        if zscore:
            self.scale = 1/self.z_std
        std, mean = torch.tensor(self.a_std, device=device), torch.tensor(self.a_mean, device=device)
        self.action_std, self.action_low, self.action_high = std, (-1-mean)/std, (1-mean)/std

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self._write_trace()
        super().reset(goal_frames, init_frame, seed)
        self.phase, self.blocks, self.behind, self.elites, self.choice = 0., 0, False, None, FRESH
        self.expected = None  # world-model latent predicted for the next frame under the chunk being executed
        # Dead reckoning from the agent's own commands, in raw action units relative to the initial pose.
        self.wrist, self.fingers = np.zeros(WRIST), np.zeros(RAW_ACTION_DIM-WRIST)
        self.moves, self.recovering = [], 0
        self.trace, self.episode, self.path = [], seed, None
        if self.goals is not None:
            self.path = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals])*self.scale

    # ------------------------------------------------------------------ subgoal schedule

    def _track(self, z):
        """Update the phase from the current latent; returns the raw estimate and its path distance."""
        m = len(self.goals)
        raw, dist, self.behind = self.phase, 0., False
        if self.track == 'threshold':
            self.phase = raw = float(self.goal_index(z))
        else:
            now = self.clock*self.blocks/INTERVAL
            if self.track == 'clock':
                self.phase = raw = min(now, m)
            else:
                s = min(int(self.phase), m-1)
                raw, dist = (float(v) for v in project(self.path, (z*self.scale)[None], s, min(s+self.window, m-1)))
                # Matched progress: monotone, at most `rate` intervals per block, and never further ahead
                # of the clock than a policy running `pace` times faster than the reference could be.
                cap = self.phase+self.rate
                if self.pace > 0:
                    cap = min(cap, 1+self.pace*self.blocks/INTERVAL)
                matched = max(self.phase, min(raw, cap))
                # Clock floor: a frozen goal pins the scene, so never fall more than `slack` intervals behind.
                floor = min(now-self.slack, m) if self.clock > 0 else float('-inf')
                self.behind = floor > matched
                self.phase = max(matched, floor)
            self.index = min(max(round(min(self.phase+self.lookahead, m))-1, 0), m-1)
        self.blocks += 1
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

    def _denoise(self, n, prefix=None, init=None, t0=1., steps=None):
        policy, h = self.policy, self.generate
        pctx = [self.history[0]]*(policy.cfg.context-len(self.history))+self.history
        z = torch.stack(pctx)[None].expand(n, -1, -1)
        with self._amp():
            if prefix is None and init is None:
                return policy.sample(z, h, self.n_steps, self.lag, self.generator)
            x = torch.randn(n, h, policy.cfg.action_dim, device=z.device, generator=self.generator)
            if init is not None:
                x = (1-t0)*init+t0*x
            fixed = torch.zeros(n, h, dtype=torch.bool, device=z.device)
            if prefix is not None:
                x[:len(prefix), :prefix.size(1)] = prefix
                fixed[:len(prefix), :prefix.size(1)] = True
            steps = steps or self.n_steps
            for s in range(steps):
                t_now, t_next = t0*(1-s/steps), t0*(1-(s+1)/steps)
                t = torch.full((n, h), t_now, device=z.device).masked_fill(fixed, 0.)
                x = torch.where(fixed[..., None], x, x+(t_next-t_now)*policy(z, x, t).float())
            return x

    def _sample(self, n, prefix=None, init=None, t0=1., steps=None):
        """n chunks of `generate` blocks from the policy, in normalized action units.

        prefix: (k, p, A) clean blocks kept fixed as the first p tokens of the first k chunks.
        init:   (n, generate, A) chunks to re-noise to level t0 before denoising (refinement).
        """
        x = self._denoise(n, prefix, init, t0, steps)
        if self.amp and not torch.isfinite(x).all():
            self.amp = False  # half precision overflowed on this GPU: use float32 from now on
            x = self._denoise(n, prefix, init, t0, steps)
        return x

    def _drift(self, base):
        """Copies of `base` with one random constant wrist offset per chunk (std `explore`, raw units)."""
        offset = torch.randn(len(base), WRIST, device=base.device, generator=self.generator)*self.explore
        shift = torch.zeros(len(base), STRIDE, RAW_ACTION_DIM, device=base.device)
        shift[:, :, :WRIST] = offset[:, None]
        shift = shift.flatten(1)/self.action_std
        return torch.maximum(torch.minimum(base+shift[:, None], self.action_high), self.action_low)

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

    def _score(self, blocks):
        """Cost of every chunk and the latent each one predicts after its first block."""
        pred = self._rollout(blocks)
        return torch.nan_to_num(self._cost(pred), nan=float('inf'), posinf=float('inf')), pred[:, 0]

    def _plan(self):
        n = self.candidates*(max(self.boost, 1) if self.behind else 1)
        kept = self.elites if self.keep and self.elites is not None else None
        k = 0 if kept is None else len(kept)
        blocks = self._sample(k+n, kept)  # rows 0..k-1 continue the previous best chunks; row 0 is the current plan
        if k+n == 1 and not self.refine:
            self.choice = FRESH
            return blocks[0]
        rows = len(blocks)  # rows from the policy; any drifted copies follow them
        if self.behind and self.drifts > 0 and self.explore > 0:
            pick = torch.randint(rows, (self.drifts,), device=blocks.device, generator=self.generator)
            blocks = torch.cat([blocks, self._drift(blocks[pick])])
        drifted = len(blocks)
        cost, first = self._score(blocks)
        for _ in range(self.refine):
            elite = blocks[cost.topk(min(max(1, n//8), len(cost)), largest=False).indices]
            again = self._sample(n, None, elite.repeat(-(-n//len(elite)), 1, 1)[:n], self.refine_t, self.refine_steps)
            more, more_first = self._score(again)
            blocks, cost, first = torch.cat([blocks, again]), torch.cat([cost, more]), torch.cat([first, more_first])
        best = int(cost.argmin())
        if rows <= best < drifted:
            proposed = int(cost[:rows].argmin())
            if not cost[best] < (1-self.gain)*cost[proposed]:
                best = proposed  # a drifted copy must clearly beat what the policy proposes
        if (k and best and not self.behind and int((cost < cost[0]).sum()) < self.top*len(cost)
                and not cost[best] < (1-self.gain)*cost[0]):
            best = 0  # on schedule and the plan being executed is still competitive: keep it
        self.last_distance, self.expected = cost, first[best]
        self.choice = KEPT if best < k else DRIFT if rows <= best < drifted else FRESH
        if self.keep:
            order = [best]+[i for i in cost.argsort().tolist() if i != best][:self.keep-1]
            self.elites = blocks[order][:, self.execute:]
        return blocks[best]

    # ------------------------------------------------------------------ idle recovery

    def _idle(self):
        if self.idle <= 0 or len(self.moves) < self.idle:
            return False
        return float(np.linalg.norm(np.sum(self.moves[-self.idle:], 0)))*WRIST_MM < self.still

    def _recover(self):
        """One block of the scripted return to the initial hand pose; ends the recovery when it is reached."""
        self.recovering += 1
        wrist, fingers = self.wrist.copy(), self.fingers.copy()
        lift, near = RECOVERY_LIFT/WRIST_MM, RECOVERY_NEAR/WRIST_MM
        block = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)
        for a in block:
            a[WRIST:] = np.clip(-fingers, -1, 1)
            if self.recovering > RECOVERY_OPEN:
                if wrist[2] < lift-near:   # rise first, so the fingers clear whatever is below them
                    a[2] = min(RECOVERY_SPEED, lift-wrist[2])
                else:
                    a[:2] = np.clip(-wrist[:2], -RECOVERY_SPEED, RECOVERY_SPEED)
            wrist, fingers = wrist+a[:WRIST], fingers+a[WRIST:]
        arrived = wrist[2] >= lift-near and np.abs(wrist[:2]).max() < near
        if (arrived and self.recovering > RECOVERY_OPEN) or self.recovering >= RECOVERY_BLOCKS:
            self.recovering = 0
        self.queue, self.elites, self.choice = [], None, RECOVERY  # start from a clean slate afterwards
        return block

    # ------------------------------------------------------------------ control loop

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        raw, dist = self._track(z)
        best = median = surprise = float('nan')
        if self.expected is not None:  # how far the last one-block prediction was from what happened
            surprise, self.expected = float((z-self.expected).square().sum()), None
        if self.recovering or self._idle():
            self.last_distance = None
            block = self._recover()
        else:
            if not self.queue:
                self.last_distance = None
                chunk = self._plan()
                if self.last_distance is not None:
                    best, median = float(self.last_distance.min()), float(self.last_distance.median())
                actions = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
                self.queue = list(actions.reshape(-1, STRIDE, RAW_ACTION_DIM))
            block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        self.wrist, self.fingers = self.wrist+block[:, :WRIST].sum(0), self.fingers+block[:, WRIST:].sum(0)
        self.moves = (self.moves+[block[:, :WRIST].sum(0)])[-max(self.idle, 1):]
        if os.environ.get(TRACE_ENV):
            self.trace.append((self.phase, raw, dist, self.behind, best, median, self.choice, surprise))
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
