"""The course planner with RefTrack's camera registration and no decoding (evaluate.py --kind servo).

This is the ablation that keeps the wrist servo of tracking.py and removes the decoded plan, so the two
parts of the reported planner can be judged separately. Without a decoded plan there are no decoded
grasps and releases to register before. The subgoal frames still show them: `progress.SceneEvents` finds
the first subgoal frame in which each box has left the table (a pick) and the first in which it stands on
the tower (a place). The frame just before each such event is the reference's last view of the hand
before that grasp or release, and these frames are the registration points.

The agent is the course planner (agent.GoalPlanningAgent) step for step: as long as no registration frame
has been passed, it returns exactly the course planner's actions. When the planner's subgoal index moves past
a registration frame k, which happens once the live latent has come close to frame k, the agent pauses the
planner and servoes the wrist until the hand's pixel centroid in both views matches frame k, exactly as
tracking.py does (same tolerance, gain, step limit and cap on corrections). The pixel-to-wrist
map is fitted from the agent's own wrist moves only, because there are no decoded wrist steps to add. Then
the planner resumes towards the next subgoal. Like tracking.py, this reads only the episode's first frame,
its subgoal frames and the camera frames.
"""
import os
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.gated import TRACE_ENV, WRIST
from assignment.training.planning.progress import SceneEvents
from assignment.training.planning.tracking import hand_position

TRACE_FIELDS = ('index', 'mode', 'error_px', 'corrections', 'target')
PLAN, REGISTER = 0, 1


class RegisteredPlanningAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, tolerance=.7, corrections=8, gain=.8, speed=3.,
                 **kwargs):
        self.tolerance, self.corrections, self.gain, self.speed = float(tolerance), int(corrections), float(gain), float(speed)
        self.trace, self.episode, self.pending, self.latent = [], None, None, None
        super().__init__(policy_path, device, candidates, tau, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self._write_trace()
        self.latent = None
        super().reset(goal_frames, init_frame, seed)
        self.trace, self.episode = [], seed
        self.stops, self.done, self.mode, self.target = [], set(), PLAN, -1  # stops: frames to register at
        self.odometer, self.moves, self.seen = np.zeros(WRIST), [], []
        self.count, self.error = 0, float('nan')
        # Finding the registration frames reads every subgoal frame, so like tracking.py's decoding it is
        # done in the first step, where evaluate.py times it.
        self.pending = None if self.goals is None else (np.asarray(init_frame), np.asarray(goal_frames))

    def _prepare(self, init_frame, goal_frames):
        frames = [init_frame]+list(goal_frames)
        self.reference = np.array([hand_position(f) for f in frames])
        events = SceneEvents(init_frame, goal_frames)
        if not events.ok:
            return  # the subgoal frames show no clean pick-and-place sequence: the course planner as it is
        usable = ~np.isnan(self.reference).all(1)  # the hand shows in at least one view
        # frames[k] is subgoal frame k (frames[0] is the first frame); the planner aims at self.goals[k-1] = frames[k].
        self.stops = sorted({t-1 for t in events.pick_times+events.place_times if t-1 >= 1 and usable[t-1]})

    def _map(self):
        """Pixels of hand motion per raw wrist unit, least squares over pairs of decisions two to five blocks apart.
        Each image coordinate is fitted from the pairs in which its view shows the hand."""
        moves, seen = np.array(self.moves), np.array(self.seen)
        pairs = [(a, b) for a in range(len(moves)) for b in range(a+2, min(a+6, len(moves)))]
        out = np.zeros((WRIST, seen.shape[1]))
        if not pairs:
            return out
        wrist = np.array([moves[b]-moves[a] for a, b in pairs])
        pixels = np.array([seen[b]-seen[a] for a, b in pairs])
        for c in range(pixels.shape[1]):
            ok = ~np.isnan(pixels[:, c])
            if ok.any():
                out[:, c] = np.linalg.lstsq(wrist[ok].T@wrist[ok]+1e-3*np.eye(WRIST), wrist[ok].T@pixels[ok, c], rcond=None)[0]
        return out  # (3, 4)

    def _correct(self, position):
        """One wrist block towards the reference's hand in frame `target`, or None when it is there, out of view or
        the corrections are used up."""
        pixels = self._map()
        error = self.reference[self.target]-position
        ok = ~np.isnan(error)
        self.error = float(np.abs(error[ok]).max()) if ok.any() else float('nan')
        if not self.error >= self.tolerance or self.count >= self.corrections or not np.abs(pixels[:, ok]).any():
            return None
        move = np.clip(self.gain*np.linalg.lstsq(pixels.T[ok], error[ok], rcond=None)[0], -self.speed, self.speed)
        block = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)
        block[:, :WRIST] = move/STRIDE
        self.count += 1
        return block

    def _encode(self, frames):
        """The planner's step encodes the live frame; step() has done that already and hands the latent over."""
        if self.latent is not None:
            z, self.latent = self.latent, None
            return z[None]
        return super()._encode(frames)

    def _observe(self, z, block):
        """Keep the planner's context (recent latents and the blocks executed after them) in step during a correction."""
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        if self.pending is not None:
            pending, self.pending = self.pending, None
            self._prepare(*pending)
        position = hand_position(frame)
        self.moves.append(self.odometer.copy())
        self.seen.append(position)
        z = self._encode(frame[None])[0]
        if self.mode == PLAN:
            self.goal_index(z)  # the planner's own subgoal rule; its step below finds the same index
            # Subgoal index i means that the planner has passed frames 1..i and aims at frame i+1.
            passed = [k for k in self.stops if k <= self.index and k not in self.done]
            if passed:
                self.mode, self.target, self.count = REGISTER, max(passed), 0
                self.done.update(passed)
        block = self._correct(position) if self.mode == REGISTER else None
        if block is None:
            self.mode = PLAN
            self.latent = z
            block = super().step(frame)
        else:
            self._observe(z, block)
        self.odometer = self.odometer+block[:, :WRIST].sum(0)
        if os.environ.get(TRACE_ENV):
            self.trace.append((self.index, self.mode, self.error, self.count, self.target))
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
