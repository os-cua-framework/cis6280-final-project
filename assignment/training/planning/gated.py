"""Event-gated subgoal schedule on top of the baseline planner (evaluate.py --kind event).

The baseline scores policy samples by the distance between the world model's predicted latent and a
subgoal latent. That distance mostly measures where the hand is: moving one box changes the latent
about five times less than 80 steps of hand motion do. A schedule that follows the latent therefore
follows the hand: after a missed grasp it keeps asking for the next subgoals while the box is still on
the table, and a subgoal that is never matched closely enough stays the goal for the rest of the episode.

Here the camera frames say what has really happened (`progress.SceneEvents`): which boxes have left
their place on the table, and whether the box in the hand has joined the tower. From that the planner is
always in one of two steps, and it aims at the part of the reference that shows this step:

  fetch a box   the reference frames in which the hand goes to the first box (in the reference's order)
                that is still on the table and takes it; left when any box leaves the table
  place it      the reference frames in which the hand brings a box to a tower of the present height;
                left when the tower has grown by the box that was taken

Within a step a clock runs through those frames at the reference's pace and stops at the last one. If
it has stood there for `patience` blocks, or a box that seemed taken is back on the table, it goes `back`
subgoal intervals and the step is tried again; after `attempts` retries the box is given up.

Candidates, world-model rollout and cost are the baseline's. The target is the reference latent one
subgoal interval ahead of the clock (interpolated between subgoal frames), never beyond the step's last
frame. When the reference's scene changes cannot be read from its frames, the episode runs the baseline.
"""
import os
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.progress import SceneEvents

INTERVAL = 16  # action blocks between two subgoal frames (80 control steps)
FETCH, PLACE, DONE = 0, 1, 2
TRACE_ENV = 'PLANNER_TRACE_DIR'
TRACE_FIELDS = ('phase', 'target', 'step', 'box', 'taken', 'tower', 'given_up', 'wait', 'fill', 'best_cost', 'median_cost')


class EventPlanningAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, gate=1, lookahead=1., patience=16, back=1.5,
                 attempts=2, hold=2, release=4, **kwargs):
        self.gate, self.lookahead, self.patience, self.back = bool(gate), float(lookahead), int(patience), float(back)
        self.attempts, self.hold, self.release = int(attempts), int(hold), int(release)
        self.events, self.trace, self.episode = None, [], None
        super().__init__(policy_path, device, candidates, tau, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self._write_trace()
        super().reset(goal_frames, init_frame, seed)
        self.trace, self.episode, self.events = [], seed, None
        self.phase, self.target, self.step_key, self.wait, self.fill = 0., 0., (FETCH, 0), 0, 0
        if self.goals is None:
            return
        self.path = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals])
        events = SceneEvents(init_frame, goal_frames) if self.gate else None
        if events is not None and events.ok:  # otherwise this episode runs the baseline's subgoal rule
            n = len(events.pick_times)
            self.events = events
            self.taken, self.streak = np.zeros(n, bool), np.zeros(n, int)  # boxes that have left their place
            self.order = []            # taken boxes, oldest first
            self.tower = []            # boxes counted as standing on the tower
            self.lost = set()          # taken boxes given up before they reached the tower
            self.skipped = set()       # boxes on the table given up
            self.on = self.off = 0     # consecutive frames that show the box in the hand on the tower / the last one off it
            self.tries = {}

    # ------------------------------------------------------------------ what the camera shows

    def _observe(self, frame):
        """Updates `taken`, `order` and `tower`; returns the boxes that are back on the table."""
        events = self.events
        gone, self.fill = events.observe(frame)
        on, off = gone >= events.shown, gone <= 1-events.shown  # nan compares False: a hidden place keeps its state
        flip = np.where(self.taken, off, on)
        self.streak = np.where(flip, self.streak+1, 0)
        ready = self.streak >= np.where(self.taken, self.release, self.hold)
        returned = [int(j) for j in np.flatnonzero(ready & self.taken)]
        for j in np.flatnonzero(ready & ~self.taken):
            self.order.append(int(j))
        self.taken = np.where(ready, ~self.taken, self.taken)
        self.streak[ready] = 0
        for j in returned:
            self.order.remove(j)
            self.lost.discard(j)
            if j in self.tower:
                self.tower.remove(j)
        # The newest taken box is in the hand until the tower shows about as many box-coloured pixels more as
        # this box added to the reference's tower. The same test, a little looser, takes the last box off again.
        held = self._held()
        steps = events.steps
        if held is not None:
            placed = self.fill >= sum(steps[j] for j in self.tower)+.5*steps[held]
            self.on, self.off = (self.on+1 if placed else 0), 0
            if self.on >= self.hold:
                self.tower.append(held)
                self.on = 0
        else:
            fell = bool(self.tower) and self.fill < sum(steps[j] for j in self.tower[:-1])+.25*steps[self.tower[-1]]
            self.on, self.off = 0, (self.off+1 if fell else 0)
            if self.off >= self.release:
                self.tower.pop()
                self.off = 0
        return returned

    def _held(self):
        """The box believed to be in the hand: the newest taken box that is neither on the tower nor given up."""
        for j in reversed(self.order):
            if j not in self.tower and j not in self.lost:
                return j
        return None

    # ------------------------------------------------------------------ schedule

    def _step(self):
        """(kind, index) of the present step and the reference frames [first, last] that show it."""
        events = self.events
        held = self._held()
        if held is not None:
            level = min(len(self.tower), len(events.place_times)-1)
            return (PLACE, held), events.pick_times[level]-.5, float(events.place_times[level])
        for j, last in enumerate(events.pick_times):
            if not self.taken[j] and j not in self.skipped:
                return (FETCH, j), float(events.place_times[j-1]) if j else 0., float(last)
        end = float(len(self.goals))
        return (DONE, 0), end, end

    def _schedule(self, frame):
        """Advance the clock of the present step; returns the reference time (in subgoal frames) to aim at."""
        returned = self._observe(frame)
        key, first, last = self._step()
        retry = bool(returned) and key[0] == FETCH and key[1] in returned  # taken, yet back on the table
        if key != self.step_key:
            self.step_key, self.wait, self.phase = key, 0, first
        phase = min(self.phase+1/INTERVAL, last)
        if key[0] != DONE and phase >= last and not retry:
            self.wait += 1
            retry = self.wait > self.patience  # the step's change did not come
        if retry:  # try the step again, or give the box up
            self.wait = 0
            self.tries[key] = self.tries.get(key, 0)+1
            if self.tries[key] > self.attempts:
                (self.lost if key[0] == PLACE else self.skipped).add(key[1])
            else:
                phase = max(last-self.back, first)
        self.phase = phase
        self.target = min(max(phase+self.lookahead, 0.), last)
        self.index = min(max(int(np.ceil(self.target))-1, 0), len(self.goals)-1)
        return self.target

    def _goal(self, t):
        i = min(int(t), len(self.path)-2)
        return torch.lerp(self.path[i], self.path[i+1], t-i)

    # ------------------------------------------------------------------ control loop

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        if self.events is None:
            return super().step(frame)
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self._goal(self._schedule(frame))
        best_cost = median_cost = float('nan')
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator)
            best = 0
            if n > 1:
                # Same rollout as GoalPlanningAgent: earlier context frames with the blocks executed after them.
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = (pred[:, -1].float()-goal).square().sum(-1)
                best = int(self.last_distance.argmin())
                best_cost, median_cost = float(self.last_distance.min()), float(self.last_distance.median())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        if os.environ.get(TRACE_ENV):
            self.trace.append((self.phase, self.target, self.step_key[0], self.step_key[1], int(self.taken.sum()),
                               len(self.tower), len(self.lost)+len(self.skipped), self.wait, self.fill, best_cost, median_cost))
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
