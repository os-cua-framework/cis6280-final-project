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
  place it      the reference frames in which the hand brings a box to a tower of the present height,
                and lets go; left when the tower has grown by the box that was taken and the hand
                no longer touches it

Within a step a clock runs through those frames at the reference's pace and stops at the last one. If
it has stood there for `patience` blocks, or a box that seemed taken is back on the table, it goes `back`
subgoal intervals and the step is tried again; after `attempts` retries the box is given up.

Getting to the next box. After a placement the policy often hovers or wanders: conditioned on the frame
it sees, few of its samples head for the next box, so there is little to select. While the clock of a
fetch step is at least `handover` subgoal intervals before the frame of the grasp, `prompt` extra
candidates are therefore sampled from the same frozen policy conditioned on reference latents instead
(the subgoal frames just before and after the clock), which show the reference on its way to that box.
Every candidate is rolled out by the world model from the real current latent and scored the same way; a
prompted candidate is executed only if its cost is at least `gain` lower than the best ordinary one. The
approach, the grasp and the whole placement are left to ordinary samples.

Decoded reference plan (`replay`). Conditioned on a subgoal frame, the frozen policy produces what the
reference did in the 80 steps after that frame; choosing among `decode` samples the one whose world-model
prediction lands closest to the next subgoal frame gives the reference's actions block by block, including
when its fingers close and open. After a placement the planner replays the stretch of that plan that
takes the hand from the tower to above the next box (from the block after the reference let go, to the
block where its final descent to the box begins), starting at the point of the stretch that matches how
far the hand has already moved since its own fingers opened. With `lead`, the episode starts the same way,
with the reference's move from the start pose to above its first box, so that the boxes are taken in the
reference's order and its later frames show the scene as it is. With `carry`, once a box has left the table
it likewise replays the reference's carry of that box, from the block after its grasp to the block where
it starts to set the box down. The descent to a box, the grasp, setting a box down and letting go are
always left to ordinary samples.

Trying a grasp again (`regrasp`). When a grasp has failed (the box is back in view in its place, or the
step has waited too long), a short scripted motion returns the wrist, by its own odometry, to where the
replayed move to that box ended, and opens the hand with the reference's letting-go blocks from the
decoded plan; the policy then descends and grasps again from the state it started the last attempt in.
This is the only scripted motion in the planner.

World-model rollout and cost are the baseline's. The target is the reference latent one subgoal interval
ahead of the clock (interpolated between subgoal frames), never beyond the step's last frame. When the
reference's scene changes cannot be read from its frames, the episode runs the baseline's subgoal rule.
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
TRACE_FIELDS = ('phase', 'target', 'step', 'box', 'taken', 'tower', 'given_up', 'wait', 'fill', 'best_cost', 'median_cost', 'prompted',
                'touch')
CLEAR = 2   # hand pixels next to the tower's boxes at or below which the hand counts as off the tower
WRIST = 3   # the first three action dimensions move the wrist; the rest are finger joints
OPENING = .1            # mean finger step per block (raw action units) by which an executed block opens (or, with
                        # the other sign, closes) the hand
GRASP = .7              # finger travel of a run of closing (or opening) blocks that is a grasp (or a release);
                        # the reference's pre-shaping between boxes moves the fingers by 0.1-0.35
SINKING = .3            # downward wrist step per block (raw units, 15 mm each) that counts as descending
ORDINARY, PROMPTED, REPLAYED, SCRIPTED = 0, 1, 2, 3  # where the executed block came from
SPEED = 3.              # wrist step per block (raw units) of the scripted return to where a grasp was started


def finger_runs(steps, floor=.03, total=GRASP):
    """(first block, block after the last) of every run of blocks that move the fingers one way by `total`."""
    runs, begin = [], None
    for b, moving in enumerate(list(steps > floor)+[False]):
        if moving and begin is None:
            begin = b
        if not moving and begin is not None:
            if steps[begin:b].sum() >= total:
                runs.append((begin, b))
            begin = None
    return runs


class EventPlanningAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, gate=1, lookahead=1., patience=16, back=1.5,
                 attempts=2, hold=2, release=4, settle=24, prompt=0, gain=.25, handover=1., replay=0, decode=8,
                 carry=0, lead=0, regrasp=0, **kwargs):
        self.gate, self.lookahead, self.patience, self.back = bool(gate), float(lookahead), int(patience), float(back)
        self.attempts, self.hold, self.release, self.settle = int(attempts), int(hold), int(release), int(settle)
        self.prompt, self.gain, self.handover = int(prompt), float(gain), float(handover)
        self.replay, self.decode, self.carry, self.lead = bool(replay), int(decode), bool(carry), bool(lead)
        self.regrasp = bool(regrasp)
        self.events, self.trace, self.episode = None, [], None
        super().__init__(policy_path, device, candidates, tau, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self._write_trace()
        super().reset(goal_frames, init_frame, seed)
        self.trace, self.episode, self.events = [], seed, None
        self.phase, self.target, self.step_key, self.wait, self.fill = 0., 0., (FETCH, 0), 0, 0
        self.standing, self.prompted, self.last = False, 0, 0.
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
            self.stood = self.touch = 0  # consecutive frames with the box at the tower; hand pixels next to the tower
            self.placed = False        # a box has just been counted as placed: the hand is at the tower
            self.took = None           # the box that has just been counted as taken: it is in the hand
            self.cursor, self.until = None, 0  # block of the decoded plan being replayed, and where the replay ends
            self.shift = 0.            # reference time of the present step minus that of the replayed stretch
            self.since = np.zeros(WRIST)       # wrist travel since the fingers last opened, raw action units
            self.held_for = np.zeros(WRIST)    # wrist travel since the fingers last closed
            self.transits, self.carries = {}, {}
            self.stall = 0             # decisions spent at the end of the present step, whatever the hand covers
            self.gone = np.zeros(n)
            self.odometer = np.zeros(WRIST)    # wrist travel since the start of the episode
            self.anchor = None         # (box, odometer) where the last replayed move to a box ended
            self.script, self.opening = [], []  # scripted blocks still to run; the reference's letting-go blocks
            if self.replay:
                self._decode()
                if self.lead and 0 in self.transits:  # start with the reference's first box: later subgoal frames then fit the scene
                    self.cursor, self.until = 0, self.transits[0][1]
            self.tries = {}

    # ------------------------------------------------------------------ what the camera shows

    def _observe(self, frame):
        """Updates `taken`, `order` and `tower`; returns the boxes that are back on the table."""
        events = self.events
        gone, self.fill, self.touch = events.observe(frame)
        self.gone = gone
        on, off = gone >= events.shown, gone <= 1-events.shown  # nan compares False: a hidden place keeps its state
        flip = np.where(self.taken, off, on)
        self.streak = np.where(flip, self.streak+1, 0)
        ready = self.streak >= np.where(self.taken, self.release, self.hold)
        returned = [int(j) for j in np.flatnonzero(ready & self.taken)]
        for j in np.flatnonzero(ready & ~self.taken):
            self.order.append(int(j))
            self.took = int(j)
        self.taken = np.where(ready, ~self.taken, self.taken)
        self.streak[ready] = 0
        for j in returned:
            self.order.remove(j)
            self.lost.discard(j)
            if j in self.tower:
                self.tower.remove(j)
        # The newest taken box is in the hand until the tower shows about as many box-coloured pixels more as
        # this box added to the reference's tower and the hand no longer touches the tower (or the box has
        # been there for `settle` decisions). The same pixel test, a little looser, takes the last box off again.
        held = self._held()
        steps = events.steps
        self.standing = False
        if held is not None:
            self.standing = self.fill >= sum(steps[j] for j in self.tower)+.5*steps[held]  # at the tower, maybe still held
            self.on, self.off = (self.on+1 if self.standing and self.touch <= CLEAR else 0), 0
            self.stood = self.stood+1 if self.standing else 0
            if self.on >= self.hold or self.stood >= self.settle:  # let go, or at the tower for long enough
                self.tower.append(held)
                self.on = self.stood = 0
                self.placed = True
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
            return (PLACE, held), events.pick_times[level]-.5, min(events.place_times[level]+1., float(len(self.goals)))
        # The reference reaches its first box from the start pose and every later one from the tower, where
        # the hand is after a placement: once something has been placed, leave the first box for last.
        left = [j for j in range(len(events.pick_times)) if not self.taken[j] and j not in self.skipped]
        if left:
            j = min(left, key=lambda j: (j == 0 and bool(self.order), j))
            return (FETCH, j), float(events.place_times[j-1]) if j else 0., float(events.pick_times[j])
        end = float(len(self.goals))
        return (DONE, 0), end, end

    def _schedule(self, frame):
        """Advance the clock of the present step; returns the reference time (in subgoal frames) to aim at."""
        returned = self._observe(frame)
        key, first, last = self._step()
        retry = bool(returned) and key[0] == FETCH and key[1] in returned  # taken, yet back on the table
        if key != self.step_key:
            self.cursor, self.script = None, []  # the scene changed under a replay or a scripted return
        if key != self.step_key:
            self.step_key, self.wait, self.stall, self.phase = key, 0, 0, first
            stretch = None
            if self.placed and key[0] == FETCH and key[1] in self.transits:
                # From the tower to above this box the way the reference went, entering its path where the
                # hand's own travel since it let go fits best.
                stretch, done, self.shift = self.transits[key[1]], self.since, 0.
            elif (self.carry and self.took == key[1] and key[0] == PLACE and key[1] in self.carries
                    and len(self.tower) <= key[1]):
                # With the box from its place to above the tower the way the reference carried this box,
                # entering where the hand's travel since it closed fits best; only while the tower holds no
                # more boxes than the reference's did then, so that its travel height clears it. The
                # reference set this box down in the interval before frame place_times+1; this step ends at `last`.
                stretch, done = self.carries[key[1]], self.held_for
                self.shift = last-(self.events.place_times[key[1]]+1.)
            if stretch is not None:
                start, stop, travel = stretch
                gap = np.linalg.norm(np.concatenate([np.zeros((1, WRIST)), travel])-done, axis=1)
                self.cursor, self.until, self.queue = start+int(gap.argmin()), stop, []
                if self.cursor >= self.until:
                    self.cursor = None  # the hand is already as far as the stretch goes
        self.placed, self.took = False, None
        if self.cursor is not None:
            self.phase = max(self.cursor/INTERVAL+self.shift, first)
        phase = min(self.phase+1/INTERVAL, last)
        if (key[0] != DONE and phase >= last and not retry and not self.standing and self.cursor is None
                and not self.script):  # (a box being let go is not a failure)
            # While the hand covers the box a grasp may be under way: only decisions that show the box still in
            # its place count towards `patience`. Four times that at the end of the step is too long either way.
            busy = key[0] == FETCH and not self.gone[key[1]] <= 1-self.events.shown
            self.stall += 1
            self.wait = 0 if busy else self.wait+1
            retry = self.wait > self.patience or self.stall > 4*self.patience  # the step's change did not come
        if retry:  # try the step again, or give the box up
            self.wait = self.stall = 0
            self.tries[key] = self.tries.get(key, 0)+1
            if self.tries[key] > self.attempts:
                (self.lost if key[0] == PLACE else self.skipped).add(key[1])
            elif self.regrasp and key[0] == FETCH and self.anchor is not None and self.anchor[0] == key[1]:
                # Back to where the replayed move ended above this box, then open the hand the way the reference
                # lets go: the state from which the policy started its last attempt.
                move = self.anchor[1]-self.odometer
                blocks = max(int(np.ceil(np.abs(move).max()/SPEED)), 1)
                step = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)
                step[:, :WRIST] = move/blocks/STRIDE
                self.script, self.queue = [step.copy() for _ in range(blocks)]+list(self.opening), []
                phase = max(last-1., first)
            else:
                phase = max(last-self.back, first)
        self.phase, self.last = phase, last
        self.target = min(max(phase+self.lookahead, 0.), last)
        self.index = min(max(int(np.ceil(self.target))-1, 0), len(self.goals)-1)
        return self.target

    def _decode(self):
        """The reference's actions read off its frames with the frozen policy, and from them, for every box, the
        blocks that take the hand above it (from the start pose for the reference's first box, from the tower
        for the others) and, with the box in the hand, from there to above the tower."""
        events, k = self.events, max(self.decode, 1)
        latents = (self.path-self.z_mean)/self.z_std
        chunks = []
        for i in range(len(self.goals)):
            context = latents[i][None, None].expand(k, self.policy.cfg.context, -1)
            samples = self.policy.sample(context, INTERVAL, self.n_steps, self.lag, self.generator)
            with self._autocast():
                pred = self.encoder.rollout(self.path[i][None, None].expand(k, 1, -1),
                                            self.encoder.action_encoder(samples), INTERVAL)
            chunks.append(samples[int((pred[:, -1].float()-self.path[i+1]).square().sum(-1).argmin())])
        self.plan = torch.cat(chunks)  # (16 x subgoals, action block), normalized like the policy's output
        raw = np.clip(self.plan.cpu().numpy()*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM).sum(1)
        wrist, fingers = raw[:, :WRIST], raw[:, WRIST:].mean(1)
        lets_go, takes = finger_runs(-fingers), finger_runs(fingers)
        if lets_go:  # the reference opening its hand, without the little wrist motion that goes with it
            blocks = np.clip(self.plan[lets_go[0][0]:lets_go[0][1]].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            blocks = blocks.reshape(-1, STRIDE, RAW_ACTION_DIM)
            blocks[:, :, :WRIST] = 0
            self.opening = list(blocks)
        stop = next((begin for begin, _ in takes if begin < INTERVAL*(events.pick_times[0]+1)), None)
        while stop and wrist[stop-1, 2] < -SINKING:  # from the start pose to above the reference's first box
            stop -= 1
        if stop and stop >= 2:
            self.transits[0] = (0, stop, np.cumsum(wrist[:stop], 0))
        for j in range(1, len(events.pick_times)):
            lo, hi = INTERVAL*(events.place_times[j-1]-1), min(INTERVAL*(events.pick_times[j]+1), len(raw))
            start = next((end for begin, end in lets_go if lo <= begin < hi), None)  # the reference lets go of box j-1
            stop = next((begin for begin, _ in takes if start is not None and start <= begin < hi), None)  # and takes box j
            if stop is None:
                continue
            while stop > start and wrist[stop-1, 2] < -SINKING:  # the final descent is the policy's
                stop -= 1
            if stop-start >= 2:
                self.transits[j] = (start, stop, np.cumsum(wrist[start:stop], 0))
        for j in range(len(events.pick_times)):
            # (its fingers close up to two frames before the first frame that shows the box's place empty)
            lo, hi = INTERVAL*(events.pick_times[j]-2), min(INTERVAL*(events.place_times[j]+1), len(raw))
            start = next((end for begin, end in takes if lo <= begin < hi), None)  # the reference has taken box j
            stop = next((begin for begin, _ in lets_go if start is not None and start <= begin < hi), None)  # and lets go
            if stop is None:
                continue
            while stop > start and wrist[stop-1, 2] < -SINKING:  # setting the box down is the policy's
                stop -= 1
            if stop-start >= 2:
                self.carries[j] = (start, stop, np.cumsum(wrist[start:stop], 0))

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
        arrived = False
        if self.script:  # back above the box and open-handed after a failed grasp
            self.queue, self.prompted = [self.script.pop(0)], SCRIPTED
        elif self.cursor is not None:  # on the way to the next box or to the tower: the reference's own move
            chunk = self.plan[self.cursor:self.cursor+1]
            raw = np.clip(chunk.cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue, self.prompted = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM)), REPLAYED
            self.cursor += 1
            if self.cursor >= self.until:
                self.cursor, self.phase = None, self.until/INTERVAL+self.shift
                arrived = self.step_key[0] == FETCH
        elif not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator)
            prompt = self.prompt if self.step_key[0] == FETCH and self.phase <= self.last-self.handover else 0
            if prompt:
                # The same policy, shown the reference frames around the clock instead of the current frame.
                at = min(max(self.phase, 0.), len(self.path)-1.)
                shown = sorted({int(np.floor(at)), int(np.ceil(at))})
                context = torch.stack(pctx)[None].repeat(prompt, 1, 1)
                context[:, -1] = torch.stack([(self.path[shown[i % len(shown)]]-self.z_mean)/self.z_std
                                              for i in range(prompt)])
                blocks = torch.cat([blocks, self.policy.sample(context, self.generate, self.n_steps, self.lag, self.generator)])
            best, self.prompted = 0, ORDINARY
            if len(blocks) > 1:
                # Same rollout as GoalPlanningAgent, from the real frames: earlier context frames with the
                # blocks executed after them.
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(len(blocks), -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(len(blocks), -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = (pred[:, -1].float()-goal).square().sum(-1)
                best = int(self.last_distance[:n].argmin())
                if prompt:
                    other = n+int(self.last_distance[n:].argmin())
                    if self.last_distance[other] < (1-self.gain)*self.last_distance[best]:
                        best, self.prompted = other, PROMPTED
                best_cost, median_cost = float(self.last_distance[best]), float(self.last_distance[:n].median())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        fingers = block[:, WRIST:].sum(0).mean()
        self.since = np.zeros(WRIST) if fingers < -OPENING else self.since+block[:, :WRIST].sum(0)
        self.held_for = np.zeros(WRIST) if fingers > OPENING else self.held_for+block[:, :WRIST].sum(0)
        self.odometer = self.odometer+block[:, :WRIST].sum(0)
        if arrived:
            self.anchor = (self.step_key[1], self.odometer.copy())
        if os.environ.get(TRACE_ENV):
            self.trace.append((self.phase, self.target, self.step_key[0], self.step_key[1], int(self.taken.sum()),
                               len(self.tower), len(self.lost)+len(self.skipped), self.wait, self.fill, best_cost, median_cost,
                               self.prompted, self.touch))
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
