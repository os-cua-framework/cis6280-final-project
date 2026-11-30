"""Tracking the reference through the frozen policy (evaluate.py --kind track).

The subgoal frames show a reference run of the same scene every 80 steps. Three observations make it
possible to follow that run closely with the frozen models:

1. Decoding. Conditioned on subgoal frame m instead of the current frame, the frozen policy outputs what
   the reference did in the 80 steps after that frame. Among `decode` samples the world model picks the one
   whose predicted latent lands closest to frame m+1. Chaining these gives the reference's actions block
   by block (wrist steps within about a centimetre per interval, and clearly visible finger closings and
   openings). Executed open loop the chain drifts and fails.

2. Registration. The drift is removed with the camera. In both views the white hand is easy to segment;
   the centroid of its pixels is a 4-number image position of the hand. Before every grasp and every
   release of the reference, the wrist is servoed until the hand's image position equals the reference's:
   first at the last subgoal frame before the fingers move, then once more at the block where they start
   to move, against the next subgoal frame minus the few decoded wrist steps in between. The
   pixel-to-wrist map is fitted by least squares from the wrist steps commanded so far and the image
   positions the camera then showed (plus the reference's own decoded steps and frames). This servo is a
   scripted controller driven by the camera; it only moves the wrist.

   Our tower stands where our first box landed, a few millimetres from the reference's. After every
   release the camera shows where the box stands (centroid of its pixels), and the following releases aim
   that many pixels off the reference's hand position.

3. Checking. Whether a box has really left its place on the table is read from the camera
   (`progress.SceneEvents`). If the reference's grasp of a box was replayed and the box is still there,
   the fingers are set back to the reference's finger pose at the registration frame (by the agent's own
   finger odometry), the wrist is registered again and the grasp is replayed, up to `attempts` times.

Only the episode's own first frame, subgoal frames and camera frames are used, with the frozen policy and
world model. If the decoded plan does not show a grasp, the episode runs the baseline planner.
"""
import os
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.gated import INTERVAL, TRACE_ENV, WRIST, finger_runs
from assignment.training.planning.progress import SceneEvents, grow, hand_mask

TRACE_FIELDS = ('cursor', 'mode', 'error_px', 'corrections', 'grasp', 'tries', 'gone')
REPLAY, REGISTER, FINGERS, BASELINE = 0, 1, 2, 3
BATCH = 256  # samples decoded at a time


def hand_position(frame, least=30, margin=2):
    """Image position of the hand: centroid (x, y) of its pixels in the left and in the right view; nan for a
    view in which the hand is barely visible or cut by the image border."""
    mask = hand_mask(frame, 0)
    half = mask.shape[1]//2
    out = []
    for left in (0, half):
        ys, xs = np.nonzero(mask[:, left:left+half])
        cut = len(xs) and (xs.min() < margin or xs.max() >= half-margin or ys.min() < margin or ys.max() >= mask.shape[0]-margin)
        out += [xs.mean(), ys.mean()] if len(xs) >= least and not cut else [np.nan, np.nan]
    return np.array(out)


def box_position(events, frame, box, least=.4):
    """Image position (x, y per view) of the box standing where the reference stacks its box number `box`: centroid
    of the box-coloured pixels near that place that are not the place of another tower box; nan for a view that
    shows too little of it."""
    place = events.owner == 2*box+1
    others = (events.owner >= 0) & (events.owner % 2 == 1) & ~place
    seen = events._boxes(np.asarray(frame)) & grow(place, 6) & ~others & ~hand_mask(frame)
    half = place.shape[1]//2
    out = []
    for left in (0, half):
        ys, xs = np.nonzero(seen[:, left:left+half])
        out += [xs.mean(), ys.mean()] if len(xs) >= max(least*place[:, left:left+half].sum(), 8) else [np.nan, np.nan]
    return np.array(out)


class ReferenceTrackingAgent(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, decode=16, tolerance=.7, corrections=8, gain=.8,
                 speed=3., attempts=2, check=12, register=1, ahead=12, ahead_release=0, follow=0, **kwargs):
        self.decode, self.tolerance, self.corrections = max(int(decode), 1), float(tolerance), int(corrections)
        self.gain, self.speed, self.attempts, self.check, self.register = float(gain), float(speed), int(attempts), int(check), bool(register)
        self.ahead, self.ahead_release, self.follow = int(ahead), int(ahead_release), bool(follow)
        self.plan, self.trace, self.episode = None, [], None
        super().__init__(policy_path, device, candidates, tau, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        self._write_trace()
        super().reset(goal_frames, init_frame, seed)
        self.trace, self.episode, self.plan = [], seed, None
        # Decoding the reference is this planner's main computation. evaluate.py times step() only, so it is
        # done in the first step rather than here, and `agent_s` includes it.
        self.pending = None if self.goals is None else (np.asarray(init_frame), np.asarray(goal_frames), seed)

    def _prepare(self, init_frame, goal_frames, seed):
        frames = [init_frame]+list(goal_frames)
        path = torch.cat([self._encode(frames[0][None]), self.goals])
        # The reference's actions, read off its frames. Its own random numbers, so that decoding does not
        # change what the baseline planner would sample in an episode that falls back to it.
        generator = torch.Generator(self.device).manual_seed(int(seed or 0)+7919)
        latents = (path-self.z_mean)/self.z_std
        chunks = []
        for i in range(len(self.goals)):
            best, least = None, float('inf')
            for start in range(0, self.decode, BATCH):  # in batches, to bound memory
                k = min(BATCH, self.decode-start)
                context = latents[i][None, None].expand(k, self.policy.cfg.context, -1)
                samples = self.policy.sample(context, INTERVAL, self.n_steps, self.lag, generator)
                with self._autocast():
                    pred = self.encoder.rollout(path[i][None, None].expand(k, 1, -1),
                                                self.encoder.action_encoder(samples), INTERVAL)
                cost = (pred[:, -1].float()-path[i+1]).square().sum(-1)
                if float(cost.min()) < least:
                    best, least = samples[int(cost.argmin())], float(cost.min())
            chunks.append(best)
        raw = np.clip(torch.cat(chunks).cpu().numpy()*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
        steps = raw.sum(1)
        fingers = steps[:, WRIST:].mean(1)
        grasps, releases = finger_runs(fingers), finger_runs(-fingers)
        if not grasps:
            return  # nothing to track: the baseline planner runs this episode
        self.plan = raw
        self.grasps = grasps
        self.finger_pose = np.concatenate([np.zeros((1, RAW_ACTION_DIM-WRIST)), np.cumsum(steps[:, WRIST:], 0)])  # before block b
        self.wrist_pose = np.concatenate([np.zeros((1, WRIST)), np.cumsum(steps[:, :WRIST], 0)])
        self.reference = np.array([hand_position(f) for f in frames])
        # Where to register, as {block: subgoal frame}: at the last subgoal frame before each grasp and each
        # release, and again at the block where the fingers start to move, against the next subgoal frame if
        # that one is at most `ahead` blocks later (the decoded wrist steps in between are subtracted).
        self.stops = {}
        usable = ~np.isnan(self.reference).all(1)  # the hand shows in at least one view
        for ahead, runs in ((self.ahead, grasps), (self.ahead_release, releases)):
            for begin, _ in (runs if self.register else []):
                before, after = begin//INTERVAL, -(-begin//INTERVAL)
                if usable[before]:
                    self.stops[INTERVAL*before] = before
                if after != before and after < len(usable) and usable[after] and INTERVAL*after-begin <= ahead:
                    self.stops[begin] = after
        events = SceneEvents(frames[0], goal_frames)
        self.events = events if events.ok and len(events.pick_times) == len(grasps) else None
        self.cursor, self.mode, self.done = 0, REPLAY, set()
        self.odometer, self.fingers = np.zeros(WRIST), np.zeros(RAW_ACTION_DIM-WRIST)
        self.moves, self.seen = [], []  # wrist odometer and hand image position at every decision
        self.count = self.grasp = 0
        # Our tower stands where our first box landed, not exactly where the reference's does. After each
        # release the camera shows where the box stands; later releases aim that many pixels off the reference.
        self.releases, self.release = releases, 0
        self.before_release = {INTERVAL*(begin//INTERVAL) for begin, _ in releases} | {begin for begin, _ in releases}
        self.shift = np.zeros(4)
        self.towers = None
        if self.events is not None and self.follow and len(releases) == len(grasps):
            self.towers = [box_position(events, frames[-1], j) for j in range(len(releases))]
        self.error, self.tries, self.gone = float('nan'), {}, float('nan')
        self.streak = 0

    # ------------------------------------------------------------------ registration

    def _map(self):
        """Pixels of hand motion per raw wrist unit, least squares over pairs of decisions a few blocks apart
        and over consecutive reference frames (their wrist steps are the decoded ones, so they count half).
        Each image coordinate is fitted from the pairs in which its view shows the hand."""
        moves, seen = np.array(self.moves), np.array(self.seen)
        wrist = [moves[b]-moves[a] for a in range(len(moves)) for b in range(a+2, min(a+6, len(moves)))]
        pixels = [seen[b]-seen[a] for a in range(len(moves)) for b in range(a+2, min(a+6, len(moves)))]
        for m in range(len(self.reference)-1):
            if INTERVAL*(m+1) < len(self.wrist_pose):
                wrist.append(.5*(self.wrist_pose[INTERVAL*(m+1)]-self.wrist_pose[INTERVAL*m]))
                pixels.append(.5*(self.reference[m+1]-self.reference[m]))
        wrist, pixels = np.array(wrist), np.array(pixels)
        out = np.zeros((WRIST, pixels.shape[1]))
        for c in range(pixels.shape[1]):
            ok = ~np.isnan(pixels[:, c])
            out[:, c] = np.linalg.lstsq(wrist[ok].T@wrist[ok]+1e-3*np.eye(WRIST), wrist[ok].T@pixels[ok, c], rcond=None)[0]
        return out  # (3, 4)

    def _correct(self, position):
        """One wrist block towards where the reference's hand is at the cursor, or None when it is there. With the
        hand visible in one view only, the correction is the smallest wrist move that fixes that view."""
        pixels = self._map()
        frame = self.stops[self.cursor]
        ahead = self.wrist_pose[min(INTERVAL*frame, len(self.wrist_pose)-1)]-self.wrist_pose[self.cursor]  # reference moves on by this
        error = self.reference[frame]-ahead@pixels-position
        if self.cursor in self.before_release:
            error = error+self.shift
        ok = ~np.isnan(error)
        self.error = float(np.abs(error[ok]).max()) if ok.any() else float('nan')
        if not self.error >= self.tolerance or self.count >= self.corrections:  # reached, hand not visible, or enough tries
            return None
        move = np.clip(self.gain*np.linalg.lstsq(pixels.T[ok], error[ok], rcond=None)[0], -self.speed, self.speed)
        block = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)
        block[:, :WRIST] = move/STRIDE
        self.count += 1
        return block

    def _set_fingers(self):
        """One block towards the reference's finger pose at the cursor, or None when the fingers are there."""
        gap = self.finger_pose[self.cursor]-self.fingers
        if np.abs(gap).max() < .05:
            return None
        block = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)
        block[:, WRIST:] = np.clip(gap/STRIDE, -1, 1)
        return block

    # ------------------------------------------------------------------ checking

    def _failed(self, frame):
        """After the grasp just replayed: is its box still in view in its place? Then go back for it."""
        if self.grasp >= len(self.grasps) or self.cursor != self.grasps[self.grasp][1]+self.check:
            return False
        box, self.grasp = self.grasp, self.grasp+1
        if self.events is None:
            return False
        self.gone = float(self.events.observe(frame)[0][box])
        if not self.gone <= 1-self.events.shown or self.tries.get(box, 0) >= self.attempts:
            return False
        self.tries[box] = self.tries.get(box, 0)+1
        self.grasp = box
        self.cursor = INTERVAL*(self.grasps[box][0]//INTERVAL)
        self.done -= {self.cursor, self.grasps[box][0]}
        return True

    def _look(self, frame):
        """A while after a release: where does the box stand, compared with the reference's?"""
        if self.towers is None or self.release >= len(self.releases) or self.cursor != self.releases[self.release][1]+self.check:
            return
        box, self.release = self.release, self.release+1
        off = box_position(self.events, frame, box)-self.towers[box]
        ok = ~np.isnan(off) & (np.abs(off) <= 10)  # further off than that it is not standing on the tower
        self.shift = np.where(ok, off, self.shift)

    # ------------------------------------------------------------------ control loop

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        if self.pending is not None:
            pending, self.pending = self.pending, None
            self._prepare(*pending)
        if self.plan is None:
            return super().step(frame)
        position = hand_position(frame)
        self.moves.append(self.odometer.copy())
        self.seen.append(position)
        block = None
        if self.mode == REPLAY:
            self._look(frame)
        if self.mode == REPLAY and self._failed(frame):
            self.mode = FINGERS
        if self.mode == FINGERS:
            block = self._set_fingers()
            if block is None:
                self.mode = REPLAY
        if self.mode == REPLAY and self.cursor in self.stops and self.cursor not in self.done:
            self.mode, self.count = REGISTER, 0
        if self.mode == REGISTER:
            block = self._correct(position)
            if block is None:
                self.mode = REPLAY
                self.done.add(self.cursor)
        if block is None:
            if self.cursor < len(self.plan):
                block = self.plan[self.cursor].copy()
                self.cursor += 1
            else:
                block = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)  # the reference is over: hold still
        self.odometer = self.odometer+block[:, :WRIST].sum(0)
        self.fingers = self.fingers+block[:, WRIST:].sum(0)
        self.index = min(self.cursor//INTERVAL, len(self.goals)-1)
        if os.environ.get(TRACE_ENV):
            self.trace.append((self.cursor, self.mode, self.error, self.count, self.grasp, sum(self.tries.values()), self.gone))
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
