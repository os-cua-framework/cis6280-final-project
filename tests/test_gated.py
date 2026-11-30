"""Scene events read from camera frames, and the event-gated subgoal schedule."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from tests.test_planner import make_checkpoints

TABLE, ZONE, HAND = (96, 92, 90), (84, 204, 156), (250, 250, 250)
COLORS = [(163, 76, 204), (242, 122, 31), (51, 140, 230), (163, 76, 204)]
SPOTS = [(20, 80), (50, 30), (90, 100), (40, 150)]  # top-left corner of each box on the table; the last one in the right view only
TOWER = (100, 200)                                   # bottom-left corner of the tower


def scene(on_table=(1, 1, 1, 1), tower=0, hand=None):
    """A flat 128x256 picture: four 12x12 boxes on a grey table, `tower` boxes stacked, a white hand."""
    frame = np.zeros((128, 256, 3), np.uint8)
    frame[:] = TABLE
    frame[96:116, 190:222] = ZONE
    for present, color, (y, x) in zip(on_table, COLORS, SPOTS):
        if present:
            frame[y:y+12, x:x+12] = color
    for level in range(tower):
        y = TOWER[0]-12*level
        frame[y:y+12, TOWER[1]:TOWER[1]+12] = COLORS[level]
    if hand is not None:
        frame[hand[0]:hand[0]+16, hand[1]:hand[1]+20] = HAND
    return frame


def reference():
    """First frame and 16 subgoal frames: box k leaves the table at frame 4k-3 and is on the tower at frame 4k-1."""
    init = scene(hand=(SPOTS[0][0]-20, SPOTS[0][1]))
    frames = []
    for k in range(4):
        gone = [0]*k+[1]*(4-k)
        y, x = SPOTS[k]
        left = gone[:]
        left[k] = 0
        frames += [scene(left, k, (60, 120)),                          # carrying box k: it left the table
                   scene(left, k, (TOWER[0]-12*k-30, TOWER[1])),       # above the tower
                   scene(left, k+1, (TOWER[0]-12*k-30, TOWER[1]+30)),  # placed
                   scene(left, k+1, (10, 120))]                        # moving on
    return init, np.stack(frames)


class Events(unittest.TestCase):
    def test_reference_sequence(self):
        from assignment.training.planning.progress import PICK, PLACE, SceneEvents
        events = SceneEvents(*reference())
        self.assertTrue(events.ok)
        self.assertEqual(events.kinds, [PICK, PLACE]*4)
        self.assertEqual((events.pick_times, events.place_times), ([1, 5, 9, 13], [3, 7, 11, 15]))
        self.assertEqual((events.box_size.tolist(), events.steps.tolist()), ([144]*4, [144.]*4))

    def test_observe(self):
        from assignment.training.planning.progress import SceneEvents
        events = SceneEvents(*reference())
        for frame, gone, fill in ((scene(), [0, 0, 0, 0], 0), (scene((0, 1, 1, 1), 1), [1, 0, 0, 0], 144),
                                  (scene((0, 0, 1, 1), 1, hand=(60, 120)), [1, 1, 0, 0], 144),
                                  (scene((1, 0, 1, 1), 1), [0, 1, 0, 0], 144),          # another box than the reference's first
                                  (scene((0, 0, 0, 1), 3), [1, 1, 1, 0], 432)):
            seen = events.observe(frame)
            np.testing.assert_array_equal(seen[0], gone)
            self.assertEqual(seen[1], fill)
        hidden = events.observe(scene(hand=(SPOTS[1][0]-2, SPOTS[1][1]-4)))[0]  # the hand covers the second box
        self.assertTrue(np.isnan(hidden[1]) and hidden[0] == 0)
        darker = (scene((0, 1, 1, 1), 1).astype(np.float32)*.6).astype(np.uint8)  # a shadow over everything
        gone, fill, _ = events.observe(darker)
        np.testing.assert_array_equal(gone, [1, 0, 0, 0])
        self.assertGreater(fill, 100)
        shifted = scene((0, 1, 1, 1))
        shifted[100:112, 205:217] = COLORS[2]                                      # another box, 5 px beside the reference's
        self.assertEqual(events.observe(shifted)[1], 144)
        self.assertEqual(events.observe(scene((0, 1, 1, 1), 1, hand=(10, 120)))[2], 0)          # hand away from the tower
        self.assertGreater(events.observe(scene((0, 1, 1, 1), 1, hand=(86, 196)))[2], 20)      # hand on the tower
        self.assertEqual(events.observe(scene((0, 1, 1, 1), 1, hand=(70, 196)))[2], 0)         # hand lifted off it

    def test_unreadable_reference(self):
        from assignment.training.planning.progress import SceneEvents
        init, frames = reference()
        self.assertFalse(SceneEvents(init, frames[:1].repeat(6, 0)).ok)                      # one pick, nothing placed
        self.assertFalse(SceneEvents(init, init[None].repeat(6, 0)).ok)                      # nothing happens
        self.assertFalse(SceneEvents(init, np.random.default_rng(0).integers(0, 256, frames.shape, dtype=np.uint8)).ok)


@unittest.skipIf(torch is None, 'torch is not installed')
class Gated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.policy = make_checkpoints(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def agent(self, **config):
        from assignment.training.planning.gated import EventPlanningAgent
        return EventPlanningAgent(self.policy, 'cpu', **{'n_steps': 3, 'candidates': 4, **config})

    def run_schedule(self, agent, frames, reset=True):
        if reset:
            init, goals = reference()
            agent.reset(goals, init, 0)
        out = []
        for frame in frames:
            agent.step(frame)
            out.append((round(agent.phase, 4), agent.step_key))
        return out

    def test_baseline_without_gates(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        init, goals = reference()
        noise = np.random.default_rng(1).integers(0, 256, (5, 128, 256, 3), dtype=np.uint8)
        still = (np.repeat(init[None], 3, 0), init)  # a reference in which nothing changes cannot be read
        for config, start in ((dict(gate=0), (goals, init)), (dict(), still)):
            ours, base = self.agent(**config), GoalPlanningAgent(self.policy, 'cpu', n_steps=3, candidates=4)
            ours.reset(*start, 7)
            base.reset(*start, 7)
            self.assertIsNone(ours.events)
            for frame in noise:
                np.testing.assert_array_equal(ours.step(frame), base.step(frame))

    def test_clock_waits_and_retries(self):
        from assignment.training.planning.gated import FETCH
        agent = self.agent(patience=4, back=.5, attempts=2)
        trail = self.run_schedule(agent, [scene(hand=(8, 80))]*60)  # no box ever leaves the table
        phases = [p for p, _ in trail]
        self.assertEqual(phases[14:19], [.9375]+[1.]*4)       # reaches the frame of the first pick and waits `patience` blocks
        self.assertEqual(phases[19], .5)                      # then goes back and comes again
        self.assertEqual(phases[27], 1.)
        self.assertEqual(agent.skipped, {0})                  # gave the box up after two retries
        self.assertEqual(trail[-1][1], (FETCH, 1))            # and aims at the next one: from the frame the first was placed
        self.assertTrue(3. <= agent.phase <= 5.)

    def test_steps_follow_the_scene(self):
        from assignment.training.planning.gated import DONE, FETCH, PLACE
        agent = self.agent(patience=50, hold=2, release=3)
        trail = self.run_schedule(agent, [scene(hand=(8, 80))]*3+[scene((1, 0, 1, 1), 0, (60, 120))]*3)
        self.assertEqual([k for _, k in trail], [(FETCH, 0)]*4+[(PLACE, 1)]*2)  # the second box was taken: place whichever it is
        self.assertEqual(trail[4][0], .5+1/16)                # at the reference's first carry, wherever the clock was
        self.assertAlmostEqual(agent.target, agent.phase+1)
        trail = self.run_schedule(agent, [scene((1, 0, 1, 1), 1, (10, 120))]*3, reset=False)
        self.assertEqual([k for _, k in trail], [(PLACE, 1), (FETCH, 2), (FETCH, 2)])  # on the tower: next, a box the
        self.assertEqual((agent.tower, trail[1][0]), ([1], 7+1/16))                    # reference fetches from the tower
        held = self.run_schedule(agent, [scene((1, 0, 0, 1), 1, (60, 120))]*2+[scene((1, 0, 0, 1), 2, (80, 196))]*4, reset=False)
        self.assertEqual([k for _, k in held], [(FETCH, 2)]+[(PLACE, 2)]*5)            # at the tower but the hand is still on it
        self.assertEqual(agent.wait, 0)
        self.run_schedule(agent, [scene((1, 0, 0, 1), 2, (10, 120))]*2, reset=False)
        self.assertEqual((agent.tower, agent.step_key), ([1, 2], (FETCH, 3)))
        trail = self.run_schedule(agent, [scene((0, 0, 0, 1), 2, (60, 120))]*2+[scene((0, 0, 0, 1), 3, (10, 120))]*2, reset=False)
        self.assertEqual([k for _, k in trail], [(FETCH, 3), (PLACE, 0), (PLACE, 0), (FETCH, 3)])
        self.assertEqual(trail[1][0], 9-.5+1/16)              # the third placement of the reference: a tower of two
        self.assertEqual(trail[3][0], 11+1/16)                # last box: from the frame the reference placed its third
        trail = self.run_schedule(agent, [scene((0, 0, 0, 1), 2, (10, 120))]*3, reset=False)  # the top box fell off
        self.assertEqual((trail[-1][1], agent.tower), ((PLACE, 0), [1, 2]))
        trail = self.run_schedule(agent, [scene((0, 0, 0, 0), 4)]*12, reset=False)  # everything stands
        self.assertEqual((trail[-1], sorted(agent.tower)), ((16., (DONE, 0)), [0, 1, 2, 3]))

    def test_failed_grasp_is_retried_at_once(self):
        from assignment.training.planning.gated import FETCH, PLACE
        agent = self.agent(patience=50, back=.75, release=3)
        frames = [scene(hand=(8, 80))]*16+[scene((0, 1, 1, 1), 0, (40, 90))]*4+[scene(hand=(8, 80))]*4
        trail = self.run_schedule(agent, frames)
        self.assertEqual([k[0] for _, k in trail[16:]], [FETCH]+[PLACE]*5+[FETCH]*2)   # taken, then back after `release` frames
        self.assertEqual(trail[22][0], .25)                   # before the grasp again, without waiting
        self.assertEqual(agent.tries, {(FETCH, 0): 1})

    def test_prompted_candidates(self):
        from assignment.training.planning.gated import EventPlanningAgent
        init, goals = reference()
        first = {}
        for name, config in (('plain', dict()), ('never', dict(prompt=4, gain=1., handover=0)),
                             ('always', dict(prompt=4, gain=-1e9, handover=0)), ('late', dict(prompt=4, gain=-1e9))):
            agent = self.agent(**config)
            agent.reset(goals, init, 3)
            first[name] = agent.step(scene(hand=(8, 80)))
            used = name in ('never', 'always')
            self.assertEqual((len(agent.last_distance), agent.prompted), (8 if used else 4, int(name == 'always')))
        np.testing.assert_array_equal(first['plain'], first['never'])   # prompted samples are drawn after the ordinary ones
        np.testing.assert_array_equal(first['plain'], first['late'])    # less than `handover` before the grasp: ordinary only
        self.assertFalse(np.array_equal(first['plain'], first['always']))
        agent = self.agent(prompt=4, gain=-1e9, hold=1)                 # on the way to a later box, and not while placing
        self.run_schedule(agent, [scene((0, 1, 1, 1), 0, (60, 120))])
        self.assertEqual((agent.step_key[0], len(agent.last_distance)), (1, 4))
        self.run_schedule(agent, [scene((0, 1, 1, 1), 1, (10, 120))]*2, reset=False)
        self.assertEqual((agent.step_key, len(agent.last_distance), agent.prompted), ((0, 1), 8, 1))
        self.assertIsInstance(agent, EventPlanningAgent)

    def test_replays_the_way_to_the_next_box(self):
        from assignment.training.planning.gated import FETCH, ORDINARY, REPLAYED
        agent = self.agent(replay=1, decode=2, hold=1)
        init, goals = reference()
        agent.reset(goals, init, 0)
        self.assertEqual(tuple(agent.plan.shape), (16*len(goals), 125))     # one decoded block per 5 control steps
        agent.transits = {1: (48, 53, np.cumsum(np.ones((5, 3)), 0))}        # blocks 48..52 lead to the reference's second box
        self.run_schedule(agent, [scene((0, 1, 1, 1), 0, (60, 120))], reset=False)   # first box taken
        self.assertIsNone(agent.cursor)
        agent.since = np.array([2.2, 2., 1.9])                               # the hand has already moved about two blocks' worth
        expected = lambda b: np.clip(agent.plan[b].cpu().numpy()*agent.a_std+agent.a_mean, -1, 1).reshape(5, 25)  # noqa: E731
        placed = scene((0, 1, 1, 1), 1, (10, 120))
        for block in (50, 51, 52):
            np.testing.assert_array_equal(agent.step(placed), expected(block))
            self.assertEqual((agent.step_key, agent.prompted), ((FETCH, 1), REPLAYED))
        self.assertIsNone(agent.cursor)                                       # handed back at the start of the descent
        agent.step(placed)
        self.assertEqual((agent.prompted, round(agent.phase, 4)), (ORDINARY, round(53/16+1/16, 4)))
        lead = self.agent(replay=1, decode=2, lead=1)                         # with `lead` the episode starts with a replay
        lead.reset(goals, init, 0)
        if 0 in lead.transits:
            self.assertEqual((lead.cursor, lead.until), (0, lead.transits[0][1]))
        lead.transits[0] = (0, 3, np.cumsum(np.ones((3, 3)), 0))
        lead.cursor, lead.until = 0, 3
        np.testing.assert_array_equal(lead.step(scene(hand=(8, 80))), np.clip(lead.plan[0].cpu().numpy()*lead.a_std+lead.a_mean, -1, 1).reshape(5, 25))
        self.assertEqual((lead.prompted, lead.cursor), (REPLAYED, 1))
        agent.reset(goals, init, 0)                                           # the scene changes under the replay: stop it
        agent.transits = {1: (48, 60, np.cumsum(np.ones((12, 3)), 0))}
        self.run_schedule(agent, [scene((0, 1, 1, 1), 0, (60, 120)), placed, placed], reset=False)
        self.assertEqual(agent.cursor, 50)
        self.run_schedule(agent, [scene((0, 0, 1, 1), 1, (60, 120))], reset=False)   # another box left the table
        self.assertIsNone(agent.cursor)

    def test_a_grasp_under_way_is_not_interrupted(self):
        agent = self.agent(patience=4, back=.5)
        covered = scene(hand=(SPOTS[0][0]-2, SPOTS[0][1]-4))                  # the hand hides the first box
        phases = [p for p, _ in self.run_schedule(agent, [covered]*34)]
        self.assertEqual(phases[15:31], [1.]*16)                               # no retry after `patience` ...
        self.assertEqual((phases[31], agent.tries), (.5, {(0, 0): 1}))         # ... only after four times that
        seen = [p for p, _ in self.run_schedule(agent, [covered]*18+[scene(hand=(8, 80))]*6)]
        self.assertEqual(seen[18:22], [1.]*4)                                  # the box in view in its place: `patience` counts
        self.assertEqual(seen[22], .5)

    def test_regrasp_returns_and_opens_the_hand(self):
        from assignment.training.planning.gated import FETCH, ORDINARY, SCRIPTED
        agent = self.agent(replay=1, decode=2, hold=1, regrasp=1, patience=2)
        init, goals = reference()
        agent.reset(goals, init, 0)
        agent.transits = {1: (48, 51, np.cumsum(np.ones((3, 3)), 0))}
        agent.opening = [np.full((5, 25), -.05, np.float32)]*2
        placed = scene((0, 1, 1, 1), 1, (10, 120))
        self.run_schedule(agent, [scene((0, 1, 1, 1), 0, (60, 120))]+[placed]*3, reset=False)   # taken, placed, replayed
        self.assertEqual((agent.cursor, agent.anchor[0]), (None, 1))
        np.testing.assert_allclose(agent.anchor[1], agent.odometer)
        agent.phase = 5-1/16                                                   # just before the frame of the grasp
        self.run_schedule(agent, [placed]*2, reset=False)                      # the box stays in view in its place
        self.assertEqual((agent.prompted, len(agent.script), agent.tries), (ORDINARY, 0, {}))
        away = agent.odometer.copy()
        blocks = []
        for _ in range(8):
            blocks.append(agent.step(placed))
            if agent.prompted != SCRIPTED:
                break
        scripted = blocks[:-1]
        self.assertEqual((agent.tries, len(scripted) >= 3), ({(FETCH, 1): 1}, True))
        back = sum(b[:, :3].sum(0) for b in scripted[:-2])
        np.testing.assert_allclose(away+back, agent.anchor[1], atol=1e-5)      # the wrist is back where the replay ended
        for b in scripted[-2:]:
            np.testing.assert_array_equal(b, agent.opening[0])                 # then the reference's letting go
        self.assertEqual(agent.step_key, (FETCH, 1))

    def test_trace(self):
        from assignment.training.planning.gated import TRACE_ENV, TRACE_FIELDS
        with tempfile.TemporaryDirectory() as out:
            os.environ[TRACE_ENV] = out
            try:
                agent = self.agent()
                self.run_schedule(agent, [scene()]*3)
                agent.reset()
            finally:
                del os.environ[TRACE_ENV]
            self.assertEqual(np.load(Path(out)/'0.npy').shape, (3, len(TRACE_FIELDS)))


if __name__ == '__main__':
    unittest.main()
