"""Reference tracking: the hand's image position, camera registration of the wrist, and the baseline fallback."""
import tempfile
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from tests.test_gated import reference, scene
from tests.test_planner import make_checkpoints

CAMERA = np.array([[3., 1., 0., -2.], [1., 1., 2., 0.], [0., -2., 0., -3.]])  # pixels (xl, yl, xr, yr) per raw wrist unit
ORIGIN = np.array([40., 60., 60., 70.])


def view(wrist):
    """A frame with the hand drawn where a linear camera sees a wrist at `wrist` (raw units from the start pose)."""
    xl, yl, xr, yr = np.rint(ORIGIN+np.asarray(wrist)@CAMERA).astype(int)
    frame = scene()
    frame[yl-6:yl+6, xl-6:xl+6] = 250
    frame[yr-6:yr+6, 128+xr-6:128+xr+6] = 250
    return frame


class HandPosition(unittest.TestCase):
    def test_centroids_of_both_views(self):
        from assignment.training.planning.tracking import hand_position
        np.testing.assert_allclose(hand_position(view([0, 0, 0])), ORIGIN-.5)
        np.testing.assert_allclose(hand_position(view([2, 1, -1]))-hand_position(view([0, 0, 0])), [2, 1, -1]@CAMERA)
        self.assertTrue(np.isnan(hand_position(scene())).all())                    # no hand in view
        cut = scene(hand=(0, 50))                                                  # cut by the top border, right view empty
        self.assertTrue(np.isnan(hand_position(cut)).all())


@unittest.skipIf(torch is None, 'torch is not installed')
class Tracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.policy = make_checkpoints(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def agent(self, **config):
        from assignment.training.planning.tracking import ReferenceTrackingAgent
        return ReferenceTrackingAgent(self.policy, 'cpu', **{'n_steps': 3, 'candidates': 4, 'decode': 2, **config})

    def test_baseline_when_nothing_can_be_tracked(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        init, goals = reference()
        ours, base = self.agent(), GoalPlanningAgent(self.policy, 'cpu', n_steps=3, candidates=4)
        ours.reset(goals, init, 7)
        base.reset(goals, init, 7)
        ours.plan = None                                    # as when the decoded plan shows no grasp
        for frame in goals[:4]:
            np.testing.assert_array_equal(ours.step(frame), base.step(frame))   # decoding used its own random numbers

    def handmade(self, agent, target):
        """A plan of 40 blocks whose first 16 move the wrist a little in every direction; register at block 16."""
        from assignment.training.planning.tracking import REPLAY
        init, goals = reference()
        agent.reset(goals, init, 0)
        plan = np.zeros((40, 5, 25), np.float32)
        for b in range(16):
            plan[b, :, b % 3] = .1 if b < 9 else -.1
        steps = plan.sum(1)
        agent.plan, agent.grasps, agent.events = plan, [(20, 24)], None
        agent.wrist_pose = np.concatenate([np.zeros((1, 3)), np.cumsum(steps[:, :3], 0)])
        agent.finger_pose = np.zeros((41, 22))
        agent.reference = np.full((17, 4), np.nan)
        agent.reference[1] = ORIGIN-.5+np.asarray(target)@CAMERA
        agent.stops = {16: 1}
        agent.cursor, agent.mode, agent.done = 0, REPLAY, set()
        agent.odometer, agent.fingers = np.zeros(3), np.zeros(22)
        agent.moves, agent.seen, agent.count, agent.grasp, agent.tries = [], [], 0, 0, {}
        agent.releases, agent.release, agent.before_release, agent.shift, agent.towers = [], 0, set(), np.zeros(4), None
        return plan

    def test_registration_brings_the_wrist_to_the_reference(self):
        from assignment.training.planning.tracking import REGISTER, REPLAY
        target = np.array([2.5, -1.5, 1.])
        agent = self.agent(tolerance=1.1, corrections=10)
        plan = self.handmade(agent, target)
        for b in range(16):
            np.testing.assert_array_equal(agent.step(view(agent.odometer)), plan[b])      # the plan as it is
        start = agent.odometer.copy()
        modes = []
        for _ in range(12):
            block = agent.step(view(agent.odometer))
            modes.append(agent.mode)
            if agent.mode == REPLAY:
                break
            self.assertEqual(np.abs(block[:, 3:]).max(), 0)                               # the servo moves the wrist only
        self.assertEqual((modes[0], modes[-1], agent.cursor), (REGISTER, REPLAY, 17))
        self.assertGreater(np.abs(start-target).max(), 1.5)
        self.assertLess(np.abs(agent.odometer-plan[16].sum(0)[:3]-target).max(), 1.)       # the drawn hand moves in whole pixels
        self.assertLess(agent.error, 1.1)

    def test_registration_gives_up_when_the_hand_is_out_of_view(self):
        from assignment.training.planning.tracking import REPLAY
        agent = self.agent()
        plan = self.handmade(agent, [1., 1., 1.])
        for b in range(16):
            agent.step(view(agent.odometer))
        np.testing.assert_array_equal(agent.step(scene()), plan[16])                       # no hand: go on with the plan
        self.assertEqual((agent.mode, agent.cursor, 16 in agent.done), (REPLAY, 17, True))


if __name__ == '__main__':
    unittest.main()
