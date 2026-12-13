"""The servo-only ablation: the course planner plus camera registration at frames found in the subgoal frames."""
import tempfile
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from tests.test_gated import reference, scene
from tests.test_planner import make_checkpoints
from tests.test_tracking import CAMERA, ORIGIN, view


@unittest.skipIf(torch is None, 'torch is not installed')
class Registered(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.policy = make_checkpoints(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def agent(self, **config):
        from assignment.training.planning.registered import RegisteredPlanningAgent
        return RegisteredPlanningAgent(self.policy, 'cpu', **{'n_steps': 3, 'candidates': 4, **config})

    def test_registration_frames_come_from_the_subgoal_frames(self):
        init, goals = reference()                 # picks at frames 1, 5, 9, 13 and places at 3, 7, 11, 15
        agent = self.agent()
        agent.reset(goals, init, 0)
        agent.step(goals[0])
        # The frame before each event, if it shows the hand: before the picks that is the first frame (skipped) and
        # frames 4, 8 and 12, where the hand straddles the border between the two views.
        self.assertEqual(agent.stops, [2, 6, 10, 14])

    def test_course_planner_without_registration_frames(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        init, goals = reference()
        ours, base = self.agent(), GoalPlanningAgent(self.policy, 'cpu', n_steps=3, candidates=4)
        ours.reset(goals, init, 7)
        base.reset(goals, init, 7)
        ours.pending, ours.stops = None, []                       # as when SceneEvents finds no clean sequence
        for frame in goals[:4]:
            np.testing.assert_array_equal(ours.step(frame), base.step(frame))

    def test_course_planner_until_a_registration_frame_is_passed(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        init, goals = reference()
        ours, base = self.agent(), GoalPlanningAgent(self.policy, 'cpu', n_steps=3, candidates=4)
        ours.reset(goals, init, 7)
        base.reset(goals, init, 7)
        ours.pending, ours.stops = None, [99]                     # a registration frame the planner never passes
        for frame in list(goals[:6])+[scene()]:
            np.testing.assert_array_equal(ours.step(frame), base.step(frame))
        self.assertEqual((ours.index, len(ours.executed)), (base.index, len(base.executed)))

    def test_a_frame_passed_while_registering_is_registered_next(self):
        from assignment.training.planning.registered import REGISTER
        from assignment.training.planning.tracking import hand_position
        init, goals = reference()
        agent = self.agent(tolerance=1.1, corrections=10)
        agent.reset(goals, init, 0)
        agent.pending, agent.stops = None, [3, 4]
        agent.reference = np.tile(ORIGIN-.5, (17, 1))             # the hand is where frames 3 and 4 show it
        agent.reference[4] = ORIGIN-.5+np.array([2., 0., 0.])@CAMERA
        wrist = np.zeros(3)
        for b in range(12):
            agent.moves.append(wrist.copy())
            agent.seen.append(hand_position(view(wrist)))
            wrist[b % 3] += .5 if b < 6 else -.5
        agent.odometer, agent.index = wrist.copy(), 1
        jumps = iter([3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4])     # the index passes frame 3, then frame 4 in the same step
        agent.goal_index = lambda z: setattr(agent, 'index', max(agent.index, next(jumps))) or agent.index
        agent.step(view(agent.odometer))                          # frame 3: within tolerance, the planner goes on
        self.assertEqual(agent.done, {3})
        agent.step(view(agent.odometer))                          # frame 4 was passed inside that planner step
        self.assertEqual((agent.mode, agent.target, agent.done), (REGISTER, 4, {3, 4}))

    def test_registration_when_the_planner_reaches_a_frame(self):
        from assignment.training.planning.registered import PLAN, REGISTER
        from assignment.training.planning.tracking import hand_position
        init, goals = reference()
        target = np.array([2.5, -1.5, 1.])
        agent = self.agent(tolerance=1.1, corrections=10)
        agent.reset(goals, init, 0)
        agent.pending, agent.stops = None, [3]
        agent.reference = np.full((17, 4), np.nan)
        agent.reference[3] = ORIGIN-.5+target@CAMERA
        wrist = np.zeros(3)
        for b in range(12):                                       # earlier wrist moves of the planner, to fit the map
            agent.moves.append(wrist.copy())
            agent.seen.append(hand_position(view(wrist)))
            wrist[b % 3] += .5 if b < 6 else -.5
        agent.odometer, agent.index = wrist.copy(), 1             # aiming at frame 2
        agent.goal_index = lambda z: setattr(agent, 'index', 3) or 3   # the live latent passes frames 2 and 3
        start, steps = wrist.copy(), 0
        for _ in range(12):
            block = agent.step(view(agent.odometer))
            steps += 1
            if steps == 1:
                self.assertEqual((agent.mode, agent.target), (REGISTER, 3))
            if agent.mode == PLAN:
                break
            self.assertEqual(np.abs(block[:, 3:]).max(), 0)       # the servo moves the wrist only
        self.assertEqual(agent.mode, PLAN)
        self.assertGreater(np.abs(start-target).max(), 1.5)
        self.assertLess(np.abs(agent.odometer-block[:, :3].sum(0)-target).max(), 1.)  # whole pixels in the drawing
        self.assertLess(agent.error, 1.1)
        self.assertEqual((len(agent.executed), 3 in agent.done), (steps, True))   # the planner's context kept in step


if __name__ == '__main__':
    unittest.main()
