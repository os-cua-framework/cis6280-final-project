"""Phase-tracking planner: path projection, baseline equivalence, options, traces and the resume cache."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

DIM = 48


def randomize(model):
    """Fresh models zero-initialise their conditioning and output layers, which would make every
    candidate score the same; give those parameters small random values instead."""
    g = torch.Generator().manual_seed(0)
    for p in model.parameters():
        if not p.any():
            p.data.normal_(0, .05, generator=g)
    return model.eval()


def make_checkpoints(root):
    from assignment.training.training.jepa import JEPAConfig, StackJEPA, save_model
    from assignment.training.training.policy import DFPolicy, PolicyConfig, save_policy
    torch.manual_seed(0)
    wm, policy = Path(root)/'model.pt', Path(root)/'policy.pt'
    save_model(wm, randomize(StackJEPA(JEPAConfig(method='smwm', dim=DIM, patch=16))), {})
    net = randomize(DFPolicy(PolicyConfig(latent_dim=DIM, dim=64, depth=2, heads=4, mlp=128)))
    rng = np.random.default_rng(0)
    save_policy(policy, net, dict(encoder=str(wm), z_mean=rng.normal(size=DIM).tolist(),
                                  z_std=rng.uniform(.5, 2, DIM).tolist(),
                                  action_mean=rng.normal(0, .1, 125).tolist(),
                                  action_std=rng.uniform(.05, .3, 125).tolist()))
    return str(policy)


def frames(n, seed):
    return np.random.default_rng(seed).integers(0, 256, (n, 128, 256, 3), dtype=np.uint8)


@unittest.skipIf(torch is None, 'torch is not installed')
class Projection(unittest.TestCase):
    def test_closest_point_on_polyline(self):
        from assignment.training.planning.planner import project
        path = torch.tensor([[0., 0.], [1., 0.], [1., 1.]])
        phase, dist = project(path, torch.tensor([[.5, .2], [1.3, .5]]), 0, 1)
        np.testing.assert_allclose(phase.numpy(), [.5, 1.5], atol=1e-6)
        np.testing.assert_allclose(dist.numpy(), [.04, .09], atol=1e-6)
        phase, dist = project(path, torch.tensor([[1.3, .5]]), 0, 0)  # window limited to the first segment
        np.testing.assert_allclose([float(phase), float(dist)], [1., .34], atol=1e-6)


@unittest.skipIf(torch is None, 'torch is not installed')
class Planner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.policy = make_checkpoints(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def agent(self, cls=None, **config):
        from assignment.training.planning.planner import PhasePlanningAgent
        return (cls or PhasePlanningAgent)(self.policy, 'cpu', **{'n_steps': 3, **config})

    def latent_agent(self, cls=None, **config):
        """Agent whose 'frames' already are latents, so a test can script the latent trajectory."""
        agent = self.agent(cls, **config)
        agent._encode = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
        return agent

    def test_baseline_switches_reproduce_the_baseline_planner(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        base = self.agent(GoalPlanningAgent, candidates=5)
        ours = self.agent(candidates=5, track='threshold', keep=0, idle=0, amp=0)
        goals, init, obs = frames(4, 1), frames(1, 2)[0], frames(6, 3)
        base.reset(goals, init, seed=7)
        ours.reset(goals, init, seed=7)
        for frame in obs:
            np.testing.assert_array_equal(base.step(frame), ours.step(frame))
            self.assertEqual(base.index, ours.index)
            np.testing.assert_array_equal(base.last_distance.numpy(), ours.last_distance.numpy())
        self.assertGreater(float(ours.last_distance.std()), 0)  # the candidates really are told apart

    def test_phase_skips_a_subgoal_that_the_threshold_rule_gets_stuck_on(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        e = np.eye(DIM, dtype=np.float32)
        # Reference: 0 -> g0 -> g1 (a detour the agent never makes) -> g2 -> g3 along axis 0.
        goals = np.stack([e[0], e[0]+e[1], 2*e[0], 3*e[0]])
        init = np.zeros(DIM, np.float32)
        track = [.08*k*e[0]+.6*e[2] for k in range(41)]  # same route, constant offset from the reference
        results = {}
        for name, cls, config in (('phase', None, dict(candidates=4, clock=0)), ('threshold', GoalPlanningAgent, dict(candidates=4))):
            agent = self.latent_agent(cls, **config)
            agent.reset(goals, init, seed=0)
            phases = []
            for z in track:
                self.assertEqual(agent.step(z).shape, (5, 25))
                self.assertTrue(0 <= agent.index < len(goals))
                phases.append(getattr(agent, 'phase', None))
            results[name] = (agent.index, phases)
        self.assertEqual(results['threshold'][0], 0)       # never within tau of g0: frozen on the first subgoal
        index, phases = results['phase']
        self.assertEqual(index, len(goals)-1)
        self.assertGreater(phases[-1], 3.5)
        self.assertTrue(all(b >= a for a, b in zip(phases, phases[1:])))
        self.assertTrue(all(b-a <= .5+1e-6 for a, b in zip(phases, phases[1:])))

    def test_clock_floor_moves_the_goal_on_and_adds_drifted_candidates(self):
        from assignment.training.planning.planner import DRIFT, FRESH, KEPT
        e = np.eye(DIM, dtype=np.float32)
        goals, init = np.stack([(j+1)*e[0] for j in range(8)]), np.zeros(DIM, np.float32)
        stuck = [init]*57                                   # the scene never changes
        frozen = self.latent_agent(candidates=4, clock=0)
        frozen.reset(goals, init, seed=0)
        moving = self.latent_agent(candidates=4, keep=2, boost=3, drifts=5, slack=1.5)
        moving.reset(goals, init, seed=0)
        sizes = set()
        for z in stuck:
            frozen.step(z)
            moving.step(z)
            sizes.add((moving.behind, len(moving.last_distance)))
            self.assertIn(moving.choice, (FRESH, KEPT, DRIFT))
        self.assertEqual((frozen.phase, frozen.behind, frozen.index), (0., False, 0))
        self.assertAlmostEqual(moving.phase, 56/16-1.5)     # 56 blocks elapsed, 1.5 intervals of slack
        self.assertEqual(moving.index, 2)
        self.assertTrue(moving.behind)
        self.assertEqual(sizes, {(False, 4), (False, 6), (True, 19)})  # first step; on schedule; behind: 2 kept + 3*4 + 5
        clock = self.latent_agent(candidates=4, track='clock')
        clock.reset(goals, init, seed=0)
        for z in stuck:
            clock.step(z)
        self.assertEqual((clock.phase, clock.behind), (3.5, False))

    def test_drift_shifts_only_the_wrist_by_a_constant_and_respects_the_action_range(self):
        agent = self.agent(candidates=4, explore=.4)
        base = torch.zeros(6, agent.generate, 125)
        raw = lambda x: x.numpy()*agent.a_std+agent.a_mean  # noqa: E731
        moved = (raw(agent._drift(base))-raw(base)).reshape(6, agent.generate, 5, 25)
        self.assertEqual(float(np.abs(moved[..., 3:]).max()), 0.)
        self.assertGreater(float(np.abs(moved[..., :3]).mean()), .05)
        np.testing.assert_allclose(moved[..., :3], np.broadcast_to(moved[:, :1, :1, :3], moved[..., :3].shape), atol=1e-5)
        far = raw(agent._drift(base+50))
        self.assertLessEqual(float(far.max()), 1+1e-5)

    def test_kept_plan_is_continued_unless_clearly_beaten(self):
        agent = self.agent(candidates=4, keep=3, clock=0, top=1., gain=1.)  # nothing can displace the plan
        agent.reset(frames(4, 1), frames(1, 2)[0], seed=3)
        obs = frames(5, 4)
        agent.step(obs[0])
        for frame in obs[1:]:
            self.assertEqual(tuple(agent.elites.shape), (3, agent.generate-1, 125))
            planned = np.clip(agent.elites[0, 0].numpy()*agent.a_std+agent.a_mean, -1, 1).reshape(5, 25)
            np.testing.assert_allclose(agent.step(frame), planned, atol=1e-6)

    def test_plan_is_replaced_only_when_clearly_beaten_or_behind_schedule(self):
        from assignment.training.planning.planner import FRESH, KEPT
        agent = self.agent(candidates=4, keep=2, clock=0)  # top 0.25, gain 0.3; 2 kept + 4 fresh = 6 candidates
        agent.reset(frames(4, 1), frames(1, 2)[0], seed=3)
        agent.step(frames(1, 4)[0])

        def choice(costs, behind=False):
            agent.behind = behind
            agent._score = lambda blocks: (torch.tensor(costs), torch.zeros(len(blocks), DIM))
            agent._plan()
            return agent.choice

        self.assertEqual(choice([1., 5., .9, 5., 5., 5.]), KEPT)          # one slightly cheaper sample: noise
        self.assertEqual(choice([1., 5., .5, 5., 5., 5.]), FRESH)         # one much cheaper sample
        self.assertEqual(choice([1., 5., .9, .92, 5., 5.]), FRESH)        # the plan fell out of the best quarter
        self.assertEqual(choice([1., 5., .9, 5., 5., 5.], behind=True), FRESH)
        self.assertEqual(choice([.8, 5., .9, 5., 5., 5.], behind=True), KEPT)   # still the cheapest

    def test_idle_hand_is_sent_back_above_its_initial_position(self):
        from assignment.training.planning.planner import RECOVERY, RECOVERY_LIFT, WRIST_MM
        agent = self.agent(candidates=4, idle=6, still=20., clock=0)
        agent.reset(frames(4, 1), frames(1, 2)[0], seed=3)
        script = iter([(.8, -.4, -.5, .3)]*4+[(0., 0., 0., 0.)]*40)  # move away and close the fingers, then freeze

        def plan():
            x, y, z, f = next(script)
            raw = np.zeros((agent.generate, 5, 25), np.float32)
            raw[..., 0], raw[..., 1], raw[..., 2], raw[..., 3:] = x, y, z, f
            agent.choice = 0
            return torch.from_numpy((raw.reshape(agent.generate, 125)-agent.a_mean)/agent.a_std)

        agent._plan = plan
        obs, kinds, blocks = frames(1, 4)[0], [], []
        while not kinds or kinds[-1] != RECOVERY or agent.recovering:  # run until the first recovery has finished
            blocks.append(agent.step(obs))
            kinds.append(agent.choice)
            self.assertTrue(np.abs(blocks[-1]).max() <= 1)
        start = kinds.index(RECOVERY)
        self.assertEqual(start, 4+6)                         # four moving blocks, then six frozen ones
        self.assertTrue(all(k == RECOVERY for k in kinds[start:]) and 3 < len(kinds)-start < 14)
        self.assertEqual(float(np.abs(blocks[start][:, :3]).max()), 0.)   # the fingers open before the wrist moves
        self.assertGreater(float(blocks[start][:, 3:].min()), -1.01)
        np.testing.assert_allclose(agent.fingers[:3], 0, atol=1e-5)       # fingers back at their initial targets
        self.assertLess(float(np.abs(agent.wrist[:2]).max())*WRIST_MM, 15.)
        self.assertGreater(agent.wrist[2]*WRIST_MM, RECOVERY_LIFT-15.)
        self.assertFalse(agent.recovering)
        never = self.agent(candidates=4, idle=0, clock=0)
        never.reset(frames(4, 1), frames(1, 2)[0], seed=3)
        script = iter([(0., 0., 0., 0.)]*40)
        agent = never
        never._plan = plan
        for _ in range(12):
            never.step(obs)
            self.assertNotEqual(never.choice, RECOVERY)

    def test_every_option_runs_and_returns_valid_actions(self):
        agent = self.agent(candidates=6, execute=2, dense=.5, keep=3, refine=1, zscore=1, lookahead=1.25, window=3,
                           drifts=5, explore=.3, slack=0)
        agent.reset(frames(5, 1), frames(1, 2)[0], seed=3)
        for frame in frames(9, 4):
            block = agent.step(frame)
            self.assertEqual((block.shape, block.dtype), ((5, 25), np.float32))
            self.assertTrue(np.isfinite(block).all() and np.abs(block).max() <= 1)
        self.assertGreaterEqual(len(agent.last_distance), 6+3+6)  # samples, kept chunks, one refinement round

    def test_non_finite_half_precision_samples_fall_back_to_float32(self):
        agent = self.agent(candidates=4)
        agent.reset(frames(4, 1), frames(1, 2)[0], seed=3)
        real, calls = agent._denoise, []

        def denoise(*args, **kwargs):
            calls.append(agent.amp)
            out = real(*args, **kwargs)
            return out*float('nan') if agent.amp else out

        agent._denoise = denoise
        block = agent.step(frames(1, 4)[0])
        self.assertEqual((calls, agent.amp), ([True, False], False))
        self.assertTrue(np.isfinite(block).all())

    def test_reset_seed_makes_episodes_independent_of_history(self):
        agent = self.agent(candidates=4, keep=2, refine=1, drifts=3, slack=0)
        goals, init, obs = frames(4, 1), frames(1, 2)[0], frames(4, 4)
        runs = []
        for burn in (0, 3):
            agent.reset(frames(3, 9), init, seed=11)
            for frame in frames(burn, 5):
                agent.step(frame)
            agent.reset(goals, init, seed=7)
            runs.append(np.stack([agent.step(frame) for frame in obs]))
        np.testing.assert_array_equal(*runs)

    def test_trace_is_written_per_episode(self):
        from assignment.training.planning.planner import TRACE_ENV, TRACE_FIELDS
        with tempfile.TemporaryDirectory() as out, mock.patch.dict(os.environ, {TRACE_ENV: out}):
            agent = self.agent(candidates=4)
            agent.reset(frames(4, 1), frames(1, 2)[0], seed=42)
            for frame in frames(3, 4):
                agent.step(frame)
            agent.reset()
            trace = np.load(Path(out)/'42.npy')
        self.assertEqual(trace.shape, (3, len(TRACE_FIELDS)))


class ResumeCache(unittest.TestCase):
    def test_finished_episodes_are_not_rerun(self):
        from assignment.training.planning import evaluate
        ran = []

        def episode(job):
            ran.append(job[4])
            return dict(scene_seed=job[4], max_placed=job[4] % 3)

        jobs = [('phase', 'p', 'w', {}, seed) for seed in (5, 3, 9, 1, 7)]
        with tempfile.TemporaryDirectory() as root, mock.patch.object(evaluate, 'run_episode', episode), \
                ThreadPoolExecutor(2) as pool:
            cache = Path(root)/'eval'/'run.partial.jsonl'
            first, resumed = evaluate.run_jobs(pool, jobs[:3], cache)
            self.assertEqual(([r['scene_seed'] for r in first], resumed, sorted(ran)), ([5, 3, 9], 0, [3, 5, 9]))
            with cache.open('a') as f:
                f.write('{"scene_seed": 1, "max_pl')  # an interrupted write
            ran.clear()
            second, resumed = evaluate.run_jobs(pool, jobs, cache)
            self.assertEqual(([r['scene_seed'] for r in second], resumed, sorted(ran)), ([5, 3, 9, 1, 7], 3, [1, 7]))
            ran.clear()
            subset, resumed = evaluate.run_jobs(pool, jobs[1:3], cache)  # the cut-off line did not swallow a later row
            self.assertEqual(([r['scene_seed'] for r in subset], resumed, ran), ([3, 9], 2, []))
            ran.clear()
            evaluate.run_jobs(pool, jobs, cache)
            self.assertEqual(ran, [])
            plain, resumed = evaluate.run_jobs(pool, jobs)
            self.assertEqual(([r['scene_seed'] for r in plain], resumed), ([5, 3, 9, 1, 7], 0))


if __name__ == '__main__':
    unittest.main()
