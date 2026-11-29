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

    def test_threshold_mode_reproduces_the_baseline_planner(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        base = self.agent(GoalPlanningAgent, candidates=5)
        ours = self.agent(candidates=5, track='threshold', amp=0)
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
        for name, cls, config in (('phase', None, dict(candidates=4)), ('threshold', GoalPlanningAgent, dict(candidates=4))):
            agent = self.agent(cls, **config)
            agent._encode = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
            agent.reset(goals, init, seed=0)
            phases = []
            for z in track:
                block = agent.step(z)
                self.assertEqual(block.shape, (5, 25))
                self.assertTrue(0 <= agent.index < len(goals))
                phases.append(getattr(agent, 'phase', None))
            results[name] = (agent.index, phases)
        self.assertEqual(results['threshold'][0], 0)       # never within tau of g0: frozen on the first subgoal
        index, phases = results['phase']
        self.assertEqual(index, len(goals)-1)
        self.assertGreater(phases[-1], 3.5)
        self.assertTrue(all(b >= a for a, b in zip(phases, phases[1:])))
        self.assertTrue(all(b-a <= .5+1e-6 for a, b in zip(phases, phases[1:])))

    def test_every_option_runs_and_returns_valid_actions(self):
        agent = self.agent(candidates=6, execute=2, dense=.5, commit=2, refine=1, vote=3, zscore=1, patience=1,
                           temp=1.3, lookahead=1.25, window=3)
        agent.reset(frames(5, 1), frames(1, 2)[0], seed=3)
        for frame in frames(7, 4):
            block = agent.step(frame)
            self.assertEqual((block.shape, block.dtype), ((5, 25), np.float32))
            self.assertTrue(np.isfinite(block).all() and np.abs(block).max() <= 1)
        self.assertEqual(len(agent.last_distance), 12)     # 6 samples plus one refinement round

    def test_commit_executes_the_previously_selected_continuation(self):
        agent = self.agent(candidates=4, commit=2)
        agent.reset(frames(4, 1), frames(1, 2)[0], seed=3)
        obs = frames(5, 4)
        agent.step(obs[0])
        for frame in obs[1:]:
            planned = np.clip(agent.plan[0].numpy()*agent.a_std+agent.a_mean, -1, 1).reshape(5, 25)
            np.testing.assert_allclose(agent.step(frame), planned, atol=1e-6)

    def test_reset_seed_makes_episodes_independent_of_history(self):
        agent = self.agent(candidates=4, commit=1, refine=1)
        goals, init, obs = frames(4, 1), frames(1, 2)[0], frames(3, 4)
        runs = []
        for burn in (0, 2):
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
            plain, resumed = evaluate.run_jobs(pool, jobs)
            self.assertEqual(([r['scene_seed'] for r in plain], resumed), ([5, 3, 9, 1, 7], 0))


if __name__ == '__main__':
    unittest.main()
