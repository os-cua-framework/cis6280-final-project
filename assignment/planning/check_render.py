"""Does this machine render the scenes the way the course's machine did?

Renders the first frame of some validation scenes and compares it with the frame stored in the
course's goals.npz, in pixels and in the units the policy sees (latent / z_std). Run from the
repository root after fetch_data.py:

  python assignment/planning/check_render.py

Reference points: an Apple M5 gives a latent shift of about 0.058; the policy was trained with input
noise of at most 0.04. A machine that renders like the course's should be far below both.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
POLICY = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt'
WM = 'checkpoints/jepa/smwm-c3/model.pt'
GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenes', type=int, default=20)
    args = p.parse_args()
    os.chdir(ROOT)
    if sys.platform == 'linux':
        os.environ.setdefault('MUJOCO_GL', 'egl')
    import torch
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.planning.agent import GoalPlanningAgent
    from assignment.training.planning.evaluate import agent_device
    device = agent_device()
    agent = GoalPlanningAgent(POLICY, device, world_model=WM)
    data = np.load(GOALS)
    seeds = data['seeds'].tolist()
    task = TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False)
    shift, pixel, off = [], [], []
    for i in np.linspace(0, len(seeds)-1, args.scenes).astype(int):
        env = StackTaskEnv(task, seeds[i])
        env.reset(('init', seeds[i]))
        env.env.resolution = 128
        frame = np.concatenate(list(env.env.render()), axis=1)
        if not shift:
            try:
                from OpenGL import GL
                print('OpenGL renderer:', GL.glGetString(GL.GL_RENDERER).decode(), '|', GL.glGetString(GL.GL_VERSION).decode())
            except Exception as error:  # the context is not current here on some backends
                print('OpenGL renderer: unknown', f'({type(error).__name__})')
        ours, theirs = agent._encode(frame[None])[0], agent._encode(data['init_frames'][i][None])[0]
        shift.append(((ours-theirs)/agent.z_std).square().mean().sqrt().item())
        diff = np.abs(frame.astype(int)-data['init_frames'][i].astype(int))
        pixel.append(diff.mean())
        off.append((diff.max(-1) > 8).mean())
        env.close()
    name = torch.cuda.get_device_name(0) if device == 'cuda' else device
    print(f'models on: {name}; {args.scenes} scenes')
    print(f'pixels: mean difference {np.mean(pixel):.3f} of 255, {np.mean(off):.2%} of pixels differ by more than 8')
    print(f'policy input shift (latent / z_std, RMS per dimension): median {np.median(shift):.4f}, max {max(shift):.4f}')
    verdict = ('renders like the course\'s machine' if np.median(shift) < .02 else
               'close, but not the same renderer' if np.median(shift) < .04 else
               'a different renderer: fine for comparing planners here, not for the reported numbers')
    print('->', verdict)


if __name__ == '__main__':
    main()
