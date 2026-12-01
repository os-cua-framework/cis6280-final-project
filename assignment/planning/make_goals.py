"""Subgoal frames for scenes outside the validation set, to rehearse the course's held-out evaluation.

Run from the repository root (the arguments are those of the course's goals.py):

  python assignment/planning/make_goals.py --out dataset/goals/scripted-test100-every80 --split test --start-seed 200000 --scenes 100

This runs assignment/training/planning/goals.py unchanged. The one difference is that the workers choose
the rendering backend the way evaluate.py does; goals.py asks for EGL, which only Linux has. The frames
come from the course's scripted controller in the simulator, exactly as the frames in the course's own
goals.npz do. The planner sees the frames only. Scenes made here are for checking, not for tuning.
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if __name__ == '__main__':
    os.chdir(ROOT)
    from assignment.training.planning import evaluate, goals
    goals.init_worker = evaluate.init_worker
    goals.main()
