"""Download what a local Planning-track run needs: the frozen world model and policy, the subgoal
images, and the course's published baseline reports (used as the reference in sweep.py's table).

  python assignment/planning/fetch_data.py

Files go to checkpoints/ and dataset/ in the repository root (both ignored by git).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS, DATA = 'YongYong/cis6280-stack-world-models-v2', 'YongYong/cis6280-stack-datasets-v2'


def main():
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from huggingface_hub import hf_hub_download
    os.chdir(ROOT)
    files = [hf_hub_download(MODELS, 'jepa/smwm-c3/model.pt', local_dir='checkpoints'),
             hf_hub_download(MODELS, 'policy/df-smwm-c1-sigma04/policy.pt', local_dir='checkpoints'),
             hf_hub_download(DATA, 'goals/scripted-val300-every80/goals.npz', repo_type='dataset', local_dir='dataset')]
    files += [hf_hub_download(MODELS, f'eval/planning-val300/{name}.sample{seed}.json', local_dir='checkpoints')
              for name in ('goal-candidates16-tau0.25', 'one-sample') for seed in (0, 2, 3)]
    for path in files:
        print(f'{os.path.getsize(path)/1e6:8.1f} MB  {os.path.relpath(path, ROOT)}')
    if not (ROOT/'assets'/'sharpa'/'wave_01'/'right_sharpa_wave'/'right_sharpa_wave.xml').exists():
        print('hand model missing: run  python scripts/fetch_assets.py')


if __name__ == '__main__':
    main()
