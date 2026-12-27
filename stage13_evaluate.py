"""Evaluate a locally trained, train-selected Stage 13 candidate; do not select with holdout metrics."""
from pathlib import Path
import argparse
import numpy as np
import torch
from stage9_compact import final

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--candidate', default='best_4dgs.npz')
    p.add_argument('--evaluation', default='evaluation')
    a=p.parse_args()
    if not a.run.startswith('stage13_') or Path(a.run).name!=a.run:
        p.error('Use a local stage13_ run name')
    if Path(a.candidate).name!=a.candidate or not a.candidate.endswith('.npz') or Path(a.evaluation).name!=a.evaluation:
        p.error('Use file/directory names, no paths')
    torch.set_num_threads(4)
    src=Path('outputs')/a.run
    out=src/a.evaluation
    out.mkdir(exist_ok=False)
    with np.load(src/a.candidate, allow_pickle=False) as z:
        data=dict(z)
    final(data,out)

if __name__=='__main__':
    main()
