"""Held-out evaluation once after train-only Stage14 selection and 7000 full-view steps."""
from pathlib import Path
import argparse,json,torch,numpy as np
from stage9_compact import final
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
 if not a.run.startswith('stage14_') or Path(a.run).name!=a.run:p.error('Use a Stage14 local output name')
 root=Path('outputs')/a.run;s=json.loads((root/'summary.json').read_text(encoding='utf8'))
 assert s['status']=='finished' and s['completed_steps']==7000 and s['args']['steps']==7000
 assert s['best']['train_raw_psnr']==max(x['train_raw_psnr'] for x in s['curves'])
 out=root/'evaluation';out.mkdir(exist_ok=False);torch.set_num_threads(4)
 with np.load(root/'best_4dgs.npz',allow_pickle=False) as z:data=dict(z)
 final(data,out)
if __name__=='__main__':main()
