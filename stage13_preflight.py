"""Real training-view forward parity and backward smoke; no holdout or author checkpoint."""
import time,numpy as np,torch
import stage5_train as s5
from stage5_train import S5
from stage4_train import ROOT,Rig,D,W,H,KEYS,atomic_json
from stage9_compact import native,row_for
from official_cps_exact import Indexed
from stage13_native_raster import render,selftest
from stage13_paper_train import full_grid
from types import SimpleNamespace

def main():
 torch.set_num_threads(4);rig=Rig();z=dict(np.load(ROOT/'outputs/stage6_finetune_2k/best_4dgs.npz',allow_pickle=False));s5.SOURCE=ROOT/'outputs/stage6_finetune_2k/best_4dgs.npz';st=S5(SimpleNamespace(resume=''));G,C,O=native(z);ref=Indexed(G,C,O,row_for(rig),bins=128);res={'synthetic':selftest(),'real':[]}
 for i in [45,150,255]:
  t=i/299.;ids=st.candidates(rig.c[0],rig.R[0],t,float(rig.f[0]),full_grid());p=st.local(ids,st.rows(),KEYS);torch.cuda.synchronize();x=time.perf_counter();im,draw=render(p,st.levels[ids],rig.c[0],rig.R[0],t,float(rig.f[0]));torch.cuda.synchronize();t1=time.perf_counter();alt=ref.render(t,16);diff=(im.detach()-alt).abs();grad=torch.autograd.grad(im.mean(),[p[k] for k in KEYS],allow_unused=True);torch.cuda.synchronize();t2=time.perf_counter();res['real'].append({'frame':i,'resolution':[W,H],'projected_candidates':len(ids),'drawn':int(draw.sum()),'max_abs':float(diff.max()),'rmse':float(diff.square().mean().sqrt()),'finite_grads':all(v is None or bool(torch.isfinite(v).all()) for v in grad),'forward_ms':(t1-x)*1000,'post_forward_ref_and_backward_ms':(t2-t1)*1000});print('REAL',res['real'][-1],flush=True)
 # Small local floating differences can be amplified by discontinuous alpha/depth support; report explicitly.
 res['pass']=all(r['rmse']<.0025 and r['finite_grads'] and r['drawn']>0 for r in res['real']);atomic_json(ROOT/'outputs'/'stage13_preflight.json',res);assert res['pass'],res
if __name__=='__main__':main()
