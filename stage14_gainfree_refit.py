"""Stage14 bounded gain-free quality refit; independent train-only selection.

Fixed topology, SH levels and temporal sigma. No official weights. Only one
held-out evaluation after the frozen train-only quality/speed gate succeeds.
"""
import argparse,json,time
import numpy as np
import torch
import stage4_train as s
import stage5_train as s5
import stage13_paper_train as prior
from stage4_train import ROOT,D,KEYS,Rig,atomic_json
from stage13_native_raster import render
from stage14_loss import fast_loss
from stage14_adam import fused_update
from stage14_full_train import UploadRing
from stage9_compact import speed,row_for,final

LR={'mu':.000015,'mt':.000010,'vel':.000025,'ls':.000025,'off':.000012,'opacity':.00045,'beta':.001}
ACTIVE=tuple(k for k in KEYS if k in LR)
SOURCE=ROOT/'outputs/stage14_selected_full_7k/best_4dgs.npz'

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--name',default='stage14_gainfree_refit_1500')
 p.add_argument('--steps',type=int,default=1500,choices=[1000,1500,2000])
 p.add_argument('--evaluate',action='store_true',help='Evaluate heldout ONCE after passing independent train selection')
 a=p.parse_args();assert a.name.startswith('stage14_') and '/' not in a.name and '\\' not in a.name
 a.resume='';torch.set_num_threads(4);torch.manual_seed(14123)
 prev=json.loads((SOURCE.parent/'summary.json').read_text());assert prev['status']=='finished' and prev['completed_steps']==7000
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False)
 rig=Rig();rig.val=rig.val+rig.probe_val;row=row_for(rig);grid=prior.full_grid();ring=UploadRing();s.paper_loss=fast_loss
 def image(st,rig,c,t,keys,propose=False,rows=None):
  assert not propose,'fixed SH topology'
  tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),grid);assert len(ids)>0
  lv=st.levels[ids];rows=st.rows() if rows is None else rows;local=st.local(ids,rows,keys)
  im,draw=render(local,lv,rig.c[c],rig.R[c],tm,float(rig.f[c]));return ids,local,im,ring.target(rig,c,t),draw
 prior.image=image
 s5.SOURCE=SOURCE;st=prior.Fresh(a);st.init_scores()
 gain=torch.zeros((20,3),device=D);levels=st.levels.clone();sigma=st.p['lt'].clone()
 base,_=prior.validate13(st,rig,gain);base_speed=speed(dict(np.load(SOURCE,allow_pickle=False)),row)
 gate={'min_raw_psnr_gain':.15,'min_train_sync_fps':530.0,'min_heldout_sync_fps':500.0,'min_heldout_psnr_gain':.05}
 res={'method':'fixed topology/SH/time-sigma, gain-free fused FP32 L1+SSIM plus 0.25 MSE, four full-resolution train views only','source':'stage14_selected_full_7k','args':vars(a),'base':{'raw_psnr':base,'timing':base_speed,'points':st.N},'gate':gate,'curves':[],'status':'running'}
 atomic_json(out/'summary.json',res);print('BASELINE',res['base'],flush=True)
 start=time.perf_counter();dur=[];mses=[];best=None;done=0
 for step in range(1,a.steps+1):
  t0=time.perf_counter();records=[];mm=[];rows=st.rows()
  for c,t in prior.obs(rig,np.random.default_rng(141233+step*31),4):
   ids,local,im,tar,draw=image(st,rig,c,t,ACTIVE,rows=rows)
   mse=(im-tar).square().mean();loss=fast_loss(im,tar)+.25*mse+1e-6*local['vel'].square().mean()
   gr=torch.autograd.grad(loss/4,[local[k] for k in ACTIVE],allow_unused=True)
   gg={k:v.detach() if v is not None else torch.zeros_like(local[k]) for k,v in zip(ACTIVE,gr)}
   records.append((ids,gg));mm.append(mse.detach())
  factor=max(.30,1-.7*step/a.steps)
  fused_update(st,records,rows,{k:v*factor for k,v in LR.items()},step,ACTIVE)
  mses.append(float(torch.stack(mm).mean()))
  del records,mm,local,im,tar,mse,loss,gr,gg,ids,draw
  if step%100==0 or torch.cuda.memory_reserved()>20*1024**3:torch.cuda.empty_cache()
  torch.cuda.synchronize();dur.append(time.perf_counter()-t0);done=step
  alloc=torch.cuda.memory_allocated();guard=alloc>28*1024**3 or torch.cuda.mem_get_info()[0]<8*1024**3
  if step%20==0 or step==a.steps or guard:
   res['progress']={'step':step,'recent_mse':float(np.mean(mses[-20:])),'median_step_seconds':float(np.median(dur[-20:])),'elapsed_seconds':time.perf_counter()-start,'gpu_allocated_bytes':alloc}
   atomic_json(out/'summary.json',res);print('STEP',res['progress'],flush=True)
  if step%250==0 or step==a.steps or guard:
   assert torch.equal(st.levels,levels) and torch.equal(st.p['lt'],sigma) and st.N==res['base']['points']
   q,_=prior.validate13(st,rig,gain)
   candidate=out/'candidate_scratch.npz';st.save_model(candidate)
   data=dict(np.load(candidate,allow_pickle=False));timing=speed(data,row);del data
   eligible=(q>=base+gate['min_raw_psnr_gain'] and timing['e2e_fps']>=gate['min_train_sync_fps'])
   entry={'step':step,'raw_psnr':q,'delta_from_baseline':q-base,'timing':timing,'eligible':eligible}
   res['curves'].append(entry);print('VALIDATE',entry,flush=True)
   if eligible and (best is None or q>best['raw_psnr']):
    candidate.replace(out/'best_4dgs.npz');best=entry;res['selected']=best
   else:candidate.unlink()
   # State is not a seamless continuation of prior 7k: optimizer reset deliberately.
   # Preserve only rolling checkpoint and current train-selected best.
   st.save_resume(out/'resume_state.npz',step);atomic_json(out/'summary.json',res)
  if guard:res['stop_reason']='GPU memory guard';break
 res['completed_steps']=done;res['elapsed_seconds']=time.perf_counter()-start
 res['status']='finished' if done==a.steps else 'stopped';res['selection_pass']=best is not None and done==a.steps
 atomic_json(out/'summary.json',res);print('COMPLETE',res.get('selected'),flush=True)
 if a.evaluate and res['selection_pass']:
  evdir=out/'evaluation';evdir.mkdir(exist_ok=False)
  data=dict(np.load(out/'best_4dgs.npz',allow_pickle=False));final(data,evdir)
  ev=json.loads((evdir/'final_summary.json').read_text())
  baseline_eval=json.loads((SOURCE.parent/'evaluation/final_summary.json').read_text())
  res['heldout_acceptance']={'psnr_delta':ev['mean_psnr_db']-baseline_eval['mean_psnr_db'],'sync_fps':ev['timing']['e2e_fps'],'accept':ev['mean_psnr_db']>=baseline_eval['mean_psnr_db']+gate['min_heldout_psnr_gain'] and ev['timing']['e2e_fps']>gate['min_heldout_sync_fps'] and ev['parity']['quality_pass']}
  atomic_json(out/'summary.json',res);print('HELDOUT_ACCEPTANCE',res['heldout_acceptance'],flush=True)

if __name__=='__main__':main()
