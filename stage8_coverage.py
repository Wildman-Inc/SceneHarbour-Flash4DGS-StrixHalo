"""Independent Stage8 coverage-aware MSE refinement; train-only model selection, no cam00 or official weights."""
import argparse, json, time, subprocess, sys, numpy as np, torch
from stage5_train import S5, train_fps
import stage5_train as s5
import stage4_train as s
from stage4_train import KEYS,D,H,W,ROOT,Rig,run_patch,validate,atomic_json

class CoverageSampler:
 # A coarse visit map, not exact unique pixel coverage. Only train-side patch history.
 def __init__(self,rig):
  self.rig=rig;self.visits=np.zeros((20,300,(H+127)//128,(W+127)//128),dtype=np.uint16)
  histories=[('stage4_fullres_190k_512_7k',7000),('stage5_sh_densify',4800),('stage6_finetune_2k',2000),('stage7_time_split_3k',2900)]
  for name,limit in histories:
   with (ROOT/'outputs'/name/'training_samples.jsonl').open(encoding='utf-8') as f:
    for line in f:
     row=json.loads(line)
     if row['step']<=limit:
      for c,t,y,x,p in row['samples']:self.count(c,t,y,x,p)
  print('VISIT_MAP',float(self.visits.mean()),float((self.visits==0).mean()),flush=True)
 def count(self,c,t,y,x,p):
  self.visits[c,t,y//128:(y+p+127)//128,x//128:(x+p+127)//128]+=1
 def sample(self,step,n,p):
  rng=np.random.default_rng(882311+step*103);out=[]
  xs=np.unique(np.r_[np.arange(0,W-p+1,128),W-p]);ys=np.unique(np.r_[np.arange(0,H-p+1,128),H-p])
  for c in rng.choice(20,n,replace=False):
   candidates=[]
   for j in range(12):
    t=int(rng.integers(300))
    while (int(c),t) in self.rig.valset:t=int(rng.integers(300))
    y=int(rng.choice(ys));x=int(rng.choice(xs))
    v=float(self.visits[c,t,y//128:(y+p+127)//128,x//128:(x+p+127)//128].mean())
    candidates.append((v+rng.random()*.15,int(c),t,y,x,p))
   _,c,t,y,x,p=min(candidates,key=lambda q:q[0]);self.count(c,t,y,x,p);out.append((c,t,y,x,p))
  return out

def run_mse_patch(state,rig,sample,rows,grad_keys,scale=1.):
 c,t,y,x,p=sample;time0=t/299.;g=s.grid(y,x,p,p);tar=rig.target(c,t,y,x,p)
 ids=state.candidates(rig.c[c],rig.R[c],time0,float(rig.f[c]),g)
 if len(ids)==0:return None,0.,0
 local=state.local(ids,rows,grad_keys);im=s.render_local(local,state.levels[ids],rig.c[c],rig.R[c],time0,float(rig.f[c]),g)
 mse=(im-tar).square().mean();l1=(im-tar).abs().mean()
 L=s.paper_loss(im,tar)-.15*l1+.6*mse+1e-5*local['vel'].square().mean()
 if not L.requires_grad:return None,float(mse),len(ids)
 gg=torch.autograd.grad(L*scale,[local[k] for k in grad_keys],allow_unused=True)
 grad={k:g.detach() if g is not None else torch.zeros_like(local[k]) for k,g in zip(grad_keys,gg)}
 return (ids,grad),float(mse.detach()),len(ids)

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--name',default='stage8_coverage_2500')
 p.add_argument('--resume',default='')
 p.add_argument('--steps',type=int,default=2500)
 p.add_argument('--patch',type=int,default=512)
 p.add_argument('--batch',type=int,default=4)
 a=p.parse_args();torch.set_num_threads(4)
 r=Rig();r.val=r.val+r.probe_val
 s5.SOURCE=ROOT/'outputs/stage7_time_split_3k/best_4dgs.npz';state=S5(a);assert state.N==430000
 sampler=CoverageSampler(r)
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False)
 state.start=0;state.events=[];state.curves=[]
 sn,mse=validate(state,r)
 assert abs(sn-32.16645028631405)<.001,sn
 state.best={'step':0,'psnr':sn,'mse':mse,'internal_render_timing':train_fps(state,r)}
 baseline=sn;state.curves.append(state.best.copy());state.save_model(out/'best_4dgs.npz')
 state.save_resume(out/'resume_state.npz',0)
 print('BASELINE',state.best,flush=True)
 info={'source':'independent Stage7 train-selected step 2900 compact model, fresh optimizer; coverage-aware train sampling and MSE-weighted loss; no official weights or holdout loaded','args':vars(a),'internal_val':r.val,'resolution':[W,H],'N':state.N,'baseline_psnr':baseline}
 lr={'mu':.000045,'mt':.00009,'vel':.00006,'ls':.00010,'off':.000035,'lt':.00009,'opacity':.00075,'beta':.0015}
 tick=time.perf_counter();dur=[];losses=[];last={};step=0
 for step in range(1,a.steps+1):
  t0=time.perf_counter();patch=768 if step%2==0 else a.patch
  samples=sampler.sample(step,a.batch,patch);rows=state.rows();records=[];mm=[]
  for sm in samples:
   rec,m,n=run_mse_patch(state,r,sm,rows,KEYS,scale=1/a.batch)
   if rec is not None:records.append(rec);mm.append(m)
  if records:
   state.record(records)
   fac=max(.4,1-step/a.steps*.55);state.update(records,rows,{k:v*fac for k,v in lr.items()},step,KEYS)
  with (out/'training_samples.jsonl').open('a') as f:f.write(json.dumps({'step':step,'samples':samples})+'\n')
  torch.cuda.synchronize();dur.append(time.perf_counter()-t0);losses.append(float(np.mean(mm)) if mm else 1.)
  if step%20==0 or step<=3 or step==a.steps:
   last={'step':step,'median_step_seconds':float(np.median(dur[-20:])),'recent_patch_mse':float(np.mean(losses[-20:])),'estimated_remaining_seconds':float(np.mean(dur[-20:]))*(a.steps-step),'elapsed_seconds':time.perf_counter()-tick,'N':state.N,'rows':rows,'gpu_reserved_bytes':torch.cuda.memory_reserved()}
   print('STEP',json.dumps(last),flush=True);atomic_json(out/'progress.json',{'run_info':info,'step':last,'best':state.best,'curves':state.curves,'events':state.events})
   if torch.cuda.memory_reserved()>24*1024**3:
    state.events.append({'step':step,'action':'stop: GPU reserve above 24 GiB'});break
  if step%100==0 or step==a.steps:
   sn,mse=validate(state,r);v={'step':step,'psnr':sn,'mse':mse}
   if step%500==0 or step==a.steps:v['internal_render_timing']=train_fps(state,r)
   state.curves.append(v);print('VAL',v,flush=True)
   if sn>state.best['psnr']:
    state.best=v;state.save_model(out/'best_4dgs.npz')
   if step==1000 and state.best['psnr']<baseline+.05:
    state.events.append({'step':step,'action':'stop: train-only improvement gate <0.05 dB'});break
  if step%250==0 or step==a.steps:
   state.save_resume(out/'resume_state.npz',step);state.save_model(out/'last_4dgs.npz')
   atomic_json(out/'progress.json',{'run_info':info,'step':last,'best':state.best,'curves':state.curves,'events':state.events,'last_checkpoint':step})
 state.save_resume(out/'resume_state.npz',step);state.save_model(out/'last_4dgs.npz')
 atomic_json(out/'progress.json',{'run_info':info,'step':last,'best':state.best,'curves':state.curves,'events':state.events,'last_checkpoint':step})
 atomic_json(out/'metrics.json',{'run_info':info,'curves':state.curves,'best':state.best,'events':state.events,'training_seconds':time.perf_counter()-tick,'completed_steps':step})
 print('TRAIN_FINISHED',state.best,flush=True)
 if state.best['psnr']>=baseline+.05:print('TRAIN_GATE_PASS; evaluate only after trainer exits',flush=True)
 else:print('REJECTED_TRAIN_GATE',flush=True)
if __name__=='__main__':main()
