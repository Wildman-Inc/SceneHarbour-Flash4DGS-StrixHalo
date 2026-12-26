"""Independent Stage7 spatiotemporal density refinement; train-only model selection, no cam00 or official weights."""
import argparse, json, time, subprocess, sys, numpy as np, torch
from stage5_train import S5, sample, train_fps
import stage4_train as s
from stage4_train import KEYS,D,H,W,ROOT,Rig,run_patch,validate,atomic_json

class S7(S5):
 def __init__(self,args):
  super().__init__(args)
  self.gradscore.zero_();self.gradcnt.zero_()
  self.tscore=torch.zeros(self.N,device=D);self.tcnt=torch.zeros(self.N,device=D)
 @torch.no_grad()
 def record(self,records):
  super().record(records)
  for ids,g in records:
   v=g['mt'].reshape(-1).abs()
   self.tscore.index_add_(0,ids,v);self.tcnt.index_add_(0,ids,(v>0).float())
 @torch.no_grad()
 def split_time(self,n):
  st=self.static;sig=self.p['lt'].exp().flatten();alpha=self.p['opacity'].sigmoid().flatten()
  score=self.tscore/self.tcnt.clamp_min(1)*sig.sqrt()
  score=torch.where((~st)&(alpha>.04)&(self.tcnt>=3)&(sig>.026)&(sig<.30),score,0)
  n=min(n,int((score>0).sum().item()),450000-self.N)
  if not n:return 0
  ids=torch.topk(score,n).indices
  new={k:v[ids].clone() for k,v in self.p.items()}
  delta=(.35*sig[ids])[:,None]
  # Shift each conditional center along the velocity so mean(t) is unchanged.
  self.p['mu'][ids]-=self.p['vel'][ids]*delta;new['mu']+=new['vel']*delta
  self.p['mt'][ids]-=delta;new['mt']+=delta
  self.p['lt'][ids]+=.5*np.log(1-.35**2);new['lt']+=.5*np.log(1-.35**2)
  # Approximate alpha conservation; learn the residual with train-only validation.
  op=torch.logit(1-(1-new['opacity'].sigmoid()).sqrt(),eps=1e-5)
  self.p['opacity'][ids]=op;new['opacity']=op
  for k in KEYS:
   self.p[k]=torch.cat((self.p[k],new[k]))
   self.m1[k][ids]=0;self.m2[k][ids]=0;self.counter[k][ids]=0
   self.m1[k]=torch.cat((self.m1[k],torch.zeros_like(new[k])));self.m2[k]=torch.cat((self.m2[k],torch.zeros_like(new[k])));self.counter[k]=torch.cat((self.counter[k],torch.zeros(n,device=D,dtype=torch.int32)))
  self.static=torch.cat((self.static,self.static[ids]));self.levels=torch.cat((self.levels,self.levels[ids]));self.N=len(self.static)
  self.gradscore=torch.zeros(self.N,device=D);self.gradcnt=torch.zeros(self.N,device=D)
  self.tscore=torch.zeros(self.N,device=D);self.tcnt=torch.zeros(self.N,device=D)
  return n

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--name',default='stage7_time_split_3k')
 p.add_argument('--resume',default='outputs/stage6_finetune_2k/resume_state.npz')
 p.add_argument('--steps',type=int,default=3000)
 p.add_argument('--patch',type=int,default=512)
 p.add_argument('--batch',type=int,default=4)
 a=p.parse_args();torch.set_num_threads(4)
 r=Rig();r.val=r.val+r.probe_val
 state=S7(a);assert state.start==2000 and state.best['step']==2000
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False)
 prior=state.best.copy();state.start=0;state.events=[];state.curves=[]
 sn,mse=validate(state,r)
 assert abs(sn-prior['psnr'])<.001,(sn,prior)
 state.best={'step':0,'psnr':sn,'mse':mse,'internal_render_timing':train_fps(state,r)}
 baseline=sn;state.curves.append(state.best.copy());state.save_model(out/'best_4dgs.npz')
 state.save_resume(out/'resume_state.npz',0)
 print('BASELINE',state.best,flush=True)
 info={'source':'independent Stage6 train-selected final state, optimizer retained; no official weights or holdout loaded','args':vars(a),'internal_val':r.val,'resolution':[W,H],'N':state.N,'baseline_psnr':baseline}
 lr={'mu':.000045,'mt':.00009,'vel':.00006,'ls':.00010,'off':.000035,'lt':.00009,'opacity':.00075,'beta':.0015}
 tick=time.perf_counter();dur=[];losses=[];last={};step=0
 for step in range(1,a.steps+1):
  t0=time.perf_counter()
  if step==301:
   n=state.split_time(40000);state.events.append({'step':step,'action':'temporal-gradient split','added':n,'N':state.N})
   print('TEMPORAL_SPLIT',n,state.N,flush=True)
  if step==901:
   before=state.N;state.densify(min(50000,450000-before))
   state.tscore=torch.zeros(state.N,device=D);state.tcnt=torch.zeros(state.N,device=D)
   state.events.append({'step':step,'action':'spatial-gradient split','added':state.N-before,'N':state.N})
  patch=768 if step%2==0 else a.patch
  samples=sample(r,6800+step,a.batch,patch);rows=state.rows();records=[];mm=[]
  for sm in samples:
   rec,m,n=run_patch(state,r,sm,rows,KEYS,ssim=.2,scale=1/a.batch)
   if rec is not None:records.append(rec);mm.append(m)
  if records:
   state.record(records)
   fac=max(.4,1-step/a.steps*.55);state.update(records,rows,{k:v*fac for k,v in lr.items()},6800+step,KEYS)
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
   if step==1400 and state.best['psnr']<baseline+.05:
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
