"""Independent Stage6 continuation; train-only model selection, no cam00 or official weights."""
import argparse, json, time, subprocess, sys, numpy as np, torch
from stage5_train import S5, sample, train_fps
import stage4_train as s
from stage4_train import KEYS,D,H,W,ROOT,Rig,run_patch,validate,atomic_json

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--name',default='stage6_finetune_2k')
 p.add_argument('--resume',default='outputs/stage5_sh_densify/resume_state.npz')
 p.add_argument('--steps',type=int,default=2000)
 p.add_argument('--patch',type=int,default=512)
 p.add_argument('--batch',type=int,default=4)
 a=p.parse_args();torch.set_num_threads(4)
 r=Rig();r.val=r.val+r.probe_val
 state=S5(a);assert state.start==4800 and state.best['step']==4800
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False)
 prior=state.best.copy();state.start=0;state.events=[];state.curves=[]
 sn,mse=validate(state,r)
 assert abs(sn-prior['psnr'])<.001,(sn,prior)
 state.best={'step':0,'psnr':sn,'mse':mse,'internal_render_timing':train_fps(state,r)}
 baseline=sn;state.curves.append(state.best.copy());state.save_model(out/'best_4dgs.npz')
 state.save_resume(out/'resume_state.npz',0)
 print('BASELINE',state.best,flush=True)
 info={'source':'independent Stage5 train-selected final state, optimizer retained; no official weights or holdout loaded','args':vars(a),'internal_val':r.val,'resolution':[W,H],'N':state.N,'baseline_psnr':baseline}
 lr={'mu':.000045,'mt':.00009,'vel':.00006,'ls':.00010,'off':.000035,'lt':.00009,'opacity':.00075,'beta':.0015}
 tick=time.perf_counter();dur=[];losses=[];last={};step=0
 for step in range(1,a.steps+1):
  t0=time.perf_counter();patch=768 if step%2==0 else a.patch
  samples=sample(r,4800+step,a.batch,patch);rows=state.rows();records=[];mm=[]
  for sm in samples:
   rec,m,n=run_patch(state,r,sm,rows,KEYS,ssim=.2,scale=1/a.batch)
   if rec is not None:records.append(rec);mm.append(m)
  if records:
   state.record(records)
   fac=max(.4,1-step/a.steps*.55);state.update(records,rows,{k:v*fac for k,v in lr.items()},4800+step,KEYS)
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
   if step==500 and state.best['psnr']<baseline+.05:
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
