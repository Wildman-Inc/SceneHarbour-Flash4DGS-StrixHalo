"""Stage14 training controller (new file, Stage13 code and outputs untouched).
References Flash4DGS main f7fb06749a4bed65e61614422fa6e565e253f08f Apache-2.0 batch-step lessons:
fused objective, compact uint8 host cache uploads; none of the author's source is copied.
Preserve independent learner, exact box SSIM, camera split and schedules.
"""
import argparse,time,math,json,shutil,numpy as np,torch
from pathlib import Path
from stage4_train import ROOT,Rig,D,H,W,KEYS,BANDS,atomic_json,atomic_npz
import stage4_train as s,stage5_train as s5,stage13_paper_train as prior
from stage13_native_raster import render,selftest
from stage14_loss import fast_loss
from stage13_paper_train import Fresh as OldFresh,obs,full_grid,gain_value,probe,validate13,prune_camera,final_prune
REF=s.paper_loss
class UploadRing:
 def __init__(self): self.buffers=[];self.events=[];self.i=0
 def target(self,rig,c,t):
  i=self.i%4;self.i+=1
  if i>=len(self.buffers):
   self.buffers.append(torch.empty((H,W,3),dtype=torch.uint8,pin_memory=True));self.events.append(torch.cuda.Event())
  else:self.events[i].synchronize()
  buf=self.buffers[i];np.copyto(buf.numpy(),rig.images[c][t]);dest=buf.to(device=D,non_blocking=True);self.events[i].record();return dest.float().div_(255.)
def main():
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--init-model',required=True);p.add_argument('--steps',type=int,default=7000);p.add_argument('--schedule-steps',type=int,default=7000);p.add_argument('--batch',type=int,default=4);p.add_argument('--loss',choices=['native','reference'],default='native');p.add_argument('--uploads',choices=['ring','reference'],default='ring');p.add_argument('--optimizer',choices=['reference','native'],default='reference');p.add_argument('--pilot',action='store_true');p.add_argument('--save-resume',action='store_true');p.add_argument('--resume',default='');p.add_argument('--opacity-lr',type=float,choices=[.003,.025],required=True);a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(1304);assert torch.cuda.is_available() and torch.version.hip
 assert a.schedule_steps>=a.steps>=1 and a.batch==4
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False)
 rig=Rig();rig.val=rig.val+rig.probe_val
 grid=full_grid();ring=UploadRing();s.paper_loss=fast_loss if a.loss=='native' else REF
 def image(st,rig,c,t,keys,propose=False,rows=None):
  tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),grid);assert len(ids)>0
  lv=st.levels[ids];rows=48 if propose else (st.rows() if rows is None else rows);local=st.local(ids,rows,keys)
  if propose:lv=(lv+1).clamp(max=5)
  im,draw=render(local,lv,rig.c[c],rig.R[c],tm,float(rig.f[c]));tar=ring.target(rig,c,t) if a.uploads=='ring' else torch.as_tensor(np.array(rig.images[c][t]),device=D,dtype=torch.float32)/255.
  return ids,local,im,tar,draw
 prior.image=image
 source=ROOT/a.init_model
 assert source.is_file(),source
 s5.SOURCE=source
 if a.optimizer=='native':
  from stage14_adam import fused_update
  OldFresh.update=fused_update
 st=OldFresh(a)
 if not a.resume:st.init_scores()
 else:st.time_score=torch.as_tensor(np.load(Path(a.resume).resolve().parent/'time_score_local.npz',allow_pickle=False)['time_score'],device=D)
 with np.load(source,allow_pickle=False) as z:
  init_pts=len(z['mu']);c=rig.c.cpu().numpy();nearest=np.sqrt(((z['mu'][:,None]-c[None])**2).sum(2).min(1));S=float(np.quantile(nearest,.001))
 gain=torch.zeros((20,3),device=D,requires_grad=True);gopt=torch.optim.Adam([gain],lr=.001);tc=[0]*6
 res={'method':'Stage15 controlled nominal opacity LR-only trial; all other Stage14 D recipe frozen','args':vars(a),'initial_points':init_pts,'nearest_camera_quantile':S,'raster_test':selftest(),'events':[],'curves':[],'status':'running'}
 if a.resume:
  prev=Path(a.resume).resolve().parent;res=json.loads((prev/'checkpoint_summary.json').read_text(encoding='utf8'))
  assert res['checkpoint_step']==st.start and res['args']['init_model']==a.init_model and res['args']['optimizer']==a.optimizer and res['args']['schedule_steps']==a.schedule_steps
  res['args']=vars(a);res['status']='running';res.pop('stop_reason',None)
  gain=torch.tensor(np.load(prev/'gain_local.npz',allow_pickle=False)['gain'],device=D,requires_grad=True);gopt=torch.optim.Adam([gain],lr=.001)
  with np.load(prev/'gain_adam.npz',allow_pickle=False) as gz:gopt.state[gain]={'step':torch.tensor(float(gz['step'])),'exp_avg':torch.as_tensor(gz['exp_avg'],device=D),'exp_avg_sq':torch.as_tensor(gz['exp_avg_sq'],device=D)}
  tc=[0]*6
  for ev in res['events']:
   if ev.get('type')=='band_probe' and 'band' in ev:tc[ev['band']]+=1
  best=res['best']['train_raw_psnr'];shutil.copy2(prev/'best_4dgs.npz',out/'best_4dgs.npz');res['resume_from_step']=st.start;res['prior_seconds']=res.get('elapsed_seconds',res['progress']['elapsed_seconds'])
 else:
  q,qg=validate13(st,rig,gain);res['baseline_train_raw_psnr']=q;res['baseline_train_gain_psnr']=qg;print('BASELINE',q,qg,flush=True);best=-1
 atomic_json(out/'summary.json',res)
 lr={'mu':.00015,'mt':.00004,'vel':.00020,'ls':.00045,'off':.00012,'lt':.0008,'opacity':a.opacity_lr,'beta':.006};tick=time.perf_counter();dur=[];losses=[];stage=st.start;last_record=0
 for step in range(st.start+1,a.steps+1):
  tt=time.perf_counter();rows=st.rows();recs=[];mms=[];dg=torch.zeros_like(gain);rng=np.random.default_rng(13337+step*31);observations=obs(rig,rng,a.batch)
  for c,t in observations:
   ids,local,im,tar,draw=image(st,rig,c,t,KEYS,rows=rows);g=gain_value(gain);pred=im*g[c].exp();loss=s.paper_loss(pred,tar)+1e-6*local['vel'].square().mean()
   gr=torch.autograd.grad(loss/a.batch,[local[k] for k in KEYS]+[gain],allow_unused=True);gg={k:x.detach() if x is not None else torch.zeros_like(local[k]) for k,x in zip(KEYS,gr[:-1])};dg+=gr[-1].detach();recs.append((ids,gg,draw));mms.append((pred.detach()-tar).square().mean())
  st.record13(recs);fac=max(.08,1-step/a.schedule_steps*.92);st.update([(i,g) for i,g,d in recs],rows,{k:v*(fac if k=='mu' else max(.35,fac)) for k,v in lr.items()},step,KEYS)
  if 500<=step<=3500:
   with torch.no_grad():
    drawn=torch.unique(torch.cat([i[d] for i,g,d in recs]));st.p['opacity'][drawn]=torch.logit((st.p['opacity'][drawn].sigmoid()*.998).clamp(.00034,.9997))
  gopt.param_groups[0]['lr']=.001*(.1**(step/a.schedule_steps));gain.grad=dg;gopt.step()
  with torch.no_grad():gain.sub_(gain.mean(0,keepdim=True));gain.clamp_(-.25,.25);gain.sub_(gain.mean(0,keepdim=True))
  if 500<=step<=3500 and step%100==0:
   pre=st.N;removed=prune_camera(st,rig,S);added=st.split_joint(4500);res['events'].append({'step':step,'type':'topology','before':pre,'invalid_pruned':removed,'split':added,'after':st.N});print('TOPOLOGY',res['events'][-1],flush=True)
  elif step>3500 and step%100==0:
   removed=prune_camera(st,rig,S);res['events'].append({'step':step,'type':'geometry_guard','pruned':removed})
  if 570<=step<=3210 and (step-570)%80==0:
   event=probe(st,rig,gain,step,tc);res['events'].append({'type':'band_probe',**event});print('PROBE',event,flush=True)
  if step in (4200,4900,5600,6300):
   pr=final_prune(st,rig,gain,step);res['events'].append(pr);print('PRUNE',pr,flush=True)
  losses.append(float(torch.stack(mms).mean()));del recs,local,im,tar,pred,loss,gr,gg,ids,draw,dg,mms
  if step%100==0 or torch.cuda.memory_reserved()>20*1024**3:torch.cuda.empty_cache()
  torch.cuda.synchronize();dur.append(time.perf_counter()-tt);stage=step
  if step%20==0 or step<=5 or step==a.steps:
   strows=torch.as_tensor(BANDS,device=D)[st.levels].float();res['progress']={'step':step,'points':st.N,'mean_total_sh_rows':float(strows.mean()),'recent_mse':float(np.mean(losses[-20:])),'median_step_seconds':float(np.median(dur[-20:])),'overall_step_seconds':float(np.median(dur[10:])) if len(dur)>10 else float(np.median(dur)),'elapsed_seconds':time.perf_counter()-tick,'remaining_seconds_est':float(np.median(dur[-20:]))*(a.steps-step),'gpu_allocated_bytes':torch.cuda.memory_allocated(),'temporal_sigma_frames_p50':float(st.p['lt'].exp().median())*299};atomic_json(out/'summary.json',res);print('STEP',res['progress'],flush=True)
  guard=torch.cuda.memory_allocated()>28*1024**3 or torch.cuda.mem_get_info()[0]<8*1024**3
  if step%250==0 or step==a.steps or guard:
   q,qg=validate13(st,rig,gain);entry={'step':step,'train_raw_psnr':q,'train_gain_psnr':qg,'points':st.N,'levels':torch.bincount(st.levels,minlength=6).cpu().tolist()};res['curves'].append(entry);print('VAL',entry,flush=True)
   if q>best:best=q;st.save_model(out/'best_4dgs.npz');res['best']=entry
   if (a.save_resume and (step%500==0 or step==a.steps)) or guard:
    st.save_resume(out/'resume_state.npz',step);atomic_npz(out/'time_score_local.npz',time_score=st.time_score.cpu().numpy());atomic_npz(out/'gain_local.npz',gain=gain.detach().cpu().numpy());gs=gopt.state[gain];atomic_npz(out/'gain_adam.npz',step=gs['step'].cpu().numpy(),exp_avg=gs['exp_avg'].cpu().numpy(),exp_avg_sq=gs['exp_avg_sq'].cpu().numpy());res['checkpoint_step']=step;atomic_json(out/'checkpoint_summary.json',res)
   atomic_json(out/'summary.json',res)
  if guard:res['stop_reason']='GPU live allocation or free memory guard';break
 res['completed_steps']=stage;res['elapsed_seconds']=res.get('prior_seconds',0)+time.perf_counter()-tick;res['status']='finished' if stage==a.steps else 'stopped';res['mean_step_seconds']=float(np.mean(dur[10:]));res['median_step_seconds']=float(np.median(dur[10:]));atomic_json(out/'summary.json',res);print('COMPLETE',res.get('best'),flush=True)
if __name__=='__main__':main()

