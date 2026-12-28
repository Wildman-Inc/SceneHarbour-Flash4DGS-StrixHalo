"""Stage15 upstream-aligned independent HIP training, pinned Flash4DGS main f7fb067.
Not an identical model/rasterizer: conditional Cholesky + velocity replaces SO(4)
dual quaternion rotations; independent first-frame MVS; native raster support and
per-Gaussian adaptive bands are retained. All selection excludes cam00.
"""
import argparse,time,math,json,shutil,os,numpy as np,torch
from pathlib import Path
from stage4_train import ROOT,Rig,D,H,W,KEYS,BANDS,atomic_npz
import stage4_train as s,stage5_train as s5,stage13_paper_train as prior
from stage13_native_raster import NativeRaster,project,selftest
from stage14_full_train import UploadRing
from stage15_loss import fast_loss
from stage15_ops import OfficialAligned,dense_update,remap_records,final_prune_stock
from stage13_paper_train import obs,full_grid,gain_value,probe,validate13,prune_camera

def atomic_json(path,obj):
 # Windows readers may transiently prevent rename. Retry without losing in-memory training state.
 tmp=path.with_name(path.name+'.partial')
 tmp.write_text(json.dumps(obj,indent=2))
 for attempt in range(30):
  try:os.replace(tmp,path);return
  except PermissionError:
   if attempt==29:raise
   time.sleep(min(.05*(attempt+1),1.0))

def main():
 global project,OfficialAligned,dense_update,prune_camera
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--init-model',required=True);p.add_argument('--steps',type=int,default=7000);p.add_argument('--resume',default='');p.add_argument('--cov',choices=['conditional','so4'],required=True);a=p.parse_args()
 if a.cov=='so4':
  import stage16_so4 as so,stage15_ops as ops
  OfficialAligned=so.SO4;project=so.project;ops.project=so.project;dense_update=so.dense_update;prune_camera=so.prune_camera
 assert a.name.startswith('stage16_') and Path(a.name).name==a.name and 0<a.steps<=7000
 torch.set_num_threads(4);torch.manual_seed(1304);assert torch.cuda.is_available() and torch.version.hip
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False);rig=Rig();rig.val=rig.val+rig.probe_val
 extent=float((rig.c-rig.c.mean(0)).norm(dim=1).max())*1.1
 grid=full_grid();ring=UploadRing();s.paper_loss=fast_loss
 def image_extended(st,rig,c,t,keys,propose=False,rows=None,screen=False):
  tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),grid);assert len(ids)>0
  lv=st.levels[ids];rows=48 if propose else (st.rows() if rows is None else rows);local=st.local(ids,rows,keys)
  if propose:lv=(lv+1).clamp(max=5)
  proj=project(local,lv,rig.c[c],rig.R[c],tm,float(rig.f[c]));draw=torch.zeros(len(proj),device=D,dtype=torch.bool);im=NativeRaster.apply(proj,draw,H,W);tar=ring.target(rig,c,t)
  return (ids,local,im,tar,draw,proj) if screen else (ids,local,im,tar,draw)
 prior.image=image_extended
 src=ROOT/a.init_model;s5.SOURCE=src;st=OfficialAligned(a);tc=[0]*6;rest_step=0
 with np.load(src,allow_pickle=False) as z:
  pts=len(z['mu']);c=rig.c.cpu().numpy();near=np.sqrt(((z['mu'][:,None]-c[None])**2).sum(2).min(1));S=float(np.quantile(near,.001))
 gain=torch.zeros((20,3),device=D,requires_grad=True);gopt=torch.optim.Adam([gain],lr=.001,eps=1e-15)
 res={'method':'Stage16 upstream-aligned independent '+a.cov+' covariance HIP approximation','upstream':'f7fb06749a4bed65e61614422fa6e565e253f08f','args':vars(a),'schedule_steps':7000,'initial_points':pts,'scene_extent':extent,'nearest_camera_quantile':S,'raster_test':selftest(),'events':[],'curves':[],'status':'running','recipe':{'opacity_lr':.025,'position_lr':[.00016*extent,.0000016*extent],'temporal_lr':.012/299,'log_scale_lr':.005,'velocity_and_offdiag_rotation_proxy_lr':.001,'dc_lr':.0025,'rest_lr':.00025,'eps':1e-15,'optimizer':'dense global main Adam + active-prefix SH global Adam; Cholesky bounds','loss':'L1 .8 + Gaussian11 sigma1.5 zero-padding SSIM .2','density':'NDC screen gradient .0002, small clone, sampled conditional split 2 children scale/1.6, alpha inherited, .005 prune','guard':'near/sweep+temporal based independent Stage13 guard','final_prune':'10 train observations exact native covered error pixels > normalized .1, weighted photo loss; opacity<.1 or score>.9','growth':'Stage13 8/2/2 independent verification schedule retained 570..3210 step80; paper .05,1e-4; actual upstream allocator differs'}}
 if a.resume:
  prev=Path(a.resume).resolve().parent;res=json.loads((prev/'checkpoint_summary.json').read_text())
  assert res['checkpoint_step']==st.start and res['args']['init_model']==a.init_model and res['args']['cov']==a.cov and res['upstream']=='f7fb06749a4bed65e61614422fa6e565e253f08f'
  st.time_score=torch.as_tensor(np.load(prev/'time_score_local.npz',allow_pickle=False)['time_score'],device=D)
  rest_step=int(res['rest_step']);tc=res['probe_counts'];res['args']=vars(a);res['status']='running';res.pop('stop_reason',None)
  gain=torch.tensor(np.load(prev/'gain_local.npz',allow_pickle=False)['gain'],device=D,requires_grad=True);gopt=torch.optim.Adam([gain],lr=.001,eps=1e-15)
  with np.load(prev/'gain_adam.npz',allow_pickle=False) as g:gopt.state[gain]={'step':torch.tensor(float(g['step'])),'exp_avg':torch.as_tensor(g['exp_avg'],device=D),'exp_avg_sq':torch.as_tensor(g['exp_avg_sq'],device=D)}
  best=res['best']['train_raw_psnr'];shutil.copy2(prev/'best_4dgs.npz',out/'best_4dgs.npz');res['prior_seconds']=max(res.get('elapsed_seconds',0),res['progress']['elapsed_seconds']);res['resume_from_step']=st.start
 else:
  st.init_scores();q,qg=validate13(st,rig,gain);res['baseline_train_raw_psnr']=q;res['baseline_train_gain_psnr']=qg;best=-1;print('BASELINE',q,qg,flush=True)
 res['recipe']['covariance']=a.cov;res['recipe']['rotation_update']='normalized two-quaternion SO4 forward, raw quaternion Adam LR.001' if a.cov=='so4' else 'Stage15 conditional proxy'
 atomic_json(out/'summary.json',res)
 tick=time.perf_counter();dur=[];losses=[];stage=st.start
 for step in range(st.start+1,a.steps+1):
  tt=time.perf_counter();rows=st.rows();recs=[];mms=[];dg=torch.zeros_like(gain);rng=np.random.default_rng(13337+step*31)
  for c,t in obs(rig,rng,4):
   ids,local,im,tar,draw,proj=image_extended(st,rig,c,t,KEYS,rows=rows,screen=True)
   pred=im*gain_value(gain)[c].exp();loss=fast_loss(pred,tar)
   gr=torch.autograd.grad(loss/4,[local[k] for k in KEYS]+[gain,proj],allow_unused=True)
   gg={k:x.detach() if x is not None else torch.zeros_like(local[k]) for k,x in zip(KEYS,gr[:len(KEYS)])};dg+=gr[-2].detach()
   recs.append((ids,gg,draw,gr[-1][:,:2].norm(dim=1).detach()));mms.append((pred.detach()-tar).square().mean())
  mapping=None
  if step<3500:
   st.record_screen(recs)
   if step>500:
    with torch.no_grad():
     seen=torch.unique(torch.cat([i[d] for i,g,d,sc in recs]));st.p['opacity'][seen]=torch.logit((st.p['opacity'][seen].sigmoid()*.998).clamp(1e-6,1-1e-6))
   if step>500 and step%100==0:
    mapping,event=st.topology(extent,step);res['events'].append(event);print('TOPOLOGY',event,flush=True)
  if step in (4200,4900,5600,6300):
   mapping,event=final_prune_stock(st,rig,step);res['events'].append(event);print('FINAL_PRUNE',event,flush=True)
  if step<7000:
   lr={'mu':extent*.00016*(.01**(step/7000)),'mt':.012/299,'vel':.001,'ls':.005,'off':.001,'lt':.005,'opacity':.025,'beta':.0025}
   if rows>1:rest_step+=1
   dense_update(st,remap_records(recs,mapping),rows,lr,step,rest_step)
   gopt.param_groups[0]['lr']=.001*(.1**(step/7000));gain.grad=dg;gopt.step()
   with torch.no_grad():gain.sub_(gain.mean(0,keepdim=True))
  if 570<=step<=3210 and (step-570)%80==0:
   ev=probe(st,rig,gain,step,tc);res['events'].append({'type':'band_probe',**ev});print('PROBE',ev,flush=True)
  if (step>=500 and step%100==99) or step==7000:
   pruned=prune_camera(st,rig,S);res['events'].append({'step':step,'type':'rig_guard','pruned':pruned})
  losses.append(float(torch.stack(mms).mean()));del recs,local,im,tar,pred,loss,gr,gg,ids,draw,proj,dg,mms
  if step%100==0 or torch.cuda.memory_reserved()>20*1024**3:torch.cuda.empty_cache()
  torch.cuda.synchronize();dur.append(time.perf_counter()-tt);stage=step
  if step%20==0 or step<=5 or step==a.steps:
   strows=torch.as_tensor(BANDS,device=D)[st.levels].float();res['progress']={'step':step,'points':st.N,'mean_total_sh_rows':float(strows.mean()),'recent_mse':float(np.mean(losses[-20:])),'median_step_seconds':float(np.median(dur[-20:])),'elapsed_seconds':res.get('prior_seconds',0)+time.perf_counter()-tick,'remaining_seconds_est':float(np.median(dur[-20:]))*(a.steps-step),'gpu_allocated_bytes':torch.cuda.memory_allocated(),'temporal_sigma_frames_p50':float((st.phys() if a.cov=='so4' else st.p)['lt'].exp().median())*299};atomic_json(out/'summary.json',res);print('STEP',res['progress'],flush=True)
  guard=torch.cuda.memory_allocated()>22.5*1024**3 or torch.cuda.mem_get_info()[0]<8*1024**3
  if step%250==0 or step==a.steps or guard:
   q,qg=validate13(st,rig,gain);entry={'step':step,'train_raw_psnr':q,'train_gain_psnr':qg,'points':st.N,'levels':torch.bincount(st.levels,minlength=6).cpu().tolist()};res['curves'].append(entry);print('VAL',entry,flush=True)
   if q>best:best=q;st.save_model(out/'best_4dgs.npz');res['best']=entry
   if step%500==0 or step==a.steps or guard:
    st.save_resume(out/'resume_state.npz',step);atomic_npz(out/'time_score_local.npz',time_score=st.time_score.cpu().numpy());atomic_npz(out/'gain_local.npz',gain=gain.detach().cpu().numpy());gs=gopt.state[gain];atomic_npz(out/'gain_adam.npz',step=gs['step'].cpu().numpy(),exp_avg=gs['exp_avg'].cpu().numpy(),exp_avg_sq=gs['exp_avg_sq'].cpu().numpy());res['checkpoint_step']=step;res['rest_step']=rest_step;res['probe_counts']=tc;atomic_json(out/'checkpoint_summary.json',res)
   if step==7000:st.save_model(out/'final_4dgs.npz');res['final_iteration']=entry
   atomic_json(out/'summary.json',res)
  if guard:res['stop_reason']='GPU live allocation or free memory guard';break
 res['completed_steps']=stage;res['elapsed_seconds']=res.get('prior_seconds',0)+time.perf_counter()-tick;res['status']='finished' if stage==a.steps else 'stopped';res['segment_mean_step_seconds']=float(np.mean(dur[10:] or dur));res['segment_median_step_seconds']=float(np.median(dur[10:] or dur));atomic_json(out/'summary.json',res);print('COMPLETE',res.get('best'),flush=True)
if __name__=='__main__':main()
