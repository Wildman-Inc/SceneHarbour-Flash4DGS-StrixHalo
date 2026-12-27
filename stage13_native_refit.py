"""Native full-view refinement of independently trained Stage12 sparse/merged model.
No author checkpoints, no held-out camera in training/selection.
A separate continuation experiment, not part of the fresh 7000-step paper-inspired run.
"""
import argparse,time,json,numpy as np,torch
import stage4_train as s
import stage5_train as s5
from stage4_train import ROOT,D,W,H,KEYS,Rig,atomic_json
from stage13_paper_train import Fresh,image,obs,validate13,probe
from stage9_compact import speed,row_for

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--name',default='stage13_native_refit')
 p.add_argument('--source',default='stage12_adaptive_sh_static')
 p.add_argument('--steps',type=int,default=2000)
 p.add_argument('--batch',type=int,default=4)
 a=p.parse_args();a.resume='';torch.set_num_threads(4);torch.manual_seed(13123)
 assert a.source.startswith(('stage6_','stage7_','stage12_','stage13_'))
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False)
 rig=Rig();rig.val=rig.val+rig.probe_val;s5.SOURCE=ROOT/'outputs'/a.source/'best_quality.npz' if a.source.startswith('stage12_') else ROOT/'outputs'/a.source/'best_4dgs.npz'
 st=Fresh(a);st.init_scores();gain=torch.zeros((20,3),device=D);row=row_for(rig);tc=[0]*6
 q,_=validate13(st,rig,gain);base_speed=speed(dict(np.load(s5.SOURCE,allow_pickle=False)),row)
 base=float(q);best=base;best_fast=base_speed['gpu_stream_fps'];st.save_model(out/'best_4dgs.npz');st.save_model(out/'best_fast.npz')
 res={'method':'native full-resolution 4-view refinement, independent learned Stage12 or prior local model; no learned camera gain; fixed topology and spatial/temporal parameters optimized, train-only sequential verified sparse SH expansion', 'source':a.source,'args':vars(a),'base':{'raw_psnr':base,'timing':base_speed,'points':st.N},'curves':[],'events':[],'status':'running'}
 atomic_json(out/'summary.json',res);print('BASELINE',res['base'],flush=True)
 lr={'mu':.000025,'mt':.000030,'vel':.000035,'ls':.000055,'off':.000018,'lt':.000045,'opacity':.00045,'beta':.0010};tick=time.perf_counter();dur=[];mses=[];done=0
 for step in range(1,a.steps+1):
  tt=time.perf_counter();rows=st.rows();rec=[];vals=[]
  for c,t in obs(rig,np.random.default_rng(131233+step*31),a.batch):
   ids,local,im,tar,draw=image(st,rig,c,t,KEYS);mse=(im-tar).square().mean();loss=s.paper_loss(im,tar)+.25*mse+1e-6*local['vel'].square().mean();gr=torch.autograd.grad(loss/a.batch,[local[k] for k in KEYS],allow_unused=True);gg={k:x.detach() if x is not None else torch.zeros_like(local[k]) for k,x in zip(KEYS,gr)};rec.append((ids,gg));vals.append(float(mse.detach()))
  fac=max(.3,1-.7*step/a.steps);st.update(rec,rows,{k:v*fac for k,v in lr.items()},step,KEYS);del rec,local,im,tar,mse,loss,gr,gg,ids,draw
  # Sparse activation after refinement has stabilized. Use same independent 8/2/2 validation gates.
  if step in (500,800,1100,1400):
   ev=probe(st,rig,gain,70000+step,tc);ev['refit_step']=step;res['events'].append(ev);print('PROBE',ev,flush=True)
  if step%100==0 or torch.cuda.memory_reserved()>20*1024**3:torch.cuda.empty_cache()
  torch.cuda.synchronize();dur.append(time.perf_counter()-tt);mses.append(float(np.mean(vals)));done=step
  if step%20==0 or step==a.steps:
   res['progress']={'step':step,'points':st.N,'mean_total_sh_rows':float(torch.as_tensor(s.BANDS,device=D)[st.levels].float().mean()),'recent_mse':float(np.mean(mses[-20:])),'median_step_seconds':float(np.median(dur[-20:])),'elapsed_seconds':time.perf_counter()-tick,'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved()};atomic_json(out/'summary.json',res);print('STEP',res['progress'],flush=True)
  guard=torch.cuda.memory_allocated()>28*1024**3 or torch.cuda.mem_get_info()[0]<8*1024**3
  if step%250==0 or step==a.steps or guard:
   q,_=validate13(st,rig,gain);path=out/f'candidate_{step}.npz';st.save_model(path);timing=speed(dict(np.load(path,allow_pickle=False)),row);e={'step':step,'raw_psnr':q,'timing':timing};res['curves'].append(e);print('VALIDATE',e,flush=True)
   if q>best:
    best=q;res['best_quality']=e;st.save_model(out/'best_4dgs.npz')
   if q>=base-.05 and timing['gpu_stream_fps']>best_fast:
    best_fast=timing['gpu_stream_fps'];res['best_speed']=e;st.save_model(out/'best_fast.npz')
   st.save_resume(out/'resume_state.npz',step);atomic_json(out/'summary.json',res)
  if guard:res['stop_reason']='live GPU allocation guard';break
 res['completed_steps']=done;res['elapsed_seconds']=time.perf_counter()-tick;res['status']='finished';atomic_json(out/'summary.json',res);print('COMPLETE',res.get('best_quality'),res.get('best_speed'),flush=True)
if __name__=='__main__':main()
