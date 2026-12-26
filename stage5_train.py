import argparse, json, time, math, pathlib, numpy as np, torch
import stage4_train as s
from stage4_train import KEYS,BANDS,D,H,W,ROOT,State,Rig,run_patch,validate,atomic_json,cov_factor
SOURCE=ROOT/'outputs/stage4_fullres_190k_512_7k/best_4dgs.npz'
class S5(State):
 def __init__(self,args):
  if args.resume:
   super().__init__(args);z=np.load(args.resume,allow_pickle=False);self.gradscore=torch.tensor(z["gradscore"],device=D) if "gradscore" in z else torch.zeros(self.N,device=D);self.gradcnt=torch.tensor(z["gradcnt"],device=D) if "gradcnt" in z else torch.zeros(self.N,device=D);return
  z=np.load(SOURCE,allow_pickle=False);self.args=args;self.start=0;self.static=torch.tensor(z['static'],device=D);self.N=len(self.static)
  self.levels=torch.tensor(z['levels'],device=D,dtype=torch.long)
  self.p={k:torch.tensor(z[k],device=D) for k in KEYS if k!='beta'}
  self.p['beta']=torch.zeros((self.N,48,3),device=D)
  for lv,count in enumerate(BANDS):
   ids=np.where(z['levels']==lv)[0]
   if len(ids):self.p['beta'][ids,:count]=torch.as_tensor(z['coefficients'][z['offsets'][ids,None]+np.arange(count)],device=D)
  self.m1={k:torch.zeros_like(v) for k,v in self.p.items()};self.m2={k:torch.zeros_like(v) for k,v in self.p.items()};self.counter={k:torch.zeros(self.N,device=D,dtype=torch.int32) for k in KEYS}
  self.curves=[];self.best={'psnr':-1,'step':0};self.events=[];self.gradscore=torch.zeros(self.N,device=D);self.gradcnt=torch.zeros(self.N,device=D)
 def save_resume(self,path,step):
  arrays={'step':np.array(step,dtype=np.int32),'static':self.static.cpu().numpy(),'levels':self.levels.cpu().numpy(),'curves':json.dumps(self.curves),'best':json.dumps(self.best),'events':json.dumps(self.events),'gradscore':self.gradscore.cpu().numpy(),'gradcnt':self.gradcnt.cpu().numpy()}
  for k in KEYS:
   arrays['p_'+k]=self.p[k].cpu().numpy();arrays['m1_'+k]=self.m1[k].cpu().numpy();arrays['m2_'+k]=self.m2[k].cpu().numpy();arrays['step_'+k]=self.counter[k].cpu().numpy()
  s.atomic_npz(path,**arrays)
 @torch.no_grad()
 def record(self,records):
  for ids,g in records:
   if 'mu' not in g:continue
   val=g['mu'].norm(dim=1)
   self.gradscore.index_add_(0,ids,val);self.gradcnt.index_add_(0,ids,(val>0).float())
 @torch.no_grad()
 def densify(self,n):
  if n<=0:return
  scale=self.p['ls'].exp().amax(1)
  alpha=self.p['opacity'].sigmoid().flatten()
  score=(self.gradscore/self.gradcnt.clamp_min(1))*scale.sqrt()
  score=torch.where((alpha>.03)&(self.gradcnt>=3)&(scale>.001),score,0)
  n=min(n,int((score>0).sum().item()));ids=torch.topk(score,n).indices
  L=cov_factor({k:v[ids] for k,v in self.p.items() if k in ('ls','off')});C=L@L.transpose(-1,-2)
  e,V=torch.linalg.eigh(C.cpu());e=e.to(D);V=V.to(D);axis=V[:,:,-1];sigma=e[:,-1].clamp_min(1e-10).sqrt()
  shift=axis*sigma[:,None]*.45
  # Preserve approximate mixture center/covariance; split principal eigenvalue.
  cov=C-.45**2*e[:,-1,None,None]*axis[:,:,None]*axis[:,None,:]
  ch=torch.linalg.cholesky(cov.cpu()+torch.eye(3)*1e-10).to(D)
  new={k:v[ids].clone() for k,v in self.p.items()}
  self.p['mu'][ids]-=shift;new['mu']+=shift
  new['ls']=ch.diagonal(dim1=-2,dim2=-1).log();new['off']=torch.stack((ch[:,1,0],ch[:,2,0],ch[:,2,1]),1)
  self.p['ls'][ids]=new['ls'];self.p['off'][ids]=new['off']
  new['opacity']=torch.logit(1-(1-new['opacity'].sigmoid()).sqrt(),eps=1e-5);self.p['opacity'][ids]=new['opacity']
  for k in KEYS:
   self.p[k]=torch.cat((self.p[k],new[k]))
   self.m1[k][ids]=0;self.m2[k][ids]=0;self.counter[k][ids]=0
   self.m1[k]=torch.cat((self.m1[k],torch.zeros_like(new[k])));self.m2[k]=torch.cat((self.m2[k],torch.zeros_like(new[k])));self.counter[k]=torch.cat((self.counter[k],torch.zeros(n,device=D,dtype=torch.int32)))
  self.static=torch.cat((self.static,self.static[ids]));self.levels=torch.cat((self.levels,self.levels[ids]));self.N=len(self.static)
  self.gradscore=torch.zeros(self.N,device=D);self.gradcnt=torch.zeros(self.N,device=D)
  print('DENSIFY',n,self.N,flush=True)
def sample(r,step,n,patch):
 rng=np.random.default_rng(95113+step*31);out=[]
 # Uniformly sample all areas rather than oversampling central area.
 xs=np.unique(np.r_[np.arange(0,W-patch+1,128),W-patch]);ys=np.unique(np.r_[np.arange(0,H-patch+1,128),H-patch])
 for c in rng.choice(20,n,replace=False):
  t=int(rng.integers(300))
  while (int(c),t) in r.valset:t=int(rng.integers(300))
  y=int(rng.choice(ys));x=int(rng.choice(xs));out.append((int(c),t,y,x,patch))
 return out
@torch.no_grad()
def train_fps(state,rig):
 from official_cps_exact import Indexed
 from official_cps_benchmark import measure
 G,C,O=s.native_model(state);i=0;R=rig.R[i].cpu().numpy().copy();R[1]*=-1
 row={'position':rig.c[i].cpu().numpy().tolist(),'rotation':R.T.tolist(),'width':W,'height':H,'fx':float(rig.f[i])*H/2,'fy':float(rig.f[i])*H/2}
 renderer=Indexed(G,C,O,row,bins=128);q=measure(renderer,16,4)
 return {'camera':rig.names[i],'gpu_stream_fps':q['gpu_stream_fps'],'e2e_fps':q['e2e_fps'],'frames':q['frames_included'],'index_setup_s':renderer.setup_seconds,'N':state.N,'level_hist':torch.bincount(state.levels,minlength=6).cpu().tolist()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--name',default='stage5_sh_densify');p.add_argument('--resume',default='');p.add_argument('--steps',type=int,default=4800);p.add_argument('--patch',type=int,default=512);p.add_argument('--batch',type=int,default=4);p.add_argument('--pilot',action='store_true');a=p.parse_args()
 torch.set_num_threads(4);r=Rig();state=S5(a);out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=bool(a.resume))
 original_val=r.val.copy()
 r.val=original_val+r.probe_val
 info={'source':'self-trained Stage4 MVS checkpoint; no official weights; cam00 never loaded','args':vars(a),'internal_val':r.val,'resolution':[W,H],'N':state.N}
 if not a.resume:
  sn,mse=validate(state,r);state.best={'step':0,'psnr':sn,'mse':mse};state.best["internal_render_timing"]=train_fps(state,r);state.curves.append(state.best.copy());state.save_model(out/'best_4dgs.npz')
  print('BASELINE',state.best,flush=True)
  state.levels.fill_(1)
  state.events.append({'step':0,'action':'zero-init first angular band; train-only checkpoint selection'});state.save_resume(out/'resume_state.npz',0)
 tick=time.perf_counter();dur=[];last={};losses=[]
 lr={'mu':.00009,'mt':.00018,'vel':.00012,'ls':.00020,'off':.00007,'lt':.00018,'opacity':.0015,'beta':.003}
 for step in range(state.start+1,a.steps+1):
  t0=time.perf_counter()
  # Grow bandwidth gradually; zero rows preserve current appearance.
  if step in (401,1201,2401,3601):
   level={401:2,1201:3,2401:4,3601:5}[step]
   # Temporal coefficients only on dynamic points; static points remain order 3.
   state.levels[~state.static if level>=4 else torch.ones_like(state.static)]=level
   state.events.append({'step':step,'action':'grow band','level':level})
  if not a.pilot and step in (801,2001,3201):
   before=state.N;state.densify(50000);state.events.append({'step':step,'action':'grad-scale split','before':before,'after':state.N})
  patch=a.patch if step<1200 or step%4 else 768
  samples=sample(r,step,a.batch,patch);rows=state.rows();records=[];mm=[]
  for sm in samples:
   rec,m,n=run_patch(state,r,sm,rows,KEYS,ssim=.2,scale=1/a.batch)
   if rec is not None:records.append(rec);mm.append(m)
  if records:
   state.record(records)
   fac=max(.3,1-step/a.steps*.65);state.update(records,rows,{k:v*fac for k,v in lr.items()},step,KEYS)
  with (out/'training_samples.jsonl').open('a') as f:f.write(json.dumps({'step':step,'samples':samples})+'\n')
  torch.cuda.synchronize();dur.append(time.perf_counter()-t0);losses.append(float(np.mean(mm)) if mm else 1.)
  if step%20==0 or step<=3 or step==a.steps:
   last={'step':step,'median_step_seconds':float(np.median(dur[-20:])),'recent_patch_mse':float(np.mean(losses[-20:])),'estimated_remaining_seconds':float(np.mean(dur[-20:]))*(a.steps-step),'elapsed_seconds':time.perf_counter()-tick,'N':state.N,'rows':rows,'gpu_reserved_bytes':torch.cuda.memory_reserved()};print('STEP',json.dumps(last),flush=True)
   atomic_json(out/'progress.json',{'run_info':info,'step':last,'best':state.best,'curves':state.curves,'events':state.events})
  if step%100==0 or step==a.steps:
   sn,mse=validate(state,r);v={'step':step,'psnr':sn,'mse':mse};
   if step%400==0 or step==a.steps:v["internal_render_timing"]=train_fps(state,r)
   state.curves.append(v);print('VAL',v,flush=True)
   if sn>state.best['psnr']:
    state.best=v;state.save_model(out/'best_4dgs.npz')
  if step%250==0 or step==a.steps:
   state.save_resume(out/'resume_state.npz',step);state.save_model(out/'last_4dgs.npz')
   atomic_json(out/'progress.json',{'run_info':info,'step':last,'best':state.best,'curves':state.curves,'events':state.events,'last_checkpoint':step})
 atomic_json(out/'metrics.json',{'run_info':info,'curves':state.curves,'best':state.best,'events':state.events,'training_seconds':time.perf_counter()-tick})
 print('TRAIN_FINISHED',state.best,flush=True)
if __name__=='__main__':main()
