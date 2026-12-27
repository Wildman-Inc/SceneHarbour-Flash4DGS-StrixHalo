"""Stage 13: independent paper-aligned fresh full-view training on RDNA3.5.
See Flash4DGS paper, Appendix C.1 and Algorithm 1 (https://arxiv.org/html/2612.30011v1).
Uses no author checkpoint, code, or held-out image. Independent MVS point seed and native HIP backward.
"""
import argparse, math,time,json,shutil,numpy as np,torch
from pathlib import Path
import stage4_train as s,stage5_train as s5
from stage5_train import S5
from stage4_train import ROOT,BASE,Rig,D,H,W,KEYS,BANDS,atomic_json,atomic_npz,cov_factor
from stage12_adaptive_sh_static import compact_np
from stage13_native_raster import render,selftest,project,NativeRaster
from stage9_compact import speed,row_for
B=np.asarray(BANDS,dtype=np.int32)

class Fresh(S5):
 @torch.no_grad()
 def mask(self,keep):
  for k in KEYS:
   for group in (self.p,self.m1,self.m2,self.counter):group[k]=group[k][keep].contiguous()
  self.static=self.static[keep];self.levels=self.levels[keep];self.N=len(self.levels);self.gradscore=self.gradscore[keep];self.gradcnt=self.gradcnt[keep];self.time_score=self.time_score[keep]
 @torch.no_grad()
 def init_scores(self):self.gradscore=torch.zeros(self.N,device=D);self.gradcnt=torch.zeros_like(self.gradscore);self.time_score=torch.zeros_like(self.gradscore)
 @torch.no_grad()
 def record13(self,recs):
  for ids,g,draw in recs:
   self.gradscore.index_add_(0,ids,g['mu'].norm(dim=1)*draw);self.time_score.index_add_(0,ids,g['mt'].flatten().abs()*draw);self.gradcnt.index_add_(0,ids,draw.float())
 @torch.no_grad()
 def split_joint(self,n):
  score=self.gradscore/self.gradcnt.clamp_min(1);score*=self.p['ls'].exp().amax(1).sqrt();allow=(self.gradcnt>=2)&(self.p['opacity'].sigmoid().flatten()>.03)&(self.p['ls'].exp().amax(1)>.001)
  score=torch.where(allow,score,0.);n=min(n,int((score>0).sum().item()),950000-self.N)
  if n<=0:self.init_scores();return 0
  ids=torch.topk(score,n).indices;L=cov_factor(self.p)[ids];C=L@L.transpose(-1,-2);ev,V=torch.linalg.eigh(C.cpu());ev=ev.to(D);V=V.to(D);direction=V[:,:,-1];shift=.35*ev[:,-1].clamp_min(1e-10).sqrt()[:,None]*direction;sig=self.p['lt'][ids].exp();dt=.35*sig;new={k:p[ids].clone() for k,p in self.p.items()}
  # Split in joint space-time; conditional center follows velocity and preserves mixture moments approximately.
  new['mu']+=shift+new['vel']*dt;self.p['mu'][ids]-=shift+new['vel']*dt;new['mt']+=dt;self.p['mt'][ids]-=dt;new['mt'].clamp_(-.2,1.2);self.p['mt'][ids]=self.p['mt'][ids].clamp(-.2,1.2);new['lt']+=.5*math.log(1-.35**2);self.p['lt'][ids]=new['lt']
  cov=C-.35**2*ev[:,-1,None,None]*direction[:,:,None]*direction[:,None,:];ch=torch.linalg.cholesky(cov.cpu()+torch.eye(3)*1e-10).to(D);new['ls']=ch.diagonal(dim1=-2,dim2=-1).log();new['off']=torch.stack((ch[:,1,0],ch[:,2,0],ch[:,2,1]),1);self.p['ls'][ids]=new['ls'];self.p['off'][ids]=new['off'];new['opacity']=torch.logit(1-(1-new['opacity'].sigmoid()).sqrt(),eps=1e-5);self.p['opacity'][ids]=new['opacity']
  for k in KEYS:
   self.p[k]=torch.cat((self.p[k],new[k]));self.m1[k][ids]=0;self.m2[k][ids]=0;self.counter[k][ids]=0;self.m1[k]=torch.cat((self.m1[k],torch.zeros_like(new[k])));self.m2[k]=torch.cat((self.m2[k],torch.zeros_like(new[k])));self.counter[k]=torch.cat((self.counter[k],torch.zeros(n,device=D,dtype=torch.int32)))
  self.static=torch.cat((self.static,self.static[ids]));self.levels=torch.cat((self.levels,self.levels[ids]));self.N=len(self.levels);self.init_scores();return n

def initial(out,rig):
 z=np.load(BASE/'mvs_full_init.npz',allow_pickle=False);rng=np.random.default_rng(13057);stat=np.flatnonzero(z['init_static']);dyn=np.flatnonzero(~z['init_static']);choices=[];times=[]
 # Existing independent seed contains static points only at midpoint. Instead of broad static lifetimes,
 # construct time-distributed subsets of those spatial seeds so *every* initial sigma is 0.035 clip.
 for t in np.linspace(0,1,13):
  ids=rng.choice(stat,min(40000,len(stat)),replace=False);choices.append(ids);times.append(np.full((len(ids),1),t,np.float32))
 choices.append(dyn);times.append(z['init_mt'][dyn]);ids=np.concatenate(choices);tm=np.concatenate(times).astype(np.float32);per=rng.permutation(len(ids));ids=ids[per];tm=tm[per];n=len(ids);beta=np.zeros((n,48,3),np.float32);beta[:,0]=(z['init_color'][ids]-.5)/.282094791773878
 p=dict(mu=z['init_mu'][ids].copy(),mt=tm,vel=np.zeros((n,3),np.float32),ls=z['init_ls'][ids].copy(),off=z['init_off'][ids].copy(),lt=np.full((n,1),np.log(.035),np.float32),opacity=np.full((n,1),math.log(.3/.7),np.float32),beta=beta);assert np.max(np.abs(np.exp(p['lt'])-.035))<1e-7
 # All temporal parameters are trainable. Static seed provenance is not a frozen parameter group.
 path=out/'initial_model.npz';atomic_npz(path,**compact_np(p,np.zeros(n,dtype=bool),np.zeros(n,dtype=np.uint8)));c=rig.c.cpu().numpy();nearest=np.sqrt(((p['mu'][:,None]-c[None])**2).sum(2).min(1));S=float(np.quantile(nearest,.001));return path,{'initial_points':n,'static_spatial_seed_instances':int(n-len(dyn)),'dynamic_seed_points':int(len(dyn)),'sigma_clip':.035,'sigma_frames':.035*299,'nearest_camera_quantile':S,'static_frozen':0}

@torch.no_grad()
def prune_camera(st,rig,S):
 t=st.p['mt'].flatten();sig=st.p['lt'].exp().flatten();span=math.sqrt(-2*math.log(.05))*sig;lo=(t-span).clamp(0,1);hi=(t+span).clamp(0,1);ok=(t+span>=0)&(t-span<=1)&(torch.ceil(lo*299)<=torch.floor(hi*299));near=torch.full_like(t,1e8);v=st.p['vel'];a=st.p['mu'];vv=(v*v).sum(1).clamp_min(1e-12)
 for cam in rig.c:
  opt=(-(a-cam)*v).sum(1)/vv;opt=torch.maximum(lo-t,torch.minimum(hi-t,opt));dist=(a-cam+v*opt[:,None]).norm(dim=1);near=torch.minimum(near,dist)
 travel=(hi-lo)*v.norm(dim=1);remove=(~ok)|(near<.5*S)|((travel>1.5*S)&(near<1.25*S));removed=int(remove.sum());
 if removed:st.mask(~remove)
 return removed

def obs(rig,rng,n):
 seen=set();out=[]
 while len(out)<n:
  c=int(rng.integers(20));t=int(rng.integers(300));k=(c,t)
  if k in seen or k in rig.valset:continue
  seen.add(k);out.append(k)
 return out

def gain_value(g):return g-g.mean(0,keepdim=True)
def full_grid():return torch.tensor([[[-1.,-1.],[1.,-1.]],[[-1.,1.],[1.,1.]]],device=D)

def image(st,rig,c,t,keys,propose=False):
 tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),full_grid());assert len(ids)>0;lv=st.levels[ids];rows=48 if propose else st.rows();p=st.local(ids,rows,keys)
 if propose:lv=(lv+1).clamp(max=5)
 im,draw=render(p,lv,rig.c[c],rig.R[c],tm,float(rig.f[c]));tar=torch.as_tensor(np.array(rig.images[c][t]),device=D,dtype=torch.float32)/255.;return ids,p,im,tar,draw

@torch.no_grad()
def check_loss(st,rig,group,gain):
 vals=[]
 for c,t in group:
  _,_,im,tar,_=image(st,rig,c,t,());vals.append(float(s.paper_loss(im*gain[c].exp(),tar)))
 return float(np.mean(vals))

def probe(st,rig,gains,step,test_counts):
 # Disjoint 8/2/2 full observation sets. Proposed coefficients start exactly at zero.
 seq=obs(rig,np.random.default_rng(13191+step),12);Wset,Rset,Vset=seq[:8],seq[8:10],seq[10:];assert len(set(seq))==12 and not set(seq)&rig.valset;N=st.N;sumg=torch.zeros((N,48,3),device=D);energy=torch.zeros(N,device=D);cross=torch.zeros(N,device=D);vis=torch.zeros(N,device=D);gain=gain_value(gains).detach();Bv=torch.as_tensor(B,device=D);idx=torch.arange(48,device=D)[None,:]
 for c,t in Wset:
  ids,p,im,tar,draw=image(st,rig,c,t,('beta',),True);lv=st.levels[ids];lo=Bv[lv];hi=Bv[(lv+1).clamp(max=5)];mask=(idx>=lo[:,None])&(idx<hi[:,None]);assert not bool((p['beta'].detach()[mask]!=0).any());loss=s.paper_loss(im*gain[c].exp(),tar);gg=torch.autograd.grad(loss,p['beta'])[0].detach();gg=gg*mask[...,None]*draw[:,None,None];e=gg.square().sum((1,2));cross.index_add_(0,ids,2*(sumg[ids]*gg).sum((1,2)));sumg.index_add_(0,ids,gg);energy.index_add_(0,ids,e);vis.index_add_(0,ids,(draw&(lv<5)).float())
 rho=(cross/((vis-1).clamp_min(1)*energy).clamp_min(1e-30)).clamp(-1,1);norm=sumg.square().sum((1,2)).sqrt();eligible=(vis>=2)&(rho>0)&(norm>1e-12)&torch.isfinite(norm)&torch.isfinite(rho);counts=[int((eligible&(st.levels==j-1)).sum()) for j in range(1,6)];good=[j for j in range(1,6) if counts[j-1]];event={'step':step,'eligible':counts,'probe':8,'proposal_check':2,'audit':2,'accepted':False,'audit_run':False}
 if not good:return event
 j=min(good,key=lambda k:(test_counts[k],-k));test_counts[j]+=1;ids=torch.where(eligible&(st.levels==j-1))[0];lo,hi=B[j-1],B[j];delta=-.05*rho[ids].sqrt()[:,None,None]*sumg[ids,lo:hi]/norm[ids,None,None];del sumg,energy,cross,vis
 old=st.p['beta'][ids,lo:hi].clone();assert not bool((old!=0).any());r0=check_loss(st,rig,Rset,gain);event.update(band=j,points=len(ids),proposal_before=r0)
 with torch.no_grad():st.p['beta'][ids,lo:hi]=delta;st.levels[ids]=j
 try:
  r1=check_loss(st,rig,Rset,gain);event['proposal_after']=r1
  if r1<r0*(1-1e-4):
   event['audit_run']=True
   with torch.no_grad():st.p['beta'][ids,lo:hi]=old;st.levels[ids]=j-1
   v0=check_loss(st,rig,Vset,gain)
   with torch.no_grad():st.p['beta'][ids,lo:hi]=delta;st.levels[ids]=j
   v1=check_loss(st,rig,Vset,gain);event.update(audit_before=v0,audit_after=v1,accepted=bool(v1<v0*(1-1e-4)))
 finally:
  if not event['accepted']:
   with torch.no_grad():st.p['beta'][ids,lo:hi]=old;st.levels[ids]=j-1
   assert torch.equal(st.p['beta'][ids,lo:hi],old) and bool((st.levels[ids]==j-1).all())
  else:
   with torch.no_grad():st.m1['beta'][ids,lo:hi]=0;st.m2['beta'][ids,lo:hi]=0
 return event

@torch.no_grad()
def validate13(st,rig,gain):
 g=gain_value(gain).detach();raw=[];corr=[]
 for c,t in rig.val:
  _,_,im,tar,_=image(st,rig,c,t,());raw.append(float((im.clamp(0,1)-tar).square().mean()));corr.append(float(((im*g[c].exp()).clamp(0,1)-tar).square().mean()))
 def ps(x):return float(np.mean(-10*np.log10(np.maximum(x,1e-12))))
 return ps(raw),ps(corr)


def final_prune(st,rig,gain,step):
 # Independent multi-view residual score: weighted absolute RGB residual across 8 training observations.
 # Probe color gradients with constant and residual pixel weights; exact T*alpha for accepted rays.
 # Keep separate from FastGS implementation; validate candidate prune using gain-free train views.
 rng=np.random.default_rng(137013+step);weight=torch.zeros(st.N,device=D);error=torch.zeros_like(weight);g=gain_value(gain).detach();rows=st.rows()
 for c,t in obs(rig,rng,8):
  tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),full_grid());local=st.local(ids,rows,());P=project(local,st.levels[ids],rig.c[c],rig.R[c],tm,float(rig.f[c])).detach().requires_grad_();draw=torch.zeros(len(P),device=D,dtype=torch.bool);im=NativeRaster.apply(P,draw,H,W);tar=torch.as_tensor(np.array(rig.images[c][t]),device=D,dtype=torch.float32)/255.;residual=(im.detach()*g[c].exp()-tar).abs();d1=torch.autograd.grad(im.sum(),P,retain_graph=True)[0];d2=torch.autograd.grad((im*residual).sum(),P)[0];weight.index_add_(0,ids,d1[:,7:10].mean(1));error.index_add_(0,ids,d2[:,7:10].mean(1))
 with torch.no_grad():
  valid=weight>1e-8;avg=torch.where(valid,error/weight.clamp_min(1e-8),torch.zeros_like(error));scale=torch.quantile(avg[valid],.99).clamp_min(1e-6) if bool(valid.any()) else torch.ones((),device=D);bad=valid&(avg/scale>.9);low=st.p['opacity'].sigmoid().flatten()<.1
  # Reversible trial on opacity only; restoration is exact when not accepted.
  gain_free=gain.detach();base,_=validate13(st,rig,gain_free);entries=[];selected=None
  for name,kill in [('low_or_high_residual',low|bad),('low_opacity',low)]:
   if int(kill.sum())==0:continue
   old=st.p['opacity'][kill].clone();st.p['opacity'][kill]=-30.;ps,_=validate13(st,rig,gain_free);st.p['opacity'][kill]=old;assert torch.equal(st.p['opacity'][kill],old);trial={'kind':name,'points':int(kill.sum()),'train_raw_psnr':ps,'drop_db':base-ps};entries.append(trial)
   if ps>=base-.20 and int((~kill).sum())>1000:selected=(name,kill);break
  n=0
  if selected is not None:n=int(selected[1].sum());st.mask(~selected[1])
  return {'step':step,'type':'final_prune','baseline_train_psnr':base,'trials':entries,'selected':None if selected is None else selected[0],'removed':n,'normalized_residual_p99':float(scale)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--name',default='stage13_paper_fresh');p.add_argument('--steps',type=int,default=7000);p.add_argument('--batch',type=int,default=4);p.add_argument('--pilot',action='store_true');p.add_argument('--resume',default='');a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(1304);assert torch.cuda.is_available() and torch.version.hip
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False);rig=Rig();rig.val=rig.val+rig.probe_val
 if a.resume:
  prev=Path(a.resume).resolve().parent;res=json.loads((prev/'summary.json').read_text(encoding='utf-8'));info=res['init'];st=Fresh(a);st.time_score=torch.zeros_like(st.gradscore);assert st.start==res['completed_steps'];gain=torch.tensor(np.load(prev/'gain_local.npz',allow_pickle=False)['gain'],device=D,requires_grad=True);gopt=torch.optim.Adam([gain],lr=.001);tc=[0]*6
  for ev in res['events']:
   if ev.get('type')=='band_probe' and 'band' in ev:tc[ev['band']]+=1
  best=res['best']['train_raw_psnr'];shutil.copy2(prev/'best_4dgs.npz',out/'best_4dgs.npz');elapsed0=res['elapsed_seconds'];res.pop('stop_reason',None);res['status']='running';res['resume_history']=res.get('resume_history',[])+[{'step':st.start,'reason':'reserved-memory guard; resume full Gaussian Adam state; reset camera gain Adam moments only'}];res['args']={'name':a.name,'steps':a.steps,'batch':a.batch,'pilot':a.pilot,'resume':True}
  if (prev/'gain_adam.npz').exists():
   with np.load(prev/'gain_adam.npz',allow_pickle=False) as gz:
    gopt.state[gain]={'step':torch.tensor(float(gz['step'])),'exp_avg':torch.as_tensor(gz['exp_avg'],device=D),'exp_avg_sq':torch.as_tensor(gz['exp_avg_sq'],device=D)}
   res['resume_history'][-1]['reason']='resume full Gaussian and camera gain Adam state'
 else:
  init,info=initial(out,rig);s5.SOURCE=init;st=Fresh(a);st.init_scores();gain=torch.zeros((20,3),device=D,requires_grad=True);gopt=torch.optim.Adam([gain],lr=.001);tc=[0]*6;res={'method':'fresh independent MVS seed + temporally compact all-trainable 4DGS; native HIP full-image differentiable splat; sequential verified 8/2/2 prefix activation; camera gains training only; paper-inspired schedule, independent topology heuristics','args':vars(a),'init':info,'raster_test':selftest(),'events':[],'curves':[],'status':'running'};best=-1;elapsed0=0.
 atomic_json(out/'summary.json',res);print('PREFLIGHT_OR_RESUME',res.get('resume_history',res['raster_test']),flush=True);lr={'mu':.00015,'mt':.00004,'vel':.00020,'ls':.00045,'off':.00012,'lt':.0008,'opacity':.003,'beta':.006};tick=time.perf_counter();dur=[];losses=[];stage=st.start
 for step in range(st.start+1,a.steps+1):
  tt=time.perf_counter();rows=st.rows();recs=[];mm=[];dg=torch.zeros_like(gain);rng=np.random.default_rng(13337+step*31);observations=obs(rig,rng,a.batch)
  for c,t in observations:
   ids,local,im,tar,draw=image(st,rig,c,t,KEYS);g=gain_value(gain);pred=im*g[c].exp();loss=s.paper_loss(pred,tar)+1e-6*local['vel'].square().mean();gr=torch.autograd.grad(loss/a.batch,[local[k] for k in KEYS]+[gain],allow_unused=True);gg={k:x.detach() if x is not None else torch.zeros_like(local[k]) for k,x in zip(KEYS,gr[:-1])};dg+=gr[-1].detach();recs.append((ids,gg,draw));mm.append(float((pred.detach()-tar).square().mean()))
  if recs:
   st.record13(recs);fac=max(.08,1-step/a.steps*.92);st.update([(i,g) for i,g,d in recs],rows,{k:v*(fac if k=='mu' else max(.35,fac)) for k,v in lr.items()},step,KEYS)
   if 500<=step<=3500:
    with torch.no_grad():
     drawn=torch.unique(torch.cat([i[d] for i,g,d in recs]));st.p['opacity'][drawn]=torch.logit((st.p['opacity'][drawn].sigmoid()*.998).clamp(.00034,.9997))
   gopt.param_groups[0]['lr']=.001*(.1**(step/a.steps));gain.grad=dg;gopt.step()
   with torch.no_grad():gain.sub_(gain.mean(0,keepdim=True));gain.clamp_(-.25,.25);gain.sub_(gain.mean(0,keepdim=True))
  if not a.pilot and 500<=step<=3500 and step%100==0:
   pre=st.N;removed=prune_camera(st,rig,info['nearest_camera_quantile']);added=st.split_joint(4500);res['events'].append({'step':step,'type':'topology','before':pre,'invalid_pruned':removed,'split':added,'after':st.N});print('TOPOLOGY',res['events'][-1],flush=True)
  elif not a.pilot and step>3500 and step%100==0:
   removed=prune_camera(st,rig,info['nearest_camera_quantile']);res['events'].append({'step':step,'type':'geometry_guard','pruned':removed})
  if (not a.pilot and 570<=step<=3210 and (step-570)%80==0) or (a.pilot and step==5):
   event=probe(st,rig,gain,step,tc);res['events'].append({'type':'band_probe',**event});print('PROBE',event,flush=True)
  if not a.pilot and step in (4200,4900,5600,6300):
   pr=final_prune(st,rig,gain,step);res['events'].append(pr);print('PRUNE',pr,flush=True)
  del recs,local,im,tar,pred,loss,gr,gg,ids,draw,dg
  if step%100==0 or torch.cuda.memory_reserved()>20*1024**3:torch.cuda.empty_cache()
  torch.cuda.synchronize();dur.append(time.perf_counter()-tt);losses.append(float(np.mean(mm)));stage=step
  if step%20==0 or step<=5 or step==a.steps:
   strows=torch.as_tensor(B,device=D)[st.levels].float();res['progress']={'step':step,'points':st.N,'mean_total_sh_rows':float(strows.mean()),'non_dc_share':float((strows-1).mean()/47),'recent_mse':float(np.mean(losses[-20:])),'median_step_seconds':float(np.median(dur[-20:])),'elapsed_seconds':elapsed0+time.perf_counter()-tick,'remaining_seconds_est':float(np.median(dur[-20:]))*(a.steps-step),'gpu_reserved_bytes':torch.cuda.memory_reserved(),'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gain_mean_abs':float(gain.mean(0).abs().max()),'gain_max_abs':float(gain.abs().max()),'temporal_sigma_frames_p50':float(st.p['lt'].exp().median())*299};atomic_json(out/'summary.json',res);print('STEP',res['progress'],flush=True)
  guard=torch.cuda.memory_allocated()>28*1024**3 or torch.cuda.mem_get_info()[0]<8*1024**3
  if step%250==0 or step==a.steps or guard:
   q,qg=validate13(st,rig,gain);entry={'step':step,'train_raw_psnr':q,'train_gain_psnr':qg,'points':st.N,'levels':torch.bincount(st.levels,minlength=6).cpu().tolist()};res['curves'].append(entry);print('VAL',entry,flush=True)
   # Select only by gain-free train validation; final holdout no camera gain.
   if q>best:best=q;st.save_model(out/'best_4dgs.npz');res['best']=entry
   st.save_resume(out/'resume_state.npz',step);atomic_npz(out/'gain_local.npz',gain=gain.detach().cpu().numpy());gs=gopt.state[gain];atomic_npz(out/'gain_adam.npz',step=gs['step'].cpu().numpy(),exp_avg=gs['exp_avg'].cpu().numpy(),exp_avg_sq=gs['exp_avg_sq'].cpu().numpy());atomic_json(out/'summary.json',res)
  if guard:res['stop_reason']='GPU live allocation or free memory guard';break
 res['completed_steps']=stage;res['elapsed_seconds']=elapsed0+time.perf_counter()-tick;res['status']='finished';atomic_json(out/'summary.json',res);print('COMPLETE',res.get('best'),flush=True)
if __name__=='__main__':main()
