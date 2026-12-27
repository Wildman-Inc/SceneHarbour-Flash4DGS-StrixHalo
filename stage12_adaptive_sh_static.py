"""Stage 12: adaptive per-Gaussian SH-prefix rate/distortion and planar static merge/refit.
Independent training; official checkpoint and cam00 are not loaded in this process.
"""
import argparse,math,time,json,numpy as np,torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
import stage4_train as s, stage5_train as s5
from stage5_train import S5,sample
from stage4_train import ROOT,Rig,D,H,W,KEYS,BANDS,atomic_json,atomic_npz,cov_factor
from stage9_compact import native,speed,row_for
from stage11_ray_compaction import ExactBlend,audit
from reconstruct import harmonic
B=np.array(BANDS,dtype=np.int32)

def compact_np(p,static,levels):
 lv=np.asarray(levels,dtype=np.uint8);off=np.r_[0,np.cumsum(B[lv])].astype(np.int32);co=np.empty((int(off[-1]),3),dtype=np.float32)
 for level,rows in enumerate(B):
  ids=np.flatnonzero(lv==level)
  if len(ids):co[off[ids,None]+np.arange(rows)]=p['beta'][ids,:rows]
 out={k:p[k] for k in KEYS if k!='beta'};out.update(static=static,levels=lv,offsets=off,coefficients=co,format='independent-4dgs-cps-v1');return out

def get_arrays(st):return {k:v.detach().cpu().numpy().copy() for k,v in st.p.items()},st.static.cpu().numpy().copy(),st.levels.cpu().numpy().copy()

@torch.no_grad()
def planar_prior(st):
 # Local point-centre PCA, not ground-truth normals. Weak one-sided flattening only on confidently planar groups.
 stid=torch.where(st.static)[0].cpu().numpy();xyz=st.p['mu'][stid].cpu().numpy();tree=cKDTree(xyz);dist,j=tree.query(xyz,k=12,workers=4);off=xyz[j]-xyz[j].mean(1,keepdims=True);cov=np.einsum('nki,nkj->nij',off,off)/12;e,v=np.linalg.eigh(cov);ok=(e[:,0]<.18*np.maximum(e[:,1],1e-12))&(e[:,1]>.08*e[:,2])&(dist[:,-1]<.10)&(dist[:,1]>1e-6)
 n=v[:,:,0];L=cov_factor(st.p)[stid];nn=torch.as_tensor(n,device=D,dtype=torch.float32);sig=torch.linalg.vector_norm(torch.bmm(nn[:,None,:],L).squeeze(1),dim=-1).cpu().numpy();target=np.maximum(.0008,np.minimum(sig,np.sqrt(np.maximum(e[:,1],0))*.55));normals=torch.zeros((st.N,3),device=D);tar=torch.ones(st.N,device=D);valid=torch.zeros(st.N,device=D,dtype=torch.bool);normals[stid]=nn;tar[stid]=torch.as_tensor(target,device=D,dtype=torch.float32);valid[stid]=torch.as_tensor(ok,device=D);st.normals=normals;st.target_sigma=tar;st.plane=valid
 return {'static':len(stid),'planar':int(ok.sum()),'normal_sigma_p50':float(np.median(sig[ok])) if ok.any() else None,'target_sigma_p50':float(np.median(target[ok])) if ok.any() else None}

def sample_band_errors(st,rig,salt):
 # Compute true prefix residual on sampled rays, using exact derivative of constant-color DC as T*alpha.
 # Sampling every 4th native pixel covers most of frame; grid geometry remains at native resolution.
 g=s.grid(0,0,960,1344)[::4,::4];rng=np.random.default_rng(94123+salt);err=torch.zeros((st.N,6),device=D);activity=torch.zeros(st.N,device=D);weights=torch.zeros(st.N,device=D)
 for c in range(20):
  for group in range(2):
   t=int(rng.integers(group*150,(group+1)*150))
   while (c,t) in rig.valset:t=int(rng.integers(group*150,(group+1)*150))
   tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),g)
   with torch.no_grad():
    marg=(-.5*((tm-st.p['mt'])/st.p['lt'].exp()).square()).exp().flatten();activity.add_(((marg>=.05)&(marg*st.p['opacity'].sigmoid().flatten()>1/255)).float())
   if len(ids)==0:continue
   local=st.local(ids,1,());local['beta']=torch.zeros((len(ids),1,3),device=D,requires_grad=True)
   im=s.render_local(local,torch.zeros_like(st.levels[ids]),rig.c[c],rig.R[c],tm,float(rig.f[c]),g)
   if not im.requires_grad:continue
   grad=torch.autograd.grad(im.sum(),local['beta'])[0];w=grad[:,0,:].mean(1).clamp_min(0)/.2820947918
   with torch.no_grad():
    weights.index_add_(0,ids,w);p=st.p;phase=2*math.pi*(tm-p['mt'][ids]);Y=harmonic(F.normalize(p['mu'][ids]-rig.c[c],dim=-1));phi=torch.cat((Y,Y*phase.cos(),Y*(phase*2).cos()),-1)
    v=phi[:,:,None]*p['beta'][ids];prefix=torch.stack([v[:,:r].sum(1) for r in B],1);lv=st.levels[ids];full=prefix[torch.arange(len(ids),device=D),lv];diff=((.5+prefix).clamp_min(0)-(.5+full).clamp_min(0)[:,None]).square().mean(2);err.index_add_(0,ids,diff*w[:,None])
  if (c+1)%5==0:print('SH_RAY_CAMERAS',c+1,'/20',flush=True)
 return err.cpu().numpy().astype(np.float64),activity.cpu().numpy().astype(np.float64),weights.cpu().numpy()

def rate_options(errors,activity,old):
 allowed=np.arange(6)[None,:]<=old[:,None];cost=activity[:,None]*B[None,:];base=float(np.sum(activity*B[old]));assert base>0
 # Exclude unobserved points from aggressive band cut; score is sampled, not an absolute image-error guarantee.
 found=[];seen=set()
 for lam in np.geomspace(1e-10,1e2,60):
  objective=np.where(allowed,errors+lam*cost,np.inf);lv=objective.argmin(axis=1);lv[activity<=0]=old[activity<=0];rate=float(np.sum(activity*B[lv])/base)
  if rate<.999:
   found.append((rate,lv.astype(np.int64),float(lam)))
 opts=[]
 for target in (.55,.70,.82,.92,.97):
  if not found:break
  rr,lv,lam=min(found,key=lambda q:abs(q[0]-target));key=round(rr,5)
  if key not in seen:opts.append((rr,lv,lam));seen.add(key)
 return opts

@torch.no_grad()
def discard_inactive(st):
 size=torch.as_tensor(B,device=D)[st.levels];mask=torch.arange(48,device=D)[None,:]>=size[:,None];st.p['beta'][mask]=0;st.m1['beta'][mask]=0;st.m2['beta'][mask]=0

def select_bands(st,rig,step,drop):
 old=st.levels.cpu().numpy().copy();baseline,_=s.validate(st,rig);errs,act,weights=sample_band_errors(st,rig,step);entries=[];selected=None
 for rate,lv,lam in rate_options(errs,act,old):
  st.levels=torch.as_tensor(lv,device=D,dtype=torch.long);ps,_=s.validate(st,rig);en={'step':step,'rate_ratio':rate,'lambda':lam,'psnr':ps,'drop_db':baseline-ps,'avg_rows':float(B[lv].mean()),'levels':np.bincount(lv,minlength=6).tolist()};entries.append(en);print('SH_TRIAL',en,flush=True)
  if ps>=baseline-drop and (selected is None or rate<selected[0]):selected=(rate,lv,en)
 st.levels=torch.as_tensor(old if selected is None else selected[1],device=D,dtype=torch.long);discard_inactive(st)
 return {'step':step,'baseline_psnr':baseline,'ray_samples':40,'sample_pixels':240*336,'observed_fraction':float((weights>0).mean()),'trials':entries,'chosen':None if selected is None else selected[2]}

@torch.no_grad()
def merge_candidates(st):
 p,static,lv=get_arrays(st);ids=np.flatnonzero(static);xyz=p['mu'][ids];tree=cKDTree(xyz);dist,idx=tree.query(xyz,k=5,workers=4);L=cov_factor(st.p)[ids].cpu().numpy();C=L@L.transpose(0,2,1);e,V=np.linalg.eigh(C);norm=V[:,:,0];a=1/(1+np.exp(-p['opacity'].reshape(-1)[ids]));dc=p['beta'][ids,0]*.28209479
 i=np.repeat(np.arange(len(ids)),4);j=idx[:,1:].ravel();d=dist[:,1:].ravel();keep=i<j;i,j,d=i[keep],j[keep],d[keep]
 rel=d/np.sqrt(np.maximum(np.minimum(e[i,-1],e[j,-1]),1e-12));normal=np.abs(np.sum(norm[i]*norm[j],axis=1));rgb=np.linalg.norm(dc[i]-dc[j],axis=1);ratio=np.sqrt(e[i,-1]/np.maximum(e[j,-1],1e-12));ok=(rel<.75)&(rgb<.18)&(normal>.80)&(ratio>.50)&(ratio<2.)&(a[i]<.85)&(a[j]<.85)
 i,j,rel,rgb,normal=i[ok],j[ok],rel[ok],rgb[ok],normal[ok];rank=rel+2*rgb+.4*(1-normal);order=np.argsort(rank,kind='stable');used=np.zeros(len(ids),bool);pairs=[]
 for k in order:
  x,y=int(i[k]),int(j[k]);
  if not used[x] and not used[y]:pairs.append((x,y));used[x]=used[y]=True
 return p,static,lv,ids,C,e,a,np.asarray(pairs,dtype=np.int64).reshape(-1,2)

def merge_data(c,cap):
 p,static,lv,ids,C,e,alph,pairs=c;p={k:v.copy() for k,v in p.items()};lv=lv.copy();pp=pairs[:cap];x,y=pp.T;ix,iy=ids[x],ids[y];delta=p['mu'][ix]-p['mu'][iy]
 # Match first/second moments using integrated optical-depth mass in approx tangent area.
 area=np.sqrt(np.maximum(e[:,1]*e[:,2],1e-20));tau=-np.log1p(-np.minimum(alph,.999));m1=tau[x]*area[x];m2=tau[y]*area[y];w=m1/np.maximum(m1+m2,1e-12);u=1-w
 cov=w[:,None,None]*C[x]+u[:,None,None]*C[y]+(w*u)[:,None,None]*delta[:,:,None]*delta[:,None,:];ch=np.linalg.cholesky(cov+np.eye(3,dtype=np.float32)*1e-10);ee=np.linalg.eigvalsh(cov);aa=np.sqrt(np.maximum(ee[:,1]*ee[:,2],1e-20));opacity=np.clip(-np.expm1(-(m1+m2)/aa),.00034,.98)
 p['mu'][ix]=w[:,None]*p['mu'][ix]+u[:,None]*p['mu'][iy];p['ls'][ix]=np.log(np.diagonal(ch,axis1=1,axis2=2));p['off'][ix]=np.stack([ch[:,1,0],ch[:,2,0],ch[:,2,1]],1);p['opacity'][ix]=np.log(opacity/(1-opacity))[:,None];p['beta'][ix]=w[:,None,None]*p['beta'][ix]+u[:,None,None]*p['beta'][iy];lv[ix]=np.maximum(lv[ix],lv[iy]);keep=np.ones(len(lv),bool);keep[iy]=False
 return compact_np({k:v[keep] for k,v in p.items()},static[keep],lv[keep])

def select_merge(st,rig,out,a,step):
 base,_=s.validate(st,rig);c=merge_candidates(st);available=len(c[-1]);entries=[];best=None
 for n in sorted(set(min(available,k) for k in (4000,10000,20000,35000))):
  if n<=0:continue
  data=merge_data(c,n);path=out/f'merge_trial_{n}.npz';atomic_npz(path,**data);s5.SOURCE=path;temp=S5(a);ps,_=s.validate(temp,rig);en={'step':step,'merged':n,'points':temp.N,'psnr':ps,'drop_db':base-ps,'avg_rows':float(B[data['levels']].mean())};entries.append(en);print('MERGE_TRIAL',en,flush=True)
  if ps>=base-.30 and (best is None or n>best[0]):best=(n,path,en)
  del temp;torch.cuda.empty_cache()
 if best is None:return st,{'step':step,'available_pairs':available,'trials':entries,'selected':None}
 s5.SOURCE=best[1];st2=S5(a);return st2,{'step':step,'available_pairs':available,'trials':entries,'selected':best[2]}

def patch12(st,rig,sm,rows,weight,reg):
 c,t,y,x,p=sm;tm=t/299.;g=s.grid(y,x,p,p);tar=rig.target(c,t,y,x,p);ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),g)
 if not len(ids):return None,0.
 local=st.local(ids,rows,KEYS);lv=st.levels[ids];im=s.render_local(local,lv,rig.c[c],rig.R[c],tm,float(rig.f[c]),g);mse=(im-tar).square().mean();L=s.paper_loss(im,tar)+.15*mse+1e-5*local['vel'].square().mean()
 # Group penalty proportional to band width; encourages low-value tails to zero without shrinking DC.
 sh=local['beta'];bands=torch.as_tensor(B,device=D)[lv]
 for lo,hi in zip(B[:-1],B[1:]):
  if lo>=rows:break
  active=bands>=hi
  if bool(active.any()):L=L+reg*(hi-lo)/48*torch.sqrt(sh[active,lo:min(hi,rows)].square().mean((1,2))+1e-9).mean()
 plane=st.plane[ids]
 if bool(plane.any()):
  fac=cov_factor({k:local[k][plane] for k in ('ls','off')});n=st.normals[ids[plane]];sig=torch.linalg.vector_norm(torch.bmm(n[:,None,:],fac).squeeze(1),dim=-1);ratio=(sig/st.target_sigma[ids[plane]]).clamp_min(1.);L=L+.0006*ratio.log().square().mean()
 grads=torch.autograd.grad(L*weight,[local[k] for k in KEYS],allow_unused=True);rec=(ids,{k:v.detach() if v is not None else torch.zeros_like(local[k]) for k,v in zip(KEYS,grads)});return rec,float(mse.detach())

def main():
 p=argparse.ArgumentParser();p.add_argument('--name',default='stage12_adaptive_sh_static');p.add_argument('--source',default='stage6_finetune_2k');p.add_argument('--steps',type=int,default=1600);p.add_argument('--patch',type=int,default=512);p.add_argument('--batch',type=int,default=4);a=p.parse_args();a.resume='';torch.set_num_threads(4);s.Blend=ExactBlend
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False);rig=Rig();rig.val=rig.val+rig.probe_val;s5.SOURCE=ROOT/'outputs'/a.source/'best_4dgs.npz';st=S5(a);row=row_for(rig);base,_=s.validate(st,rig);timing=speed(dict(np.load(s5.SOURCE,allow_pickle=False)),row);res={'method':'independent rate distortion on sampled DC-ray gradients, SH prefix selection + weak static neighborhood PCA penalty + moment-merged overlapping static pairs; no cam00 or official weights','args':vars(a),'base_psnr':base,'base_timing':timing,'gradient_audit':audit(),'events':[],'curves':[],'checked_candidates':[],'status':'running'};atomic_json(out/'summary.json',res);print('BASELINE',base,timing,flush=True)
 # Start with adaptive selection; reselect after actual training to protect functional bands.
 res['events'].append({'type':'band_select',**select_bands(st,rig,0,.25)});res['events'].append({'type':'plane',**planar_prior(st)});atomic_json(out/'summary.json',res)
 lr={'mu':.00006,'mt':.00010,'vel':.00008,'ls':.00015,'off':.00005,'lt':.00012,'opacity':.0011,'beta':.002};best_quality=(-1,None);best_fast=(-1,None);tick=time.perf_counter();dur=[];loss=[]
 for step in range(1,a.steps+1):
  tt=time.perf_counter()
  if step in (301,801,1301):
   event=select_bands(st,rig,step,.15);res['events'].append({'type':'band_select',**event});atomic_json(out/'summary.json',res)
  if step==501:
   # Merge only compatible static neighbors, choose by train PSNR; preserve model if all fail.
   st,event=select_merge(st,rig,out,a,step);res['events'].append({'type':'merge',**event});res['events'].append({'type':'plane',**planar_prior(st)});atomic_json(out/'summary.json',res)
  patch=768 if step%2==0 else a.patch;recs=[];mm=[];rows=st.rows()
  for sm in sample(rig,91000+step,a.batch,patch):
   rec,m=patch12(st,rig,sm,rows,1/a.batch,.0012)
   if rec is not None:recs.append(rec);mm.append(m)
  if recs:
   fac=max(.4,1-.6*step/a.steps);st.update(recs,rows,{k:v*fac for k,v in lr.items()},step,KEYS)
  torch.cuda.synchronize();dur.append(time.perf_counter()-tt);loss.append(float(np.mean(mm)) if mm else 1.)
  if step%20==0 or step<=3:
   res['progress']={'step':step,'N':st.N,'mean_rows':float(torch.as_tensor(B,device=D)[st.levels].float().mean()),'recent_mse':float(np.mean(loss[-20:])),'median_step_seconds':float(np.median(dur[-20:])),'remaining_seconds_est':float(np.median(dur[-20:]))*(a.steps-step),'elapsed_seconds':time.perf_counter()-tick,'gpu_reserved_bytes':torch.cuda.memory_reserved()};atomic_json(out/'summary.json',res);print('STEP',res['progress'],flush=True)
  if step%100==0 or step==a.steps:
   ps,mse=s.validate(st,rig);entry={'step':step,'train_psnr':ps,'mse':mse,'points':st.N,'levels':torch.bincount(st.levels,minlength=6).cpu().tolist()};res['curves'].append(entry);print('VAL',entry,flush=True)
   # Measure speed only at predetermined checkpoints; no repeated test-view selection.
   if step%200==0 or step==a.steps:
    candidate=out/f'candidate_{step}.npz';st.save_model(candidate);tm=speed(dict(np.load(candidate,allow_pickle=False)),row);en={**entry,'timing':tm};res['checked_candidates'].append(en);print('CHECK',en,flush=True)
    if ps>best_quality[0]:best_quality=(ps,step);st.save_model(out/'best_quality.npz');res['best_quality']=en
    if ps>=base-.05 and tm['gpu_stream_fps']>best_fast[0]:best_fast=(tm['gpu_stream_fps'],step);st.save_model(out/'best_speed.npz');res['best_speed']=en
   atomic_json(out/'summary.json',res)
  if step%200==0 or step==a.steps:st.save_resume(out/'resume_state.npz',step)
  if torch.cuda.memory_reserved()>24*1024**3:res['stop_reason']='GPU reserve above 24 GiB';break
 res['completed_steps']=step;res['elapsed_seconds']=time.perf_counter()-tick;res['quality_gate']=bool(best_quality[0]>=base+.05);res['speed_gate']=bool(best_fast[0]>=timing['gpu_stream_fps']*1.04);res['status']='finished';atomic_json(out/'summary.json',res);print('COMPLETE',res['quality_gate'],res['speed_gate'],flush=True)
if __name__=='__main__':main()
