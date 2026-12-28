"""Independent official-aligned Stage15 topology, dense-global Adam, exact coverage scoring."""
import ctypes as ct, math, numpy as np, torch
from stage4_train import ROOT,D,H,W,KEYS,cov_factor,BANDS
from stage13_paper_train import Fresh,obs
from stage13_native_raster import dll,ptr,chk,project
from stage15_loss import fast_loss

_adam=None;_metric=None
def adam_dll():
 global _adam
 if _adam is None:
  _adam=ct.CDLL(str(ROOT/'stage15_adam.dll'));f=_adam.stage15_dense_adam;f.argtypes=[ct.c_void_p]*8+[ct.c_int]*6+[ct.c_float]*2+[ct.c_void_p];f.restype=ct.c_int
 return _adam
def metric_dll():
 global _metric
 if _metric is None:
  _metric=ct.CDLL(str(ROOT/'stage15_raster_metric.dll'));f=_metric.stage15_metric_count;f.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*4;f.restype=ct.c_int
 return _metric

@torch.no_grad()
def dense_update(st,records,rows,lr,step,rest_step):
 ids=torch.cat([r[0] for r in records]);stream=torch.cuda.current_stream().cuda_stream
 for k in KEYS:
  a=torch.cat([r[1][k] for r in records]);g=torch.zeros((st.N,)+tuple(a.shape[1:]),device=D,dtype=torch.float32);g.index_add_(0,ids,a)
  assert torch.isfinite(g).all(),k
  p=st.p[k];assert p.is_contiguous() and st.m1[k].is_contiguous()
  dim=g[0].numel();stride=p[0].numel()
  rc=adam_dll().stage15_dense_adam(ptr(p),ptr(st.m1[k]),ptr(st.m2[k]),ptr(st.counter[k]),ptr(g),ptr(st.levels),ptr(st.p['ls']),ptr(st.p['lt']),st.N,dim,stride,KEYS.index(k),step,rest_step,lr[k],.00025,stream);chk(rc)

class OfficialAligned(Fresh):
 @torch.no_grad()
 def record_screen(self,recs):
  total=torch.zeros(self.N,device=D);seen=torch.zeros_like(total);time=torch.zeros_like(total)
  for ids,g,draw,screen in recs:
   total.index_add_(0,ids,screen*draw);seen.index_add_(0,ids,draw.float());time.index_add_(0,ids,g['mt'].flatten()*draw)
  hit=seen>0;self.gradscore.add_(torch.where(hit,total*len(recs)/seen.clamp_min(1),0));self.time_score.add_(torch.where(hit,time*len(recs)/seen.clamp_min(1),0));self.gradcnt.add_(hit)
 @torch.no_grad()
 def topology(self,extent,step):
  n=self.N;dev=self.levels.device
  # True NDC projected-center gradient threshold, per iteration seen-view normalization.
  g=self.gradscore/self.gradcnt.clamp_min(1);eligible=torch.where(g>=.0002)[0]
  if len(eligible):
   # Spatial marginal covariance eigen-radius is a coordinate-adapted proxy for SO(4) scale.
   L=cov_factor({k:v[eligible] for k,v in self.p.items()});v=self.p['vel'][eligible];sigma=self.p['lt'][eligible].exp();C=L@L.transpose(-1,-2)+(v*sigma)[:,:,None]*(v*sigma)[:,None,:]
   ext=torch.linalg.eigvalsh(C.cpu())[:,-1].clamp_min(0).sqrt().to(dev)
   clone=eligible[ext<=.01*extent];split=eligible[ext>.01*extent]
  else:clone=split=eligible
  # No silently imposed point cap; abort before pathological host/GPU allocation.
  predicted=n+len(clone)+len(split)
  if predicted>3_000_000 or predicted*1800>20*1024**3:
   raise RuntimeError(f'native representation safety limit: stock densification would allocate {predicted} pts')
  owner=torch.cat((clone,split.repeat(2)))
  if len(owner):
   child={k:p[owner].clone() for k,p in self.p.items()}
   if len(split):
    jj=len(clone);sid=split.repeat(2);gen=torch.Generator(device=dev).manual_seed(14015+step)
    dt=torch.randn((len(sid),1),device=dev,generator=gen)*self.p['lt'][sid].exp()
    L=cov_factor({k:v[sid] for k,v in self.p.items()})
    dx=(L@torch.randn((len(sid),3,1),device=dev,generator=gen)).squeeze(-1)+self.p['vel'][sid]*dt
    child['mu'][jj:]+=dx;child['mt'][jj:]+=dt
    child['ls'][jj:]-=math.log(1.6);child['off'][jj:]/=1.6;child['lt'][jj:]-=math.log(1.6)
   for k in KEYS:
    self.p[k]=torch.cat((self.p[k],child[k]),0);self.m1[k]=torch.cat((self.m1[k],torch.zeros_like(child[k])),0);self.m2[k]=torch.cat((self.m2[k],torch.zeros_like(child[k])),0);self.counter[k]=torch.cat((self.counter[k],torch.zeros(len(owner),device=dev,dtype=torch.int32)),0)
   self.static=torch.cat((self.static,self.static[owner]));self.levels=torch.cat((self.levels,self.levels[owner]));self.N=len(self.levels)
  # Split parents removed; clone parents and alpha of all children retained, no opacity redistribution.
  remove=self.p['opacity'].sigmoid().flatten()<.005;remove[split]=True
  if bool(remove.all()):raise RuntimeError('topology would empty model')
  keep=~remove;old_to_new=torch.full((n,),-1,device=dev,dtype=torch.long);original=keep[:n];newids=torch.cumsum(keep.long(),0)-1;old_to_new[original]=newids[:n][original]
  self.init_scores()
  if bool(remove.any()):self.mask(keep)
  event={'step':step,'type':'stock_clone_split_prune','before':n,'after':self.N,'eligible_screen_gradient':len(eligible),'clones':len(clone),'split_parents':len(split),'newborns':len(owner),'opacity_pruned':int(remove.sum())-len(split),'threshold':.0002,'extent':extent}
  return old_to_new,event
 @torch.no_grad()
 def prune_map(self,keep):
  n=self.N;old_to_new=torch.full((n,),-1,device=D,dtype=torch.long);old_to_new[keep]=torch.arange(int(keep.sum()),device=D);self.mask(keep);return old_to_new

def remap_records(recs,mapping):
 if mapping is None:return [(i,g) for i,g,*_ in recs]
 ret=[]
 for ids,g,*_ in recs:
  new=mapping[ids];keep=new>=0;ret.append((new[keep],{k:v[keep] for k,v in g.items()}))
 return ret

@torch.no_grad()
def coverage(local,levels,cam,R,t,fo,target):
 # Same independent raster support/order and transmittance as training; score counts actual used pixels.
 p=project(local,levels,cam,R,t,fo);n=len(p);stream=torch.cuda.current_stream().cuda_stream;d=dll()
 count=torch.empty(n,device=D,dtype=torch.int64);chk(d.rdna_pairs_count(ptr(p),n,H,W,16,ptr(count),stream));cum=count.cumsum(0);pairs=int(cum[-1]);assert pairs<=32_000_000 and n<=2**20
 keys=torch.empty(max(1,pairs),device=D,dtype=torch.int64);ordered=torch.empty_like(keys);ranges=torch.empty(((H+15)//16)*((W+15)//16)+1,device=D,dtype=torch.int64)
 if pairs:
  chk(d.rdna_emit_packed(ptr(p),n,H,W,16,ptr(cum),ptr(keys),stream));size=d.rdna_sort_workspace(ptr(keys),ptr(ordered),pairs);scratch=torch.empty(size,device=D,dtype=torch.uint8);chk(d.rdna_sort_packed(ptr(scratch),size,ptr(keys),ptr(ordered),pairs,stream))
 im=torch.empty((H,W,3),device=D);tr=torch.empty((H,W),device=D);last=torch.empty((H,W),device=D,dtype=torch.int32)
 chk(d.rdna_train_forward(ptr(p),ptr(ordered),pairs,ptr(ranges),H,W,ptr(im),ptr(tr),ptr(last),stream))
 e=(im-target).abs().mean(-1);metric=((e-e.min())/(e.max()-e.min()).clamp_min(1e-12)>.1).to(torch.uint8).contiguous();score=torch.zeros(n,device=D,dtype=torch.int32)
 chk(metric_dll().stage15_metric_count(ptr(p),ptr(ordered),ptr(ranges),H,W,ptr(last),ptr(metric),ptr(score),stream))
 return score,fast_loss(im,target)

@torch.no_grad()
def final_prune_stock(st,rig,step):
 score=torch.zeros(st.N,device=D);from stage13_paper_train import full_grid
 grid=full_grid()
 for c,t in obs(rig,np.random.default_rng(15155+step),10):
  tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),grid);p=st.local(ids,st.rows(),())
  target=torch.as_tensor(np.array(rig.images[c][t]),device=D,dtype=torch.float32)/255
  counts,photo=coverage(p,st.levels[ids],rig.c[c],rig.R[c],tm,float(rig.f[c]),target)
  score.index_add_(0,ids,counts.float()*photo)
 score=(score-score.min())/(score.max()-score.min()).clamp_min(1e-12)
 drop=(st.p['opacity'].sigmoid().flatten()<.1)|(score>.9)
 if bool(drop.all()):drop.zero_()
 keep=~drop;before=st.N;mapping=st.prune_map(keep)
 return mapping,{'step':step,'type':'fastgs_coverage_prune','before':before,'after':st.N,'removed':int(drop.sum()),'views':10,'high_error_threshold':.1,'score_threshold':.9,'opacity_threshold':.1}
