"""ROCm 10.2 HIP Graph replay test on the fixed Stage3 model (NC data local only)."""
from pathlib import Path
import ctypes as ct, json, time, numpy as np, torch
from stage3_evaluate import Native,load_model,ROOT
class Persistent(Native):
 def __init__(self,*args,**kw):
  super().__init__(*args,**kw);self.cum=torch.empty_like(self.counts);self.ranges=torch.empty(((self.h+31)//32)*((self.w+31)//32)+1,device='cuda',dtype=torch.int64);self.cache={}
  self.graphs={};self.graph_enabled=False;self.capture_enabled=False;self.capacity=0
 def _check(self,e):
  if e:raise RuntimeError(f'HIP error {e}')
 def pre_count(self,t,tile=32):
  p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream
  self._check(self.project(p(self.G),p(self.C),p(self.O),p(self.cam),p(self.R),float(t),self.focal,self.n,self.h,p(self.proj),p(self.depth),st))
  self._check(self.count(p(self.proj),self.n,self.h,self.w,tile,p(self.counts),st))
  torch.cumsum(self.counts,dim=0,out=self.cum)
  return int(self.cum[-1].item())
 def reserve(self,counts):
  self.capacity=2**(max(max(counts),1)-1).bit_length()
  self.keys=torch.empty(self.capacity,device='cuda',dtype=torch.int64);self.sorted=torch.empty_like(self.keys)
  self.cache={n:self.query(self.keys.data_ptr(),self.sorted.data_ptr(),n) for n in set(counts) if n}
  self.scratchcap=max(self.cache.values(),default=1);self.scratch=torch.empty(self.scratchcap,device='cuda',dtype=torch.uint8)
 def launch_tail(self,n,tile=32):
  p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream
  if n:
   self._check(self.pack(p(self.proj),self.n,self.h,self.w,tile,p(self.cum),p(self.keys),st))
   self._check(self.sort(p(self.scratch),self.cache[n],p(self.keys),p(self.sorted),n,st))
  self._check(self.comp(p(self.proj),p(self.sorted),n,p(self.ranges),self.h,self.w,p(self.out),tile,st))
 def render(self,t,tile=32):
  n=self.pre_count(t,tile);self.pairs=n
  if n>self.capacity:raise RuntimeError('pair count beyond benchmark capacity; fallback required')
  if n and n not in self.cache:
   size=self.query(self.keys.data_ptr(),self.sorted.data_ptr(),n)
   if size>self.scratchcap:raise RuntimeError('scratch capacity exceeded; fallback required')
   self.cache[n]=size
  if self.graph_enabled and n in self.graphs:self.graphs[n].replay()
  else:self.launch_tail(n,tile)
  return self.out
 def capture(self,ts):
  tic=time.perf_counter()
  for t in ts:
   n=self.pre_count(t)
   if n in self.graphs:continue
   self.launch_tail(n);torch.cuda.synchronize()
   g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g):self.launch_tail(n)
   self.graphs[n]=g
  torch.cuda.synchronize();return time.perf_counter()-tic
def bench(r,times,count=3):
 for t in times:r.render(float(t),32)
 torch.cuda.synchronize()
 ms=[]
 for i in range(count):
  t0=time.perf_counter()
  for t in times:r.render(float(t),32)
  torch.cuda.synchronize();ms.append((time.perf_counter()-t0)*1000/len(times))
 return dict(fps=1000/float(np.median(ms)),batches_ms=ms)
@torch.no_grad()
def main():
 name='stage3_pruned_14336_cost6';path=ROOT/'outputs'/name/'verified_4dgs.npz';m=load_model(path);zz=np.load(path)
 z=np.load(ROOT/'research_data_neu3d/sear_steak_full/views.npz');ids=np.flatnonzero(~z['train'])
 C=torch.tensor(z['camera'][ids[0]],device='cuda');R=torch.tensor(z['rot'][ids[0]],device='cuda');F=float(z['focal'][ids[0]]);ts=z['time'][ids][::2]
 center=[.38+.24*i/10 for i in range(10)]
 G=torch.cat([m.mu,m.mt,m.vel,(-m.lt.clamp(-4,1.)).exp(),m.opacity.sigmoid(),m.cov().reshape(-1,9)],-1).contiguous();coeff=torch.tensor(zz['coefficients'],device='cuda').contiguous();off=torch.tensor(zz['offsets'],device='cuda').contiguous()
 n=1014;dll='rdna_alpha_1em4.dll'
 def make(cls,dl=dll,micro=True):
  r=cls(G,coeff,off,n,n,dl,micro=micro);r.cam=C;r.R=R;r.focal=F;return r
 base=make(Native,'rdna_inference_v5.dll',False)
 orig=make(Native);p=make(Persistent)
 times=list(ts)+center
 counts=[p.pre_count(t) for t in times];p.reserve(counts)
 def parity(r):
  maxs=[];rm=[]
  for t in ts:
   a=base.render(float(t),32);b=r.render(float(t),32);d=(a-b).abs();maxs.append(float(d.max()));rm.append(float(d.square().mean().sqrt()))
  return {'max_delta':max(maxs),'max_rmse':max(rm),'quality_pass':max(maxs)<.5/255 and max(rm)<1e-4}
 res={'rocm_package':'10.2.0','torch':torch.__version__,'hip':torch.version.hip,'points':len(G),'resolution':[n,n],'pair_range':[min(counts),max(counts)],'results':{}}
 for mode,r in [('original',orig),('persistent_buffers',p)]:
  v={'central':bench(r,center),'full':bench(r,ts),**parity(r)};res['results'][mode]=v;print(mode,json.dumps(v),flush=True)
 try:
  setup=p.capture(times);p.graph_enabled=True
  v={'central':bench(p,center),'full':bench(p,ts),**parity(p),'capture_seconds':setup,'graph_count':len(p.graphs)}
  res['results']['hip_graph_replay']=v;print('graph',json.dumps(v),flush=True)
 except Exception as e:
  res['graph_error']=str(e);print('GRAPH REJECTED',e,flush=True)
 (ROOT/'rocm_upgrade_10_2'/'stage3_graph_10_results.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
