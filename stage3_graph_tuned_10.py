"""Whole-frame graph cache for predetermined timestamps, fixed pose and immutable model.
Interactive unseen time/pose must use dynamic path; graph cache invalidated on geometry or camera change."""
from stage3_graph_10 import *
class Whole(Persistent):
 def __init__(self,*args,mode=4,**kw):
  super().__init__(*args,**kw)
  d=ct.CDLL(str(ROOT/args[-1]));fn=d.rdna_compose_micro
  fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
  self.comp=lambda *args:fn(*args[:-2],mode,args[-1])
  self.whole={};self.use_whole=False;self.pose_guard=None
 def launch_head(self,t,tile=32):
  p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream
  self._check(self.project(p(self.G),p(self.C),p(self.O),p(self.cam),p(self.R),float(t),self.focal,self.n,self.h,p(self.proj),p(self.depth),st))
  self._check(self.count(p(self.proj),self.n,self.h,self.w,tile,p(self.counts),st))
  torch.cumsum(self.counts,dim=0,out=self.cum)
 def fingerprint(self):
  return (self.focal,tuple((q.data_ptr(),q._version,tuple(q.shape)) for q in (self.G,self.C,self.O,self.cam,self.R)))
 def capture_whole(self,ts):
  self.pose_guard=self.fingerprint()
  tic=time.perf_counter()
  for t in ts:
   t=float(t)
   if t in self.whole:continue
   n=self.pre_count(t)
   self.launch_tail(n);torch.cuda.synchronize()
   g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g):
    self.launch_head(t);self.launch_tail(n)
   self.whole[t]=(g,n)
  torch.cuda.synchronize();return time.perf_counter()-tic
 def render(self,t,tile=32):
  t=float(t)
  if self.use_whole and self.pose_guard!=self.fingerprint():
   self.use_whole=False;self.graph_enabled=False;self.whole.clear();self.graphs.clear()
   return Native.render(self,t,tile)
  if self.use_whole and t in self.whole and tile==32:
   g,n=self.whole[t];self.pairs=n;g.replay();return self.out
  return super().render(t,tile)
@torch.no_grad()
def main():
 path=ROOT/'outputs/stage3_pruned_14336_cost6/verified_4dgs.npz';m=load_model(path);zz=np.load(path)
 z=np.load(ROOT/'research_data_neu3d/sear_steak_full/views.npz');ids=np.flatnonzero(~z['train']);ts=z['time'][ids][::2];center=[.38+.24*i/10 for i in range(10)]
 C=torch.tensor(z['camera'][ids[0]],device='cuda');R=torch.tensor(z['rot'][ids[0]],device='cuda');F=float(z['focal'][ids[0]])
 G=torch.cat([m.mu,m.mt,m.vel,(-m.lt.clamp(-4,1.)).exp(),m.opacity.sigmoid(),m.cov().reshape(-1,9)],-1).contiguous();coeff=torch.tensor(zz['coefficients'],device='cuda').contiguous();off=torch.tensor(zz['offsets'],device='cuda').contiguous()
 n=1014;ref=Native(G,coeff,off,n,n,'rdna_inference_v5.dll');ref.cam=C;ref.R=R;ref.focal=F
 base=[ref.render(float(t),32).clone() for t in ts]
 times=list(ts)+center
 out={}
 for mode in (4,1):
  p=Whole(G,coeff,off,n,n,'rdna_alpha_1em4.dll',micro=True,mode=mode);p.cam=C;p.R=R;p.focal=F;p.reserve([p.pre_count(t) for t in times])
  for state in ('dynamic','tail_graph','whole_frame_graph'):
   try:
    row={}
    if state=='tail_graph':row['setup_seconds']=p.capture(times);p.graph_enabled=True
    if state=='whole_frame_graph':row['setup_seconds']=p.capture_whole(times);p.use_whole=True
    row['central']=bench(p,center);row['full']=bench(p,ts)
    errs=[];rms=[]
    for t,b in zip(ts,base):
     d=(p.render(float(t),32)-b).abs();errs.append(float(d.max()));rms.append(float(d.square().mean().sqrt()))
    row.update(max_delta=max(errs),max_rmse=max(rms),quality_pass=max(errs)<.5/255 and max(rms)<1e-4,tail_graph_count=len(p.graphs),whole_graph_count=len(p.whole))
   except Exception as e:
    row={'error':str(e)}
   out[f'mode{mode}:{state}']=row;print(mode,state,json.dumps(row),flush=True)
   (ROOT/'rocm_upgrade_10_2/stage3_graph_tuned_10.json').write_text(json.dumps(out,indent=2))
  del p;torch.cuda.synchronize()
if __name__=='__main__':main()
