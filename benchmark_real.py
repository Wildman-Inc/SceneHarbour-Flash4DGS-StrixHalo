import ctypes as ct, json, numpy as np
from packed_rdna import *
from benchmark_rdna import load_model
from reconstruct import Model,pixel_grid
class Actual(Packed):
 def __init__(self,*args,micro=False,**kwargs):
  super().__init__(*args,**kwargs)
  if micro:
   d=ct.CDLL(str(ROOT/args[-1]));fn=d.rdna_compose_micro;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
   self.comp=lambda *args:fn(*args[:-2],1,args[-1])
@torch.no_grad()
def main():
 import sys
 path=ROOT/'outputs'/sys.argv[1]/'verified_4dgs.npz';m=load_model(path)
 dataset=sys.argv[2] if len(sys.argv)>2 else 'sear_steak_pilot'
 z=np.load(ROOT/'research_data_neu3d'/dataset/'views.npz')
 ids=np.flatnonzero(~z['train']);c=torch.tensor(z['camera'][ids[0]],device='cuda');r=torch.tensor(z['rot'][ids[0]],device='cuda');f=float(z['focal'][ids[0]])
 G=torch.cat([m.mu,m.mt,m.vel,(-m.lt.clamp(-4,1.)).exp(),m.opacity.sigmoid(),m.cov().reshape(-1,9)],-1).contiguous()
 zz=np.load(path);coeff=torch.tensor(zz['coefficients'],device='cuda').contiguous();off=torch.tensor(zz['offsets'],device='cuda').contiguous()
 out=[]
 for h,w in [(112,112),(1014,1014)]:
  refs=Actual(G,coeff,off,h,w,'rdna_inference_v5.dll');refs.cam=c;refs.R=r;refs.focal=f
  times=[float(z['time'][i]) for i in ids[::2]]
  base=[refs.render(t,32).clone() for t in times]
  row={'resolution':[w,h],'N':len(G),'reference':benchmark(refs,32,10),'variants':{}}
  if h==112:
   grd=torch.tensor(pixel_grid(h),device='cuda');e=[]
   for t,b in zip(times,base):e.append(float((m.render(c,r,t,grd,f)-b).abs().max()))
   row['native_vs_torch_max_delta']=max(e)
  for tag in ('v8','1em6','1em5','5em5'):
   dll='rdna_inference_v8.dll' if tag=='v8' else 'rdna_alpha_'+tag+'.dll'
   a=Actual(G,coeff,off,h,w,dll,micro=True);a.cam=c;a.R=r;a.focal=f
   de=[];rm=[]
   for t,b in zip(times,base):
    q=a.render(t,32);d=(q-b).abs();de.append(float(d.max()));rm.append(float(d.square().mean().sqrt()))
   v=benchmark(a,32,10);v.update(max_delta=max(de),max_rmse=max(rm),quality_pass=max(de)<.5/255 and max(rm)<1e-4);row['variants'][tag]=v
  print('ACTUAL',json.dumps(row),flush=True);out.append(row)
  (ROOT/'outputs'/sys.argv[1]/'native_benchmark.json').write_text(json.dumps(out,indent=2))
main()
