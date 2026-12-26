"""Local-only evaluation of Stage3 quality and native RDNA3.5 renderer. No data export."""
from packed_rdna import *
from benchmark_rdna import load_model
import argparse,ctypes as ct
class Native(Packed):
 def __init__(self,*args,micro=False):
  super().__init__(*args)
  if micro:
   d=ct.CDLL(str(ROOT/args[-1]));fn=d.rdna_compose_micro
   fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
   self.comp=lambda *args:fn(*args[:-2],1,args[-1])
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--quality-only',action='store_true');a=p.parse_args()
 path=ROOT/'outputs'/a.name/'verified_4dgs.npz';m=load_model(path);zz=np.load(path)
 data=ROOT/'research_data_neu3d'
 z=np.load(data/'sear_steak_full/views.npz');ids=np.flatnonzero(~z['train'])
 C=torch.tensor(z['camera'][ids[0]],device='cuda');R=torch.tensor(z['rot'][ids[0]],device='cuda');F=float(z['focal'][ids[0]]);ts=z['time'][ids]
 G=torch.cat([m.mu,m.mt,m.vel,(-m.lt.clamp(-4,1.)).exp(),m.opacity.sigmoid(),m.cov().reshape(-1,9)],-1).contiguous();coeff=torch.tensor(zz['coefficients'],device='cuda').contiguous();off=torch.tensor(zz['offsets'],device='cuda').contiguous()
 def build(res,dll,micro=False):
  r=Native(G,coeff,off,res,res,dll,micro=micro);r.cam=C;r.R=R;r.focal=F;return r
 res={}
 for n in [112,224]:
  targets=z['images'][ids] if n==112 else np.asarray(np.load(data/'sear_steak_stage3_224/images_rgb_uint8.npy',mmap_mode='r')[ids],dtype='f')/255.
  ref=build(n,'rdna_inference_v5.dll');errs=[]
  for i,t in enumerate(ts):errs.append(float((ref.render(float(t),32).clamp(0,1)-torch.tensor(targets[i],device='cuda')).square().mean()))
  res[str(n)]={'mean_PSNR_dB':float(np.mean(-10*np.log10(np.maximum(errs,1e-12)))),'mean_MSE':float(np.mean(errs))}
  print('quality',n,res[str(n)],flush=True)
 if not a.quality_only:
  n=1014;ref=build(n,'rdna_inference_v5.dll');base=[ref.render(float(t),32).clone() for t in ts[::2]]
  speed={'reference':benchmark(ref,32,10),'variants':{}}
  for tag in ('v8','1em6','1em5','5em5','1em4','3em4'):
   dll='rdna_inference_v8.dll' if tag=='v8' else 'rdna_alpha_'+tag+'.dll';r=build(n,dll,True)
   de=[];rm=[]
   for t,b in zip(ts[::2],base):
    x=r.render(float(t),32);d=(x-b).abs();de.append(float(d.max()));rm.append(float(d.square().mean().sqrt()))
   row=benchmark(r,32,10)
   full=[]
   for repeat in range(3):
    t0=time.perf_counter()
    for t in ts[::2]:r.render(float(t),32)
    torch.cuda.synchronize();full.append((time.perf_counter()-t0)*1000/len(ts[::2]))
   row['full_timeline_fps']=float(1000/np.median(full));row.update(max_delta=max(de),max_rmse=max(rm),quality_pass=max(de)<.5/255 and max(rm)<1e-4);speed['variants'][tag]=row
   print('benchmark',tag,row,flush=True)
  res['native1014']=speed
 res['nprims']=len(G)
 print('RESULT',a.name,json.dumps(res),flush=True)
 (path.parent/'stage3_eval.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
