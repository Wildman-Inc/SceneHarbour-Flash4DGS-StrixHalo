"""Camera-coherent angular SH cache: exact-ish FP32 parity and separate cache-build costs."""
import argparse,ctypes as ct,time,json,math,numpy as np,torch
from stage9_compact import native,row_for,reduce_timing
from stage4_train import ROOT,Rig,D,W,H,atomic_json
from stage4_evaluate import holdout_camera,DATA
from official_cps_exact import Indexed,profile
from official_cps_benchmark import measure

class Cached(Indexed):
 def __init__(self,G,C,O,row,bins=128):
  self._cache_ready=False
  super().__init__(G,C,O,row,bins=bins,mode=-1)
  self.cache=torch.empty((len(G),9),device=D,dtype=torch.float32)
  self.cache_dll=ct.CDLL(str(ROOT/'rdna_official_cps_cached.dll'));P=ct.c_void_p;I=ct.c_int;F=ct.c_float
  self.prep=self.cache_dll.rdna_prepare_sh_cache;self.prep.argtypes=[P,P,P,P,I,P,P];self.prep.restype=I
  f=self.cache_dll.rdna_project_cached;f.argtypes=[P,P,P,P,P,F,F,I,I,I,P,P,P];f.restype=I
  self.project=lambda g,c,o,cam,r,t,fo,n,h,proj,depth,st:f(self.selected.data_ptr(),g,self.cache.data_ptr(),cam,r,t,fo,n,h,self.w,proj,depth,st)
  self._cache_ready=True;self.cache_pos=None;self.camera_row=row
  t0=time.perf_counter();self.rebuild();torch.cuda.synchronize();self.cache_setup_ms=(time.perf_counter()-t0)*1000
 def rebuild(self):
  pos=tuple(self.camera_row['position'])
  if self.cache_pos==pos:return
  p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream
  err=self.prep(p(self.G),p(self.C),p(self.O),p(self.cam),len(self.G),p(self.cache),st)
  if err:raise RuntimeError(f'HIP SH cache error {err}')
  self.cache_pos=pos
 def set_camera(self,row):
  super().set_camera(row);self.camera_row=row
  if self._cache_ready:self.rebuild()

def camera(rig,i):
 R=rig.R[i].cpu().numpy().copy();R[1]*=-1
 return {'position':rig.c[i].cpu().numpy().tolist(),'rotation':R.T.tolist(),'width':W,'height':H,'fx':float(rig.f[i])*H/2,'fy':float(rig.f[i])*H/2}

def compare(base,opt,ts):
 de=[];rm=[]
 for t in ts:
  a=base.render(float(t),16).clone();b=opt.render(float(t),16);d=(a-b).abs();de.append(float(d.max()));rm.append(float(d.square().mean().sqrt()))
 return {'frames':len(ts),'max_delta':max(de),'max_rmse':max(rm),'quality_pass':max(de)<.5/255 and max(rm)<1e-4}

def changing_view(base,opt,rows):
 out={};ts=np.arange(0,300,5)/299.
 parity=[]
 for t in ts[:10]:
  row=rows[len(parity)%len(rows)];base.set_camera(row);opt.set_camera(row)
  parity.append(compare(base,opt,[t]))
 for k,r in [('baseline',base),('cached_rebuild_every_frame',opt)]:
  times=[];gput=[];e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True)
  for rep in range(3):
   for i,t in enumerate(ts):
    tic=time.perf_counter_ns();e0.record();r.set_camera(rows[i%len(rows)]);r.render(float(t),16);e1.record();e1.synchronize()
    if i>=5:times.append((time.perf_counter_ns()-tic)*1e-6);gput.append(e0.elapsed_time(e1))
  out[k]={'frames':len(times),'gpu_fps':1000/float(np.mean(gput)),'e2e_fps':1000/float(np.mean(times)),'gpu_p95_ms':float(np.percentile(gput,95))}
 out['parity']={'frames':len(parity),'max_delta':max(v['max_delta'] for v in parity),'max_rmse':max(v['max_rmse'] for v in parity),'quality_pass':all(v['quality_pass'] for v in parity)}
 return out

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--name',default='stage10_camera_cache');p.add_argument('--models',nargs='+',default=['stage7_time_split_3k','stage8_coverage_2500']);a=p.parse_args()
 torch.set_num_threads(4);out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False);rig=Rig();row=row_for(rig);rows=[camera(rig,i) for i in range(3)]
 results={}
 for name in a.models:
  data=dict(np.load(ROOT/'outputs'/name/'best_4dgs.npz',allow_pickle=False));G,C,O=native(data)
  base=Indexed(G,C,O,row,bins=128);opt=Cached(G,C,O,row,bins=128)
  gate=compare(base,opt,np.arange(300)/299.);print('TRAIN_PARITY',name,gate,flush=True)
  res={'train_parity':gate,'cache_setup_ms':opt.cache_setup_ms,'cache_bytes':opt.cache.numel()*opt.cache.element_size()}
  if gate['quality_pass']:
   b=measure(base,16,4);q=measure(opt,16,4)
   res.update(train_baseline=reduce_timing(b),train_cached=reduce_timing(q),train_gpu_gain=q['gpu_stream_fps']/b['gpu_stream_fps']-1)
   res['baseline_profile_ms_median']=profile(base,np.arange(0,300,10)/299.)
   res['cached_profile_ms_median']=profile(opt,np.arange(0,300,10)/299.)
   res['changing_view']=changing_view(base,opt,rows)
   # No model change; verify heldout parity and speed only if train-side gain >=2%.
   if res['train_gpu_gain']>=.02:
    cam=holdout_camera();base.set_camera(cam);opt.set_camera(cam)
    hold=compare(base,opt,np.arange(300)/299.);res['holdout_parity']=hold
    if hold['quality_pass']:
     b=measure(base,16,4);q=measure(opt,16,4)
     gt=np.load(DATA/'official_flash4dgs/sear_steak/cam00_rgb_1352x1014.npy',mmap_mode='r');errors=[]
     for i in range(300):
      im=opt.render(i/299.,16).clamp(0,1);g=torch.as_tensor(np.array(gt[i]),device=D,dtype=torch.float32)/255.;errors.append(float((im-g).square().mean()))
     res.update(holdout_baseline=reduce_timing(b),holdout_cached=reduce_timing(q),holdout_cached_psnr_db=float(np.mean(-10*np.log10(np.maximum(errors,1e-12)))),holdout_cached_gpu_p95_ms=float(np.percentile(q['gpu_stream_ms_per_frame'],95)),holdout_cached_e2e_p95_ms=float(np.percentile(q['e2e_ms_per_frame'],95)),holdout_gpu_gain=q['gpu_stream_fps']/b['gpu_stream_fps']-1)
  results[name]=res;atomic_json(out/'summary.json',results);print('RESULT',name,res,flush=True)
  del base,opt,G,C,O,data;torch.cuda.empty_cache()
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
