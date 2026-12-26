"""RDNA3.5 optimization sweep using unchanged official-size 16x16 tile support."""
from official_cps_benchmark import *
class Tuned(Native):
 def __init__(self,G,C,O,row,mode=-1,dll='rdna_official_cps_opt.dll'):
  super().__init__(G,C,O,dll=dll,mode=-1);self.set_camera(row);self.mode=mode
  self.cum=torch.empty_like(self.counts);self.ranges=torch.empty(((H+15)//16)*((W+15)//16)+1,device='cuda',dtype=torch.int64)
  if mode>=0:
   fn=self.dll.rdna_compose_micro16;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
   self.comp=lambda *args:fn(*args[:-2],self.mode,args[-1])
 def render(self,t,tile=16,profile=False):
  assert tile==16;p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream;N=self.n;h=self.h;w=self.w
  events=[]
  def run(label,fn):
   if not profile:return fn()
   b=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);b.record();r=fn();e.record();events.append((label,b,e));return r
  def check(e):
   if e:raise RuntimeError(f'HIP error {e}')
  run('project',lambda:check(self.project(p(self.G),p(self.C),p(self.O),p(self.cam),p(self.R),t,self.focal,N,h,p(self.proj),p(self.depth),st)))
  run('tile_count',lambda:check(self.count(p(self.proj),N,h,w,tile,p(self.counts),st)))
  counts=self.counts[:N];cum=self.cum[:N];run('scan',lambda:torch.cumsum(counts,dim=0,out=cum));tic=time.perf_counter();n=int(cum[-1].item());wait=(time.perf_counter()-tic)*1000;self.pairs=n;assert n<=32_000_000
  if self.capacity<max(n,1):
   self.capacity=2**(max(n,1)-1).bit_length();self.keys=torch.empty(self.capacity,device='cuda',dtype=torch.int64);self.sorted=torch.empty_like(self.keys)
  if n:
   run('emit',lambda:check(self.pack(p(self.proj),N,h,w,tile,p(self.cum),p(self.keys),st)))
   size=self.query(p(self.keys),p(self.sorted),n);assert size>0
   if self.scratchcap<size:self.scratchcap=size;self.scratch=torch.empty(size,device='cuda',dtype=torch.uint8)
   run('sort',lambda:check(self.sort(p(self.scratch),size,p(self.keys),p(self.sorted),n,st)))
  run('compose',lambda:check(self.comp(p(self.proj),p(self.sorted),n,p(self.ranges),h,w,p(self.out),tile,st)))
  if profile:
   torch.cuda.synchronize();self.last_profile={k:b.elapsed_time(e) for k,b,e in events};self.last_profile['host_count_readback_wait_ms']=wait
  return self.out
@torch.no_grad()
def tune(scene):
 base,G,C,O,row=setup(scene,'rdna_official_cps_v2.dll',-1);ts=np.arange(0,300,10)/299.;refs=[base.render(float(t),16).clone() for t in ts];torch.cuda.synchronize()
 result=[]
 for mode in [-1,0,1,2,3,4,5]:
  r=Tuned(G,C,O,row,mode=mode)
  de=[];rm=[]
  for t,b in zip(ts,refs):
   im=r.render(float(t),16);d=(im-b).abs();de.append(float(d.max()));rm.append(float(d.square().mean().sqrt()))
  timing=[]
  for k in range(3):
   t0=time.perf_counter()
   for t in ts:r.render(float(t),16)
   torch.cuda.synchronize();timing.append((time.perf_counter()-t0)*1000/len(ts))
  prof=[]
  for t in ts:r.render(float(t),16,profile=True);prof.append(r.last_profile)
  row0={'mode':mode,'e2e_batch_ms':timing,'e2e_batch_fps':float(1000/np.median(timing)),'max_delta':max(de),'max_rmse':max(rm),'quality_pass':max(de)<.5/255 and max(rm)<1e-4,'stage_ms_median':{k:float(np.median([p[k] for p in prof])) for k in prof[0]}}
  print('TUNE',scene,row0,flush=True);result.append(row0)
 refprof=Tuned(G,C,O,row,mode=-1,dll='rdna_official_cps_v2.dll');profiles=[]
 for t in ts:refprof.render(float(t),16,profile=True);profiles.append(refprof.last_profile)
 baseline={k:float(np.median([p[k] for p in profiles])) for k in profiles[0]}
 best=max([x for x in result if x['quality_pass']],key=lambda x:x['e2e_batch_fps'])
 out={'scene':scene,'parity_reference':'rdna_official_cps_v2 baseline tile16','sample_frames':list(range(0,300,10)),'baseline_stage_ms_median':baseline,'variants':result,'selected':best}
 (ROOT/'outputs'/f'official_cps_{scene}'/'tune_micro16.json').write_text(json.dumps(out,indent=2));print('SELECTED',json.dumps(out['selected']),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',choices=['coffee_martini','sear_steak']);p.add_argument('--full',action='store_true');a=p.parse_args()
 if not a.full:tune(a.scene);return
 z=json.loads((ROOT/'outputs'/f'official_cps_{a.scene}'/'tune_micro16.json').read_text());mode=z['selected']['mode']
 base,G,C,O,row=setup(a.scene,'rdna_official_cps_v2.dll',-1)
 r=Tuned(G,C,O,row,mode=mode)
 timing=measure(r,16);q=quality(a.scene,r,16)
 errs=[];rms=[]
 for i in range(300):
  b=base.render(i/299.,16).clone();im=r.render(i/299.,16);d=(im-b).abs();errs.append(float(d.max()));rms.append(float(d.square().mean().sqrt()))
 gate={'max_delta':max(errs),'max_rmse':max(rms),'quality_pass':max(errs)<.5/255 and max(rms)<1e-4,'frames':300}
 result={'scene':a.scene,'mode':mode,'resolution':[W,H],'timing':timing,'quality':q,'parity':gate,'baseline_stage_ms_median':z['baseline_stage_ms_median'],'optimized_stage_ms_median':z['selected']['stage_ms_median']}
 (ROOT/'outputs'/f'official_cps_{a.scene}'/'optimized_micro16.json').write_text(json.dumps(result,indent=2));print('FINAL',a.scene,{'mode':mode,'e2e_fps':timing['e2e_fps'],'gpu_stream_fps':timing['gpu_stream_fps'],'mean_psnr_db':q['mean_psnr_db'],'parity':gate},flush=True)
if __name__=='__main__':main()
