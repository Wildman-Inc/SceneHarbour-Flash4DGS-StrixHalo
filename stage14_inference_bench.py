"""Stage14 inference: pinned Apache-2.0 research design reference, FP32 parity.
Only original Wildman HIP code + independent algorithmic implementation.
Official numeric v1.0 data remain local (never pickle/checkpoint upload).
Run in SceneHarbour-Flash4DGS-Clean after building new DLL; outputs local.
"""
from official_cps_exact import *
import itertools,sys,os
from scipy.spatial.transform import Rotation,Slerp

class Stage14(Indexed):
 def __init__(self,G,C,O,row,bins=128,emit=0,compose=0,initial=1<<20):
  super().__init__(G,C,O,row,bins=bins,mode=-1)
  self.emit_mode=emit;self.compose_mode=compose;self.initial=initial;self.resizes=0
  self.d14=ct.CDLL(str(ROOT/os.environ.get('STAGE14_DLL','rdna_stage14_inference.dll')))
  self.counter=torch.zeros(1,device='cuda',dtype=torch.int64)
  P=ct.c_void_p;I=ct.c_int;F=ct.c_float;U=ct.c_ulonglong;S=ct.c_size_t
  self.stage14_emit=self.d14.rdna_stage14_emit
  self.stage14_emit.argtypes=[P,P,P,P,P,P,F,F,I,I,I,P,P,P,P,U,I,P];self.stage14_emit.restype=I
  self.stage14_clear=self.d14.rdna_stage14_clear_keys
  self.stage14_clear.argtypes=[P,U,P];self.stage14_clear.restype=I
  self.stage14_query=self.d14.rdna_stage14_sort_workspace
  self.stage14_query.argtypes=[P,P,S];self.stage14_query.restype=S
  self.stage14_sort=self.d14.rdna_stage14_sort
  self.stage14_sort.argtypes=[P,S,P,P,S,P];self.stage14_sort.restype=I
  self.stage14_compose=self.d14.rdna_stage14_compose
  self.stage14_compose.argtypes=[P,P,ct.c_longlong,P,I,I,P,I,P];self.stage14_compose.restype=I
  # Mode -1 keeps the proven deterministic prefix emission/sort, varies only blend.
  self.comp=lambda proj,keys,n,ranges,h,w,out,tile,st:self.stage14_compose(proj,keys,n,ranges,h,w,out,self.compose_mode,st)

 def _grow(self,n):
  assert 1<=n<=32_000_000,('pair count exceeds ceiling',n)
  self.capacity=(n+32767)//32768*32768 if self.emit_mode>=4 and n>=32768 else 2**(n-1).bit_length()
  self.keys=torch.empty(self.capacity,device='cuda',dtype=torch.int64);self.sorted=torch.empty_like(self.keys)
  size=self.stage14_query(self.keys.data_ptr(),self.sorted.data_ptr(),self.capacity)
  assert size>0;self.scratchcap=size;self.scratch=torch.empty(size,device='cuda',dtype=torch.uint8)
  self.resizes+=1

 def render(self,t,tile=16,profile=False):
  if self.emit_mode<0:return super().render(t,tile,profile=profile)
  assert tile==16
  i=min(self.num_bins-1,max(0,int(t*self.num_bins)));self.selected=self.bins[i] if 0<=t<=1 else self.all
  N=len(self.selected);self.n=N
  p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream;h=self.h;w=self.w
  def check(e):
   if e:raise RuntimeError(f'HIP error {e}')
  if not self.capacity:self._grow(self.initial)
  ev=[]
  def run(label,fn):
   if not profile:return fn()
   b=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);b.record();r=fn();e.record();ev.append((label,b,e));return r
  t0=time.perf_counter()
  padded=self.emit_mode>=4
  for tries in range(2):
   if padded:run('clear',lambda:check(self.stage14_clear(p(self.keys),self.capacity,st)))
   run('emit', lambda:check(self.stage14_emit(p(self.selected),p(self.G),p(self.C),p(self.O),p(self.cam),p(self.R),
               t,self.focal,N,h,w,p(self.proj),p(self.depth),p(self.counter),p(self.keys),self.capacity,self.emit_mode%4,st)))
   if padded:
    # Sentinel fill guarantees every sorted slot is initialized even on
    # overflow. Read back count only after composition; discard on overflow.
    cap=self.capacity
    run('sort',lambda:check(self.stage14_sort(p(self.scratch),self.scratchcap,p(self.keys),p(self.sorted),cap,st)))
    run('compose',lambda:check(self.stage14_compose(p(self.proj),p(self.sorted),cap,p(self.ranges),h,w,p(self.out),self.compose_mode,st)))
   n=int(self.counter.item())
   assert 0<=n<=32_000_000,('pair count exceeded guard',n)
   if n<=self.capacity:break
   self._grow(n if not padded else min(32_000_000,max(n,int(n*1.15))))
  else:raise RuntimeError('capacity recovery failed')
  wait=(time.perf_counter()-t0)*1000
  self.pairs=n
  if not padded:
   if n:
    run('sort',lambda:check(self.stage14_sort(p(self.scratch),self.scratchcap,p(self.keys),p(self.sorted),n,st)))
   run('compose',lambda:check(self.stage14_compose(p(self.proj),p(self.sorted),n,p(self.ranges),h,w,p(self.out),self.compose_mode,st)))
  if profile:
   torch.cuda.synchronize();self.last_profile={k:b.elapsed_time(e) for k,b,e in ev};self.last_profile['emit_wall_ms']=wait
  return self.out

def cfgname(config):
 return '%s_c%d'%('prefix' if config[0]<0 else 'wave%d'%config[0],config[1])

def setup14(scene):
 v,C,O=ckpt(scene);G=gaussian(v,'official');cams=camjson(scene);row=cams['cam00_0000']
 return G,C,O,row,cams

def make14(G,C,O,row,config,initial=1<<20):
 return Stage14(G,C,O,row,emit=config[0],compose=config[1],initial=initial)

def camera_pose(row):
 pos=torch.as_tensor(np.asarray(row['position'],np.float32),device='cuda')
 R=np.asarray(row['rotation'],np.float32).T.copy();R[1]*=-1
 return pos,torch.as_tensor(R,device='cuda'),float(2*row['fy']/row['height'])

def get_moving_poses(row,cams):
 # Smooth closed path within adjacent known camera baselines (not held-out GT).
 rows=[v for k,v in cams.items() if k.endswith('_0000')]
 assert len(rows)>=3
 others=[v for v in rows if v['img_name']!=row['img_name']]
 d=lambda v:np.linalg.norm(np.array(v['position'])-np.array(row['position']))
 others=sorted(others,key=d)[:2]
 points=np.asarray([row['position'],others[0]['position'],others[1]['position']],np.float64)
 rr=np.asarray([row['rotation'],others[0]['rotation'],others[1]['rotation']],np.float64)
 # loop from first neighbour to base and then second neighbour; Slerp uses rotations.
 sl=Slerp([0,.5,1],Rotation.from_matrix(rr[[1,0,2]]))
 from scipy.interpolate import PchipInterpolator
 tr=PchipInterpolator([0,.5,1],points[[1,0,2]],axis=0)
 poses=[]
 for i in range(300):
  u=.5+.42*np.sin(2*np.pi*i/299)
  p=dict(row);p['position']=tr(u).tolist();p['rotation']=sl([u]).as_matrix()[0].tolist()
  poses.append(camera_pose(p))
 return poses

def choose_pose(r,poses,i):
 if poses is not None:r.cam,r.R,r.focal=poses[i]

@torch.no_grad()
def parity_sample(base,test,frames,poses=None,check_all_keys=True,targets=None):
 maxdelta=0.;maxrmse=0.;key_mismatch=0;key_count_mismatch=0;maxdiffer=0
 pbase=[];pnew=[]
 for i in frames:
  choose_pose(base,poses,i);choose_pose(test,poses,i)
  b=base.render(i/299.).clone();bn=int(base.ranges[-1].item())
  x=test.render(i/299.);xn=int(test.ranges[-1].item())
  key_count_mismatch+=bn!=xn
  if check_all_keys and bn==xn:
   # Compare valid keys including IDs, not sentinels or allocation order.
   key_mismatch+=not bool(torch.equal(base.sorted[:bn],test.sorted[:xn]))
  d=(x-b).abs();de=float(d.max());rm=float(d.square().mean().sqrt())
  maxdelta=max(maxdelta,de);maxrmse=max(maxrmse,rm);maxdiffer+=de>0
  if targets is not None:
   target=torch.as_tensor(np.array(targets[i]),device='cuda',dtype=torch.float32)/255.
   pbase.append(-10*math.log10(max(float((b.clamp(0,1)-target).square().mean()),1e-12)))
   pnew.append(-10*math.log10(max(float((x.clamp(0,1)-target).square().mean()),1e-12)))
 out=dict(frames=len(frames),max_delta=maxdelta,max_rmse=maxrmse,differing_frames=maxdiffer,key_count_mismatch_frames=key_count_mismatch,key_mismatch_frames=key_mismatch,pass_gate=maxdelta<.5/255 and maxrmse<1e-4 and key_count_mismatch==0 and (not check_all_keys or key_mismatch==0))
 if targets is not None:out.update(baseline_mean_psnr_db=float(np.mean(pbase)),candidate_mean_psnr_db=float(np.mean(pnew)),psnr_delta_db=float(np.mean(pnew)-np.mean(pbase)))
 return out

@torch.no_grad()
def sample_measure(r,frames,poses=None,reps=2):
 # Synchronized full wall-clock frame incl dispatch, readback, completion;
 # excludes asset preparation, image decode/readback, display, camera upload.
 vals=[];pairs=[]
 for rep in range(reps):
  tic=time.perf_counter()
  j=0
  while time.perf_counter()-tic<.35:
   i=frames[j%len(frames)];choose_pose(r,poses,i);r.render(i/299.);torch.cuda.synchronize();j+=1
  for i in frames:
   choose_pose(r,poses,i);torch.cuda.synchronize();t=time.perf_counter_ns()
   r.render(i/299.);torch.cuda.synchronize();vals.append((time.perf_counter_ns()-t)*1e-6);pairs.append(r.pairs)
 return dict(e2e_fps=float(1000/np.mean(vals)),mean_ms=float(np.mean(vals)),p95_ms=float(np.percentile(vals,95)),median_pairs=float(np.median(pairs)))

@torch.no_grad()
def measure_pair_full(base,test,poses=None,reverse=False):
 # Interleave baseline and candidate per pass to reduce thermal/clock drift.
 names=['base','stage14'];rs={'base':base,'stage14':test}
 vals={n:{'plain':[],'event_wall':[],'gpu':[],'pairs':[]} for n in names}
 e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True)
 for event_mode in [False,True]:
  for rep in range(4):
   order=names[::-1] if (rep+int(reverse))%2 else names
   for name in order:
    r=rs[name];tic=time.perf_counter();j=0
    while time.perf_counter()-tic<1.:
     i=j%300;choose_pose(r,poses,i);r.render(i/299.);torch.cuda.synchronize();j+=1
    v=[];u=[];pp=[]
    for i in range(300):
     choose_pose(r,poses,i);torch.cuda.synchronize();t=time.perf_counter_ns()
     if event_mode:
      e0.record();r.render(i/299.);e1.record();e1.synchronize();wall=(time.perf_counter_ns()-t)*1e-6
     else:
      r.render(i/299.);torch.cuda.synchronize();wall=(time.perf_counter_ns()-t)*1e-6
     if i>=11:
      v.append(wall);pp.append(r.pairs)
      if event_mode:u.append(e0.elapsed_time(e1))
    vals[name]['event_wall' if event_mode else 'plain']+=v
    if event_mode:vals[name]['gpu']+=u
    else:vals[name]['pairs']+=pp
    print('INTERLEAVED FULL',name,rep+1,'event' if event_mode else 'plain','wall',1000/np.mean(v),'GPU',1000/np.mean(u) if event_mode else None,flush=True)
 out={}
 for name,x in vals.items():
  times=x['plain'];gpu=x['gpu'];event=x['event_wall'];pairs=x['pairs']
  out[name]=dict(passes=4,discard_first=11,frames_included=1156,e2e_fps=float(1000/np.mean(times)),gpu_stream_fps=float(1000/np.mean(gpu)),event_wall_fps=float(1000/np.mean(event)),e2e_mean_ms=float(np.mean(times)),gpu_stream_mean_ms=float(np.mean(gpu)),e2e_p95_ms=float(np.percentile(times,95)),gpu_stream_p95_ms=float(np.percentile(gpu,95)),median_pairs=float(np.median(pairs)))
 return out

@torch.no_grad()
def tie_test():
 # 257 identical depths (multiple wave32 reservations, partial final wave)
 # Bright, ordered noncommutative compositing; force overflow and retry.
 n=257;G=torch.zeros((n,18),device='cuda');G[:,2]=3.;G[:,3]=.5;G[:,7]=1.;G[:,8]=.025
 G[:,9]=.03;G[:,13]=.03;G[:,17]=.03
 g=torch.Generator(device='cuda');g.manual_seed(1414)
 C=torch.rand((n,3),generator=g,device='cuda')*2.-1.
 O=torch.arange(n+1,dtype=torch.int32,device='cuda')
 row={'position':[0,0,0],'rotation':[[1,0,0],[0,1,0],[0,0,1]],'width':W,'height':H,'fx':900.,'fy':900.}
 base=Indexed(G,C,O,row,bins=8)
 # Wide time support keeps all temporal bins populated.
 configs=[(0,0),(1,0),(2,0),(3,0),(1,2),(-1,2),(4,0),(5,2),(-1,5),(1,8)]
 results=[]
 for config in configs:
  test=Stage14(G,C,O,row,bins=8,emit=config[0],compose=config[1],initial=16)
  b=base.render(.5).clone();bn=int(base.ranges[-1].item())
  maxerr=0.;maxrms=0.
  for rep in range(3):
   x=test.render(.5);xn=int(test.ranges[-1].item())
   assert bn>0 and bn==xn and torch.equal(base.sorted[:bn],test.sorted[:xn]),(config,bn,xn)
   d=(x-b).abs();maxerr=max(maxerr,float(d.max()));maxrms=max(maxrms,float(d.square().mean().sqrt()))
   assert maxerr<.5/255 and maxrms<1e-4,(config,maxerr,maxrms)
  if config[0]>=0:assert test.resizes>=2,(config,test.resizes)
  results.append({'variant':cfgname(config),'valid_pairs':bn,'bit_exact_output':maxerr==0,'max_delta':maxerr,'max_rmse':maxrms,'all_depth_ties_key_exact':True,'capacity_resize_count':test.resizes})
 return results

@torch.no_grad()
def scene_benchmark(scene,quick=False):
 G,C,O,row,cams=setup14(scene)
 base=Indexed(G,C,O,row,bins=128)
 test=Stage14(G,C,O,row,bins=128,emit=0,compose=0)
 poses=get_moving_poses(row,cams)
 fixed=camera_pose(row)
 # Sweep emission independently, then use best emission with blend variants.
 # Reuse candidate's device buffers but reset capacity if switching from prefix.
 frames=list(range(0,300,10))
 results=[]
 baseline=sample_measure(base,frames)
 for emit in [-1,0,1,2,3,4,5,6,7]:
  test.emit_mode=emit;test.compose_mode=0;test.set_camera(row)
  base.set_camera(row)
  if emit==0 or emit>=4: # fresh capacity/workspace for padded path
   test.capacity=0;test.scratchcap=0
   test.initial=1<<20 if emit<4 else (620_000 if scene=='sear_steak' else 870_000)
  gate=parity_sample(base,test,frames)
  tm=sample_measure(test,frames) if gate['pass_gate'] else None
  rec={'config':[emit,0],'variant':cfgname((emit,0)),'gate':gate,'sample_timing':tm};results.append(rec);print('SWEEP',scene,rec,flush=True)
 options=[v for v in results if v['gate']['pass_gate'] and v['sample_timing']]
 best=max(options,key=lambda v:v['sample_timing']['e2e_fps'])
 # test other blend paths against best emission and prefix alone.
 for emit,compose in itertools.product(sorted(set([-1,best['config'][0]])),[1,2,3,4,5,6,7,8]):
  test.emit_mode=emit;test.compose_mode=compose;test.capacity=0;test.scratchcap=0
  test.set_camera(row);base.set_camera(row)
  gate=parity_sample(base,test,frames)
  tm=sample_measure(test,frames) if gate['pass_gate'] else None
  rec={'config':[emit,compose],'variant':cfgname((emit,compose)),'gate':gate,'sample_timing':tm};results.append(rec);print('SWEEP',scene,rec,flush=True)
 options=[v for v in results if v['gate']['pass_gate'] and v['sample_timing']]
 selected=max(options,key=lambda v:v['sample_timing']['e2e_fps'])
 out={'scene':scene,'resolution':[W,H],'model_sha256':hashlib.sha256((DATA/'official_flash4dgs'/scene/'cps_export.npz').read_bytes()).hexdigest(),'baseline_sample':baseline,'variants':results,'selected':selected}
 outdir=ROOT/'outputs'/'stage14_inference';outdir.mkdir(exist_ok=True);outfile=outdir/(scene+'.json')
 outfile.write_text(json.dumps(out,indent=2));print('SELECT',scene,selected,flush=True)
 if quick:return out
 # Selection is complete; verify full fixed + moving paths on selected variant.
 test=make14(G,C,O,row,selected['config'],initial=(620_000 if scene=='sear_steak' else 870_000) if selected['config'][0]>=4 else 1<<20);base.set_camera(row)
 gt=np.load(DATA/'official_flash4dgs'/scene/'cam00_rgb_1352x1014.npy',mmap_mode='r')
 fixed_gate=parity_sample(base,test,list(range(300)),targets=gt);print('FIXED GATE',scene,fixed_gate,flush=True)
 moving_gate=parity_sample(base,test,list(range(300)),poses);print('MOVING GATE',scene,moving_gate,flush=True)
 out.update(fixed_gate=fixed_gate,moving_gate=moving_gate);outfile.write_text(json.dumps(out,indent=2))
 if not fixed_gate['pass_gate'] or not moving_gate['pass_gate']:return out
 # Four synchronized passes and a separate four-event-pass measurement;
 # paired run order alternates, robust to GPU clock/temperature drift.
 base.set_camera(row);test.set_camera(row)
 fixed=measure_pair_full(base,test,reverse=scene!='sear_steak')
 moving=measure_pair_full(base,test,poses,reverse=scene=='sear_steak')
 out.update(fixed_timing=fixed,moving_timing=moving,new_resizes=test.resizes);outfile.write_text(json.dumps(out,indent=2))
 print('FINAL',scene,{k:v for k,v in out.items() if k!='variants'},flush=True)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--scene',choices=['sear_steak','coffee_martini','both'],default='both');p.add_argument('--quick',action='store_true');p.add_argument('--tie-only',action='store_true');a=p.parse_args()
 torch.set_num_threads(4);assert torch.version.hip and torch.cuda.is_available()
 outdir=ROOT/'outputs'/'stage14_inference';outdir.mkdir(exist_ok=True)
 ties=tie_test();(outdir/'ties.json').write_text(json.dumps(ties,indent=2));print('TIE',ties,flush=True)
 if a.tie_only:return
 for scene in ['sear_steak','coffee_martini'] if a.scene=='both' else [a.scene]:scene_benchmark(scene,a.quick)
if __name__=='__main__':main()
