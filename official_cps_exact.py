"""Exact-quality speed-up evaluation: rectangular sentinel candidates, temporal candidate bins."""
from official_cps_tune import *
class Indexed(Tuned):
 def __init__(self,G,C,O,row,bins=64,mode=-1):
  super().__init__(G,C,O,row,mode=mode,dll='rdna_official_cps_indexed.dll')
  self.num_bins=bins;self.fulln=len(G);self.bins=[]
  t0=time.perf_counter();pr=G[:,[3,7]].cpu().numpy().astype(np.float64)
  mu=pr[:,0];sigma=1/pr[:,1];extent=np.sqrt(-2*np.log(.05))*sigma
  lo=mu-extent-1e-6;hi=mu+extent+1e-6
  for i in range(bins):
   ids=np.flatnonzero((lo<=(i+1)/bins)&(hi>=i/bins)).astype(np.int32)
   assert len(ids)>0;self.bins.append(torch.tensor(ids,device='cuda'))
  self.all=torch.arange(len(G),device='cuda',dtype=torch.int32);self.counts_per_bin=[len(x) for x in self.bins];self.setup_seconds=time.perf_counter()-t0
  f=self.dll.rdna_project_indexed;P=ct.c_void_p;I=ct.c_int;F=ct.c_float;f.argtypes=[P,P,P,P,P,P,F,F,I,I,I,P,P,P];f.restype=I
  self.project=lambda g,c,o,cam,r,t,fo,n,h,proj,depth,st:f(self.selected.data_ptr(),g,c,o,cam,r,t,fo,n,h,self.w,proj,depth,st)
 def render(self,t,tile=16,profile=False):
  i=min(self.num_bins-1,max(0,int(t*self.num_bins)))
  self.selected=self.bins[i] if 0<=t<=1 else self.all;self.n=len(self.selected)
  return super().render(t,tile,profile=profile)
def profile(r,ts):
 pr=[]
 for t in ts:r.render(float(t),16,profile=True);pr.append(r.last_profile)
 return {k:float(np.median([p[k] for p in pr])) for k in pr[0]}
def make(kind,G,C,O,row):
 if kind=='sentinel':return Tuned(G,C,O,row,dll='rdna_official_cps_sentinel.dll')
 if kind.startswith('index'):return Indexed(G,C,O,row,bins=int(kind[5:]))
 if kind=='baseline':return Tuned(G,C,O,row,dll='rdna_official_cps_v2.dll')
 raise ValueError(kind)
@torch.no_grad()
def sweep(scene):
 base,G,C,O,row=setup(scene,'rdna_official_cps_v2.dll',-1);ts=np.arange(0,300,10)/299.;refs=[base.render(float(t),16).clone() for t in ts];torch.cuda.synchronize()
 result=[]
 for kind in ['baseline','sentinel','index16','index64','index128']:
  r=make(kind,G,C,O,row);de=[];rm=[];pair=[];valid=[]
  for t,b in zip(ts,refs):
   im=r.render(float(t),16);d=(im-b).abs();de.append(float(d.max()));rm.append(float(d.square().mean().sqrt()));pair.append(r.pairs);valid.append(int(r.ranges[-1].item()))
  timing=[]
  for k in range(3):
   t0=time.perf_counter()
   for t in ts:r.render(float(t),16)
   torch.cuda.synchronize();timing.append((time.perf_counter()-t0)*1000/len(ts))
  out={'kind':kind,'e2e_batch_ms':timing,'e2e_batch_fps':float(1000/np.median(timing)),'max_delta':max(de),'max_rmse':max(rm),'quality_pass':max(de)<.5/255 and max(rm)<1e-4,'median_sort_candidates':float(np.median(pair)),'median_valid_pairs':float(np.median(valid)),'profile_ms_median':profile(r,ts)}
  if kind.startswith('index'):out.update(candidate_gaussians_min=min(r.counts_per_bin),candidate_gaussians_median=float(np.median(r.counts_per_bin)),candidate_gaussians_max=max(r.counts_per_bin),setup_seconds=r.setup_seconds)
  print('SWEEP',scene,out,flush=True);result.append(out)
 best=max([x for x in result if x['quality_pass']],key=lambda x:x['e2e_batch_fps']);doc={'scene':scene,'sample_indices':list(range(0,300,10)),'variants':result,'selected':best}
 (ROOT/'outputs'/f'official_cps_{scene}'/'tune_exact.json').write_text(json.dumps(doc,indent=2));print('SELECT',scene,best,flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',choices=['coffee_martini','sear_steak']);p.add_argument('--full',action='store_true');p.add_argument('--kind');a=p.parse_args()
 if not a.full:sweep(a.scene);return
 z=json.loads((ROOT/'outputs'/f'official_cps_{a.scene}'/'tune_exact.json').read_text());kind=a.kind or z['selected']['kind']
 base,G,C,O,row=setup(a.scene,'rdna_official_cps_v2.dll',-1);r=make(kind,G,C,O,row)
 timing=measure(r,16);q=quality(a.scene,r,16)
 errs=[];rms=[]
 for i in range(300):
  b=base.render(i/299.,16).clone();im=r.render(i/299.,16);d=(im-b).abs();errs.append(float(d.max()));rms.append(float(d.square().mean().sqrt()))
 gate={'max_delta':max(errs),'max_rmse':max(rms),'quality_pass':max(errs)<.5/255 and max(rms)<1e-4,'frames':300}
 out={'scene':a.scene,'kind':kind,'resolution':[W,H],'timing':timing,'quality':q,'parity':gate,'tune_selected':z['selected'],'baseline_profile':z['variants'][0]['profile_ms_median']}
 (ROOT/'outputs'/f'official_cps_{a.scene}'/'optimized_exact.json').write_text(json.dumps(out,indent=2));print('FINAL',a.scene,{'kind':kind,'e2e_fps':timing['e2e_fps'],'gpu_stream_fps':timing['gpu_stream_fps'],'mean_psnr_db':q['mean_psnr_db'],'parity':gate},flush=True)
if __name__=='__main__':main()
