"""Corrected single-predicate reference vs exact temporal-index render.
The historical two-pass ellipse baseline had rare count/emit disagreements, diagnosed
on frame270 (single overwriting slot). This renderer emits every bbox candidate,
with invalid ellipse candidates sorted as sentinels. Reference and optimization use same predicate.
"""
from official_cps_exact import *
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',choices=['coffee_martini','sear_steak']);p.add_argument('--bins',type=int,default=128);a=p.parse_args()
 base,G,C,O,row=setup(a.scene,'rdna_official_cps_v2.dll',-1)
 ref=make('sentinel',G,C,O,row);opt=Indexed(G,C,O,row,bins=a.bins)
 de=[];rm=[];old_de=[];old_rm=[];valid=[];cand=[]
 for i in range(300):
  t=i/299.;b=ref.render(t,16).clone();v=int(ref.ranges[-1].item());valid.append(v);cand.append(ref.pairs)
  x=opt.render(t,16);assert int(opt.ranges[-1].item())==v
  d=(x-b).abs();de.append(float(d.max()));rm.append(float(d.square().mean().sqrt()))
  orig=base.render(t,16);d0=(orig-b).abs();old_de.append(float(d0.max()));old_rm.append(float(d0.square().mean().sqrt()))
 gate={'reference':'single-predicate sentinel corrected baseline','frames':300,'max_delta':max(de),'max_rmse':max(rm),'quality_pass':max(de)<.5/255 and max(rm)<1e-4,'historical_baseline_max_delta':max(old_de),'historical_baseline_max_rmse':max(old_rm),'historical_baseline_differing_frames':sum(x>0 for x in old_de)}
 print('PARITY',a.scene,gate,flush=True)
 out=ROOT/'outputs'/f'official_cps_{a.scene}'
 ts=np.arange(0,300,10)/299.
 for name,r in [('corrected_baseline',ref),('optimized_indexed',opt)]:
  tm=measure(r,16);q=quality(a.scene,r,16);pr=profile(r,ts)
  doc={'scene':a.scene,'variant':name,'resolution':[W,H],'gaussians_total':len(G),'camera':'cam00','timestamps':'0..299 / 299','timing':tm,'quality':q,'stage_profile_ms_median':pr,'parity':gate,'median_valid_pairs':float(np.median(valid)),'median_sort_candidates':float(np.median(cand)),'torch':torch.__version__,'hip':torch.version.hip}
  if name=='optimized_indexed':doc.update(temporal_bins=a.bins,candidate_gaussians_min=min(opt.counts_per_bin),candidate_gaussians_median=float(np.median(opt.counts_per_bin)),candidate_gaussians_max=max(opt.counts_per_bin),index_setup_seconds=opt.setup_seconds)
  (out/f'{name}.json').write_text(json.dumps(doc,indent=2))
  print('FINAL',a.scene,name,{'e2e_fps':tm['e2e_fps'],'gpu_stream_fps':tm['gpu_stream_fps'],'mean_psnr_db':q['mean_psnr_db'],'profile':pr,'parity':gate},flush=True)
if __name__=='__main__':main()
