"""Stage11 diagnostic: common renderer, numeric aggregates only; no checkpoint-derived training."""
import json, numpy as np, torch
from stage4_train import ROOT,Rig,atomic_json
from stage9_compact import native,row_for
from official_cps_eval import ckpt,gaussian,camjson
from official_cps_exact import Indexed
from stage4_evaluate import holdout_camera

def q(x):
 a=np.asarray(x,dtype=np.float64)
 return dict(mean=float(a.mean()),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),max=float(a.max()))
@torch.no_grad()
def stats(G,C,O,levels,row):
 a=G.cpu().numpy().astype(np.float64);cov=a[:,9:].reshape(-1,3,3);scale=np.sqrt(np.maximum(np.linalg.eigvalsh(cov),0));sigma=1/a[:,7];alpha=a[:,8];counts=np.diff(O.cpu().numpy());n=len(a)
 ret={'total_gaussians':n,'sh_levels':{str(int(k)):int(v) for k,v in zip(*np.unique(levels,return_counts=True))},'coefficient_rows':q(counts),'conditional_spatial_sigma_min':q(scale[:,0]),'conditional_spatial_sigma_max':q(scale[:,-1]),'temporal_sigma':q(sigma),'opacity':q(alpha),'velocity_norm':q(np.linalg.norm(a[:,4:7],axis=1))}
 r=Indexed(G,C,O,row,bins=128);ts=np.linspace(0,1,31);active=[];visible=[];pairs=[];valid=[];cands=[];per=[];valid_per=[]
 for t in ts:
  op=alpha*np.exp(-.5*((t-a[:,3])/sigma)**2);marg=np.exp(-.5*((t-a[:,3])/sigma)**2);active.append(int(((marg>=.05)&(op>1/255)).sum()))
  r.render(float(t),16);count=r.counts[:r.n].cpu().numpy();valid.append(int(r.ranges[-1].item()));pairs.append(int(r.pairs));visible.append(int((count>0).sum()));cands.append(int(r.n));per.append(float(r.pairs/max(1,visible[-1])));valid_per.append(float(valid[-1]/max(1,visible[-1])))
 ret.update(active_after_time_alpha=q(active),candidate_bins=q(cands),visible_aabb_gaussians=q(visible),sort_candidates=q(pairs),valid_tile_pairs=q(valid),candidate_per_visible=q(per),valid_pair_per_visible=q(valid_per),sample_frames=len(ts));del r;return ret
@torch.no_grad()
def main():
 torch.set_num_threads(4);rig=Rig();row=row_for(rig);out=ROOT/'outputs'/'stage11_model_diagnostics';out.mkdir(exist_ok=True);res={}
 for name in ['official_numeric', 'stage4_fullres_190k_512_7k','stage6_finetune_2k','stage7_time_split_3k','stage8_coverage_2500']:
  if name=='official_numeric':
   z,C,O=ckpt('sear_steak');G=gaussian(z,'official');lv=z['levels']
  else:
   z=dict(np.load(ROOT/'outputs'/name/'best_4dgs.npz',allow_pickle=False));G,C,O=native(z);lv=z['levels']
  res[name]=stats(G,C,O,lv,row);atomic_json(out/'summary.json',res);print(name,json.dumps(res[name]),flush=True);del G,C,O,z;torch.cuda.empty_cache()
if __name__=='__main__':main()
