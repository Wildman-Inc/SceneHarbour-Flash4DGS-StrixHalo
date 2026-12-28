"""Density-aware first-timestamp seed variants. No learned model/official source copied.
D: upstream-described isotropic KNN3 spatial RMS scale (time and opacity held matched).
E: KNN distance to nearest 3 likely active points (same geometry/time; independent hypothesis).
"""
import numpy as np
from scipy.spatial import cKDTree
from stage4_train import ROOT,atomic_npz
import json
out=ROOT/'outputs/stage14_initialization';report={}
with np.load(out/'first300k_timecontrol.npz',allow_pickle=False) as z:
 a={k:z[k].copy() for k in z.files}
 p=a['mu'];t=a['mt'].flatten();n=len(p);ds,ix=cKDTree(p).query(p,k=4,workers=8);scale=np.sqrt(np.mean(ds[:,1:]**2,axis=1));scale=np.clip(scale,np.sqrt(1e-7),.15)
 old=np.exp(a['ls'])
 report['old_scale_med']=np.median(old,axis=0).tolist();report['knn3_scale_med']=float(np.median(scale));report['knn3_percentiles']=np.quantile(scale,[.01,.25,.5,.75,.99]).tolist()
 d={**a,'ls':np.log(np.repeat(scale[:,None],3,axis=1)).astype(np.float32),'off':np.zeros_like(a['off'])};atomic_npz(out/'first300k_spatial_knn.npz',**d)
 # Query per temporal bin using ±2.45sigma (temporal marginal > .05 at the point's time).
 temporal=np.linspace(-.1,1.1,61);group=np.clip(np.searchsorted(temporal,t,side='right')-1,0,len(temporal)-2);scale2=np.zeros(n,dtype=np.float32)
 for g in np.unique(group):
  q=np.flatnonzero(group==g);center=(temporal[g]+temporal[g+1])/2
  keep=np.flatnonzero(np.abs(t-center)<.035*np.sqrt(-2*np.log(.05)))
  ds,idx=cKDTree(p[keep]).query(p[q],k=4,workers=8)
  scale2[q]=np.clip(np.sqrt(np.mean(ds[:,1:]**2,axis=1)),np.sqrt(1e-7),.15)
 report['active_knn3_percentiles']=np.quantile(scale2,[.01,.25,.5,.75,.99]).tolist()
 e={**a,'ls':np.log(np.repeat(scale2[:,None],3,axis=1)).astype(np.float32),'off':np.zeros_like(a['off'])};atomic_npz(out/'first300k_active_knn.npz',**e)
(out/'density_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
