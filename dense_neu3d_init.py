from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from reconstruct import *
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--name',default='sear_steak_pilot');ap.add_argument('--anchors',type=int,default=3);ap.add_argument('--grid',type=int,default=40);ap.add_argument('--cams',type=int,default=4);args=ap.parse_args()
base=Path('research_data_neu3d')/args.name
z=np.load(base/'views.npz')
I=z['images']; C=z['camera']; R=z['rot']; T=z['time']; F=z['focal']; train=z['train']; P=z['init_mu']; M=z['init_mt']; K=z['init_color']
n=I.shape[1]; rng=np.random.default_rng(18)
pall=[];tall=[];coll=[];sall=[]
anchors=np.unique(M); times=np.unique(T)
for t in times[np.unique(np.round(np.linspace(0,len(times)-1,args.anchors)).astype(int))]:
 ids=np.where(train & np.isclose(T,t))[0]
 near_t=anchors[np.argmin(np.abs(anchors-t))]
 xyz=P[np.isclose(M[:,0],near_t)]
 for idx in ids[np.unique(np.round(np.linspace(0,len(ids)-1,args.cams)).astype(int))]:
  v=(xyz-C[idx])@R[idx].T
  uv=v[:,:2]/v[:,2:]*F[idx]
  keep=(v[:,2]>.25)&(v[:,2]<5)&(np.abs(uv)<1.15).all(1)
  uv=uv[keep];depth=v[keep,2]
  # Dense grid initialized from multi-view triangulation, sampled only from training images.
  a=(np.arange(args.grid)+.5)/args.grid*2-1; xx,yy=np.meshgrid(a,-a); g=np.stack((xx,yy),-1).reshape(-1,2)
  dist,near=cKDTree(uv).query(g,k=5)
  ds=depth[near];d=ds[:,0]*.55+np.median(ds,axis=1)*.45
  xyz2=C[idx]+np.column_stack((g*d[:,None]/F[idx],d))@R[idx]
  xy=np.clip(np.floor(np.column_stack(((g[:,0]+1)*n/2,(1-g[:,1])*n/2))).astype(int),0,n-1)
  col=I[idx,xy[:,1],xy[:,0]]
  pall.append(xyz2);tall.append(np.full((len(g),1),t));coll.append(col);sall.append(d/F[idx]*(2/args.grid)*.64)
p=np.concatenate(pall).astype('f');mt=np.concatenate(tall).astype('f');cl=np.concatenate(coll).astype('f');sg=np.concatenate(sall).astype('f')
idx=rng.permutation(len(p));p=p[idx];mt=mt[idx];cl=cl[idx];sg=sg[idx]
_,ix=np.unique(np.column_stack((np.round(p/.028),np.round(mt*10))),axis=0,return_index=True)
p=p[ix];mt=mt[ix];cl=cl[ix];sg=sg[ix]
v={k:z[k] for k in z.files};v.update(init_mu=p,init_mt=mt,init_color=cl,init_sigma=sg)
np.savez_compressed(base/'views_dense.npz',**v)
print('points',len(p),'sigma',np.quantile(sg,[0,.5,1]))
