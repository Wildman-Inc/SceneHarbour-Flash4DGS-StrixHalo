"""Stage4 independent full-frame multiview depth/geometry initialization.
Uses training-only source calibration and images; cam00 and official CPS weights are never accessed.
"""
from pathlib import Path
import sys, argparse, json, time, numpy as np, torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'research_data_neu3d';BASE=DATA/'sear_steak_stage4_fullres'
sys.path.insert(0,str(ROOT/'vendor_cv'));import cv2
def pixgrid(h,w):
 x=(np.arange(w,dtype='f')+.5)/w*2-1;y=1-(np.arange(h,dtype='f')+.5)/h*2
 X,Y=np.meshgrid(x,y);return np.stack((X,Y),-1)
def load_calibration():
 z=np.load(DATA/'sear_steak_full/views.npz',allow_pickle=False);ix=np.arange(60,21*60,60);assert np.all(z['train'][ix])
 names=np.asarray([f'cam{i:02d}' for i in range(1,21)])
 return z['camera'][ix],z['rot'][ix],z['focal'][ix],names,z['init_mu'],z['init_mt']
def sparse_points(images,C,R,fs,t):
 # SIFT features on full aspect only, 3 nearest-camera matching, robust reprojection check.
 n=len(images);h,w=images[0][t].shape[:2];sift=cv2.SIFT_create(nfeatures=2800,contrastThreshold=.022);match=cv2.BFMatcher(cv2.NORM_L2)
 feat=[];P=[]
 for i in range(n):
  kp,d=sift.detectAndCompute(cv2.cvtColor(images[i][t],cv2.COLOR_RGB2GRAY),None);feat.append((np.array([k.pt for k in kp],dtype='f'),d))
  rc=R[i].copy();rc[1]*=-1;f=fs[i]*h/2;K=np.array([[f,0,w/2-.5],[0,f,h/2-.5],[0,0,1]])
  P.append(K@np.column_stack((rc,-rc@C[i])))
 pairs=set()
 for i in range(n):
  nbr=np.argsort(np.linalg.norm(C-C[i],axis=1));pairs.update(tuple(sorted((i,int(j)))) for j in nbr[1:4])
 result=[]
 for i,j in sorted(pairs):
  k0,d0=feat[i];k1,d1=feat[j]
  if d0 is None or d1 is None or len(d0)<2 or len(d1)<2:continue
  good=[a for a,b in match.knnMatch(d0,d1,k=2) if a.distance<.76*b.distance]
  if len(good)<12:continue
  x=np.asarray([k0[m.queryIdx] for m in good]);y=np.asarray([k1[m.trainIdx] for m in good])
  q=cv2.triangulatePoints(P[i],P[j],x.T,y.T).T
  ok=np.abs(q[:,3])>1e-8;X=q[:,:3]/np.where(ok,q[:,3],1)[:,None]
  for ids,pix in [(i,x),(j,y)]:
   v=(X-C[ids])@R[ids].T;f=fs[ids]*h/2
   pp=np.stack((v[:,0]/np.maximum(v[:,2],1e-6)*f+w/2-.5,-v[:,1]/np.maximum(v[:,2],1e-6)*f+h/2-.5),1)
   ok&=(v[:,2]>.2)&(v[:,2]<9)&(np.linalg.norm(pp-pix,axis=1)<1.8)
  result.extend(X[ok])
 a=np.asarray(result,'f');a=a[np.isfinite(a).all(1)];assert len(a)>100
 _,ii=np.unique(np.round(a/.009).astype(int),axis=0,return_index=True);a=a[ii];print('full-view SIFT',t,len(a),flush=True)
 return a
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=512);p.add_argument('--height',type=int,default=384);p.add_argument('--refs',type=int,default=8);p.add_argument('--anchors',type=int,default=13);p.add_argument('--planes',type=int,default=56);p.add_argument('--neighbors',type=int,default=4);p.add_argument('--step',type=int,default=3);p.add_argument('--target',type=int,default=190000);p.add_argument('--name',default='mvs_full_init.npz');a=p.parse_args();assert 0<a.target
 C,R,fs,names,oldP,oldT=load_calibration();files=[BASE/f'{c}_rgb_1352x1014.npy' for c in names];assert all(f.is_file() for f in files)
 ims=[np.load(f,mmap_mode='r') for f in files];w,h=a.width,a.height;tic=time.perf_counter();rng=np.random.default_rng(7)
 # Retain only required training anchor images downsampled for MVS, with original full aspect.
 anchors=np.unique(np.round(np.linspace(0,299,a.anchors)).astype(int));t_sift=[0,150,299];alltimes=sorted(set(anchors)|set(t_sift)|set(np.round(np.linspace(0,299,17)).astype(int)))
 cache=[]
 for i,im in enumerate(ims):
  cache.append({t:cv2.resize(im[t],(w,h),interpolation=cv2.INTER_AREA) for t in alltimes})
  if i%4==0:print('mvs image cache',i,flush=True)
 tri={t:sparse_points(cache,C,R,fs,t) for t in t_sift}
 refs=np.unique(np.round(np.linspace(0,len(C)-1,a.refs)).astype(int));g=torch.tensor(pixgrid(h,w),device='cuda')
 gcpu=g.cpu().numpy();masks={}
 motion_times=np.round(np.linspace(0,299,17)).astype(int)
 for i in refs:
  stack=np.stack([cache[i][int(t)] for t in motion_times]).astype('f')/255.
  spread=(np.quantile(stack,.9,axis=0)-np.quantile(stack,.1,axis=0)).max(-1)
  masks[i]=maximum_filter((spread>.055).astype(np.uint8),size=9)>0
  print('motion mask',names[i],float(masks[i].mean()),flush=True)
 tv=[];ts=[];col=[];sig=[];stat=[];normal=[];quality=[]
 all_anchor=sorted(set(anchors)|{150})
 for t in all_anchor:
  near=min(t_sift,key=lambda k:abs(k-t));xyz=tri[near]
  for i in refs:
   v=(xyz-C[i])@R[i].T;fy=float(fs[i]);fx=fy*h/w
   uv=v[:,:2]/v[:,2:].clip(1e-6)*np.array([fx,fy]);keep=(v[:,2]>.2)&(v[:,2]<8)&(np.abs(uv)<1.3).all(1);uv=uv[keep];dep=v[keep,2]
   if len(dep)<20:
    v=(oldP-C[i])@R[i].T;uv=v[:,:2]/v[:,2:].clip(1e-6)*np.array([fx,fy]);keep=(v[:,2]>.2)&(v[:,2]<8)&(np.abs(uv)<1.3).all(1);uv=uv[keep];dep=v[keep,2]
   dmin,dmax=np.quantile(dep,[.01,.99]);dmin=max(.22,dmin-.25);dmax=min(8.,dmax+.34)
   depths=torch.tensor(1/np.linspace(1/dmin,1/dmax,a.planes,dtype='f'),device='cuda')
   _,k=cKDTree(uv).query(gcpu.reshape(-1,2),k=min(5,len(dep)));ds=dep[k];prior_np=(.45*ds[:,0]+.55*np.median(ds,axis=1)).reshape(h,w).astype('f')
   prior=torch.as_tensor(prior_np,device='cuda');cc=torch.tensor(C[i],device='cuda');rr=torch.tensor(R[i],device='cuda')
   ray=torch.cat((g/torch.tensor([fx,fy],device='cuda'),torch.ones((h,w,1),device='cuda')),dim=-1)@rr
   ref=torch.from_numpy(cache[i][t]).to('cuda',dtype=torch.float32).permute(2,0,1)[None]/255.
   cand=sorted([j for j in range(len(C)) if j!=i],key=lambda j:float(np.linalg.norm(C[j]-C[i])))[:a.neighbors]
   # Process 7-14 planes at a time to bound temporary memory. Store scalar costs only.
   costs=[]
   for ds0 in depths.split(8):
    pos=cc+ds0[:,None,None,None]*ray[None];errors=[]
    for j in cand:
     cj=torch.tensor(C[j],device='cuda');rj=torch.tensor(R[j],device='cuda');cam=(pos-cj)@rj.T
     f2=float(fs[j]);fx2=f2*h/w
     uv=torch.stack((cam[...,0]/cam[...,2].clamp_min(.01)*fx2,-cam[...,1]/cam[...,2].clamp_min(.01)*f2),-1)
     valid=(uv.abs()<=1).all(-1)&(cam[...,2]>.2)
     im=torch.from_numpy(cache[j][t]).to('cuda',dtype=torch.float32).permute(2,0,1)[None]/255.
     warp=F.grid_sample(im.expand(len(ds0),-1,-1,-1),uv,mode='bilinear',padding_mode='border',align_corners=False)
     e=(warp-ref).abs().mean(dim=1,keepdim=True);e=F.avg_pool2d(e,5,1,2,count_include_pad=False)[:,0]+(~valid)*.5
     errors.append(e)
    e=torch.stack(errors).sort(0).values[:min(3,len(cand))].mean(0)
    # Generic sparse-depth regularization, not learned any camera00 quality.
    e=e+.028*(ds0[:,None,None].reciprocal()-prior.reciprocal()[None]).abs()
    costs.append(e)
   cost=torch.cat(costs);v2,best=cost.topk(2,dim=0,largest=False);d=depths[best[0]]
   confidence=(v2[1]-v2[0]).clamp_min(0);trust=(confidence/.0025).clamp(0,1)*((.16-v2[0])/.12).clamp(0,1)
   # Use robust SIFT prior on textureless surfaces; trust stronger photometric evidence.
   dep=(prior*(1-.9*trust)+d*(.9*trust)).cpu().numpy()
   # Back-project points in metric-normalized world; estimate orientation from depth map.
   rays=ray.cpu().numpy();world=C[i]+dep[...,None]*rays
   yy,xx=np.meshgrid(np.arange(a.step//2,h,a.step),np.arange(a.step//2,w,a.step),indexing='ij');yy=yy.reshape(-1);xx=xx.reshape(-1)
   dynamic=masks[i][yy,xx];keep=dynamic if t!=150 else np.ones_like(dynamic)
   if t==150 and t not in anchors:keep=~dynamic
   yy=yy[keep];xx=xx[keep];dynamic=dynamic[keep]
   p0=world[yy,xx];d0=dep[yy,xx]
   dx=world[yy,np.minimum(xx+1,w-1)]-world[yy,np.maximum(xx-1,0)];dy=world[np.minimum(yy+1,h-1),xx]-world[np.maximum(yy-1,0),xx]
   n=np.cross(dx,dy);ln=np.linalg.norm(n,axis=1);n=n/np.maximum(ln[:,None],1e-9)
   bad=(ln<1e-7)|(np.linalg.norm(dx,axis=1)>.12)|(np.linalg.norm(dy,axis=1)>.12);n[bad]=R[i][2]
   fpx=fy*h/2;ss=np.clip(d0/fpx*a.step*.72,.0025,.07)
   # Use actual full-resolution colors at selected ray centers.
   fullx=np.clip(((xx+.5)*1352/w).astype(int),0,1351);fully=np.clip(((yy+.5)*1014/h).astype(int),0,1013)
   clr=np.asarray(ims[i][t])[fully,fullx].astype('f')/255.
   tt=np.where(dynamic,t/299.,.5).reshape(-1,1)
   tv.append(p0);ts.append(tt);col.append(clr);sig.append(ss);normal.append(n);stat.append(~dynamic)
   qr={'camera':str(names[i]),'frame':int(t),'points':len(p0),'static':int((~dynamic).sum()),'trust_mean':float(trust.mean()),'ms':float(v2[0].median())};quality.append(qr);print('MVS',qr,'elapsed',time.perf_counter()-tic,flush=True)
 P=np.concatenate(tv).astype('f');T=np.concatenate(ts).astype('f');C0=np.concatenate(col).astype('f');S=np.concatenate(sig).astype('f');N=np.concatenate(normal).astype('f');static=np.concatenate(stat)
 # Distinct time bins in voxel deduplication; preserve static/dynamic split.
 ix=rng.permutation(len(P));P=P[ix];T=T[ix];C0=C0[ix];S=S[ix];N=N[ix];static=static[ix]
 vox=np.column_stack((np.round(P/.007),np.round(T[:,0]*1000),static.astype('f')))
 _,ix=np.unique(vox,axis=0,return_index=True);P=P[ix];T=T[ix];C0=C0[ix];S=S[ix];N=N[ix];static=static[ix]
 # Static and dynamic groups balanced to keep broad coverage. No upsampling duplicates.
 ks=np.flatnonzero(static);kd=np.flatnonzero(~static);cap_static=min(len(ks),int(a.target*.5));cap_dyn=min(len(kd),a.target-cap_static)
 if cap_static+cap_dyn<a.target:cap_static=min(len(ks),a.target-cap_dyn)
 take=[rng.choice(ks,cap_static,replace=False)]
 vals=np.unique(T[kd,0]);remain=cap_dyn
 for j,t in enumerate(vals):
  ids=kd[np.isclose(T[kd,0],t)];k=min(len(ids),remain//(len(vals)-j));take.append(rng.choice(ids,k,replace=False));remain-=k
 ids=np.sort(np.concatenate(take));P=P[ids];T=T[ids];C0=C0[ids];S=S[ids];N=N[ids];static=static[ids]
 # Flatten each Gaussian along estimated surface normal; stable Cholesky factor.
 lam=np.where(static,.38,.62).astype('f');cov=S[:,None,None]**2*(np.eye(3,dtype='f')[None]-(1-lam[:,None,None]**2)*N[:,:,None]*N[:,None,:])
 L=np.linalg.cholesky(cov.astype(np.float64)).astype('f');ls=np.log(np.diagonal(L,axis1=1,axis2=2));off=np.stack((L[:,1,0],L[:,2,0],L[:,2,1]),1)
 temporal=np.where(static,1.4,.075).astype('f')[:,None]
 out=BASE/a.name;np.savez_compressed(out,init_mu=P,init_mt=T,init_color=C0,init_sigma=S,init_ls=ls,init_off=off,init_lt=np.log(temporal),init_static=static)
 rec={'count':len(P),'static':int(static.sum()),'dynamic':int((~static).sum()),'source':'training-only full-view SIFT + photometric plane-sweep; no official weights','args':vars(a),'elapsed_seconds':time.perf_counter()-tic,'quality':quality,'sift_counts':{str(t):len(x) for t,x in tri.items()}}
 (BASE/(a.name+'.json')).write_text(json.dumps(rec,indent=2));print('MVS_COMPLETE', {k:v for k,v in rec.items() if k!='quality'},flush=True)
if __name__=='__main__':main()
