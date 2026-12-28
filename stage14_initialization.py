"""Stage14 independent first-timestamp training-only MVS and exact subset control.
Upstream Flash4DGS commit f7fb067... initial dense first frame/cap 300k is the reference design.
No upstream code/weights used in this implementation; existing independent Stage4 geometry conventions.
"""
import argparse,time,json,math,numpy as np,torch,torch.nn.functional as F
from scipy.spatial import cKDTree
from stage4_init import sparse_points,pixgrid,cv2
from stage4_train import ROOT,BASE,Rig,atomic_npz
from stage12_adaptive_sh_static import compact_np
def main():
 a=argparse.ArgumentParser();a.add_argument('--target',type=int,default=300000);a.add_argument('--width',type=int,default=640);a.add_argument('--height',type=int,default=480);a.add_argument('--planes',type=int,default=72);a.add_argument('--refs',type=int,default=20);a.add_argument('--step',type=int,default=2);a=a.parse_args()
 torch.set_num_threads(4);cv2.setNumThreads(4);out=ROOT/'outputs'/'stage14_initialization';out.mkdir(exist_ok=False);t0=time.perf_counter();rng=np.random.default_rng(14014)
 base=ROOT/'outputs/stage13_paper_fresh/initial_model.npz';assert base.is_file()
 with np.load(base,allow_pickle=False) as z:
  n=len(z['levels']);assert n==615000 and int(z['levels'].max())==0
  ids=np.sort(rng.choice(n,a.target,replace=False));arrays={k:z[k][ids] for k in ('mu','mt','vel','ls','off','lt','opacity','static','levels')};arrays.update(coefficients=z['coefficients'][z['offsets'][ids]],offsets=np.arange(a.target+1,dtype=np.int32),format='independent-4dgs-cps-v1');atomic_npz(out/'subset300k.npz',**arrays)
 rig=Rig();C=rig.c.cpu().numpy();R=rig.R.cpu().numpy();f=rig.f;W,H=a.width,a.height
 frames=[cv2.resize(im[0],(W,H),interpolation=cv2.INTER_AREA) for im in rig.images]
 sparse=sparse_points([{0:img} for img in frames],C,R,f,0);grid=torch.as_tensor(pixgrid(H,W),device='cuda');gc=grid.cpu().numpy();imgs=torch.as_tensor(np.stack(frames),device='cuda').permute(0,3,1,2).contiguous().float()/255
 P=[];colors=[];normals=[];sigmas=[];quality=[]
 refs=np.unique(np.round(np.linspace(0,len(C)-1,a.refs)).astype(int))
 for i in refs:
  v=(sparse-C[i])@R[i].T;fy=float(f[i]);fx=fy*H/W;uv=v[:,:2]/v[:,2:].clip(1e-6)*np.array([fx,fy]);keep=(v[:,2]>.2)&(v[:,2]<9)&(np.abs(uv)<1.3).all(1);uv=uv[keep];dep=v[keep,2];assert len(dep)>20
  d0,d1=np.quantile(dep,[.005,.995]);d0=max(.22,d0-.3);d1=min(9.,d1+.4);depths=torch.tensor(1/np.linspace(1/d0,1/d1,a.planes,dtype=np.float32),device='cuda')
  _,k=cKDTree(uv).query(gc.reshape(-1,2),k=5,workers=4);ds=dep[k];prior=torch.as_tensor((.45*ds[:,0]+.55*np.median(ds,axis=1)).reshape(H,W).astype(np.float32),device='cuda')
  cc=torch.as_tensor(C[i],device='cuda');rr=torch.as_tensor(R[i],device='cuda');ray=torch.cat([grid/torch.tensor([fx,fy],device='cuda'),torch.ones((H,W,1),device='cuda')],dim=-1)@rr
  cand=sorted([j for j in range(len(C)) if j!=i],key=lambda j:float(np.linalg.norm(C[j]-C[i])))[:4];cost=[]
  for dep_batch in depths.split(8):
   world=cc+dep_batch[:,None,None,None]*ray[None];errors=[]
   for j in cand:
    camera=(world-torch.as_tensor(C[j],device='cuda'))@torch.as_tensor(R[j],device='cuda').T;fj=float(f[j]);uvj=torch.stack([camera[...,0]/camera[...,2].clamp_min(.01)*(fj*H/W),-camera[...,1]/camera[...,2].clamp_min(.01)*fj],-1);valid=(uvj.abs()<=1).all(-1)&(camera[...,2]>.2);warp=F.grid_sample(imgs[j:j+1].expand(len(dep_batch),-1,-1,-1),uvj,mode='bilinear',padding_mode='border',align_corners=False)
    errors.append(F.avg_pool2d((warp-imgs[i:i+1]).abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)[:,0]+(~valid)*.5)
   e=torch.stack(errors).sort(0).values[:3].mean(0);e+=.028*(dep_batch[:,None,None].reciprocal()-prior.reciprocal()[None]).abs();cost.append(e)
  cost=torch.cat(cost);val,which=cost.topk(2,dim=0,largest=False);d=depths[which[0]];trust=((val[1]-val[0])/.0025).clamp(0,1)*((.16-val[0])/.12).clamp(0,1);d=(prior*(1-.9*trust)+d*.9*trust).cpu().numpy();world=C[i]+d[...,None]*ray.cpu().numpy()
  yy,xx=np.meshgrid(np.arange(a.step//2,H,a.step),np.arange(a.step//2,W,a.step),indexing='ij');yy=yy.reshape(-1);xx=xx.reshape(-1)
  p=world[yy,xx];dx=world[yy,np.minimum(xx+1,W-1)]-world[yy,np.maximum(xx-1,0)];dy=world[np.minimum(yy+1,H-1),xx]-world[np.maximum(yy-1,0),xx];norm=np.cross(dx,dy);ll=np.linalg.norm(norm,axis=1);norm=norm/np.maximum(ll[:,None],1e-8);bad=(ll<1e-7)|(np.linalg.norm(dx,axis=1)>.12)|(np.linalg.norm(dy,axis=1)>.12);norm[bad]=R[i][2]
  field=np.clip(d[yy,xx]/(fy*H/2)*a.step*.72,.0025,.07);fullx=np.clip(((xx+.5)*1352/W).astype(int),0,1351);fully=np.clip(((yy+.5)*1014/H).astype(int),0,1013)
  P.append(p);normals.append(norm);sigmas.append(field);colors.append(np.asarray(rig.images[i][0])[fully,fullx].astype(np.float32)/255);quality.append({'camera':rig.names[i],'source_frame':0,'count':len(p),'trust_mean':float(trust.mean()),'median_cost':float(val[0].median())});print('MVS',quality[-1],round(time.perf_counter()-t0,2),flush=True)
 P=np.concatenate(P).astype('f');N=np.concatenate(normals).astype('f');S=np.concatenate(sigmas).astype('f');C0=np.concatenate(colors).astype('f');perm=rng.permutation(len(P));vox=np.round(P[perm]/.0035).astype(np.int32);_,indices=np.unique(vox,axis=0,return_index=True);ix=perm[indices];assert len(ix)>=a.target,(len(ix),a.target);take=rng.choice(ix,a.target,replace=False);P=P[take];N=N[take];S=S[take];C0=C0[take];n=len(P)
 # Same Stage13 conditional covariance storage. Set temporal widths unchanged; sample centre distribution uniform as the contemporary upstream explicitly documents.
 cov=S[:,None,None]**2*(np.eye(3,dtype='f')[None]-(1-.62**2)*N[:,:,None]*N[:,None,:]);L=np.linalg.cholesky(cov.astype(np.float64)).astype('f');beta=np.zeros((n,48,3),'f');beta[:,0]=(C0-.5)/.282094791773878
 p=dict(mu=P,mt=rng.uniform(-.1,1.1,(n,1)).astype('f'),vel=np.zeros((n,3),'f'),ls=np.log(np.diagonal(L,axis1=1,axis2=2)),off=np.stack([L[:,1,0],L[:,2,0],L[:,2,1]],1),lt=np.full((n,1),np.log(.035),'f'),opacity=np.full((n,1),math.log(.3/.7),'f'),beta=beta)
 atomic_npz(out/'first300k.npz',**compact_np(p,np.zeros(n,dtype=bool),np.zeros(n,dtype=np.uint8)));report=dict(baseline_points=615000,subset_points=a.target,first_timestamp_points=n,first_timestamp_candidates=len(ix),sift_points=len(sparse),seconds=time.perf_counter()-t0,source='training cams only, frame 0, independently generated plane-sweep',quality=quality,parameters=vars(a));(out/'report.json').write_text(json.dumps(report,indent=2));print('STAGE14_INIT_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='quality'}),flush=True)
if __name__=='__main__':main()
