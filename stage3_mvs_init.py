"""Stage3 local-only photometric multiview depth initialization, independent implementation.
Plane sweep uses only training cameras; cam00 pixels never accessed in initialization.
Outputs NC-derived points locally, not for publication.
"""
from stage3_train import *
from scipy.spatial import cKDTree
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--res',type=int,default=224);ap.add_argument('--anchors',type=int,default=7);ap.add_argument('--cams',type=int,default=5);ap.add_argument('--grid',type=int,default=40);ap.add_argument('--planes',type=int,default=40);ap.add_argument('--neighbors',type=int,default=4);ap.add_argument('--name',default='mvs_init.npz');a=ap.parse_args()
 base=ROOT/'research_data_neu3d'/f'sear_steak_stage3_{a.res}';z=np.load(base/'calibration.npz');I=np.load(base/'images_rgb_uint8.npy',mmap_mode='r')
 C,R,T,F,P,M=z['camera'],z['rot'],z['time'],z['focal'],z['init_mu'],z['init_mt'];train=z['train'];times=np.unique(T);anchors=np.unique(M);N=a.res;dev='cuda';rng=np.random.default_rng(18)
 # Sampling all rays and neighbor colors by plane, GPU vectorized.
 g=torch.tensor(pixel_grid(N),device=dev);PP=[];TT=[];CC=[];SS=[];stats=[]
 with torch.no_grad():
  for t in times[np.unique(np.round(np.linspace(0,len(times)-1,a.anchors)).astype(int))]:
   ii=np.flatnonzero(train & np.isclose(T,t));assert min(ii)>=60
   xyz=P[np.isclose(M[:,0],anchors[np.argmin(np.abs(anchors-t))])]
   for i in ii[np.unique(np.round(np.linspace(0,len(ii)-1,a.cams)).astype(int))]:
    v=(xyz-C[i])@R[i].T;uv=v[:,:2]/v[:,2:]*F[i];keep=(v[:,2]>.25)&(v[:,2]<5)&(np.abs(uv)<1.15).all(1)
    uv=uv[keep];dep=v[keep,2]
    dmin,dmax=np.quantile(dep,[.015,.985]);dmin=max(.25,dmin-.2);dmax=min(5.,dmax+.28)
    depths=torch.tensor(1/np.linspace(1/dmin,1/dmax,a.planes,dtype='f'),device=dev)
    # Weak SIFT depth prior in inverse depth, robust nearest five.
    _,near=cKDTree(uv).query(g.cpu().numpy().reshape(-1,2),k=5)
    ds=dep[near];prior=ds[:,0]*.55+np.median(ds,axis=1)*.45;prior=torch.tensor(prior.reshape(N,N),device=dev,dtype=torch.float32)
    c=torch.tensor(C[i],device=dev);r=torch.tensor(R[i],device=dev)
    ray=torch.cat((g/float(F[i]),torch.ones((N,N,1),device=dev)),dim=-1)@r
    pos=c+depths[:,None,None,None]*ray[None]
    ref=torch.from_numpy(np.array(I[i])).to(dev,dtype=torch.float32).permute(2,0,1)[None]/255.
    cand=sorted([j for j in ii if j!=i],key=lambda j:float(np.linalg.norm(C[j]-C[i])))[:a.neighbors]
    errors=[];valids=[]
    for j in cand:
     jc=torch.tensor(C[j],device=dev);jr=torch.tensor(R[j],device=dev)
     cam=(pos-jc)@jr.T;px=cam[...,0]/cam[...,2].clamp_min(.01)*float(F[j]);py=-cam[...,1]/cam[...,2].clamp_min(.01)*float(F[j])
     u=torch.stack((px,py),-1);valid=(u.abs()<=1).all(-1)&(cam[...,2]>.15)
     im=torch.from_numpy(np.array(I[j])).to(dev,dtype=torch.float32).permute(2,0,1)[None]/255.
     warp=F.grid_sample(im.expand(a.planes,-1,-1,-1),u,mode='bilinear',padding_mode='border',align_corners=False) if False else torch.nn.functional.grid_sample(im.expand(a.planes,-1,-1,-1),u,mode='bilinear',padding_mode='border',align_corners=False)
     err=(warp-ref).abs().mean(dim=1,keepdim=True)
     # 5x5 local support reduces pixelwise ambiguity, border-invalid candidates penalized.
     err=torch.nn.functional.avg_pool2d(err,5,1,2,count_include_pad=False)[:,0];err=err+~valid*.5
     errors.append(err);valids.append(valid)
    e=torch.stack(errors,dim=0);e=e.sort(dim=0).values
    # Robust aggregate over the best two neighbours, tie using sparse prior.
    cost=e[:min(3,len(cand))].mean(dim=0)+.035*(depths[:,None,None].reciprocal()-prior.reciprocal()[None]).abs()
    v2,best=cost.topk(2,dim=0,largest=False);depth=depths[best[0]]
    # Confidence-adaptive, smoothly fill textureless background with the prior.
    conf=(v2[1]-v2[0]).clamp_min(0)
    trust=(conf/.004).clamp(0,1)*((.16-v2[0])/.12).clamp(0,1)
    depth=prior*(1-trust*.85)+depth*trust*.85
    # Center sampled grid; use high-res decoded training colors.
    y=((np.arange(a.grid)+.5)*N/a.grid).astype(int).clip(0,N-1);x=y.copy();yy,xx=np.meshgrid(y,x,indexing='ij')
    dep2=depth[yy,xx].cpu().numpy().reshape(-1);xy=g[yy,xx].cpu().numpy().reshape(-1,2);p2=C[i]+np.column_stack((xy*dep2[:,None]/F[i],dep2))@R[i]
    clr=np.asarray(I[i])[yy,xx].reshape(-1,3).astype('f')/255.
    sig=dep2/F[i]*(2/a.grid)*.75
    PP.append(p2);TT.append(np.full((len(p2),1),t));CC.append(clr);SS.append(sig)
    stat={'cam':int(i//60),'time':float(t),'median_confidence':float(conf.median()),'mean_trust':float(trust.mean()),'median_depth':float(depth.median()),'prior_median':float(prior.median())};stats.append(stat);print(stat,flush=True)
 p=np.concatenate(PP).astype('f');mt=np.concatenate(TT).astype('f');clr=np.concatenate(CC).astype('f');sig=np.concatenate(SS).astype('f')
 i=rng.permutation(len(p));p=p[i];mt=mt[i];clr=clr[i];sig=sig[i]
 _,ix=np.unique(np.column_stack((np.round(p/.018),np.round(mt*10))),axis=0,return_index=True)
 p=p[ix];mt=mt[ix];clr=clr[ix];sig=sig[ix]
 np.savez_compressed(base/a.name,init_mu=p,init_mt=mt,init_color=clr,init_sigma=sig)
 (base/(a.name+'.json')).write_text(json.dumps({'args':vars(a),'count':len(p),'stats':stats},indent=2))
 print('mvs count',len(p),flush=True)
if __name__=='__main__':main()
