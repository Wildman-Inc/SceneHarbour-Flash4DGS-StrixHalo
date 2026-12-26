"""Independent experimental 4D Gaussian reconstructor based on paper equations.
No upstream Flash4DGS source or weights. Native Windows PyTorch ROCm gfx1151.
"""
import argparse, json, math, time, pathlib, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
BANDS=(1,4,9,16,32,48)
BG=np.array([.035,.047,.075],np.float32)
ROOT=pathlib.Path(__file__).resolve().parent

def camera(angle,elev=.17):
    C=np.array([3.8*np.sin(angle),elev*3.8,3.8*np.cos(angle)],np.float32)
    f=-C/np.linalg.norm(C); r=np.cross(f,[0,1,0]); r=r/np.linalg.norm(r); u=np.cross(r,f)
    return C,np.stack([r,u,f]).astype(np.float32)
def pixel_grid(n):
    a=(np.arange(n,dtype=np.float32)+.5)/n*2-1
    x,y=np.meshgrid(a,-a)
    return np.stack([x,y],-1)
def procedural_scene(C,R,t,n,focal=2.45):
    # Independent ray/sphere surface renderer (not the Gaussian model).
    g=pixel_grid(n); dirs=np.concatenate([g/focal,np.ones((n,n,1),np.float32)],-1)@R
    dirs/=np.linalg.norm(dirs,axis=-1,keepdims=True)
    objects=[
      (np.array([-.59+.60*t,.12+.13*np.sin(2*math.pi*t),.05]),.39,np.array([.92,.23,.12])),
      (np.array([.68-.51*t,-.15,.25-.35*t]),.32,np.array([.10,.65,.91])),
      (np.array([-.02,-.52,-.26]),.28,np.array([.32,.83,.41])),
      (np.array([.15+.10*np.sin(2*math.pi*t),.57,-.46]),.19,np.array([.96,.75,.19])),
    ]
    depth=np.full((n,n),1e6,np.float32); out=np.broadcast_to(BG,(n,n,3)).copy()
    for idx,(center,rad,col) in enumerate(objects):
        oc=C-center; b=dirs@oc; discr=b*b-(oc@oc-rad*rad)
        dist=-b-np.sqrt(np.maximum(discr,0)); hit=(discr>=0)&(dist>0)&(dist<depth)
        p=C+dist[...,None]*dirs; normal=(p-center)/rad
        light=np.array([-.4,.8,.45]);light=light/np.linalg.norm(light)
        lam=np.maximum(normal@light,0)
        half=light-dirs;half/=np.maximum(np.linalg.norm(half,axis=-1,keepdims=True),1e-8)
        spec=np.maximum(np.sum(normal*half,axis=-1),0)**18
        stripe=.82+.18*np.cos(12*normal[...,0]+4*normal[...,2]+idx)
        temporal=.85+.15*np.cos(2*math.pi*t+idx*.7)
        clr=(.34+.66*lam[...,None])*col*stripe[...,None]*temporal + .18*spec[...,None]
        out[hit]=np.clip(clr[hit],0,1); depth[hit]=dist[hit]
    return out.astype(np.float32)
def make_data(n):
    data=ROOT/('data' if n==48 else 'data_'+str(n)); data.mkdir(exist_ok=True)
    frames=[];C=[];R=[];T=[];tags=[]
    # Six training views, two held-out views; eight timestamps, plus interpolated times in test.
    for v in range(8):
        c,r=camera(2*math.pi*v/8,.20 if v%2==0 else .12)
        times=np.linspace(0,1,9) if v<6 else np.linspace(.0625,.9375,8)
        for ti,t in enumerate(times):
            im=procedural_scene(c,r,float(t),n)
            frames.append(im);C.append(c);R.append(r);T.append(t);tags.append(v<6)
            Image.fromarray(np.uint8(np.clip(im*255,0,255))).save(data/f'v{v:02d}_t{ti:02d}.png')
    np.savez(data/'views.npz',images=np.array(frames),camera=np.array(C),rot=np.array(R),time=np.array(T,np.float32),train=np.array(tags),focal=np.float32(2.45))
    return np.array(frames),np.array(C),np.array(R),np.array(T,np.float32),np.array(tags)
def init_from_masks(frames,C,R,T,tags,N):
    rng=np.random.default_rng(14); n=frames.shape[1]
    all_p=[];all_t=[];all_c=[]
    # Visual hull computed only using training images. No access to procedural object coordinates.
    gx=np.linspace(-1.1,1.1,20); gy=np.linspace(-1,1,20); gz=np.linspace(-.9,.9,20)
    grid=np.stack(np.meshgrid(gx,gy,gz,indexing='ij'),-1).reshape(-1,3)
    for t,k in zip((0,.5,1),(N//3,N//3,N-2*(N//3))):
        inds=np.where(tags & np.isclose(T,t))[0]; votes=np.zeros(len(grid)); colors=np.zeros((len(grid),3)); weight=np.zeros(len(grid))
        for idx in inds:
            xyz=(grid-C[idx])@R[idx].T
            uv=xyz[:,:2]/xyz[:,2:]*2.45
            ix=np.clip(((uv[:,0]+1)*.5*n).astype(int),0,n-1); iy=np.clip(((1-uv[:,1])*.5*n).astype(int),0,n-1)
            col=frames[idx,iy,ix]; mask=(np.linalg.norm(col-BG,axis=-1)>.055)&(np.abs(uv)<1).all(1)
            votes+=mask; colors+=col*mask[:,None]; weight+=mask
        sel=np.flatnonzero(votes>=max(3,len(inds)-1))
        if len(sel)<k:sel=np.argsort(votes)[-max(k,30):]
        chosen=rng.choice(sel,k,replace=len(sel)<k)
        all_p.append(grid[chosen]+rng.normal(0,.032,(k,3)));all_t.append(np.full((k,1),t));all_c.append(colors[chosen]/np.maximum(weight[chosen,None],1))
    return (np.concatenate(all_p).astype(np.float32),np.concatenate(all_t).astype(np.float32),np.concatenate(all_c).astype(np.float32))
def harmonic(d):
    # Orthonormal real SH using associated Legendre recurrence, ordered by l then m.
    x,y,z=d.unbind(-1); z=z.clamp(-.999999,.999999); az=torch.atan2(y,x)
    q={}; root=torch.sqrt(torch.clamp(1-z*z,min=1e-8)); q[0,0]=torch.ones_like(z)
    for m in range(1,4):q[m,m]=-(2*m-1)*root*q[m-1,m-1]
    for m in range(3):
        q[m+1,m]=(2*m+1)*z*q[m,m]
        for l in range(m+2,4): q[l,m]=((2*l-1)*z*q[l-1,m]-(l+m-1)*q[l-2,m])/(l-m)
    ys=[]
    for l in range(4):
        for m in range(-l,l+1):
            a=abs(m); norm=math.sqrt((2*l+1)/(4*math.pi)*math.factorial(l-a)/math.factorial(l+a))
            s=q[l,a]*norm
            if m<0:s=s*math.sqrt(2)*torch.sin(a*az)
            if m>0:s=s*math.sqrt(2)*torch.cos(a*az)
            ys.append(s)
    return torch.stack(ys,-1)
class Model(nn.Module):
    def __init__(self,init,dev,dense=False):
        super().__init__(); p,t,col=init; N=len(p)
        def par(x):return nn.Parameter(torch.as_tensor(x,device=dev,dtype=torch.float32).clone())
        self.mu=par(p); self.mt=par(t); self.vel=par(np.zeros_like(p));self.ls=par(np.full_like(p,math.log(.13)))
        self.off=par(np.zeros_like(p));self.lt=par(np.full_like(t,math.log(.36)))
        self.opacity=par(np.full_like(t,-.08))
        co=np.zeros((N,48,3),np.float32);co[:,0]=(col-.5)/.2820947918
        self.beta=par(co);self.register_buffer('levels',torch.full((N,),5 if dense else 0,device=dev,dtype=torch.long))
        self.register_buffer('sizes',torch.tensor(BANDS,device=dev))
    def cov(self):
        a,b,c=self.off.unbind(-1); s=self.ls.clamp(-4.6,.0).exp();x,y,z=s.unbind(-1);zero=torch.zeros_like(x)
        L=torch.stack([x,zero,zero,a,y,zero,b,c,z],-1).reshape(-1,3,3)
        return L@L.transpose(-1,-2)
    def color(self,mean,cam,t,probe=None,j=0,eligible=None,compact=False):
        d=F.normalize(mean-cam,dim=-1);Y=harmonic(d);dt=(t-self.mt[:,0])*2*math.pi
        if compact:
            col=torch.zeros_like(mean)+.5
            for lev in range(6):
                ids=torch.where(self.levels==lev)[0]; sz=BANDS[lev]
                if ids.numel()==0:continue
                b=Y[ids,:min(16,sz)]
                if sz>=32:b=torch.cat((b,Y[ids]*dt[ids,None].cos()),-1)
                if sz==48:b=torch.cat((b,Y[ids]*(2*dt[ids,None]).cos()),-1)
                col[ids]+=(b[...,None]*self.beta[ids,:sz]).sum(1)
            return col
        phi=torch.cat((Y,Y*dt[:,None].cos(),Y*(2*dt[:,None]).cos()),-1)
        mask=torch.arange(48,device=mean.device)[None,:]<self.sizes[self.levels,None]
        col=.5+(phi[...,None]*self.beta*mask[...,None]).sum(1)
        if probe is not None:col=col+(phi[:,BANDS[j-1]:BANDS[j],None]*probe).sum(1)*eligible[:,None]
        return col
    def render(self,cam,R,t,grid,focal,probe=None,j=0,eligible=None,compact=False):
        # Exact conditional moments of a joint 4D Gaussian parameterized by time scale,
        # conditional covariance and x|t regression vector. No 4D rotor needed.
        dt=t-self.mt;mean=self.mu+self.vel*dt; C=self.cov()
        xyz=(mean-cam)@R.T; X,Y,Z=xyz.unbind(-1); Z=Z.clamp(min=.15)
        p=focal*torch.stack([X/Z,Y/Z],-1)
        o=torch.zeros_like(Z); jaco=focal*torch.stack([1/Z,o,-X/Z.square(),o,1/Z,-Y/Z.square()],-1).reshape(-1,2,3)
        proj=jaco@R@C@R.T@jaco.transpose(-1,-2)
        blur=(1.4/grid.shape[0])**2
        a=proj[:,0,0]+blur;b=proj[:,0,1];c=proj[:,1,1]+blur;det=(a*c-b*b).clamp_min(1e-10)
        diff=grid.reshape(1,-1,2)-p[:,None];dx,dy=diff.unbind(-1)
        q=(c[:,None]*dx.square()-2*b[:,None]*dx*dy+a[:,None]*dy.square())/det[:,None]
        temporal=(-.5*(dt/self.lt.clamp(-4,1.0).exp()).square()).exp()
        alpha=(self.opacity.sigmoid()*temporal*(-.5*q.clamp_min(0)).exp()).clamp(0,.985)
        col=self.color(mean,cam,t,probe,j,eligible,compact)
        ids=torch.argsort(Z);alpha=alpha[ids];col=col[ids]
        one=1-alpha;trans=torch.cat((torch.ones_like(one[:1]),one[:-1]),dim=0).cumprod(dim=0)
        w=alpha*trans;rgb=w.T@col+(1-w.sum(0)[:,None])*torch.as_tensor(BG,device=Z.device)
        return rgb.reshape(*grid.shape[:2],3)
def loss(a,b):
    x=a.permute(2,0,1)[None];y=b.permute(2,0,1)[None]
    pool=lambda z:F.avg_pool2d(z,7,1,3,count_include_pad=False)
    m=pool(x);n=pool(y);v=pool(x*x)-m*m;w=pool(y*y)-n*n;s=pool(x*y)-m*n
    ssim=((2*m*n+.0001)*(2*s+.0009)/((m*m+n*n+.0001)*(v+w+.0009))).mean()
    return .8*(a-b).abs().mean()+.2*(1-ssim)
def run(args):
    torch.manual_seed(10);np.random.seed(10);random.seed(10);torch.set_num_threads(4)
    dev=torch.device('cuda' if args.device=='gpu' else 'cpu')
    if args.device=='gpu' and (not torch.cuda.is_available() or torch.version.hip is None):raise RuntimeError('AMD ROCm device required; no CPU fallback')
    sync=lambda: torch.cuda.synchronize() if dev.type=='cuda' else None
    device_info=str(torch.cuda.get_device_properties(0)) if dev.type=='cuda' else 'CPU'
    print(device_info,flush=True)
    datafile=ROOT/getattr(args,'dataset',None) if getattr(args,'dataset',None) else ROOT/('data' if args.res==48 else 'data_'+str(args.res))/'views.npz'
    if not datafile.exists() or args.regenerate: arrays=make_data(args.res)
    else:
        z=np.load(datafile);arrays=(z['images'],z['camera'],z['rot'],z['time'],z['train'])
        if arrays[0].shape[1]!=args.res:raise RuntimeError('Resolution mismatch: use --regenerate')
    frames,C,R,T,tags=arrays
    focal=np.full(len(T),2.45,np.float32)
    if getattr(args,'dataset',None):
        z=np.load(datafile)
        focal=z['focal'] if z['focal'].ndim else np.full(len(T),float(z['focal']),np.float32)
        pts,mt,clr=z['init_mu'],z['init_mt'],z['init_color']
        rng=np.random.default_rng(14);groups=np.unique(mt[:,0]);picked=[]
        for i,t in enumerate(groups):
            gs=np.flatnonzero(np.isclose(mt[:,0],t));count=args.points//len(groups)+(args.points%len(groups) if i==len(groups)-1 else 0)
            picked.extend(rng.choice(gs,count,replace=len(gs)<count).tolist())
        init=(pts[picked],mt[picked],clr[picked])
    else:
        init=init_from_masks(*arrays,args.points)
    im=torch.tensor(frames,device=dev);ca=torch.tensor(C,device=dev);rot=torch.tensor(R,device=dev);ts=torch.tensor(T,device=dev)
    grid=torch.tensor(pixel_grid(args.res),device=dev);train=np.flatnonzero(tags);test=np.flatnonzero(~tags)
    if args.prune_indices:
        kept=np.array(json.loads(pathlib.Path(args.prune_indices).read_text())['kept'],int)
        assert len(kept)>=12 and set(kept).issubset(set(train))
        train=kept
    out=ROOT/'outputs'/args.name;out.mkdir(parents=True,exist_ok=True)
    def render(m,i,**kw):return m.render(ca[i],rot[i],ts[i],grid,float(focal[i]),**kw)
    def eval_loss(m,inds,**kw):return torch.stack([loss(render(m,int(i),**kw),im[int(i)]) for i in inds]).mean()
    rng=np.random.default_rng(427)
    # Identical optimization sequence for both variants; hold-out cameras never used in allocation.
    schedule=(np.concatenate([rng.permutation(train) for _ in range((args.steps+len(train)-1)//len(train))])[:args.steps] if args.cover_all_views else rng.choice(train,args.steps,replace=True))
    results={}
    for dense in ([False,True] if args.compare else [False]):
        mode='uniform' if dense else 'verified'; torch.manual_seed(10)
        if getattr(args,'sparse',False):
            from sparse_train import SparseModel
            m=SparseModel(init,dev,dense and not args.uniform_progressive,tile=16,chunk=getattr(args,'sparse_chunk',8))
        else:m=Model(init,dev,dense and not args.uniform_progressive)
        if getattr(args,'dataset',None) and 'init_sigma' in z.files and args.use_init_sigma:
            with torch.no_grad():m.ls.copy_(torch.as_tensor(np.log(z['init_sigma'][picked]),device=dev)[:,None].expand(-1,3))
        elif getattr(args,'initial_sigma',None):
            with torch.no_grad():m.ls.fill_(math.log(args.initial_sigma))
        with torch.no_grad():
            if args.opacity_init is not None:m.opacity.fill_(args.opacity_init)
            if args.temporal_sigma is not None:m.lt.fill_(math.log(args.temporal_sigma))
            valinds=np.random.default_rng(501).choice(train,min(6,len(train)),replace=False)
            initial=float(eval_loss(m,valinds))
            best_loss=initial;best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
            initial_psnr=float(np.mean([-10*np.log10(max(float((render(m,int(q))-im[int(q)]).square().mean()),1e-12)) for q in valinds]))
            print('INIT internal train loss',initial,'PSNR',initial_psnr,flush=True)
        opt=torch.optim.Adam([{'params':[m.mu,m.vel,m.mt],'lr':args.geom_lr},{'params':[m.ls,m.lt,m.off,m.opacity],'lr':args.geom_lr},{'params':[m.beta],'lr':args.color_lr}])
        events=[]; attempts=np.zeros(5,int)
        start=time.perf_counter();sync()
        for step,i in enumerate(schedule,1):
            if dense and args.uniform_progressive:
                m.levels.fill_(min(5,step//max(1,args.steps//8)))
            opt.zero_grad(set_to_none=True)
            pred=render(m,int(i));L=loss(pred,im[int(i)])
            # Tiny regularization to prevent degenerate covariance and unbounded temporal motion.
            L=L+.0001*m.vel.square().mean()+.0003*m.off.square().mean()
            if getattr(args,'fg_weight',0):
                fg=(im[int(i)]-torch.as_tensor(BG,device=dev)).square().sum(-1)>.004
                L=L+args.fg_weight*((pred-im[int(i)]).abs()*fg[...,None]).sum()/(fg.sum().clamp_min(1)*3)
            L.backward()
            if step<=args.freeze_geometry:
                for par in (m.mu,m.vel,m.mt,m.ls,m.lt,m.off):par.grad=None
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
            opt.step()
            if args.clamp_dc:
                with torch.no_grad():m.beta[:,0].clamp_(-.5/.2820947918,.5/.2820947918)
            with torch.no_grad():
                m.mt.clamp_(-.3,1.3);m.ls.clamp_(-4.4,-.2);m.lt.clamp_(-3.0,.5);m.off.clamp_(-.4,.4);m.vel.clamp_(-2,2)
            if not dense and step>=args.grow_start and step%args.grow_every==0:
                # Equation 3-8. Three disjoint sets of TRAIN observations, never final test.
                levels=m.levels.detach().cpu().numpy();possible=[b for b in range(1,6) if np.any(levels==b-1)]
                if possible:
                    j=min(possible,key=lambda b:(attempts[b-1],b));attempts[j-1]+=1
                    indices=np.random.default_rng(22000+step).choice(train,12,replace=False)
                    W,Rset,V=indices[:8],indices[8:10],indices[10:12]
                    assert len(set(indices))==12
                    elig=m.levels==j-1; grad=[]
                    for q in W:
                        delta=torch.zeros((len(levels),BANDS[j]-BANDS[j-1],3),device=dev,requires_grad=True)
                        value=loss(render(m,int(q),probe=delta,j=j,eligible=elig),im[int(q)])
                        g=torch.autograd.grad(value,delta)[0];grad.append(g.detach())
                    G=torch.stack(grad);Gsum=G.sum(0);ener=G.square().sum((2,3));visible=(ener>1e-20).sum(0)
                    den=(visible-1).clamp_min(1)*ener.sum(0)
                    rho=((Gsum.square().sum((1,2))-ener.sum(0))/den.clamp_min(1e-20)).clamp(-1,1)
                    sel=elig & (visible>=2) & (rho>0); norm=Gsum.square().sum((1,2)).sqrt().clamp_min(1e-15)
                    proposal=-args.radius*rho.clamp_min(0).sqrt()[:,None,None]*Gsum/norm[:,None,None]
                    # Frozen joint update evaluated on R then V with fixed coefficients.
                    with torch.no_grad():
                        oldR=float(eval_loss(m,Rset));newR=float(eval_loss(m,Rset,probe=proposal,j=j,eligible=sel))
                        oldV=newV=None
                        if newR<oldR*(1-args.margin):
                            oldV=float(eval_loss(m,V));newV=float(eval_loss(m,V,probe=proposal,j=j,eligible=sel))
                        accept=oldV is not None and newV<oldV*(1-args.margin) and bool(sel.any())
                        if accept:
                            m.beta[sel,BANDS[j-1]:BANDS[j]]=proposal[sel];m.levels[sel]+=1
                        ev=dict(step=step,band=j,candidates=int(sel.sum()),accepted=bool(accept),check_before=oldR,check_after=newR,audit_before=oldV,audit_after=newV,
                                probe=W.tolist(),check=Rset.tolist(),audit=V.tolist());events.append(ev)
                    print(mode,'gate',ev,flush=True)
            if args.keep_best and (step%50==0 or step==args.steps):
                with torch.no_grad():
                    score=float(eval_loss(m,valinds))
                    print('internal train checkpoint',step,score,flush=True)
                    if score<best_loss:
                        best_loss=score;best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
            if step%20==0 or step==1:print(mode,step,'loss',float(L.detach()),'levels',torch.bincount(m.levels,minlength=6).tolist(),flush=True)
        if args.keep_best:m.load_state_dict(best_state)
        sync();train_s=time.perf_counter()-start
        with torch.no_grad():
            mse=[];parity=[];preds=[]
            for i in test:
                pred=render(m,int(i),compact=True);raw=render(m,int(i));parity.append(float((pred-raw).abs().max()));pred=pred.clamp(0,1)
                mse.append(float((pred-im[int(i)]).square().mean())); preds.append(pred.cpu().numpy())
            # Dense tensor training reference vs grouped-prefix inference. Same solution, no fused HIP kernel.
            frametimes=[]
            for compact in (False,True):
                for i in test[:2]:render(m,int(i),compact=compact)
                sync();tic=time.perf_counter()
                for k in range(2):
                    for i in test:render(m,int(i),compact=compact)
                sync();frametimes.append((time.perf_counter()-tic)/(2*len(test)))
            levels=m.levels.cpu().numpy();b=m.beta.cpu().numpy();counts=np.asarray(BANDS)[levels]
            offsets=np.concatenate(([0],np.cumsum(counts))).astype(np.int32)
            geom={k:getattr(m,k).detach().cpu().numpy() for k in ('mu','mt','vel','ls','off','lt','opacity')}
            flat=np.concatenate([b[i,:k] for i,k in enumerate(counts)])
            export=out/f'{mode}_4dgs.npz';np.savez(export,**geom,levels=levels.astype(np.uint8),offsets=offsets,coefficients=flat,format='independent-4dgs-cps-v1')
            # Reload CPS, reconstruct model and prove render parity for an unseen frame.
            z=np.load(export);m2=Model(init,dev)
            for k in geom:getattr(m2,k).copy_(torch.tensor(z[k],device=dev))
            m2.levels.copy_(torch.tensor(z['levels'],device=dev));m2.beta.zero_()
            for i in range(len(levels)):m2.beta[i,:counts[i]]=torch.tensor(z['coefficients'][offsets[i]:offsets[i+1]],device=dev)
            reload_error=float((render(m2,int(test[0]),compact=True)-render(m,int(test[0]),compact=True)).abs().max())
            assert reload_error<1e-5 and max(parity)<1e-5
            assert all(not a['accepted'] or (a['check_after']<a['check_before']*(1-args.margin) and a['audit_after']<a['audit_before']*(1-args.margin)) for a in events)
            gif=[];gtgif=[];comp=[]
            for k,i in enumerate(test):
                pi=Image.fromarray(np.uint8(preds[k]*255));gi=Image.fromarray(np.uint8(frames[i]*255))
                pi.save(out/f'{mode}_heldout_{k:02d}.png');gif.append(pi.resize((args.res*5,args.res*5),Image.Resampling.NEAREST));gtgif.append(gi)
            gif[0].save(out/f'{mode}_heldout.gif',save_all=True,append_images=gif[1:min(16,len(gif))],duration=115,loop=0)
            panel=Image.new('RGB',(args.res*8,args.res*2))
            for k in range(8):panel.paste(gtgif[k],(k*args.res,0));panel.paste(Image.fromarray(np.uint8(preds[k]*255)),(k*args.res,args.res))
            panel.resize((args.res*16,args.res*4),Image.Resampling.NEAREST).save(out/f'{mode}_comparison.png')
            res=dict(variant=mode,device=device_info,hip=torch.version.hip,torch=torch.__version__,nprims=len(levels),resolution=args.res,train_views=len(train),test_views=len(test),steps=args.steps,unique_train_observations=len(np.unique(schedule)),seconds=train_s,initial_internal_train_PSNR=initial_psnr,best_internal_train_loss=best_loss,
                     mean_PSNR_dB=float(np.mean(-10*np.log10(np.maximum(np.array(mse),1e-12)))),mean_MSE=float(np.mean(mse)),level_counts=np.bincount(levels,minlength=6).tolist(),
                     active_non_dc_fraction=float((counts-1).mean()/47),coefficient_rows=int(sum(counts)),dense_rows=len(levels)*48,checkpoint_bytes=export.stat().st_size,
                     compact_render_fps=1/frametimes[1],dense_eval_fps=1/frametimes[0],compact_dense_max_delta=max(parity),reload_max_delta=reload_error,events=events)
            results[mode]=res
            (out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
            print('RESULT',json.dumps({k:v for k,v in res.items() if k!='events'}),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['gpu','cpu'],default='gpu');ap.add_argument('--res',type=int,default=48);ap.add_argument('--points',type=int,default=96);ap.add_argument('--steps',type=int,default=240);ap.add_argument('--grow-start',type=int,default=40);ap.add_argument('--grow-every',type=int,default=20);ap.add_argument('--radius',type=float,default=.05);ap.add_argument('--margin',type=float,default=1e-4);ap.add_argument('--name',default='rdna35');ap.add_argument('--compare',action='store_true');ap.add_argument('--regenerate',action='store_true');ap.add_argument('--uniform-progressive',action='store_true');ap.add_argument('--prune-indices');ap.add_argument('--geom-lr',type=float,default=.008);ap.add_argument('--color-lr',type=float,default=.02);ap.add_argument('--dataset');ap.add_argument('--sparse',action='store_true');ap.add_argument('--sparse-chunk',type=int,default=8);ap.add_argument('--initial-sigma',type=float);ap.add_argument('--fg-weight',type=float,default=0);ap.add_argument('--use-init-sigma',action='store_true');ap.add_argument('--opacity-init',type=float);ap.add_argument('--temporal-sigma',type=float);ap.add_argument('--freeze-geometry',type=int,default=0);ap.add_argument('--keep-best',action='store_true');ap.add_argument('--clamp-dc',action='store_true');ap.add_argument('--cover-all-views',action='store_true')
    run(ap.parse_args())
