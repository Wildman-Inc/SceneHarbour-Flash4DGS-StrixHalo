"""Stage16 independent mathematical SO(4) Gaussian coordinates.
Reference: Flash4DGS f7fb067 (Apache-2.0), no source copied.
Quaternion layout scalar-first, reverse basis to spatial xyz + temporal t.
"""
import math
import torch
from stage4_train import KEYS,D,State
from stage15_ops import OfficialAligned,adam_dll,ptr,chk
from stage13_native_raster import project as conditional_project

def hamilton(a,b):
    s=a[...,0:1];v=a[...,1:];t=b[...,0:1];w=b[...,1:]
    return torch.cat((s*t-(v*w).sum(-1,keepdim=True),s*w+t*v+torch.cross(v.expand_as(s*w),w.expand_as(s*w),dim=-1)),-1)

def rotation(l,r):
    l=torch.nn.functional.normalize(l,dim=-1);r=torch.nn.functional.normalize(r,dim=-1)
    c=r*torch.tensor([1.,-1.,-1.,-1.],device=r.device,dtype=r.dtype)
    basis=torch.eye(4,device=l.device,dtype=l.dtype)[None,:,:].expand(len(l),-1,-1)
    return hamilton(hamilton(l[:,None,:],basis),c[:,None,:]).transpose(1,2).flip((1,2))

def factor(p):
    return rotation(p['vel'],p['off'])*torch.cat((p['ls'],p['lt']),1).exp()[:,None,:]

def physical(p):
    # Orthogonal projection of the spatial factor orthogonal to the time row
    # avoids subtractive covariance cancellation at small temporal widths.
    A=factor(p);b=A[:,3,:];var=b.square().sum(1).clamp_min(1e-14)
    v=(A[:,:3,:]*b[:,None,:]).sum(2)/var[:,None]
    B=A[:,:3,:]-v[:,:,None]*b[:,None,:]
    # Stable row-wise Gram-Schmidt, equals Cholesky of conditional covariance.
    x=B[:,0,:];y=B[:,1,:];z=B[:,2,:]
    a=x.square().sum(1).clamp_min(1e-14).sqrt();u=x/a[:,None]
    d=(y*u).sum(1);e=(z*u).sum(1)
    yy=y-d[:,None]*u;bb=yy.square().sum(1).clamp_min(1e-14).sqrt();w=yy/bb[:,None]
    f=(z*w).sum(1);zz=z-e[:,None]*u-f[:,None]*w
    cc=zz.square().sum(1).clamp_min(1e-14).sqrt()
    return {**p,'vel':v,'off':torch.stack((d,e,f),1),'ls':torch.stack((a,bb,cc),1).log(),'lt':(.5*var.log())[:,None]}

def project(p,*args,**kwargs):
    return conditional_project(physical(p),*args,**kwargs)

class SO4(OfficialAligned):
    def __init__(self,args):
        super().__init__(args);self._cache=None
        if not args.resume:
            # Controlled experiment starts isotropic spatial covariance, zero velocity.
            assert self.p['off'].abs().max()<1e-8 and self.p['vel'].abs().max()<1e-8
            for k in ('vel','off'):
                self.p[k]=torch.zeros((self.N,4),device=D);self.p[k][:,0]=1
                self.m1[k]=torch.zeros_like(self.p[k]);self.m2[k]=torch.zeros_like(self.p[k])
        assert self.p['vel'].shape==(self.N,4) and self.p['off'].shape==(self.N,4)
    @torch.no_grad()
    def phys(self):
        if self._cache is None:self._cache=physical(self.p)
        return self._cache
    def invalidate(self): self._cache=None
    @torch.no_grad()
    def candidates(self,*args):
        raw=self.p;v=self.phys();self.p=v
        try:return State.candidates(self,*args)
        finally:self.p=raw
    @torch.no_grad()
    def mask(self,keep):
        self.invalidate();super().mask(keep)
    @torch.no_grad()
    def save_model(self,path):
        raw=self.p;v=self.phys();self.p=v
        try:State.save_model(self,path)
        finally:self.p=raw
    @torch.no_grad()
    def topology(self,extent,step):
        n=self.N;dev=self.levels.device
        g=self.gradscore/self.gradcnt.clamp_min(1);eligible=torch.where(g>=.0002)[0]
        rad=self.p['ls'][eligible].exp().amax(1)
        clone=eligible[rad<=.01*extent];split=eligible[rad>.01*extent]
        predicted=n+len(clone)+len(split)
        if predicted>3_000_000:raise RuntimeError(f'point safety limit {predicted}')
        owner=torch.cat((clone,split.repeat(2)))
        if len(owner):
            ch={k:p[owner].clone() for k,p in self.p.items()}
            if len(split):
                j=len(clone);sid=split.repeat(2);gen=torch.Generator(device=dev).manual_seed(14015+step)
                A=factor({k:v[sid] for k,v in self.p.items()})
                dx=(A@torch.randn((len(sid),4,1),device=dev,generator=gen)).squeeze(2)
                ch['mu'][j:]+=dx[:,:3];ch['mt'][j:]+=dx[:,3:]
                ch['ls'][j:]-=math.log(1.6);ch['lt'][j:]-=math.log(1.6)
            for k in KEYS:
                self.p[k]=torch.cat((self.p[k],ch[k]));self.m1[k]=torch.cat((self.m1[k],torch.zeros_like(ch[k])));self.m2[k]=torch.cat((self.m2[k],torch.zeros_like(ch[k])));self.counter[k]=torch.cat((self.counter[k],torch.zeros(len(owner),device=dev,dtype=torch.int32)))
            self.static=torch.cat((self.static,self.static[owner]));self.levels=torch.cat((self.levels,self.levels[owner]));self.N=len(self.levels)
        rm=self.p['opacity'].sigmoid().flatten()<.005;rm[split]=True
        assert not bool(rm.all());keep=~rm;newidx=torch.cumsum(keep.long(),0)-1;mapping=torch.where(keep[:n],newidx[:n],-1)
        self.init_scores();self.invalidate()
        if bool(rm.any()):self.mask(keep)
        return mapping,{'step':step,'type':'SO4_stock_clone_split_prune','before':n,'after':self.N,'clones':len(clone),'split_parents':len(split),'newborns':len(owner),'opacity_pruned':int(rm.sum())-len(split)}

@torch.no_grad()
def dense_update(st,records,rows,lr,step,rest_step):
    ids=torch.cat([r[0] for r in records]);stream=torch.cuda.current_stream().cuda_stream
    for k in KEYS:
        a=torch.cat([r[1][k] for r in records]);g=torch.zeros((st.N,)+tuple(a.shape[1:]),device=D);g.index_add_(0,ids,a)
        assert torch.isfinite(g).all(),k
        p=st.p[k];m=st.m1[k];v=st.m2[k]
        if k in ('vel','off'):
            # Actual dimensionless Adam on two raw quaternions (normalization occurs in forward).
            m.mul_(.9).add_(g,alpha=.1);v.mul_(.999).addcmul_(g,g,value=.001)
            p.addcdiv_(m,v.sqrt()/math.sqrt(1-.999**step)+1e-15,value=-.001/(1-.9**step));st.counter[k].fill_(step)
        else:
            chk(adam_dll().stage15_dense_adam(ptr(p),ptr(m),ptr(v),ptr(st.counter[k]),ptr(g),ptr(st.levels),ptr(st.p['ls']),ptr(st.p['lt']),st.N,g[0].numel(),p[0].numel(),KEYS.index(k),step,rest_step,lr[k],.00025,stream))
    st.invalidate()

@torch.no_grad()
def prune_camera(st,rig,S):
    p=st.phys();t=p['mt'].flatten();sig=p['lt'].exp().flatten();span=math.sqrt(-2*math.log(.05))*sig;lo=(t-span).clamp(0,1);hi=(t+span).clamp(0,1)
    ok=(t+span>=0)&(t-span<=1)&(torch.ceil(lo*299)<=torch.floor(hi*299))
    near=torch.full_like(t,1e8);v=p['vel'];a=p['mu'];vv=(v*v).sum(1).clamp_min(1e-12)
    for cam in rig.c:
        opt=(-(a-cam)*v).sum(1)/vv;opt=torch.maximum(lo-t,torch.minimum(hi-t,opt));near=torch.minimum(near,(a-cam+v*opt[:,None]).norm(dim=1))
    travel=(hi-lo)*v.norm(dim=1);rm=(~ok)|(near<.5*S)|((travel>1.5*S)&(near<1.25*S));n=int(rm.sum())
    if n:st.mask(~rm)
    return n
