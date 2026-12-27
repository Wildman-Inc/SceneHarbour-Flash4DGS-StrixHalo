"""Independent torch projection + differentiable native HIP full-image tile raster.
Gradients are exact locally, with discrete support/depth order frozen like ordinary splatting.
"""
import ctypes as ct, math, numpy as np,torch
import torch.nn.functional as F
from stage4_train import ROOT,D,W,H,cov_factor,BANDS
from reconstruct import harmonic
P=ct.c_void_p;I=ct.c_int;L=ct.c_longlong;S=ct.c_size_t
DLL=None

def dll():
 global DLL
 if DLL is not None:return DLL
 d=ct.CDLL(str(ROOT/'rdna_train_raster.dll'))
 for name,args,res in [('rdna_pairs_count',[P,I,I,I,I,P,P],I),('rdna_emit_packed',[P,I,I,I,I,P,P,P],I),('rdna_sort_workspace',[P,P,S],S),('rdna_sort_packed',[P,S,P,P,S,P],I),('rdna_train_forward',[P,P,L,P,I,I,P,P,P,P],I),('rdna_train_backward',[P,P,P,I,I,P,P,P,P,P],I),('rdna_compose_packed',[P,P,L,P,I,I,P,I,P],I)]:
  f=getattr(d,name);f.argtypes=args;f.restype=res
 DLL=d;return d

def ptr(x):return x.data_ptr()
def chk(x):
 if x:raise RuntimeError(f'HIP raster error {x}')
class NativeRaster(torch.autograd.Function):
 @staticmethod
 def forward(ctx,p,drawn,h,w):
  d=dll();n=len(p);assert 0<n<=2**20 and ((h+15)//16)*((w+15)//16)<=8192 and p.shape==(n,12) and p.dtype==torch.float32 and p.is_contiguous()
  stream=torch.cuda.current_stream().cuda_stream;counts=torch.empty(n,device=D,dtype=torch.int64);chk(d.rdna_pairs_count(ptr(p),n,h,w,16,ptr(counts),stream));cum=counts.cumsum(0);pairs=int(cum[-1].item());assert 0<=pairs<=32_000_000
  keys=torch.empty(max(1,pairs),device=D,dtype=torch.int64);sort=torch.empty_like(keys);ranges=torch.empty(((h+15)//16)*((w+15)//16)+1,device=D,dtype=torch.int64)
  if pairs:
   chk(d.rdna_emit_packed(ptr(p),n,h,w,16,ptr(cum),ptr(keys),stream));size=d.rdna_sort_workspace(ptr(keys),ptr(sort),pairs);assert size>0;scratch=torch.empty(size,device=D,dtype=torch.uint8);chk(d.rdna_sort_packed(ptr(scratch),size,ptr(keys),ptr(sort),pairs,stream))
  out=torch.empty((h,w,3),device=D);tr=torch.empty((h,w),device=D);last=torch.empty((h,w),device=D,dtype=torch.int32);chk(d.rdna_train_forward(ptr(p),ptr(sort),pairs,ptr(ranges),h,w,ptr(out),ptr(tr),ptr(last),stream));ctx.save_for_backward(p,sort,ranges,tr,last);ctx.h=h;ctx.w=w;ctx.drawn=drawn;return out
 @staticmethod
 def backward(ctx,g):
  p,sort,ranges,tr,last=ctx.saved_tensors;d=dll();gp=torch.zeros_like(p);stream=torch.cuda.current_stream().cuda_stream;g=g.contiguous();chk(d.rdna_train_backward(ptr(p),ptr(sort),ptr(ranges),ctx.h,ctx.w,ptr(tr),ptr(last),ptr(g),ptr(gp),stream));ctx.drawn.copy_(gp[:,5]>0);gp[:,5]=0;return gp,None,None,None

def project(p,levels,cam,R,t,fo,h=H,w=W):
 dt=t-p['mt'];mean=p['mu']+p['vel']*dt;L=cov_factor(p);C=L@L.transpose(-1,-2);X,Y,Z=((mean-cam)@R.T).unbind(-1);z=Z.clamp_min(.2);fx=fo*h/w;fy=fo;px=fx*X/z;py=fy*Y/z;zero=torch.zeros_like(z);cx=(X/z).clamp(-1.3/fx,1.3/fx);cy=(Y/z).clamp(-1.3/fy,1.3/fy);j0=fx*torch.stack((1/z,zero,-cx/z),-1);j1=fy*torch.stack((zero,1/z,-cy/z),-1);J=torch.stack((j0,j1),1)@R;proj=J@C@J.transpose(-1,-2);a=proj[:,0,0]+1.2/w**2;b=proj[:,0,1];c=proj[:,1,1]+1.2/h**2;det=(a*c-b*b).clamp_min(1e-24);ia=c/det;ib=-b/det;ic=a/det;marg=(-.5*(dt/p['lt'].exp()).square()).exp().flatten();alpha=p['opacity'].sigmoid().flatten()*marg;alpha=torch.where((marg>=.05)&(Z>.2),alpha,torch.zeros_like(alpha))
 color=.5+.282094791773878*p['beta'][:,0]
 # Compute active prefixes only; grouped Torch geometry remains differentiable.
 for lv,nr in enumerate(BANDS[1:],1):
  if nr>p['beta'].shape[1]:break
  sel=torch.where(levels==lv)[0]
  if not len(sel):continue
  Ylm=harmonic(F.normalize(p['mu'][sel]-cam,dim=-1));phase=2*math.pi*dt[sel];phi=Ylm[:,:min(nr,16)]
  if nr>=32:phi=torch.cat((phi,Ylm*phase.cos()),1)
  if nr>=48:phi=torch.cat((phi,Ylm*(phase*2).cos()),1)
  val=.5+(p['beta'][sel,:nr]*phi[...,None]).sum(1);color=color.index_copy(0,sel,val)
 color=color.clamp_min(0);qmax=(2*torch.log((alpha.detach()*255).clamp_min(1))).clamp(0,40);rx=(qmax*a.detach()).clamp_min(0).sqrt();ry=(qmax*c.detach()).clamp_min(0).sqrt();return torch.cat((torch.stack((px,py,ia,ib,ic,z.detach(),alpha),1),color,torch.stack((rx,ry),1)),1).contiguous()

def render(p,levels,cam,R,t,fo,h=H,w=W):
 proj=project(p,levels,cam,R,t,fo,h,w);drawn=torch.zeros(len(proj),device=D,dtype=torch.bool);im=NativeRaster.apply(proj,drawn,h,w);return im,drawn

def selftest():
 torch.manual_seed(1304);h=w=16;n=7;d=torch.zeros((n,12),device=D);d[:,:2]=torch.rand((n,2),device=D)*.1-.05;d[:,2]=1.1;d[:,3]=.1;d[:,4]=1.3;d[:,5]=torch.arange(n,device=D)+1;d[:,6]=torch.rand(n,device=D)*.25+.15;d[:,7:10]=torch.rand(n,3,device=D);d[:,10:12]=3
 # All points overlap single tile, alpha well within thresholds, no early termination; independent dense reference.
 x=d.clone().requires_grad_();drawn=torch.zeros(n,device=D,dtype=torch.bool);out=NativeRaster.apply(x,drawn,h,w);g=torch.randn_like(out);gr=torch.autograd.grad((out*g).sum(),x)[0]
 x=d.clone().requires_grad_();xx=(torch.arange(w,device=D)+.5)*2/w-1;yy=1-(torch.arange(h,device=D)+.5)*2/h;py,px=torch.meshgrid(yy,xx,indexing='ij');dx=px[None]-x[:,0,None,None];dy=py[None]-x[:,1,None,None];q=x[:,2,None,None]*dx.square()+2*x[:,3,None,None]*dx*dy+x[:,4,None,None]*dy.square();a=x[:,6,None,None]*(-.5*q).exp();tr=torch.cat((torch.ones_like(a[:1]),1-a[:-1]),0).cumprod(0);ref=((tr*a)[...,None]*x[:,None,None,7:10]).sum(0);gg=torch.autograd.grad((ref*g).sum(),x)[0];delta=float((out-ref).abs().max());relative=float((gr-gg).norm()/gg.norm());mx=float((gr-gg).abs().max());a={'forward_max_abs':delta,'gradient_rel_l2':relative,'gradient_max_abs':mx,'drawn_count':int(drawn.sum())};assert delta<2e-6 and relative<3e-5 and int(drawn.sum())==n,a;return a
if __name__=='__main__':print(selftest(),flush=True)
