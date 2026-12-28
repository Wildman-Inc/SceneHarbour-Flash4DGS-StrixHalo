"""Official-compatible 11x11 zero-padded Gaussian SSIM semantics using independently written two native HIP kernels."""
import ctypes as ct, time, json
from pathlib import Path
import torch
import torch.nn.functional as F
def reference(a,b):
 x=a.permute(2,0,1)[None];y=b.permute(2,0,1)[None]
 ax=torch.arange(-5,6,device=a.device,dtype=a.dtype);g=torch.exp(-ax.square()/(2*1.5**2));g=g/g.sum()
 k=(g[:,None]*g[None,:])[None,None].expand(3,1,11,11).contiguous()
 def conv(z):return F.conv2d(z,k,padding=5,groups=3)
 mx,my=conv(x),conv(y);vx=conv(x*x)-mx*mx;vy=conv(y*y)-my*my;cv=conv(x*y)-mx*my
 s=(2*mx*my+.0001)*(2*cv+.0009)/((mx*mx+my*my+.0001)*(vx+vy+.0009))
 return .8*(a-b).abs().mean()+.2*(1-s.mean())
ROOT=Path(__file__).resolve().parent
_DLL=None
def dll():
 global _DLL
 if _DLL is None:
  _DLL=ct.CDLL(str(ROOT/'stage15_loss.dll'))
  f=_DLL.stage15_gaussian_loss
  f.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_void_p];f.restype=ct.c_int
 return _DLL
class BoxLoss(torch.autograd.Function):
 @staticmethod
 def forward(ctx,a,b):
  assert a.shape==b.shape and a.dtype==torch.float32 and b.dtype==torch.float32 and a.device.type=='cuda' and b.device==a.device and a.ndim==3 and a.shape[2]==3
  a=a.contiguous();b=b.contiguous()
  h,w,_=a.shape;coeff=torch.empty((h,w,3,3),device=a.device);l=torch.empty_like(a);g=torch.empty_like(a)
  rc=dll().stage15_gaussian_loss(a.data_ptr(),b.data_ptr(),coeff.data_ptr(),l.data_ptr(),g.data_ptr(),h,w,torch.cuda.current_stream().cuda_stream)
  if rc:raise RuntimeError(f'Stage15 Gaussian loss HIP status {rc}')
  ctx.save_for_backward(g)
  return l.mean()
 @staticmethod
 def backward(ctx,grad):
  return ctx.saved_tensors[0]*grad,None
def fast_loss(a,b):return BoxLoss.apply(a,b)
def selftest():
 torch.manual_seed(104);d='cuda';out=[]
 for h,w,mode in [(9,13,'random'),(31,32,'random'),(1014,1352,'random'),(1014,1352,'correlated'),(17,19,'flat')]:
  a=torch.rand((h,w,3),device=d);b=(a+torch.randn_like(a)*.04).clamp(0,1) if mode=='correlated' else torch.rand_like(a)
  if mode=='flat':a.fill_(.7);b.fill_(.69)
  a=a.requires_grad_();l0=reference(a.double().cpu(),b.double().cpu()).float() if mode=='flat' else reference(a,b);g0=torch.autograd.grad(l0,a)[0];l1=fast_loss(a,b);g1=torch.autograd.grad(l1,a)[0];e=dict(h=h,w=w,mode=mode,loss_ref=float(l0),loss_native=float(l1),loss_abs=float((l0-l1).abs()),grad_rel=float((g0-g1).norm()/g0.norm().clamp_min(1e-20)),grad_max=float((g0-g1).abs().max()))
  assert e['loss_abs']<3e-6 and e['grad_rel']<3e-3,e
  if h==1014:
   for name,fn in [('reference',reference),('native',fast_loss)]:
    for _ in range(3):torch.autograd.grad(fn(a,b),a)[0]
    torch.cuda.synchronize();t=time.perf_counter()
    for _ in range(20):torch.autograd.grad(fn(a,b),a)[0]
    torch.cuda.synchronize();e[name+'_ms']=(time.perf_counter()-t)*50
  out.append(e)
 return out
if __name__=='__main__':print(json.dumps(selftest(),indent=2))

