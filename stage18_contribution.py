"""Stage18 local contribution metrics from exact Stage13/15 native raster order."""
import ctypes as ct, math
import torch
import torch.nn.functional as F
from stage13_native_raster import dll, ptr, chk, project
from stage4_train import ROOT,D,H,W

_metric=None
def metric_dll():
    global _metric
    if _metric is None:
        _metric=ct.CDLL(str(ROOT/'stage18_contribution.dll'))
        f=_metric.stage18_contribution; f.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*8; f.restype=ct.c_int
    return _metric

@torch.no_grad()
def tile_weights(err, top_fraction):
    assert 0<top_fraction<=1 and err.ndim==2
    h,w=err.shape; tx=(w+15)//16;ty=(h+15)//16
    # Eq18 mean squared RGB (factor 1/3); Eq19 divides T-alpha mass by valid-pixel tile area again.
    sums=F.pad(err,(0,tx*16-w,0,ty*16-h)).reshape(ty,16,tx,16).sum((1,3))
    nw=(w-torch.arange(tx,device=err.device)*16).clamp(max=16)
    nh=(h-torch.arange(ty,device=err.device)*16).clamp(max=16)
    area=(nh[:,None]*nw[None,:]).reshape(-1);avg=sums.reshape(-1)/area
    k=max(1,math.ceil(avg.numel()*top_fraction))
    idx=torch.argsort(avg,descending=True,stable=True)[:k]; weights=torch.zeros_like(avg);weights[idx]=avg[idx]/area[idx]
    return weights.contiguous()

@torch.no_grad()
def measure_projected(p,target,*,top_fraction=.25,debug=False):
    h,w=target.shape[:2]; n=len(p); assert p.shape==(n,12) and p.is_contiguous() and p.dtype==torch.float32 and 0<n<=2**20
    assert target.shape==(h,w,3) and target.dtype==torch.float32 and target.device==p.device and ((w+15)//16)*((h+15)//16)<=8192
    stream=torch.cuda.current_stream().cuda_stream; d=dll()
    counts=torch.empty(n,device=p.device,dtype=torch.int64)
    chk(d.rdna_pairs_count(ptr(p),n,h,w,16,ptr(counts),stream));cum=counts.cumsum(0);pairs=int(cum[-1])
    assert 0<=pairs<=32_000_000
    keys=torch.empty(max(1,pairs),device=p.device,dtype=torch.int64);ordered=torch.empty_like(keys)
    ranges=torch.empty(((w+15)//16)*((h+15)//16)+1,device=p.device,dtype=torch.int64)
    if pairs:
        chk(d.rdna_emit_packed(ptr(p),n,h,w,16,ptr(cum),ptr(keys),stream))
        size=d.rdna_sort_workspace(ptr(keys),ptr(ordered),pairs);assert size>0
        scratch=torch.empty(size,device=p.device,dtype=torch.uint8)
        chk(d.rdna_sort_packed(ptr(scratch),size,ptr(keys),ptr(ordered),pairs,stream))
    im=torch.empty((h,w,3),device=p.device);tr=torch.empty((h,w),device=p.device);last=torch.empty((h,w),device=p.device,dtype=torch.int32)
    chk(d.rdna_train_forward(ptr(p),ptr(ordered),pairs,ptr(ranges),h,w,ptr(im),ptr(tr),ptr(last),stream))
    difference=im-target;error=difference.abs().mean(-1);weights=tile_weights(difference.square().mean(-1),top_fraction)
    mass=torch.zeros(n,device=p.device);residual=torch.zeros_like(mass);mass2=torch.zeros_like(mass)
    vis=torch.zeros(n,device=p.device,dtype=torch.int32);replay=torch.empty_like(tr)
    chk(metric_dll().stage18_contribution(ptr(p),ptr(ordered),ptr(ranges),h,w,ptr(last),ptr(weights),ptr(mass),ptr(residual),ptr(mass2),ptr(vis),ptr(replay),stream))
    radius=torch.where(vis>0,torch.maximum(p[:,10]*w*.5,p[:,11]*h*.5),0)
    # image_loss is raw mean absolute RGB error, not gain correction or L1+SSIM.
    valid_keys=ordered[:pairs];valid_keys=valid_keys[valid_keys!=-1];valid_counts=torch.bincount(valid_keys & 0xfffff,minlength=n)
    result=dict(mass=mass,error_mass=residual,mass2=mass2,visibility=vis,radius=radius,pairs_per_point=valid_counts,pairs_reserved_per_point=counts,valid_pairs=valid_keys.numel(),
                image_loss=error.mean(),sum_mass_expected=(1-tr).sum(dtype=torch.float64),pairs=pairs,
                replay_trans_max_abs=(tr-replay).abs().max())
    if debug:result.update(image=im,trans=tr,replay_trans=replay,last=last,keys=ordered[:pairs],ranges=ranges,tile_error=weights)
    return result

@torch.no_grad()
def measure(local,levels,cam,R,t,fo,target,*,h=H,w=W,top_fraction=.25,debug=False):
    assert target.shape==(h,w,3)
    return measure_projected(project(local,levels,cam,R,t,fo,h,w),target,top_fraction=top_fraction,debug=debug)
