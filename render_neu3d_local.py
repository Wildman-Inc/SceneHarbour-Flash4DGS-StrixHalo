"""Local-only NC research preview (the dataset license does not allow commercial deployment)."""
import sys, subprocess, ctypes as ct, numpy as np, torch
from pathlib import Path
from benchmark_rdna import load_model
from packed_rdna import Packed, ROOT
class Render(Packed):
 def __init__(self,*args):
  super().__init__(*args)
  d=ct.CDLL(str(ROOT/args[-1]))
  fn=d.rdna_compose_micro;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
  self.comp=lambda *args:fn(*args[:-2],1,args[-1])
@torch.no_grad()
def main():
 name=sys.argv[1]; data=sys.argv[2];p=ROOT/'outputs'/name
 m=load_model(p/'verified_4dgs.npz');model=np.load(p/'verified_4dgs.npz');z=np.load(ROOT/'research_data_neu3d'/data/'views.npz');ids=np.flatnonzero(~z['train']);j=ids[0]
 g=torch.cat([m.mu,m.mt,m.vel,(-m.lt.clamp(-4,1.)).exp(),m.opacity.sigmoid(),m.cov().reshape(-1,9)],-1).contiguous()
 coeff=torch.tensor(model['coefficients'],device='cuda');off=torch.tensor(model['offsets'],device='cuda')
 n=512;rr=Render(g,coeff,off,n,n,'rdna_alpha_1em6.dll');rr.cam=torch.tensor(z['camera'][j],device='cuda');rr.R=torch.tensor(z['rot'][j],device='cuda');rr.focal=float(z['focal'][j])
 duration=len(ids)*5/30;frames=len(ids)*5
 out=p/'local_nc_4dgs_heldout_30fps.mp4'
 cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{n}x{n}','-r','30','-i','pipe:0','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 try:
  for t in np.linspace(0,1,frames):
   frame=(rr.render(float(t),32).clamp(0,1)*255).to(torch.uint8).cpu().numpy()
   proc.stdin.write(frame.tobytes())
 finally:
  proc.stdin.close();ret=proc.wait()
 if ret:raise RuntimeError(ret)
 print(out,frames)
main()
