"""Numerical official CPS checkpoint interoperability: independent paper equations.
NC research only. Never uses pickle or official code. All media and models remain local.
"""
import numpy as np, torch, json, ctypes as ct, time, argparse, pathlib, subprocess, math, hashlib
from PIL import Image
from packed_rdna import Packed
ROOT=pathlib.Path(__file__).resolve().parent
DATA=ROOT/'research_data_neu3d'
W,H=1352,1014
def ckpt(scene):
 path=DATA/'official_flash4dgs'/scene/'cps_export.npz'
 z=np.load(path,allow_pickle=False);ks=set(['chain','levels','sh_packed','xyz','dc','opacity','scale','rot','t_mean','t_scale','rquat']);assert set(z.files)==ks
 v={k:z[k] for k in ks};z.close()
 assert np.array_equal(v['chain'],[3,5,7,16,16]);N=len(v['xyz']);assert 0<N<=2**20
 for k,c in [('xyz',3),('dc',3),('opacity',1),('scale',3),('rot',4),('t_mean',1),('t_scale',1),('rquat',4)]:
  a=v[k];assert a.shape==(N,c) and a.dtype==np.float32 and np.isfinite(a).all()
 assert v['levels'].dtype==np.uint8 and (v['levels']<=5).all()
 counts=np.array([1,4,9,16,32,48],dtype=np.int32)[v['levels']]
 off=np.empty(N+1,np.int32);off[0]=0;np.cumsum(counts,out=off[1:])
 assert int(off[-1])-N==len(v['sh_packed'])
 coeff=np.empty((int(off[-1]),3),np.float32);keep=np.ones(len(coeff),dtype=bool);keep[off[:-1]]=False
 coeff[off[:-1]]=v['dc'];coeff[keep]=v['sh_packed'];assert np.isfinite(coeff).all()
 return v,torch.as_tensor(coeff,device='cuda'),torch.as_tensor(off,device='cuda')
def gaussian(v,choice):
 # Original 4DGS paper Eq (8) is left quaternion multiplication followed by right.
 ql=v['rot'].astype(np.float64);qr=v['rquat'].astype(np.float64)
 ql/=np.linalg.norm(ql,axis=1)[:,None];qr/=np.linalg.norm(qr,axis=1)[:,None]
 a,b,c,d=ql.T;p,q,r,s=qr.T
 L=np.stack([a,-b,-c,-d,b,a,-d,c,c,d,a,-b,d,-c,b,a],axis=-1).reshape(-1,4,4)
 R=np.stack([p,-q,-r,-s,q,p,s,-r,r,-s,p,q,s,r,-q,p],axis=-1).reshape(-1,4,4)
 rot=L@R
 # Serialized official rquat uses the inverse right action and reversed coordinate basis.
 # Interoperability convention verified in public utils/general_utils.py (112-134), no upstream code execution.
 if choice=="official":rot=(L@R.transpose(0,2,1))[:,::-1,::-1].copy()
 if choice in ['flip','flipT']:rot=rot[:,::-1,::-1].copy()
 if choice in ['T','flipT']:rot=rot.transpose(0,2,1).copy()
 # Covariance factor and conditional moments via orthogonal residual for numerical stability.
 scale=np.exp(np.concatenate([v['scale'],v['t_scale']],axis=1).astype(np.float64))
 A=rot*scale[:,None,:];At=A[:,3,:];Ax=A[:,:3,:];tv=(At*At).sum(axis=1)
 velocity=(Ax*At[:,None,:]).sum(axis=2)/tv[:,None];conditional=Ax-velocity[:,:,None]*At[:,None,:];cov=conditional@conditional.transpose(0,2,1)
 # Compare stable factor to direct Schur complement on random sample.
 i=np.linspace(0,len(rot)-1,400,dtype=int);Q=A[i]@A[i].transpose(0,2,1)
 C=Q[:,:3,:3]-Q[:,:3,3:4]*Q[:,3:4,:3]/Q[:,3:4,3:4]
 err=np.max(np.abs(C-cov[i])/np.maximum(1,np.abs(C)));assert err<1e-8,err
 val=np.concatenate([v['xyz'],v['t_mean'],velocity,1/np.sqrt(tv)[:,None],1/(1+np.exp(-v['opacity'].astype(np.float64))),cov.reshape(-1,9)],axis=1).astype(np.float32)
 assert val.shape==(len(v['xyz']),18) and np.isfinite(val).all()
 return torch.as_tensor(val,device='cuda')
def camjson(scene):
 rows=json.loads((DATA/'official_flash4dgs'/scene/'cameras.json').read_text());d={x['img_name']:x for x in rows}
 assert len([k for k in d if k.startswith('cam00_')])==300
 return d
class Native(Packed):
 def __init__(self,G,C,O,h=H,w=W,dll='rdna_official_cps_ref.dll',mode=-1):
  super().__init__(G,C,O,h,w,dll)
  self.dll=ct.CDLL(str(ROOT/dll));P=ct.c_void_p;I=ct.c_int;F=ct.c_float
  f=self.dll.rdna_project_rect;f.argtypes=[P,P,P,P,P,F,F,I,I,I,P,P,P];f.restype=I
  self.project=lambda g,c,o,cam,r,t,fo,n,h,proj,depth,st:f(g,c,o,cam,r,t,fo,n,h,self.w,proj,depth,st)
  self.orig=self.comp;self.mode=mode
  fn=self.dll.rdna_compose_micro;fn.argtypes=[P,P,ct.c_longlong,P,I,I,P,I,P];fn.restype=I
  if mode>=0:self.comp=lambda *args:fn(*args[:-2],self.mode,args[-1])
 def set_camera(self,row):
  pos=np.asarray(row['position'],np.float32);R=np.asarray(row['rotation'],np.float32)
  assert R.shape==(3,3) and np.max(np.abs(R.T@R-np.eye(3)))<1e-4
  # camera JSON is C2W; image-right, image-up, forward. Original fx=fy.
  R=R.T.copy();R[1]*=-1
  assert abs(float(row['fx'])/row['width'] / (float(row['fy'])/row['height'])*row['width']/row['height']-1)<1e-5
  self.cam=torch.tensor(pos,device='cuda');self.R=torch.tensor(R,device='cuda');self.focal=float(2*row['fy']/row['height'])
def decode(scene,cam,frames,width=W,height=H):
 src=DATA/scene/f'{cam}.mp4';assert src.is_file()
 filt='+'.join(f'eq(n\\,{i})' for i in frames);vf=f"select={filt},scale={width}:{height}:flags=bicubic"
 cmd=['ffmpeg','-hide_banner','-loglevel','error','-threads','4','-i',str(src),'-vf',vf,'-frames:v',str(len(frames)),'-fps_mode','vfr','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
 b=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
 a=np.frombuffer(b,np.uint8);assert a.size==len(frames)*width*height*3,a.size
 return a.reshape(len(frames),height,width,3).copy()
@torch.no_grad()
def pilot(scene):
 v,C,O=ckpt(scene);cams=camjson(scene);test_frames=[25,150];camera='cam01';ims=decode(scene,camera,test_frames)
 gt=torch.tensor(ims,device='cuda',dtype=torch.float32)/255.;rows=[]
 out=ROOT/'outputs'/f'official_cps_{scene}';out.mkdir(exist_ok=True)
 for choice in ['official']:
  G=gaussian(v,choice);r=Native(G,C,O,mode=1);errs=[]
  for i,t in enumerate(test_frames):
   r.set_camera(cams[f'{camera}_{t:04d}']);im=r.render(t/300,32).clamp(0,1);mse=float((im-gt[i]).square().mean());p=-10*math.log10(max(mse,1e-12));errs.append(p)
   print('PILOT',scene,choice,t,p,'pairs',r.pairs,flush=True)
  png=Image.fromarray((im*255).byte().cpu().numpy());png.thumbnail((676,507));png.save(out/f'train_pilot_{choice}.png')
  rows.append({'choice':choice,'train_psnr':errs,'mean_train_psnr':float(np.mean(errs))})
 best=max(rows,key=lambda a:a['mean_train_psnr'])
 Image.fromarray(ims[-1]).resize((676,507)).save(out/'train_pilot_gt.png')
 (out/'pilot.json').write_text(json.dumps({'rows':rows,'selected':best,'camera':camera,'frames':test_frames},indent=2))
 print('SELECT',scene,best,flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',choices=['coffee_martini','sear_steak']);p.add_argument('--pilot',action='store_true');a=p.parse_args()
 assert torch.version.hip and torch.cuda.is_available()
 if a.pilot:pilot(a.scene)
if __name__=='__main__':main()
