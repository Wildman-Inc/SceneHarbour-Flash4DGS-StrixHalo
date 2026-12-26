"""Stage4 full-resolution patch training, original independent 4D Gaussian representation.
No official CPS weights. NC local-only. Sparse gradients and per-primitive Adam.
"""
import argparse, json, time, math, os, pathlib, numpy as np, torch
import torch.nn.functional as F
from reconstruct import harmonic, BANDS, loss as paper_loss
from stage3_train import Blend
from official_cps_eval import Native
ROOT=pathlib.Path(__file__).resolve().parent;DATA=ROOT/'research_data_neu3d';BASE=DATA/'sear_steak_stage4_fullres'
H,W=1014,1352;D='cuda';KEYS=('mu','mt','vel','ls','off','lt','opacity','beta')
def atomic_npz(path,**arrays):
 tmp=path.with_name(path.name+'.partial')
 with tmp.open('wb') as f:np.savez(f,**arrays)
 os.replace(tmp,path)
def atomic_json(path,obj):
 tmp=path.with_name(path.name+'.partial');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,path)
def grid(y,x,ph,pw,h=H,w=W):
 ax=(torch.arange(x,x+pw,device=D,dtype=torch.float32)+.5)*2/w-1
 ay=1-(torch.arange(y,y+ph,device=D,dtype=torch.float32)+.5)*2/h
 yy,xx=torch.meshgrid(ay,ax,indexing='ij');return torch.stack((xx,yy),-1)
def cov_factor(p):
 a,b,c=p['off'].unbind(-1);x,y,z=p['ls'].clamp(-8.,-.1).exp().unbind(-1);o=torch.zeros_like(x)
 return torch.stack([x,o,o,a,y,o,b,c,z],-1).reshape(-1,3,3)
class Rig:
 def __init__(self):
  z=np.load(BASE/'calibration_train.npz',allow_pickle=False)
  self.names=z['camera_names'].tolist();assert len(self.names)==20 and 'cam00' not in self.names
  self.c=torch.as_tensor(z['camera'],device=D);self.R=torch.as_tensor(z['rot'],device=D);self.f=z['focal']
  self.images=[np.load(BASE/f'{c}_rgb_1352x1014.npy',mmap_mode='r') for c in self.names]
  assert all(x.shape==(300,H,W,3) and x.dtype==np.uint8 for x in self.images)
  rng=np.random.default_rng(611)
  self.val=[(i,int(rng.integers(2,298))) for i in range(20)]
  self.probe_val=[(i,int(rng.integers(2,298))) for i in range(20)]
  self.valset=set(self.val)|set(self.probe_val)
 def samples(self,step,n,patch,salt=0):
  r=np.random.default_rng(81211+step*17+salt*1000003);cams=r.choice(20,n,replace=False)
  out=[]
  for c in cams:
   t=int(r.integers(0,300))
   while (int(c),t) in self.valset:t=int(r.integers(0,300))
   # Full-resolution raw pixel patches, including the right and bottom edges.
   x=int(r.integers(0,W-patch+1));y=int(r.integers(0,H-patch+1));out.append((int(c),t,y,x,patch))
  return out
 def target(self,c,t,y,x,p):return torch.as_tensor(np.array(self.images[c][t,y:y+p,x:x+p]),device=D,dtype=torch.float32)/255.
class State:
 def __init__(self,args):
  self.args=args
  if args.resume:
   z=np.load(args.resume,allow_pickle=False);self.start=int(z['step']);self.p={k:torch.tensor(z['p_'+k],device=D) for k in KEYS};self.static=torch.tensor(z['static'],device=D);self.levels=torch.tensor(z['levels'],device=D,dtype=torch.long)
   self.m1={k:torch.tensor(z['m1_'+k],device=D) for k in KEYS};self.m2={k:torch.tensor(z['m2_'+k],device=D) for k in KEYS};self.counter={k:torch.tensor(z['step_'+k],device=D) for k in KEYS};self.curves=json.loads(str(z['curves'].item()));self.best=json.loads(str(z['best'].item()));self.events=json.loads(str(z['events'].item()))
  else:
   z=np.load(args.init,allow_pickle=False);n0=len(z['init_mu']);n=min(args.points,n0) if args.points else n0
   ids=np.arange(n0) if n==n0 else np.sort(np.random.default_rng(14).choice(n0,n,replace=False))
   P=z['init_mu'][ids].astype('f');T=z['init_mt'][ids].astype('f');C=z['init_color'][ids].astype('f')
   st=z['init_static'][ids] if 'init_static' in z.files else np.zeros(n,dtype=bool)
   ls=z['init_ls'][ids] if 'init_ls' in z.files else np.broadcast_to(np.log(z['init_sigma'][ids])[:,None],(n,3)).copy()
   off=z['init_off'][ids] if 'init_off' in z.files else np.zeros_like(P)
   lt=z['init_lt'][ids] if 'init_lt' in z.files else np.full_like(T,math.log(.16))
   B=np.zeros((n,48,3),'f');B[:,0]=(C-.5)/.2820947918
   self.p={k:torch.tensor(v,device=D,dtype=torch.float32) for k,v in dict(mu=P,mt=T,vel=np.zeros_like(P),ls=ls,off=off,lt=lt,opacity=np.full_like(T,args.opacity_init),beta=B).items()}
   self.static=torch.as_tensor(st,device=D);self.levels=torch.zeros(n,device=D,dtype=torch.long);self.start=0
   self.m1={k:torch.zeros_like(v) for k,v in self.p.items()};self.m2={k:torch.zeros_like(v) for k,v in self.p.items()}
   self.counter={k:torch.zeros(n,device=D,dtype=torch.int32) for k in KEYS};self.curves=[];self.best={'psnr':-1,'step':0};self.events=[]
  self.N=len(self.static)
 def rows(self):return int(BANDS[int(self.levels.max().item())])
 def save_model(self,path):
  levels=self.levels.cpu().numpy();counts=np.asarray(BANDS)[levels];offsets=np.concatenate(([0],np.cumsum(counts))).astype(np.int32);beta=self.p['beta'].detach().cpu().numpy()
  # Compact prefix packing by level; no per-primitive Python GPU assignment.
  cf=np.empty((int(offsets[-1]),3),np.float32)
  for lv,nn in enumerate(BANDS):
   ids=np.flatnonzero(levels==lv)
   if len(ids):cf[offsets[ids,None]+np.arange(nn)[None]]=beta[ids,:nn]
  arrays={k:self.p[k].detach().cpu().numpy() for k in KEYS if k!='beta'}
  atomic_npz(path,**arrays,levels=levels.astype(np.uint8),offsets=offsets,coefficients=cf,static=self.static.cpu().numpy(),format='independent-4dgs-cps-v1')
 def save_resume(self,path,step):
  arrays={'step':np.array(step,dtype=np.int32),'static':self.static.cpu().numpy(),'levels':self.levels.cpu().numpy(),'curves':json.dumps(self.curves),'best':json.dumps(self.best),'events':json.dumps(self.events)}
  for k in KEYS:
   arrays['p_'+k]=self.p[k].cpu().numpy();arrays['m1_'+k]=self.m1[k].cpu().numpy();arrays['m2_'+k]=self.m2[k].cpu().numpy();arrays['step_'+k]=self.counter[k].cpu().numpy()
  atomic_npz(path,**arrays)
 @torch.no_grad()
 def candidates(self,cam,R,t,fo,g):
  p=self.p;dt=t-p['mt'];time=(-.5*(dt/p['lt'].exp()).square()).exp().flatten()
  # conservative preselection. Final tile/pixel support is exact projection.
  ids=torch.where(time>.049999)[0];dt=dt[ids];m=p['mu'][ids]+p['vel'][ids]*dt
  xyz=(m-cam)@R.T;X,Y,Z=xyz.unbind(-1);ok=Z>.2
  z=Z.clamp_min(.2);fx=fo*H/W;fy=fo
  qx=fx*X/z;qy=fy*Y/z
  sd=(p['ls'][ids].exp().square().sum(-1)+p['off'][ids].square().sum(-1)).sqrt()
  # Frobenius covariance factor bound, q<=40 (wider than raster compact support).
  rx=math.sqrt(40.)*fx*sd/z*torch.sqrt(1+(X/z).square())+2/W
  ry=math.sqrt(40.)*fy*sd/z*torch.sqrt(1+(Y/z).square())+2/H
  lo=g.amin((0,1));hi=g.amax((0,1))
  keep=ok&(qx+rx>=lo[0])&(qx-rx<=hi[0])&(qy+ry>=lo[1])&(qy-ry<=hi[1])
  return ids[keep]
 def local(self,ids,rows,grad_keys):
  ret={}
  for k in KEYS:
   raw=self.p[k][:,:rows] if k=='beta' else self.p[k]
   ret[k]=raw[ids].detach().requires_grad_(k in grad_keys)
  return ret
 @torch.no_grad()
 def update(self,records,rows,lr,step,grad_keys):
  ids=torch.cat([r[0] for r in records]);unique,inv=torch.unique(ids,sorted=True,return_inverse=True)
  st=self.static[unique]
  for k in grad_keys:
   x=self.p[k][:,:rows] if k=='beta' else self.p[k]
   mm=self.m1[k][:,:rows] if k=='beta' else self.m1[k];vv=self.m2[k][:,:rows] if k=='beta' else self.m2[k]
   grad0=torch.cat([r[1][k] for r in records]);grad=torch.zeros((len(unique),)+tuple(grad0.shape[1:]),device=D,dtype=torch.float32);grad.index_add_(0,inv,grad0)
   if k in ('mt','lt','vel'):grad[st]=0
   assert torch.isfinite(grad).all(),k
   # Per-parameter cap prevents rare near-degenerate projection from corrupting all points.
   gnorm=grad.norm();grad.mul_(torch.minimum(torch.tensor(1.,device=D),.1/gnorm.clamp_min(1e-12)))
   m=mm[unique].mul(.9).add(grad,alpha=.1);v=vv[unique].mul(.999).addcmul(grad,grad,value=.001)
   cnt=self.counter[k][unique]+1;self.counter[k][unique]=cnt
   shape=(len(cnt),)+(1,)*(grad.ndim-1);bc1=(1-.9**cnt.float()).reshape(shape);bc2=(1-.999**cnt.float()).reshape(shape)
   xx=x[unique];xx.addcdiv_(m/bc1,(v/bc2).sqrt()+1e-8,value=-lr[k])
   if k=='beta':xx[:,0].clamp_(-.5/.2820947918,4./.2820947918);xx[:,1:].clamp_(-3.,3.)
   if k=='ls':xx.clamp_(-8.,-.4)
   if k=='off':xx.clamp_(-.15,.15)
   if k=='opacity':xx.clamp_(-8.,8.)
   if k=='mt':xx.clamp_(-.2,1.2);xx[st]=.5
   if k=='lt':xx.clamp_(-4.,.5);xx[st]=math.log(1.4)
   if k=='vel':xx.clamp_(-1.5,1.5);xx[st]=0
   x[unique]=xx;mm[unique]=m;vv[unique]=v
  return len(unique)
def render_local(p,levels,cam,R,t,fo,g,tile=16,chunk=8):
 n=len(p['mu']);h,w=g.shape[:2];assert h%tile==0 and w%tile==0
 if n==0:return torch.zeros((h,w,3),device=D)
 dt=t-p['mt'];mean=p['mu']+p['vel']*dt;L=cov_factor(p);C=L@L.transpose(-1,-2)
 xyz=(mean-cam)@R.T;X,Y,Z=xyz.unbind(-1);Z=Z.clamp_min(.2);fx=fo*H/W;fy=fo
 px=fx*X/Z;py=fy*Y/Z;uv=torch.stack((px,py),-1)
 o=torch.zeros_like(Z);cx=(X/Z).clamp(-1.3/fx,1.3/fx);cy=(Y/Z).clamp(-1.3/fy,1.3/fy)
 j0=fx*torch.stack((1/Z,o,-cx/Z),-1);j1=fy*torch.stack((o,1/Z,-cy/Z),-1)
 J=torch.stack((j0,j1),1)@R
 proj=J@C@J.transpose(-1,-2);a=proj[:,0,0]+1.2/W**2;b=proj[:,0,1];c=proj[:,1,1]+1.2/H**2
 det=(a*c-b*b).clamp_min(1e-24);ia=c/det;ib=-b/det;ic=a/det
 marginal=(-.5*(dt/p['lt'].exp()).square()).exp().flatten();alpha=(p['opacity'].sigmoid().flatten()*marginal)
 rows=p['beta'].shape[1]
 if rows==1:color=(.5+.2820947918*p['beta'][:,0]).clamp_min(0.)
 else:
  direction=F.normalize(p['mu']-cam,dim=-1);Ylm=harmonic(direction);phi=Ylm[:,:min(16,rows)]
  phase=2*math.pi*dt
  if rows>=32:phi=torch.cat((phi,Ylm*phase.cos()),-1)
  if rows>=48:phi=torch.cat((phi,Ylm*(phase*2).cos()),-1)
  bands=torch.as_tensor(BANDS,device=D);mask=torch.arange(rows,device=D)[None]<bands[levels,None]
  color=(.5+(p['beta']*phi[...,None]*mask[...,None]).sum(1)).clamp_min(0.)
 S=tile;tg=g.reshape(h//S,S,w//S,S,2).permute(0,2,1,3,4).reshape(-1,S*S,2)
 with torch.no_grad():
  order=torch.argsort(Z.detach(),stable=True);qmax=(2*torch.log((alpha*255.).clamp_min(1))).clamp(0,40)*.5+.001
  # Coarse ellipse AABB in depth order, then exact rectangle intersection only
  # on surviving sparse pairs, rather than all tiles x all patch candidates.
  low=tg.amin(1);high=tg.amax(1);uo=uv[order];qo=qmax[order];ao=alpha[order];mo=marginal[order]
  bxrad=(qo*a[order]).sqrt()+1e-6;byrad=(qo*c[order]).sqrt()+1e-6
  pair_t=[];pair_g=[]
  for base in range(0,len(tg),128):
   l=low[base:base+128];u=high[base:base+128]
   ov=(uo[None,:,0]+bxrad[None]>=l[:,None,0])&(uo[None,:,0]-bxrad[None]<=u[:,None,0])&(uo[None,:,1]+byrad[None]>=l[:,None,1])&(uo[None,:,1]-byrad[None]<=u[:,None,1])&(ao[None]>=1/255)&(mo[None]>.05)
   co=ov.nonzero();ti=co[:,0]+base;gi=order[co[:,1]]
   ax=low[ti,0]-uv[gi,0];bx=high[ti,0]-uv[gi,0];ay=low[ti,1]-uv[gi,1];by=high[ti,1]-uv[gi,1]
   aa=ia[gi];bb=ib[gi];cc=ic[gi];inner=(ax<=0)&(bx>=0)&(ay<=0)&(by>=0)
   def clamp(z,l,u):return torch.minimum(torch.maximum(z,l),u)
   def qfun(x,y):return (aa*x*x+2*bb*x*y+cc*y*y).clamp_min(0)
   q0=qfun(ax,clamp(-bb*ax/cc,ay,by));q1=qfun(bx,clamp(-bb*bx/cc,ay,by));q2=qfun(clamp(-bb*ay/aa,ax,bx),ay);q3=qfun(clamp(-bb*by/aa,ax,bx),by)
   q=torch.minimum(torch.minimum(q0,q1),torch.minimum(q2,q3));keep=inner|(q<=qmax[gi]);pair_t.append(ti[keep]);pair_g.append(gi[keep])
  tile_ids=torch.cat(pair_t);gaussian_ids=torch.cat(pair_g)
  if len(gaussian_ids)==0:return torch.zeros((h,w,3),device=D)
  counts=torch.bincount(tile_ids,minlength=len(tg));starts=counts.cumsum(0)-counts
  # Similar-sized tile lists grouped to minimize padding; every tile remains independent.
  tile_order=torch.argsort(counts,descending=True,stable=True);undo=torch.argsort(tile_order)
 output=[];bg=torch.zeros(3,device=D);batch_tiles=32
 for k in range(0,len(tg),batch_tiles):
  tids=tile_order[k:k+batch_tiles];gg=tg[tids];num=len(tids)
  with torch.no_grad():
   cnt=counts[tids];K=int(cnt.max().item())
   if K==0:output.append(bg.expand(num,S*S,3));continue
   j=torch.arange(K,device=D)[None,:];ix=(starts[tids,None]+j).clamp_max(len(gaussian_ids)-1)
   idx=gaussian_ids[ix];mask=j<cnt[:,None]
  diff=gg[:,None,:,:]-uv[idx][:,:,None,:];dx,dy=diff.unbind(-1)
  q=(ia[idx][...,None]*dx.square()+2*ib[idx][...,None]*dx*dy+ic[idx][...,None]*dy.square()).clamp_min(0)
  al=(alpha[idx][...,None]*(-.5*q).exp()).clamp(0,.99);al=torch.where((al>=1/255)&mask[...,None],al,0.)
  rgb=Blend.apply(al,color[idx],bg);output.append(rgb)
 return torch.cat(output,0)[undo].reshape(h//S,w//S,S,S,3).permute(0,2,1,3,4).reshape(h,w,3)
def run_patch(state,rig,sample,rows,grad_keys,ssim=.2,scale=1.):
 c,t,y,x,p=sample;time0=t/299.;g=grid(y,x,p,p);tar=rig.target(c,t,y,x,p)
 ids=state.candidates(rig.c[c],rig.R[c],time0,float(rig.f[c]),g)
 if len(ids)==0:return None,0.,0
 local=state.local(ids,rows,grad_keys)
 im=render_local(local,state.levels[ids],rig.c[c],rig.R[c],time0,float(rig.f[c]),g)
 mse=(im-tar).square().mean();l1=(im-tar).abs().mean();L=(1-ssim)*l1+ssim*(paper_loss(im,tar)-.8*l1)/.2
 if 'vel' in grad_keys:L=L+1e-5*local['vel'].square().mean()
 if not L.requires_grad:return None,float(mse),len(ids)
 gg=torch.autograd.grad(L*scale,[local[k] for k in grad_keys],allow_unused=True)
 grad={k:g.detach() if g is not None else torch.zeros_like(local[k]) for k,g in zip(grad_keys,gg)}
 return (ids,grad),float(mse.detach()),len(ids)
def probe_band(state,rig,step,j,patch=128,radius=.015):
 # Zero coefficient block probe; actual proposal is checked on two independent
 # training-only camera/time/patch sets before activating the prefix.
 if not bool((state.levels==j-1).any()):return {'step':step,'band':j,'accepted':False,'reason':'no eligible points'}
 start,end=BANDS[j-1],BANDS[j];rows=max(state.rows(),end);parts=[]
 Pset=rig.samples(step,6,patch,salt=17+j)
 for sm in Pset:
  c,t,y,x,p=sm;gg=grid(y,x,p,p);tar=rig.target(c,t,y,x,p)
  ids=state.candidates(rig.c[c],rig.R[c],t/299.,float(rig.f[c]),gg)
  if len(ids)==0:continue
  lev=state.levels[ids].clone();eligible=lev==j-1
  if not bool(eligible.any()):continue
  lev[eligible]=j;local=state.local(ids,rows,('beta',))
  # Inactive coefficients must be zero (independent growth from DC).
  assert bool((local['beta'][eligible,start:end]==0).all())
  im=render_local(local,lev,rig.c[c],rig.R[c],t/299.,float(rig.f[c]),gg)
  v=paper_loss(im,tar);gr=torch.autograd.grad(v,local['beta'])[0][eligible,start:end].detach()
  en=gr.square().sum((1,2));visible=en>1e-20
  if bool(visible.any()):parts.append((ids[eligible][visible],gr[visible],en[visible]))
 if not parts:return {'step':step,'band':j,'accepted':False,'reason':'no visible candidates'}
 ids=torch.cat([x[0] for x in parts]);g=torch.cat([x[1] for x in parts]);en=torch.cat([x[2] for x in parts]);u,inv=torch.unique(ids,sorted=True,return_inverse=True)
 G=torch.zeros((len(u),end-start,3),device=D);E=torch.zeros(len(u),device=D);cnt=torch.zeros(len(u),device=D)
 G.index_add_(0,inv,g);E.index_add_(0,inv,en);cnt.index_add_(0,inv,torch.ones_like(en))
 norm2=G.square().sum((1,2));rho=((norm2-E)/((cnt-1).clamp_min(1)*E).clamp_min(1e-20)).clamp(-1,1);sel=(cnt>=2)&(rho>0)&(norm2>1e-20)
 ids=u[sel]
 if len(ids)==0:return {'step':step,'band':j,'accepted':False,'reason':'no cross-observation agreement'}
 delta=-radius*rho[sel].sqrt()[:,None,None]*G[sel]/norm2[sel].sqrt()[:,None,None]
 @torch.no_grad()
 def score(samples):
  q=[]
  for c,t,y,x,p in samples:
   gg=grid(y,x,p,p);ii=state.candidates(rig.c[c],rig.R[c],t/299.,float(rig.f[c]),gg)
   if len(ii)==0:continue
   local=state.local(ii,state.rows(),())
   im=render_local(local,state.levels[ii],rig.c[c],rig.R[c],t/299.,float(rig.f[c]),gg);q.append(float(paper_loss(im,rig.target(c,t,y,x,p))))
  return float(np.mean(q)) if q else 1e9
 used={(x[0],x[1]) for x in Pset};salt=47+j
 while True:
  Rset=rig.samples(step,4,patch,salt=salt);salt+=100
  if not used&{(x[0],x[1]) for x in Rset}:break
 used|={(x[0],x[1]) for x in Rset};salt=77+j
 while True:
  Vset=rig.samples(step,4,patch,salt=salt);salt+=100
  if not used&{(x[0],x[1]) for x in Vset}:break
 oldR=score(Rset);oldV=score(Vset)
 with torch.no_grad():state.p['beta'][ids,start:end]=delta;state.levels[ids]=j
 try:newR=score(Rset);newV=score(Vset)
 except Exception:
  with torch.no_grad():state.p['beta'][ids,start:end]=0.;state.levels[ids]=j-1
  raise
 accept=newR<oldR*(1-1e-5) and newV<oldV*(1-1e-5)
 if not accept:
  with torch.no_grad():state.p['beta'][ids,start:end]=0.;state.levels[ids]=j-1
 return {'step':step,'band':j,'candidates':len(ids),'accepted':accept,'check_before':oldR,'check_after':newR,'audit_before':oldV,'audit_after':newV,'radius':radius,'probe_views':6,'check_views':4,'audit_views':4,'patch':patch,'selection':'training-only disjoint deterministic salts'}
@torch.no_grad()
def native_model(state):
 p=state.p;L=cov_factor(p);C=(L@L.transpose(-1,-2)).reshape(-1,9)
 G=torch.cat((p['mu'],p['mt'],p['vel'],(-p['lt']).exp(),p['opacity'].sigmoid(),C),-1).contiguous()
 counts=torch.as_tensor(BANDS,device=D)[state.levels];off=torch.cat((torch.zeros(1,device=D,dtype=torch.long),counts.cumsum(0))).to(torch.int32)
 mask=torch.arange(48,device=D)[None,:]<counts[:,None];coeff=p['beta'][mask].contiguous()
 return G,coeff,off
@torch.no_grad()
def validate(state,rig):
 G,C,O=native_model(state);r=Native(G,C,O,h=H,w=W,dll='rdna_official_cps_sentinel.dll',mode=-1)
 errors=[]
 for i,t in rig.val:
  r.cam=rig.c[i];r.R=rig.R[i];r.focal=float(rig.f[i]);im=r.render(t/299.,16).clamp(0,1)
  gt=torch.as_tensor(np.array(rig.images[i][t]),device=D,dtype=torch.float32)/255.
  errors.append(float((im-gt).square().mean()))
 return float(np.mean(-10*np.log10(np.maximum(errors,1e-12)))),float(np.mean(errors))
def main():
 p=argparse.ArgumentParser();p.add_argument('--init',default=str(BASE/'mvs_full_init.npz'));p.add_argument('--resume',default='');p.add_argument('--name',default='stage4_fullres_190k');p.add_argument('--points',type=int,default=190000);p.add_argument('--steps',type=int,default=7000);p.add_argument('--patch',type=int,default=128);p.add_argument('--batch',type=int,default=4);p.add_argument('--warmup',type=int,default=250);p.add_argument('--checkpoint-every',type=int,default=100);p.add_argument('--resume-every',type=int,default=250);p.add_argument('--opacity-init',type=float,default=.3);p.add_argument('--ssim',type=float,default=.2)
 p.add_argument('--lr-color',type=float,default=.005);p.add_argument('--lr-opacity',type=float,default=.002);p.add_argument('--lr-mu',type=float,default=.00012);p.add_argument('--lr-cov',type=float,default=.0003);p.add_argument('--lr-vel',type=float,default=.00018);p.add_argument('--lr-time',type=float,default=.0003);p.add_argument('--pilot',action='store_true');p.add_argument('--band-growth',action='store_true');a=p.parse_args()
 assert torch.cuda.is_available() and torch.version.hip and a.patch%16==0 and a.patch<=min(H,W)
 torch.set_num_threads(4);torch.manual_seed(301);rig=Rig();state=State(a)
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=bool(a.resume) or a.pilot)
 info={'source':'independent full-view MVS train-only; no official CPS initial weights','args':vars(a),'N':state.N,'static':int(state.static.sum()),'dynamic':int((~state.static).sum()),'train_images':6000,'holdout':'cam00 never loaded by trainer','resolution':[W,H],'sample_pixels_per_step':a.batch*a.patch*a.patch,'full4view_pixels':a.batch*W*H,'internal_val':rig.val,'internal_probe_val':rig.probe_val,'torch':torch.__version__,'hip':torch.version.hip}
 print('TRAIN_START',json.dumps(info),flush=True)
 atomic_json(out/'run_info.json',info)
 if not a.pilot and state.start==0:
  psnr,mse=validate(state,rig);state.best={'step':0,'psnr':psnr,'mse':mse};state.curves.append(state.best.copy());state.save_model(out/'best_4dgs.npz');print('VAL',state.best,flush=True);state.save_resume(out/'resume_state.npz',0)
 lr={'mu':a.lr_mu,'mt':a.lr_time,'vel':a.lr_vel,'ls':a.lr_cov,'off':a.lr_cov*.3,'lt':a.lr_time,'opacity':a.lr_opacity,'beta':a.lr_color}
 tick=time.perf_counter();dur=[];losses=[];candhist=[];unique_hist=[];seen=set();last_status={'step':state.start}
 sample_log=out/'training_samples.jsonl'
 for step in range(state.start+1,a.steps+1):
  t0=time.perf_counter();rows=state.rows();keys=('beta','opacity') if step<=a.warmup else KEYS
  records=[];mse=[];cand=[]
  samples=rig.samples(step,a.batch,a.patch)
  for sm in samples:
   rec,m,n=run_patch(state,rig,sm,rows,keys,ssim=a.ssim,scale=1/a.batch)
   if rec is not None:records.append(rec);mse.append(m);cand.append(n);seen.add((sm[0],sm[1]))
  if records:
   # Slow fine-tuning decay; the time and geometry state is explicitly independent.
   factor=1. if step<1000 else max(.2,1-(step-1000)/max(1,a.steps)*.7)
   nu=state.update(records,rows,{k:v*factor for k,v in lr.items()},step,keys)
  else:nu=0
  with sample_log.open('a',encoding='utf-8') as f:f.write(json.dumps({'step':step,'samples':samples,'updated_candidates':nu})+'\n')
  torch.cuda.synchronize();dt=time.perf_counter()-t0;dur.append(dt);losses.append(float(np.mean(mse)) if mse else 1.);candhist.extend(cand);unique_hist.append(nu)
  if step%20==0 or step<=3 or step==a.steps:
   s={'step':step,'median_step_seconds':float(np.median(dur[-20:])),'recent_patch_mse':float(np.mean(losses[-20:])),'candidate_median':float(np.median(candhist[-80:])) if candhist else 0,'unique_update_median':float(np.median(unique_hist[-20:])),'elapsed_seconds':time.perf_counter()-tick,'estimated_remaining_seconds':float(np.median(dur[-20:]))*(a.steps-step),'seen_train_observations_this_run':len(seen),'max_active_rows':rows,'gpu_reserved_bytes':int(torch.cuda.memory_reserved())}
   last_status=s;print('STEP',json.dumps(s),flush=True);atomic_json(out/'progress.json',{'run_info':info,'step':s,'best':state.best,'curves':state.curves,'events':state.events})
  if a.band_growth and step>=600 and step%400==0:
   # Try the lowest unfilled band periodically; rotate attempted bands.
   possible=[j for j in range(1,6) if bool((state.levels==j-1).any())]
   if possible:
    attempts={j:sum(1 for e in state.events if e.get('band')==j) for j in possible};j=min(possible,key=lambda j:(attempts[j],j))
    event=probe_band(state,rig,step,j,patch=min(128,a.patch));state.events.append(event);print('BAND_GATE',json.dumps(event),flush=True)
  if not a.pilot and (step%a.checkpoint_every==0 or step==a.steps):
   psnr,mse=validate(state,rig);val={'step':step,'psnr':psnr,'mse':mse};state.curves.append(val);print('VAL',val,flush=True)
   if psnr>state.best['psnr']:
    state.best=val;state.save_model(out/'best_4dgs.npz')
  if not a.pilot and (step%a.resume_every==0 or step==a.steps):
   state.save_resume(out/'resume_state.npz',step);state.save_model(out/'last_4dgs.npz')
   print('CHECKPOINT',step,flush=True);atomic_json(out/'progress.json',{'run_info':info,'step':last_status,'best':state.best,'curves':state.curves,'events':state.events,'last_checkpoint':step})
 if not a.pilot:
  state.save_resume(out/'resume_state.npz',a.steps);state.save_model(out/'last_4dgs.npz')
 atomic_json(out/'metrics.json',{'run_info':info,'curves':state.curves,'best':state.best,'events':state.events,'median_step_seconds':float(np.median(dur)),'training_seconds':time.perf_counter()-tick,'seen_train_observations_this_run':len(seen),'sampled_main_training_pixels_this_run':(a.steps-state.start)*a.batch*a.patch*a.patch})
 print('TRAIN_FINISHED',state.best,flush=True)
if __name__=='__main__':main()
