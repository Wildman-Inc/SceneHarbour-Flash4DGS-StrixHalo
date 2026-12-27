"""Stage11 independent numerical audit + ray contribution based compaction (training-only)."""
import argparse, math, time, numpy as np, torch
import stage4_train as s, stage5_train as s5
from stage5_train import S5,sample
from stage9_compact import arrays,train_quality,speed,row_for
from stage4_train import ROOT,Rig,D,H,W,KEYS,BANDS,atomic_json,atomic_npz
from stage3_train import Blend

class ExactBlend(torch.autograd.Function):
 @staticmethod
 def forward(ctx,alpha,colors,bg):
  tr=torch.cat((torch.ones_like(alpha[:,:1]),1-alpha[:,:-1]),dim=1).cumprod(dim=1);w=alpha*tr;c=colors-bg
  ctx.save_for_backward(alpha,tr,w,c);return torch.bmm(w.transpose(1,2),c)+bg
 @staticmethod
 def backward(ctx,grad):
  alpha,tr,w,c=ctx.saved_tensors;dot=torch.bmm(c,grad.transpose(1,2));future=torch.cat((torch.flip(torch.flip((w*dot)[:,1:],[1]).cumsum(dim=1),[1]),torch.zeros_like(dot[:,:1])),1)
  return tr*dot-future/(1-alpha),torch.bmm(w,grad),None

def audit():
 torch.manual_seed(114);a=torch.rand(4,12,64,device=D)*.89+.1;a[:,0,:]=.99;a[:,3,:]=.985;c=torch.rand(4,12,3,device=D);bg=torch.zeros(3,device=D);g=torch.randn(4,64,3,device=D)
 def grad(fn):
  x=a.clone().requires_grad_();y=c.clone().requires_grad_();im=fn(x,y);return torch.autograd.grad((im*g).sum(),[x,y])
 def ref(x,y):
  tr=torch.cat((torch.ones_like(x[:,:1]),1-x[:,:-1]),dim=1).cumprod(dim=1);return torch.bmm((x*tr).transpose(1,2),y)
 base=grad(ref);out={}
 for label,typ in [('old',Blend),('exact',ExactBlend)]:
  nxt=grad(lambda x,y:typ.apply(x,y,bg));out[label]={'alpha_max_abs':float((base[0]-nxt[0]).abs().max()),'alpha_rel_l2':float((base[0]-nxt[0]).norm()/base[0].norm()),'color_max_abs':float((base[1]-nxt[1]).abs().max())}
 assert out['exact']['alpha_rel_l2']<1e-5;return out

def ray_score(st,rig):
 # Every training camera, six temporal strata, uniform grid of native pixel centers at stride 2.
 # Colors fixed at positive constant: derivative w.r.t. DC equals sum T_i alpha_i * Y00.
 score=torch.zeros(st.N,device=D);seen=torch.zeros(st.N,device=D);g=s.grid(0,0,992,1344)[::2,::2];rng=np.random.default_rng(85113)
 for c in range(20):
  for b in range(6):
   t=int(rng.integers(b*50,(b+1)*50))
   while (c,t) in rig.valset:t=int(rng.integers(b*50,(b+1)*50))
   tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),g)
   if not len(ids):continue
   local=st.local(ids,1,());local['beta']=torch.zeros((len(ids),1,3),device=D,requires_grad=True)
   im=s.render_local(local,torch.zeros_like(st.levels[ids]),rig.c[c],rig.R[c],tm,float(rig.f[c]),g)
   if not im.requires_grad:continue
   gr=torch.autograd.grad(im.sum(),local['beta'])[0];w=gr[:,0,:].mean(-1).clamp_min(0)/.2820947918
   score.index_add_(0,ids,w);seen.index_add_(0,ids,(w>0).float())
  print('RAY_CAMERA',c+1,'/20',flush=True)
 return score.cpu().numpy(),seen.cpu().numpy()

def main():
 p=argparse.ArgumentParser();p.add_argument('--name',default='stage11_ray_compaction');p.add_argument('--source',default='stage6_finetune_2k');p.add_argument('--steps',type=int,default=800);a=p.parse_args();a.resume='';torch.set_num_threads(4)
 out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False);res={'gradient_audit':audit(),'source':a.source,'method':'train-only sampled exact visibility-gradient DC; no official weights or holdout images used'};atomic_json(out/'summary.json',res);print('AUDIT',res['gradient_audit'],flush=True)
 s.Blend=ExactBlend;rig=Rig();rig.val=rig.val+rig.probe_val;s5.SOURCE=ROOT/'outputs'/a.source/'best_4dgs.npz';st=S5(a);z=dict(np.load(s5.SOURCE,allow_pickle=False));score,seen=ray_score(st,rig);st=None;torch.cuda.empty_cache();atomic_npz(out/'local_contribution.npz',score=score,seen=seen)
 res['contribution']={'samples':120,'pixels_per_sample':496*672,'nonzero_fraction':float((score>0).mean()),'score_percentiles':np.percentile(score,[0,10,25,50,75,90,95,99,100]).tolist()};print('CONTRIBUTION',res['contribution'],flush=True)
 row=row_for(rig);base=train_quality(z,rig);t=speed(z,row);res['baseline']={'psnr':base,'timing':t};print('BASE',res['baseline'],flush=True)
 order=np.argsort(score,kind='stable');lv=z['levels'];n=len(lv);res['candidates']=[];best=None
 for frac in (.05,.10,.15,.20,.30):
  keep=np.ones(n,bool);keep[order[:int(frac*n)]]=False;d=arrays(z,keep,lv);ps=train_quality(d,rig);tm=speed(d,row);entry={'fraction':frac,'points':int(keep.sum()),'train_psnr':ps,'drop_db':base-ps,'retained_ray_score':float(score[keep].sum()/score.sum()),'timing':tm};res['candidates'].append(entry);print('PRUNE',entry,flush=True);atomic_json(out/'summary.json',res)
  if ps>=base-.4 and tm['gpu_stream_fps']>=t['gpu_stream_fps']*1.04 and (best is None or tm['gpu_stream_fps']>best[0]):best=(tm['gpu_stream_fps'],d,entry)
 if best is None:
  res['status']='no compaction pass; use Stage6 control';atomic_json(out/'summary.json',res);print('NO_GATE',flush=True);return
 # Refit selected point set, retain independent data and reset optimizer. Exact alpha derivative.
 atomic_npz(out/'initial_pruned.npz',**best[1]);s5.SOURCE=out/'initial_pruned.npz';state=S5(a);res['selected']=best[2];res['status']='refitting';atomic_json(out/'summary.json',res)
 lr={'mu':.00009,'mt':.00015,'vel':.00010,'ls':.00020,'off':.00007,'lt':.00018,'opacity':.0015,'beta':.0025};best_ps=best[2]['train_psnr'];state.save_model(out/'best_4dgs.npz');res['fit']=[];tick=time.perf_counter()
 for step in range(1,a.steps+1):
  patch=512 if step%2 else 768;rr=state.rows();recs=[]
  for sm in sample(rig,70000+step,4,patch):
   rec,m,k=s.run_patch(state,rig,sm,rr,KEYS,ssim=.2,scale=.25)
   if rec:recs.append(rec)
  if recs:state.update(recs,rr,{k:v*max(.3,1-step/a.steps*.6) for k,v in lr.items()},step,KEYS)
  if step%20==0:print('FIT_STEP',step,'elapsed',time.perf_counter()-tick,flush=True)
  if step%100==0 or step==a.steps:
   ps,mse=s.validate(state,rig);res['fit'].append({'step':step,'train_psnr':ps,'mse':mse});print('FIT_VAL',step,ps,flush=True)
   if ps>best_ps:best_ps=ps;state.save_model(out/'best_4dgs.npz')
   res['best_train_psnr']=best_ps;atomic_json(out/'summary.json',res)
  if torch.cuda.memory_reserved()>24*1024**3:res['stopped']='memory cap';break
 last=dict(np.load(out/'best_4dgs.npz',allow_pickle=False));tm=speed(last,row);res['refit_timing']=tm;res['status']='train gate pass' if best_ps>=base-.05 and tm['gpu_stream_fps']>=t['gpu_stream_fps']*1.04 else 'train gate rejected';atomic_json(out/'summary.json',res);print('COMPLETE',res['status'],flush=True)
if __name__=='__main__':main()
