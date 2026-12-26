"""Training-only contribution/cost pruning for Stage3 NC reconstruction.
Select the smallest model passing the internal train-side PSNR gate, before cam00 audit.
"""
from stage3_train import *
def subset(m,ids):
 d=m.mu.device;n=len(ids);i=torch.tensor(ids,device=d,dtype=torch.long)
 p=PatchModel((m.mu.detach().cpu().numpy()[ids],m.mt.detach().cpu().numpy()[ids],np.zeros((n,3),'f')),d)
 with torch.no_grad():
  for k in ['mu','mt','vel','ls','off','lt','opacity','beta','levels']:getattr(p,k).copy_(getattr(m,k)[i])
 return p
@torch.no_grad()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--name',default='stage3_mvs24k_224');ap.add_argument('--prefix',default='stage3_pruned');ap.add_argument('--gate-db',type=float,default=.15);a=ap.parse_args()
 d='cuda';m=load(ROOT/'outputs'/a.name/'verified_4dgs.npz',d);m.cut=1e-8;n=len(m.mu)
 data=ROOT/'research_data_neu3d/sear_steak_stage3_224';z=np.load(data/'calibration.npz');im=np.load(data/'images_rgb_uint8.npy',mmap_mode='r');grid=torch.tensor(pixel_grid(224),device=d)
 C=torch.tensor(z['camera'],device=d);R=torch.tensor(z['rot'],device=d);T=torch.tensor(z['time'],device=d);fo=z['focal'];train=np.flatnonzero(z['train'])
 rng=np.random.default_rng(2198);val=rng.choice(np.array([i*60+j for i in range(1,21) for j in [6,33,54]]),20,replace=False)
 ids=np.array([i*60+j for i in range(1,21) for j in [2,15,29,42,57]]);ids=np.setdiff1d(ids,val);assert min(ids)>=60
 def render(m,i,importance=None):
  return m.render(C[i],R[i],T[i],grid,float(fo[i]),224,importance=importance)
 def score(m):
  e=[float((render(m,int(i)).clamp(0,1)-torch.tensor(np.asarray(im[i]),device=d,dtype=torch.float32)/255.).square().mean()) for i in val]
  return float(np.mean(-10*np.log10(np.maximum(e,1e-12))))
 tic=time.perf_counter();importance=[torch.zeros(n,device=d) for _ in range(3)]
 for i in ids:render(m,int(i),importance)
 w,cost,mx=[x.cpu().numpy() for x in importance]
 base=score(m);print('base',base,'importance observation',len(ids),'sec',time.perf_counter()-tic,flush=True)
 # Favor consistently useful splats; cost exponent modest to avoid discarding broad background.
 choices=[]
 for exp in [0.0,.3,.6]:
  rank=w/np.maximum(cost,1.)**exp
  for count in [20480,18432,16384,14336,12288]:
   keep=np.sort(np.argsort(rank)[-count:]);candidate=subset(m,keep);s=score(candidate);row={'exp':exp,'count':count,'internal_psnr':s,'delta_db':s-base,'quality_pass':s>=base-a.gate_db};choices.append(row)
   print('prune',row,flush=True)
   if row['quality_pass']:
    out=ROOT/'outputs'/f'{a.prefix}_{count}_cost{int(exp*10)}';out.mkdir(exist_ok=False);save(candidate,out/'verified_4dgs.npz')
    (out/'prune_metrics.json').write_text(json.dumps({'baseline_internal_psnr':base,'method':'sum compositing weight / projected tile count exponent','importance_observations':len(ids),'importance_indices':ids.tolist(),'internal_eval_indices':val.tolist(),'row':row},indent=2))
 best=min([x for x in choices if x['quality_pass']],key=lambda x:(x['count'],-x['internal_psnr']),default=None)
 report={'baseline_internal_psnr':base,'selected':best,'candidates':choices,'importance_observations':len(ids),'seconds':time.perf_counter()-tic}
 (ROOT/'outputs'/a.name/'prune_sweep.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps(report),flush=True)
if __name__=='__main__':main()
