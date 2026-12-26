"""Stage4 independent model evaluation — use cam00 only AFTER train-side checkpoint selection.
Non-commercial dataset and derived checkpoint stay local. No official CPS initial weights.
"""
from pathlib import Path
import argparse,json,time,math,hashlib,collections,numpy as np,torch
from PIL import Image
from stage4_train import H,W,D,KEYS,cov_factor,atomic_json
from reconstruct import BANDS
from official_cps_exact import Tuned,Indexed
from official_cps_benchmark import measure
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'research_data_neu3d'
def union_area(rects):
 # Exact union of half-open axis-aligned patch rectangles via x-sweep.
 if not rects:return 0
 cuts=sorted(set(v for r in rects for v in (r[0],r[2])));area=0
 for x0,x1 in zip(cuts,cuts[1:]):
  y=sorted((r[1],r[3]) for r in rects if r[0]<x1 and r[2]>x0)
  if not y:continue
  lo,hi=y[0];L=0
  for a,b in y[1:]:
   if a>hi:L+=hi-lo;lo,hi=a,b
   else:hi=max(hi,b)
  L+=hi-lo;area+=(x1-x0)*L
 return area
def coverage(log,maxstep):
 rows={}
 with log.open(encoding='utf-8') as f:
  for line in f:
   try:x=json.loads(line)
   except json.JSONDecodeError:continue
   if x['step']<=maxstep:rows[x['step']]=x['samples']
 groups=collections.defaultdict(list);pixels=0
 for step,samples in rows.items():
  for c,t,y,x,p in samples:groups[(c,t)].append((x,y,x+p,y+p));pixels+=p*p
 unique=sum(union_area(v) for v in groups.values());tile_union=0
 for rects in groups.values():
  r=[(x0//16,y0//16,(x1+15)//16,(y1+15)//16) for x0,y0,x1,y1 in rects];tile_union+=union_area(r)
 return {'selected_step_limit':maxstep,'logged_steps':len(rows),'unique_camera_time_observations':len(groups),'sampled_pixels_with_repeats':pixels,'unique_pixels_exact_union':unique,'unique_pixel_coverage_6000_frames':unique/(6000*H*W),'unique_pixel_coverage_5960_gradient_eligible_frames':unique/(5960*H*W),'tiles_touched_16x16_exact_union':tile_union,'tiles_touched_fraction_6000_frames':tile_union/(6000*((W+15)//16)*((H+15)//16)),'equivalent_full_4view_iterations':pixels/(4*H*W),'fraction_of_7000_full4view_pixels':pixels/(7000*4*H*W)}
def load_model(path):
 z=np.load(path,allow_pickle=False);n=len(z['mu']);p={k:torch.tensor(z[k],device=D) for k in KEYS if k!='beta'}
 L=cov_factor(p);C=(L@L.transpose(-1,-2)).reshape(-1,9)
 G=torch.cat((p['mu'],p['mt'],p['vel'],(-p['lt']).exp(),p['opacity'].sigmoid(),C),-1).contiguous()
 coeff=torch.tensor(z['coefficients'],device=D).contiguous();off=torch.tensor(z['offsets'],device=D,dtype=torch.int32).contiguous()
 lv=z['levels'];assert np.array_equal(np.diff(z['offsets']),np.asarray(BANDS)[lv]) and len(coeff)==int(off[-1])
 return G,coeff,off,{'gaussians':n,'static':int(z['static'].sum()),'dynamic':int(n-z['static'].sum()),'levels':np.bincount(lv,minlength=6).tolist(),'coeff_rows':len(coeff)}
def holdout_camera():
 # Independent LLFF source normalization. No official CPS camera pose needed.
 z=np.load(DATA/'sear_steak_full/views.npz',allow_pickle=False);assert not z['train'][0]
 C=z['camera'][0];R=z['rot'][0];fo=float(z['focal'][0]);rc=R.copy();rc[1]*=-1
 return {'position':C.tolist(),'rotation':rc.T.tolist(),'width':W,'height':H,'fx':fo*H/2,'fy':fo*H/2}
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--name',default='stage4_fullres_190k_512_7k');p.add_argument('--checkpoint',default='best_4dgs.npz');p.add_argument('--require-complete',action='store_true');a=p.parse_args()
 root=ROOT/'outputs'/a.name;train=json.loads((root/'metrics.json').read_text())
 if a.require_complete:assert int(train['run_info']['args']['steps'])==7000 and (root/'last_4dgs.npz').exists()
 path=root/a.checkpoint;out=root/'evaluation';out.mkdir(exist_ok=True)
 G,C,O,meta=load_model(path);row=holdout_camera();ref=Tuned(G,C,O,row,dll='rdna_official_cps_sentinel.dll');fast=Indexed(G,C,O,row,bins=128)
 # Heldout first accessed here, only after best selection.
 gt=np.load(DATA/'official_flash4dgs/sear_steak/cam00_rgb_1352x1014.npy',mmap_mode='r');assert gt.shape==(300,H,W,3)
 errors=[];ch=[];maxdelta=[];rmse=[]
 for i in range(300):
  t=i/299.;b=ref.render(t,16).clone();q=fast.render(t,16);target=torch.as_tensor(np.array(gt[i]),device=D,dtype=torch.float32)/255.
  delta=(q-b).abs();maxdelta.append(float(delta.max()));rmse.append(float(delta.square().mean().sqrt()))
  diff=(q.clamp(0,1)-target).square();errors.append(float(diff.mean()));ch.append(diff.mean((0,1)).cpu().numpy().tolist())
  if i in (0,75,150,225,299):
   pred=(q.clamp(0,1)*255).round().byte().cpu().numpy();panel=Image.new('RGB',(W*2,H));panel.paste(Image.fromarray(gt[i]),(0,0));panel.paste(Image.fromarray(pred),(W,0));panel.save(out/f'cam00_{i:04d}_comparison_local.png')
  if i%100==0:print('EVAL quality',i,-10*math.log10(max(errors[-1],1e-12)),flush=True)
 parity={'frames':300,'max_delta':max(maxdelta),'max_rmse':max(rmse),'quality_pass':max(maxdelta)<.5/255 and max(rmse)<1e-4}
 assert parity['quality_pass'],parity
 print('PARITY',parity,flush=True)
 quality={'frames':300,'mean_psnr_db':float(np.mean(-10*np.log10(np.maximum(errors,1e-12)))),'mean_rgb_mse':float(np.mean(errors)),'mean_channel_psnr':float(np.mean(-10*np.log10(np.maximum(ch,1e-12)))),'per_frame_psnr':[float(-10*np.log10(max(x,1e-12))) for x in errors]}
 # Render speed only, identical to official checkpoint comparison protocol.
 timing=measure(fast,16);stats={}
 for key in ['e2e','gpu_stream']:
  v=np.asarray(timing[key+'_ms_per_frame']).ravel()
  stats[key]={'mean_ms':float(v.mean()),'mean_fps':float(1000/v.mean()),'p50_ms':float(np.percentile(v,50)),'p95_ms':float(np.percentile(v,95)),'p95_latency_equivalent_fps':float(1000/np.percentile(v,95)),'per_frame_fps_p95':float(np.percentile(1000/v,95))}
 beststep=int(train['best']['step']) if 'best' in a.checkpoint else int(train['run_info']['args']['steps'])
 cov=coverage(root/'training_samples.jsonl',beststep);cov_all=coverage(root/'training_samples.jsonl',int(train['run_info']['args']['steps']))
 report={'source':'our independent SIFT/MVS initialization; trained only cam01-20; no official checkpoint initial weights','selected_checkpoint':a.checkpoint,'selected_checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'selected_step':beststep,'training_best_internal':train['best'],'resolution':[W,H],'holdout':'cam00, all 300 frames','model':meta,'quality':quality,'timing':timing,'latency_percentiles':stats,'parity':parity,'coverage_at_selected_checkpoint':cov,'coverage_all_iterations':cov_all,'official_paper':{'psnr_db':34.17,'fps':1930},'official_weights_independent_hip':{'psnr_db':34.12986499103493,'gpu_stream_fps':504.4802090023373,'e2e_fps':472.03514358810907},'temporal_index':{'bins':128,'setup_seconds':fast.setup_seconds,'median_candidates':float(np.median(fast.counts_per_bin))},'torch':torch.__version__,'hip':torch.version.hip}
 atomic_json(out/'stage4_final_evaluation.json',report)
 summary={k:v for k,v in report.items() if k not in ('timing','quality')};summary['timing']={k:v for k,v in timing.items() if not k.endswith('_ms_per_frame')};summary['quality']={k:v for k,v in quality.items() if k!='per_frame_psnr'}
 atomic_json(out/'stage4_summary.json',summary);print('EVAL_COMPLETE',json.dumps(summary),flush=True)
def guarded_main():
 import sys,os,subprocess
 name=sys.argv[sys.argv.index('--name')+1] if '--name' in sys.argv else 'stage4_fullres_190k_512_7k'
 root=ROOT/'outputs'/name;out=root/'evaluation';out.mkdir(exist_ok=True)
 chk=sys.argv[sys.argv.index('--checkpoint')+1] if '--checkpoint' in sys.argv else 'best_4dgs.npz'
 expected=hashlib.sha256((root/chk).read_bytes()).hexdigest()
 summary=out/'stage4_summary.json'
 if summary.exists():
  old=json.loads(summary.read_text())
  if old.get('selected_checkpoint_sha256')==expected:print('EVAL_ALREADY_COMPLETE',expected,flush=True);return
 lock=out/'evaluation.lock'
 try:
  with lock.open('x',encoding='utf-8') as f:f.write(json.dumps({'pid':os.getpid(),'checkpoint_sha256':expected,'time':time.time()}))
 except FileExistsError:raise RuntimeError('Evaluation lock exists. Verify PID in evaluation.lock; a second GPU run is forbidden.')
 try:
  pidfile=ROOT/'outputs'/(name+'.pid')
  if pidfile.exists():
   pid=int(pidfile.read_text(encoding='utf-8-sig').strip())
   # Wait for training process to exit; no overlap between evaluation and optimizer.
   while subprocess.run(['powershell','-NoProfile','-Command',f'if(Get-Process -Id {pid} -ErrorAction SilentlyContinue){{exit 0}}else{{exit 1}}'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:time.sleep(3)
  main()
 finally:
  if lock.exists():
   try:
    if json.loads(lock.read_text()).get('pid')==os.getpid():lock.unlink()
   except Exception:pass
if __name__=='__main__':guarded_main()
