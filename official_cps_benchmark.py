"""Official checkpoint fixed-protocol render metrics; independent pipeline, local only."""
from official_cps_eval import *
def setup(scene,dll,mode):
 v,C,O=ckpt(scene);G=gaussian(v,'official');r=Native(G,C,O,dll=dll,mode=mode);cams=camjson(scene)
 rows=[cams[f'cam00_{i:04d}'] for i in range(300)]
 assert all(x['position']==rows[0]['position'] and x['rotation']==rows[0]['rotation'] and x['fx']==rows[0]['fx'] and x['fy']==rows[0]['fy'] for x in rows)
 r.set_camera(rows[0]);return r,G,C,O,rows[0]
@torch.no_grad()
def measure(r,tile,npass=4):
 times=[];gput=[];pairs=[]
 e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True)
 # GPU event interval includes pipeline host stalls (count readback); E2E additionally includes Python/event-sync overhead.
 for rep in range(npass):
  v=[];u=[];pp=[]
  for i in range(300):
   t0=time.perf_counter_ns();e0.record();r.render(i/299.,tile);e1.record();e1.synchronize()
   e=(time.perf_counter_ns()-t0)*1e-6;g=e0.elapsed_time(e1)
   if i>=11:v.append(e);u.append(g);pp.append(r.pairs)
  times.append(v);gput.append(u);pairs.append(pp)
  print('FPS pass',rep+1,'stream',1000/np.mean(u),'E2E',1000/np.mean(v),'pairs',np.median(pp),flush=True)
 return {'passes':npass,'discard_first':11,'frames_included':npass*289,'e2e_fps':float(1000/np.mean(times)),'gpu_stream_fps':float(1000/np.mean(gput)),'e2e_ms_per_frame':times,'gpu_stream_ms_per_frame':gput,'e2e_per_pass_fps':[float(1000/np.mean(a)) for a in times],'gpu_stream_per_pass_fps':[float(1000/np.mean(a)) for a in gput],'median_pairs':float(np.median(pairs))}
@torch.no_grad()
def quality(scene,r,tile):
 gt=np.load(DATA/'official_flash4dgs'/scene/'cam00_rgb_1352x1014.npy',mmap_mode='r');assert gt.shape==(300,H,W,3)
 mse=[];ch=[];q=[]
 outdir=ROOT/'outputs'/f'official_cps_{scene}';outdir.mkdir(exist_ok=True)
 for i in range(300):
  im=r.render(i/299.,tile).clamp(0,1);target=torch.tensor(np.array(gt[i]),device='cuda',dtype=torch.float32)/255.
  diff=(im-target).square();mse.append(float(diff.mean()));ch.append(diff.mean(dim=(0,1)).cpu().numpy().tolist())
  # PNG-export metrics (quantized predicted image), separate from float metric.
  q.append(float(((im.mul(255).round().div(255)-target).square()).mean()))
  if i in [0,150,299]:
   im0=Image.fromarray((im*255).round().byte().cpu().numpy());im0.thumbnail((676,507));im0.save(outdir/f'cam00_{i:04d}_local_preview.png')
   gt0=Image.fromarray(gt[i]);gt0.thumbnail((676,507));gt0.save(outdir/f'cam00_{i:04d}_gt_preview.png')
  if i%100==0:print('quality progress',scene,i,-10*math.log10(max(mse[-1],1e-12)),flush=True)
 return {'frames':300,'mean_psnr_db':float(np.mean(-10*np.log10(np.maximum(mse,1e-12)))),'mean_rgb_mse':float(np.mean(mse)),'mean_per_channel_psnr_db':float(np.mean(-10*np.log10(np.maximum(ch,1e-12)))),'mean_quantized_psnr_db':float(np.mean(-10*np.log10(np.maximum(q,1e-12)))),'per_frame_mse':mse,'per_frame_channel_mse':ch}
def main():
 p=argparse.ArgumentParser();p.add_argument('scene',choices=['coffee_martini','sear_steak']);p.add_argument('--dll',default='rdna_official_cps_v2.dll');p.add_argument('--mode',type=int,default=-1);p.add_argument('--tile',type=int,default=16);p.add_argument('--label',default='baseline');p.add_argument('--timing-only',action='store_true');p.add_argument('--quality-only',action='store_true');a=p.parse_args()
 torch.set_num_threads(4);assert torch.version.hip and torch.cuda.is_available()
 r,G,C,O,cam=setup(a.scene,a.dll,a.mode);path=ROOT/'outputs'/f'official_cps_{a.scene}'/f'{a.label}.json'
 row={'scene':a.scene,'model_source':'HF laputazz/Flash4DGS lossless cps_export.npz','official_model_sha256':hashlib.sha256((DATA/'official_flash4dgs'/a.scene/'cps_export.npz').read_bytes()).hexdigest(),'gaussians':len(G),'resolution':[W,H],'camera':'cam00','timestamps':'0..299 / 299','dtype':'FP32','dll':a.dll,'mode':a.mode,'tile':a.tile,'torch':torch.__version__,'hip':torch.version.hip}
 if not a.quality_only:
  row['timing']=measure(r,a.tile);path.write_text(json.dumps(row,indent=2));print('TIMING',a.scene,a.label,{k:v for k,v in row['timing'].items() if k!='e2e_ms_per_frame' and k!='gpu_stream_ms_per_frame'},flush=True)
 if not a.timing_only:
  row['quality']=quality(a.scene,r,a.tile);path.write_text(json.dumps(row,indent=2));print('QUALITY',a.scene,a.label,{k:v for k,v in row['quality'].items() if not k.startswith('per_frame')},flush=True)
if __name__=='__main__':main()
