"""Decode high-res views with the identical Stage2 calibration and train/holdout split.
Local-only non-commercial dataset; do not redistribute raw or derived images."""
from pathlib import Path
import argparse, subprocess, concurrent.futures, numpy as np, time, json
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--res',type=int,default=224);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
 src=ROOT/'research_data_neu3d/sear_steak'
 old=ROOT/'research_data_neu3d/sear_steak_full'
 out=ROOT/'research_data_neu3d'/f'sear_steak_stage3_{a.res}';out.mkdir(exist_ok=True)
 meta=json.loads((old/'metadata.json').read_text())
 ids=meta['selected_camera_ids']; res=a.res; count=len(meta['frame_indices']); assert count==60 and len(ids)==21
 tmp=out/'images_rgb_uint8.partial.npy'; dst=out/'images_rgb_uint8.npy'
 if dst.exists(): print('Already exists',dst);return
 frames=np.lib.format.open_memmap(tmp, mode='w+',dtype=np.uint8,shape=(count*len(ids),res,res,3))
 def decode(i):
  path=src/f'{ids[i]}.mp4'; vf=f"select=not(mod(n\\,5)),crop=2028:2028:(iw-2028)/2:(ih-2028)/2,scale={res}:{res}:flags=lanczos"
  data=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-threads','2','-i',str(path),'-vf',vf,'-frames:v',str(count),'-fps_mode','vfr','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
  img=np.frombuffer(data.stdout,np.uint8).reshape(count,res,res,3)
  frames[i*count:(i+1)*count]=img
  return i
 tic=time.perf_counter()
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  fut=[pool.submit(decode,i) for i in range(len(ids))]
  for f in concurrent.futures.as_completed(fut):print('decoded',ids[f.result()],flush=True)
 frames.flush();del frames;tmp.rename(dst)
 z=np.load(old/'views.npz');np.savez(out/'calibration.npz',**{k:z[k] for k in z.files if k!='images'})
 meta.update(processed_res=res,storage='uint8_rgb',source_calibration='identical to Stage2',decode_seconds=time.perf_counter()-tic)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('stage3 dataset ready',time.perf_counter()-tic,flush=True)
if __name__=='__main__':main()
