"""Stage4 local-only original-resolution Sear Steak training material.
Training cameras only; cam00 is never decoded by this script.
"""
from pathlib import Path
from PIL import Image
import argparse,subprocess,numpy as np,time,concurrent.futures,json,os
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'research_data_neu3d';BASE=DATA/'sear_steak_stage4_fullres'
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);a=p.parse_args()
 BASE.mkdir(exist_ok=True);src=DATA/'sear_steak';meta=json.loads((DATA/'sear_steak_full/metadata.json').read_text())
 cams=meta['selected_camera_ids'];assert len(cams)==21 and cams[0]=='cam00'
 names=cams[1:];size=2704*2028*3;T=300;H=1014;W=1352
 def one(name):
  out=BASE/f'{name}_rgb_1352x1014.npy';tmp=BASE/f'{name}_rgb_1352x1014.partial.npy'
  if out.exists():
   mm=np.load(out,mmap_mode='r');assert mm.shape==(T,H,W,3) and mm.dtype==np.uint8;print('EXISTS',name,flush=True);return
  mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(T,H,W,3));t0=time.perf_counter()
  cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-threads','2','-i',str(src/f'{name}.mp4'),'-frames:v','300','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
  proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=16*1024*1024)
  try:
   for i in range(T):
    b=proc.stdout.read(size);assert len(b)==size,(name,i,len(b))
    mm[i]=np.asarray(Image.frombytes('RGB',(2704,2028),b).resize((W,H),Image.Resampling.BICUBIC),dtype=np.uint8)
    if i in [99,199]:print('DECODING',name,i+1,'sec',time.perf_counter()-t0,flush=True)
   proc.stdout.close();err=proc.stderr.read();assert proc.wait()==0,err
   mm.flush();del mm;tmp.rename(out);print('READY',name,'seconds',time.perf_counter()-t0,flush=True)
  finally:
   if proc.poll() is None:proc.terminate();proc.wait()
 # Prioritize evenly spaced reference cameras for early initialization and timing.
 prio=['cam01','cam05','cam09','cam12','cam16','cam20','cam02','cam04','cam06','cam08','cam10','cam11','cam13','cam14','cam15','cam17','cam18','cam19','cam03','cam07']
 assert set(prio)==set(names)
 tic=time.perf_counter()
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  for _ in pool.map(one,prio):pass
 z=np.load(DATA/'sear_steak_full/views.npz',allow_pickle=False)
 # Source LLFF independent calibration/normalization, not the pretrained checkpoint.
 ix=np.arange(0,21*60,60)
 assert np.all(z['train'][ix[1:]]) and not z['train'][0]
 np.savez(BASE/'calibration_train.npz',camera=z['camera'][ix[1:]],rot=z['rot'][ix[1:]],focal=z['focal'][ix[1:]],camera_names=np.asarray(names),time=np.linspace(0,1,300,dtype='f'),init_mu=z['init_mu'],init_mt=z['init_mt'],init_color=z['init_color'])
 rec={'camera_names':names,'train_images':len(names)*T,'resolution':[W,H],'native_original_resolution':[2704,2028],'resize':'full-frame PIL bicubic, no crop','heldout':'cam00 excluded','seconds':time.perf_counter()-tic,'calibration':'source LLFF pose transformation and train-side SIFT geometry normalization (Stage2), no official weights'}
 (BASE/'metadata.json').write_text(json.dumps(rec,indent=2));print('DECODE_COMPLETE',rec,flush=True)
if __name__=='__main__':main()
