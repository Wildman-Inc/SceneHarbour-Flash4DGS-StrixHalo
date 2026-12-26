"""Independent held-out decoder for Stage4. Run after independent training only."""
from pathlib import Path
import subprocess,numpy as np
from PIL import Image
root=Path(__file__).resolve().parent; data=root/'research_data_neu3d'; src=data/'sear_steak'/'cam00.mp4'
# Historical evaluation path; this contains decoded source pixels, not official weights.
out=data/'official_flash4dgs/sear_steak/cam00_rgb_1352x1014.npy';out.parent.mkdir(parents=True,exist_ok=True)
if out.exists():
 a=np.load(out,mmap_mode='r',allow_pickle=False);assert a.shape==(300,1014,1352,3) and a.dtype==np.uint8
else:
 tmp=out.with_name(out.stem+'.partial.npy');a=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(300,1014,1352,3));size=2704*2028*3
 p=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-threads','4','-i',str(src),'-frames:v','300','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 for i in range(300):
  rgb=p.stdout.read(size);assert len(rgb)==size,(i,len(rgb));a[i]=np.asarray(Image.frombytes('RGB',(2704,2028),rgb).resize((1352,1014),Image.Resampling.BICUBIC),dtype=np.uint8)
 p.stdout.close();err=p.stderr.read();assert p.wait()==0,err;a.flush();del a;tmp.rename(out)
print('Held-out source RGB available locally; never use it for training or checkpoint selection.')
