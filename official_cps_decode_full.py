"""Prepare exact official full-frame bicubic RGB evaluation material, NC local only."""
from pathlib import Path
import subprocess,numpy as np,time,concurrent.futures
from PIL import Image
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'research_data_neu3d'
def decode(s):
 src=DATA/s/'cam00.mp4';out=DATA/'official_flash4dgs'/s/'cam00_rgb_1352x1014.npy';tmp=out.with_name(out.stem+'.partial.npy')
 if out.exists():print('existing',s,flush=True);return
 mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(300,1014,1352,3))
 cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-threads','4','-i',str(src),'-frames:v','300','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
 t0=time.perf_counter();p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=16*1024*1024);sz=2704*2028*3
 for i in range(300):
  b=p.stdout.read(sz);assert len(b)==sz,(s,i,len(b));pic=Image.frombytes('RGB',(2704,2028),b)
  mm[i]=np.asarray(pic.resize((1352,1014),Image.Resampling.BICUBIC),dtype=np.uint8)
  if i%100==0:print('decode',s,i,time.perf_counter()-t0,flush=True)
 p.stdout.close();err=p.stderr.read();assert p.wait()==0,err
 mm.flush();del mm;tmp.rename(out);print('ready',s,time.perf_counter()-t0,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p:
 for _ in p.map(decode,['coffee_martini','sear_steak']):pass
