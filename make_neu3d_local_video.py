import sys, pathlib, subprocess, numpy as np
from PIL import Image,ImageDraw
root=pathlib.Path(__file__).resolve().parent
name=sys.argv[1];data=sys.argv[2]
p=root/'outputs'/name;z=np.load(root/'research_data_neu3d'/data/'views.npz');ids=np.flatnonzero(~z['train'])
width=896;height=480
tmp=p/'local_playback_frames';tmp.mkdir(exist_ok=True)
for k,i in enumerate(ids):
 im=Image.new('RGB',(width,height),(17,18,23))
 gt=Image.fromarray(np.uint8(z['images'][i]*255)).resize((448,448),Image.Resampling.BILINEAR)
 pred=Image.open(p/f'verified_heldout_{k:02d}.png').resize((448,448),Image.Resampling.BILINEAR)
 im.paste(gt,(0,32));im.paste(pred,(448,32))
 dr=ImageDraw.Draw(im);dr.text((12,11),'Ground truth / held-out cam00',fill='white');dr.text((460,11),'Independent 4DGS reconstruction',fill='white')
 im.save(tmp/f'{k:04d}.png')
subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate','6','-i',str(tmp/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(p/'local_nc_research_comparison.mp4')],check=True)
print(p/'local_nc_research_comparison.mp4')
