from reconstruct import *
from benchmark_rdna import HIP,load_model
from PIL import ImageDraw,ImageFont
import subprocess
@torch.no_grad()
def main():
    import argparse; ap=argparse.ArgumentParser();ap.add_argument('--model',default='tuned_full');ap.add_argument('--suffix',default='');args=ap.parse_args()
    m=load_model(ROOT/'outputs'/args.model/'verified_4dgs.npz')
    n=384;gpu=HIP(m,n,'rdna_inference_v3.dll')
    out=ROOT/'outputs'/('demo'+args.suffix);out.mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19);title=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',25)
    for i in range(96):
        time=i/95;angle=2*math.pi*(.78+.70*time)
        C,R=camera(angle,.2);gt=procedural_scene(C,R,time,n)
        pred=gpu.render(torch.tensor(C,device='cuda'),torch.tensor(R,device='cuda'),time,16,1).clamp(0,1).cpu().numpy()
        panel=Image.new('RGB',(800,462),'#101922');d=ImageDraw.Draw(panel)
        d.text((16,7),'SceneHarbour  /  4D Gaussian reconstruction',font=title,fill='#e3f4ff')
        for k,(label,img) in enumerate([('Independent synthetic reference',gt),('Learned 4DGS  |  AMD HIP',pred)]):
            x=8+400*k;panel.paste(Image.fromarray(np.uint8(np.clip(img,0,1)*255)),(x,52));d.text((x,34),label,font=font,fill='#c2d2df')
        d.text((16,439),f'Novel view + time  |  t = {time:.3f}  |  trained at 96 x 96, {len(m.mu)} Gaussians',font=font,fill='#9db4c5')
        panel.save(out/f'frame{i:03d}.png')
        if i==47:panel.save(ROOT/'outputs'/('SceneHarbour_RDNA4DGS_preview'+args.suffix+'.png'))
    subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-framerate','24','-i',str(out/'frame%03d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(ROOT/'outputs'/('SceneHarbour_RDNA4DGS_demo'+args.suffix+'.mp4'))],check=True)
if __name__=='__main__':main()
