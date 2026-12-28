"""Single held-out evaluation of official-aligned final iteration; report both PSNR conventions.
RGB float MSE metric matches prior SceneHarbour; per-channel PSNR matches upstream train log;
RGB8 round-to-nearest matches offline rendered-image metric (quantization convention noted).
"""
import argparse,json,numpy as np,torch
from pathlib import Path
from stage9_compact import native,holdout_camera,Tuned,Indexed,measure,reduce_timing,W,H,D,atomic_json
from stage4_evaluate import DATA
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert a.run in ('stage15_selected_official_7k','stage15_selected_official_7k_resume6500')
root=Path('outputs')/a.run;s=json.loads((root/'summary.json').read_text());assert s['status']=='finished' and s['completed_steps']==7000 and s['final_iteration']['step']==7000
o=root/'evaluation';o.mkdir(exist_ok=False);torch.set_num_threads(4)
with np.load(root/'final_4dgs.npz',allow_pickle=False) as z:data=dict(z)
G,C,O=native(data);row=holdout_camera();ref=Tuned(G,C,O,row,dll='rdna_official_cps_sentinel.dll');r=Indexed(G,C,O,row,bins=128,mode=-1)
gt=np.load(DATA/'official_flash4dgs/sear_steak/cam00_rgb_1352x1014.npy',mmap_mode='r')
errors=[];channel=[];quant=[];deltas=[];rms=[]
for i in range(300):
 t=i/299.;b=ref.render(t,16).clone();im=r.render(t,16);d=(im-b).abs();deltas.append(float(d.max()));rms.append(float(d.square().mean().sqrt()))
 g=torch.as_tensor(np.array(gt[i]),device=D,dtype=torch.float32)/255.;squared=(im.clamp(0,1)-g).square();errors.append(float(squared.mean()));channel.append(squared.mean((0,1)).cpu().tolist())
 q=(im.clamp(0,1)*255).round()/255;quant.append(float((q-g).square().mean()))
timing=measure(r,16,4);doc={'resolution':[W,H],'holdout':'cam00 all 300 frames, final iteration selected before holdout','frames':300,'mean_psnr_db':float(np.mean(-10*np.log10(np.maximum(errors,1e-12)))),'mean_channel_psnr_db':float(np.mean(-10*np.log10(np.maximum(channel,1e-12)))),'mean_rgb8_round_psnr_db':float(np.mean(-10*np.log10(np.maximum(quant,1e-12)))),'mean_rgb_mse':float(np.mean(errors)),'timing':reduce_timing(timing),'gpu_p95_ms':float(np.percentile(np.asarray(timing['gpu_stream_ms_per_frame']).ravel(),95)),'e2e_p95_ms':float(np.percentile(np.asarray(timing['e2e_ms_per_frame']).ravel(),95)),'parity':{'frames':300,'max_delta':max(deltas),'max_rmse':max(rms),'quality_pass':max(deltas)<.5/255 and max(rms)<1e-4},'index_setup_seconds':r.setup_seconds,'bins':128,'mode':-1}
assert doc['parity']['quality_pass'];atomic_json(o/'final_summary.json',doc);print('FINAL',doc,flush=True)
