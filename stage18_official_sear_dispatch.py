"""Same author Sear Steak numeric checkpoint benchmark, fixed predeclared modes."""
import json,time,hashlib
from pathlib import Path
import torch,numpy as np
from official_cps_eval import ckpt,gaussian,camjson,DATA
from official_cps_benchmark import measure
from stage14_inference_bench import Indexed,measure_pair_full
from stage18_inference_dispatch import Dispatch
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs'/'stage18_official_sear_dispatch'
def hash_tensor(t):
    a=t.detach().cpu().contiguous().numpy();return {'shape':list(a.shape),'dtype':str(a.dtype),'sha256':hashlib.sha256(a.tobytes(order='C')).hexdigest()}
def timing_compact(t):
    return {k:v for k,v in t.items() if not k.endswith('_ms_per_frame')}
@torch.no_grad()
def main():
    torch.set_num_threads(4);assert torch.cuda.is_available() and torch.version.hip
    OUT.mkdir(exist_ok=False);p=DATA/'official_flash4dgs/sear_steak/cps_export.npz'
    v,C,O=ckpt('sear_steak');G=gaussian(v,'official');cams=camjson('sear_steak');row=cams['cam00_0000']
    assert all((cams[f'cam00_{i:04d}']['position'],cams[f'cam00_{i:04d}']['rotation'],cams[f'cam00_{i:04d}']['fx'],cams[f'cam00_{i:04d}']['fy'])==(row['position'],row['rotation'],row['fx'],row['fy']) for i in range(300))
    source={'author_model':'https://huggingface.co/laputazz/Flash4DGS/resolve/main/n3dv/sear_steak/point_cloud/iteration_7000/cps_export.npz','npz_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'npz_bytes':p.stat().st_size,'G':hash_tensor(G),'C':hash_tensor(C),'O':hash_tensor(O),'camera_json_sha256':hashlib.sha256((p.parent/'cameras.json').read_bytes()).hexdigest(),'target_sha256':hashlib.sha256((p.parent/'cam00_rgb_1352x1014.npy').read_bytes()).hexdigest(),'dll_sha256':hashlib.sha256((ROOT/'stage18_inference_dispatch.dll').read_bytes()).hexdigest()}
    print('SOURCE',source,flush=True)
    base=Indexed(G,C,O,row,bins=128);modes=[(4,0),(4,1)];renders=[Dispatch(G,C,O,row,variant=a,blend=b) for a,b in modes]
    gt=np.load(p.parent/'cam00_rgb_1352x1014.npy',mmap_mode='r');assert gt.shape==(300,1014,1352,3)
    errs=[];channels=[];quant=[];gate=[{'config':list(x),'max_rgb_delta':0.,'max_rmse':0.,'key_count_mismatch_frames':0,'key_mismatch_frames':0,'frames':300} for x in modes]
    for i in range(300):
        ts=i/299.;im=base.render(ts).clone();bn=int(base.ranges[-1].item());target=torch.tensor(np.array(gt[i]),device='cuda',dtype=torch.float32)/255.
        d=(im.clamp(0,1)-target).square();errs.append(float(d.mean()));channels.append(d.mean((0,1)).cpu().tolist());quant.append(float(((im.clamp(0,1)*255).round()/255-target).square().mean()))
        for q,r in zip(gate,renders):
            z=r.render(ts);nn=int(r.ranges[-1].item());diff=(z-im).abs()
            q['max_rgb_delta']=max(q['max_rgb_delta'],float(diff.max()));q['max_rmse']=max(q['max_rmse'],float(diff.square().mean().sqrt()));q['key_count_mismatch_frames']+=int(bn!=nn)
            if bn==nn:q['key_mismatch_frames']+=int(not torch.equal(base.sorted[:bn],r.sorted[:nn]))
        if i%100==0:print('QUALITY',i,-10*np.log10(max(errs[-1],1e-12)),flush=True)
    quality={'rgb_float_psnr_db':float(np.mean(-10*np.log10(np.maximum(errs,1e-12)))),'rgb8_round_psnr_db':float(np.mean(-10*np.log10(np.maximum(quant,1e-12)))),'mean_channel_psnr_db':float(np.mean(-10*np.log10(np.maximum(channels,1e-12))))}
    for q in gate:q['exact_pass']=q['max_rgb_delta']==0 and q['max_rmse']==0 and q['key_count_mismatch_frames']==0 and q['key_mismatch_frames']==0
    report={'source':source,'hardware':'MS-S1 Max AMD Ryzen AI Max+ 395 Radeon 8060S iGPU (gfx1151)','torch_version':torch.__version__,'hip_version':torch.version.hip,'resolution':[1352,1014],'camera':'official fixed cam00','frames':300,'temporal_bins':128,'quality':quality,'mode_selection':'predeclared modes (4,0),(4,1); exact parity before timing; no quality tuning','parity':gate,'timings':{}}
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    for q,r in zip(gate,renders):
        if not q['exact_pass']:continue
        tag='mode'+str(q['config'][0])+'_blend'+str(q['config'][1])
        # Same historical standalone 4×289 protocol and paired full event/plain.
        report['timings'][tag]={'standalone':timing_compact(measure(r,16,4)),'paired':measure_pair_full(base,r,reverse=bool(q['config'][1]))}
        (OUT/'summary.json').write_text(json.dumps(report,indent=2));print('TIMING',tag,report['timings'][tag],flush=True)
    print('FINAL',report,flush=True)
if __name__=='__main__':main()
