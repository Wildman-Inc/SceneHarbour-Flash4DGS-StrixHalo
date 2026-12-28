"""Local-only exact official-checkpoint RX6900XT benchmark, no training."""
import argparse,hashlib,json,time,numpy as np,torch
from stage18_inference_dispatch import Dispatch,exact
from stage14_inference_bench import parity_sample,measure_pair_full,get_moving_poses
from official_cps_exact import Indexed,Tuned
from official_cps_eval import ckpt,gaussian,camjson,DATA,H,W
from official_cps_benchmark import measure
from stage9_compact import reduce_timing
from stage4_train import ROOT
def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
args=argparse.ArgumentParser();args.add_argument('--blend',type=int,choices=(0,1),default=1);args.add_argument('--moving-timing',action='store_true');args.add_argument('--baseline-standalone',action='store_true');a=args.parse_args();out=ROOT/'outputs'/f'official_sear_rdna2_mode4{a.blend}';out.mkdir(exist_ok=True)
torch.set_num_threads(4);assert 'gfx1030' in torch.cuda.get_device_properties(0).gcnArchName
model=DATA/'official_flash4dgs/sear_steak/cps_export.npz';digest=hashlib.sha256(model.read_bytes()).hexdigest();assert digest=='99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077'
v,C,O=ckpt('sear_steak');G=gaussian(v,'official');cams=camjson('sear_steak');row=cams['cam00_0000']
assert all(cams[f'cam00_{i:04d}']['position']==row['position'] and cams[f'cam00_{i:04d}']['rotation']==row['rotation'] and cams[f'cam00_{i:04d}']['fy']==row['fy'] for i in range(300))
meta={'source':'HF laputazz/Flash4DGS n3dv/sear_steak/point_cloud/iteration_7000/cps_export.npz','checkpoint_sha256':digest,'G_sha256':sha(G),'C_sha256':sha(C),'O_sha256':sha(O),'camera_sha256':hashlib.sha256((model.parent/'cameras.json').read_bytes()).hexdigest(),'gaussians':len(G),'coeff_rows':len(C),'torch':torch.__version__,'hip':torch.version.hip,'config':[4,a.blend],'resolution':[W,H]}
assert meta['G_sha256']=='b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643' and meta['C_sha256']=='03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf' and meta['O_sha256']=='68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501' and meta['camera_sha256']=='8e4c31672af8e3e884f3d45ee1c0b057083eb3ff6324c3d79e1a3826b275b052'
print('INPUT',meta,flush=True)
base=Indexed(G,C,O,row,bins=128);opt=Dispatch(G,C,O,row,variant=4,blend=a.blend);ref=Tuned(G,C,O,row,dll='rdna_official_cps_sentinel.dll')
gt=np.load(model.parent/'cam00_rgb_1352x1014.npy',mmap_mode='r');assert gt.shape==(300,H,W,3)
mse=[];quant=[];delts=[];rms=[]
for i in range(300):
    im=base.render(i/299.);r=ref.render(i/299.);d=(im-r).abs();delts.append(float(d.max()));rms.append(float(d.square().mean().sqrt()))
    g=torch.as_tensor(np.array(gt[i]),device='cuda',dtype=torch.float32)/255.;p=im.clamp(0,1);mse.append(float((p-g).square().mean()));quant.append(float(((p*255).round()/255-g).square().mean()))
fixed=parity_sample(base,opt,list(range(300)));poses=get_moving_poses(row,cams);moving=parity_sample(base,opt,list(range(300)),poses)
assert exact(fixed) and exact(moving) and max(delts)==0 and max(rms)==0,(fixed,moving,max(delts),max(rms))
report=dict(meta=meta,quality={'mean_psnr_db':float(np.mean(-10*np.log10(mse))),'mean_rgb8_psnr_db':float(np.mean(-10*np.log10(quant))),'sentinel_max_abs':max(delts),'sentinel_max_rmse':max(rms)},fixed_parity=fixed,moving_parity=moving)
def save():
    (out/'final.json').write_text(json.dumps(report,indent=2));print('REPORT',report,flush=True)
save()
base.set_camera(row);opt.set_camera(row);report['fixed_paired']=measure_pair_full(base,opt,reverse=False);save()
if a.moving_timing:report['moving_paired']=measure_pair_full(base,opt,poses,reverse=True);save()
base.set_camera(row);opt.set_camera(row)
if a.baseline_standalone:report['legacy_protocol_base']=reduce_timing(measure(base,16,4))
report['legacy_protocol_selected']=reduce_timing(measure(opt,16,4));save()

