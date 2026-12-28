"""Single held-out evaluation of official-aligned final iteration; report both PSNR conventions.
RGB float MSE metric matches prior SceneHarbour; per-channel PSNR matches upstream train log;
RGB8 round-to-nearest matches offline rendered-image metric (quantization convention noted).
"""
import argparse,json,numpy as np,torch
from pathlib import Path
from stage9_compact import native,holdout_camera,Tuned,Indexed,measure,reduce_timing,W,H,D,atomic_json
from stage4_evaluate import DATA
from stage14_inference_bench import make14,measure_pair_full
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert Path(a.run).name==a.run and a.run.startswith('stage18_')
root=Path('outputs')/a.run;s=json.loads((root/'summary.json').read_text());sel=json.loads((Path('outputs')/'stage18_selection.json').read_text());assert sel['selected']==a.run and s['status']=='finished' and s['points']<=795611 and s['completed_steps'] in (250,500)
o=root/'evaluation';o.mkdir(exist_ok=False);torch.set_num_threads(4)
with np.load(root/'final_4dgs.npz',allow_pickle=False) as z:data=dict(z)
G,C,O=native(data);row=holdout_camera();r=Indexed(G,C,O,row,bins=128,mode=-1)
# Legacy full sentinel packs 20-bit global point slots. A >2^20 model must
# use compact exact per-frame temporal candidates instead, avoiding alias.
assert max(r.counts_per_bin)<=2**20
large=len(G)>2**20
if large:
 ref=Indexed(G,C,O,row,bins=128,mode=-1)
 mu=data['mt'].reshape(-1).astype(np.float64);sigma=np.exp(data['lt'].reshape(-1).astype(np.float64));extent=np.sqrt(-2*np.log(.05))*sigma+1e-6
else:ref=Tuned(G,C,O,row,dll='rdna_official_cps_sentinel.dll')
exact_counts=[]
gt=np.load(DATA/'official_flash4dgs/sear_steak/cam00_rgb_1352x1014.npy',mmap_mode='r')
opt=make14(G,C,O,row,(6,1),initial=620000)
errors=[];channel=[];quant=[];deltas=[];rms=[];opt_delta=[];opt_rms=[];key_bad=0;count_bad=0
for i in range(300):
 t=i/299.
 if large:
  ix=np.flatnonzero(np.abs(t-mu)<=extent).astype(np.int32);assert 0<len(ix)<=2**20
  exact_counts.append(len(ix));ref.selected=torch.as_tensor(ix,device=D);ref.n=len(ix)
  b=Tuned.render(ref,t,16).clone()
 else:b=ref.render(t,16).clone()
 im=r.render(t,16);d=(im-b).abs();deltas.append(float(d.max()));rms.append(float(d.square().mean().sqrt()))
 g=torch.as_tensor(np.array(gt[i]),device=D,dtype=torch.float32)/255.;squared=(im.clamp(0,1)-g).square();errors.append(float(squared.mean()));channel.append(squared.mean((0,1)).cpu().tolist())
 q=(im.clamp(0,1)*255).round()/255;quant.append(float((q-g).square().mean()))
 test=opt.render(t,16);dd=(test-im).abs();opt_delta.append(float(dd.max()));opt_rms.append(float(dd.square().mean().sqrt()))
 bn=int(r.ranges[-1]);xn=int(opt.ranges[-1]);count_bad+=bn!=xn
 if bn==xn:key_bad+=not bool(torch.equal(r.sorted[:bn],opt.sorted[:xn]))
timing=measure(r,16,4);doc={'resolution':[W,H],'holdout':'cam00 all 300 frames, fixed-budget contribution/temporal candidate selected on train validation before holdout','frames':300,'mean_psnr_db':float(np.mean(-10*np.log10(np.maximum(errors,1e-12)))),'mean_channel_psnr_db':float(np.mean(-10*np.log10(np.maximum(channel,1e-12)))),'mean_rgb8_round_psnr_db':float(np.mean(-10*np.log10(np.maximum(quant,1e-12)))),'mean_rgb_mse':float(np.mean(errors)),'timing':reduce_timing(timing),'gpu_p95_ms':float(np.percentile(np.asarray(timing['gpu_stream_ms_per_frame']).ravel(),95)),'e2e_p95_ms':float(np.percentile(np.asarray(timing['e2e_ms_per_frame']).ravel(),95)),'parity':{'frames':300,'max_delta':max(deltas),'max_rmse':max(rms),'quality_pass':max(deltas)<.5/255 and max(rms)<1e-4},'index_setup_seconds':r.setup_seconds,'bins':128,'mode':-1}
doc['parity']['reference']='exact FP64 per-frame temporal compact selection, same raster (legacy global 20-bit sentinel unsafe for >2^20 points)' if large else 'full sentinel'
doc['parity']['full_model_points']=len(G);doc['parity']['max_binned_active_slots']=max(r.counts_per_bin)
if large:doc['parity']['max_exact_active_slots']=max(exact_counts)
assert doc['parity']['quality_pass']
og={'configuration':'published fixed Stage14 wave6/c1, no heldout tuning','frames':300,'max_delta':max(opt_delta),'max_rmse':max(opt_rms),'key_count_mismatch_frames':count_bad,'key_mismatch_frames':key_bad}
og['exact_pass']=og['max_delta']==0. and og['max_rmse']==0. and count_bad==0 and key_bad==0
doc['stage14_exact_inference_gate']=og
if og['exact_pass']:
 doc['paired_stage14_timing']=measure_pair_full(r,opt,reverse=True)
atomic_json(o/'final_summary.json',doc);print('FINAL',doc,flush=True)
