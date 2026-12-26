import pathlib,json,requests
root=pathlib.Path('outputs');out={}
paper={'coffee_martini':{'psnr':28.84,'fps':1671},'sear_steak':{'psnr':34.17,'fps':1930}}
for s in paper:
 d=root/f'official_cps_{s}';rows={}
 for name in ['baseline_v2','corrected_baseline','optimized_indexed']:
  z=json.loads((d/f'{name}.json').read_text());t=z['timing'];q=z['quality']
  rows[name]={'mean_psnr_db':q['mean_psnr_db'],'mean_per_channel_psnr_db':q['mean_per_channel_psnr_db'],'mean_quantized_psnr_db':q['mean_quantized_psnr_db'],'mean_rgb_mse':q['mean_rgb_mse'],'gpu_stream_fps':t['gpu_stream_fps'],'e2e_fps':t['e2e_fps'],'frames':q['frames'],'timed_frames':t['frames_included'],'passes':t['passes'],'discard_first':t['discard_first'],'gpu_stream_per_pass_fps':t['gpu_stream_per_pass_fps'],'e2e_per_pass_fps':t['e2e_per_pass_fps']}
  if name=='baseline_v2':sz={'gaussians':z['gaussians'],'sha256':z['official_model_sha256']}
  if 'parity' in z:rows[name]['parity']=z['parity']
  if 'stage_profile_ms_median' in z:rows[name]['stage_profile_ms_median']=z['stage_profile_ms_median']
  if name=='optimized_indexed':
   rows[name].update({k:z[k] for k in ['temporal_bins','candidate_gaussians_min','candidate_gaussians_median','candidate_gaussians_max','index_setup_seconds','median_valid_pairs','median_sort_candidates']})
 tune=json.loads((d/'tune_exact.json').read_text());rows['baseline_v2']['stage_profile_ms_median']=tune['variants'][0]['profile_ms_median']
 a=rows['optimized_indexed'];p=paper[s];out[s]={'checkpoint':sz,'paper':p,'results':rows,'comparison':{'psnr_difference_db':a['mean_psnr_db']-p['psnr'],'gpu_fps_over_paper':a['gpu_stream_fps']/p['fps'],'e2e_fps_over_paper':a['e2e_fps']/p['fps'],'memory_bandwidth_ratio_target_fps':p['fps']*256/1008,'user_bandwidth_sensitivity_target_fps':p['fps']*273/1008,'gpu_fps_over_bandwidth_target':a['gpu_stream_fps']/(p['fps']*256/1008),'e2e_speedup_vs_initial':a['e2e_fps']/rows['baseline_v2']['e2e_fps'],'gpu_speedup_vs_initial':a['gpu_stream_fps']/rows['baseline_v2']['gpu_stream_fps']}}
try:
 rev=requests.get('https://api.github.com/repos/BinCVER/Flash4DGS/commits/main',timeout=10).json()['sha']
except Exception:rev=None
try:
 hf=requests.get('https://huggingface.co/api/models/laputazz/Flash4DGS',timeout=10).json()['sha']
except Exception:hf=None
doc={'sources':{'paper':'https://arxiv.org/html/2612.30011v1','upstream_4dgs':'https://arxiv.org/html/2310.10642v3','official_checkpoint':'https://huggingface.co/laputazz/Flash4DGS','hf_revision':hf,'implementation_format_reference':'https://github.com/BinCVER/Flash4DGS','implementation_commit':rev,'dataset':'https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0'},'hardware':'Ryzen AI Max+395, Radeon 8060S gfx1151, MS-S1 Max','software':'Windows PyTorch 2.15.0+rocm10.2.0, HIP 7.17.26434','resolution':[1352,1014],'camera':'cam00','timestamps':'frame/299; 300 test frames','policy':'NC research only; no pickle, no upstream code execution, no raw data/models distributed','timing_note':'GPU stream interval includes count-readback host stalls; E2E includes render-call and per-frame event synchronization/launch overhead. Neither includes input decode, output transfer, setup, nor display. Negative scan event readings are invalid and should not be interpreted as times.','scenes':out}
pathlib.Path('official_cps_summary.json').write_text(json.dumps(doc,indent=2))
print('revisions',rev,hf)
for s in out:print(s,out[s]['comparison'],out[s]['results']['optimized_indexed']['candidate_gaussians_median'])
