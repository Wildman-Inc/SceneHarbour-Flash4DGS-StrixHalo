import json, numpy as np
from reconstruct import *
from benchmark_rdna import HIP,load_model
@torch.no_grad()
def run():
    z=np.load(ROOT/'data_96/views.npz');idx=np.flatnonzero(~z['train']);grid=torch.tensor(pixel_grid(96),device='cuda');res={}
    for name in ['tuned_full','tuned_pruned','tuned_conservative','high_quality']:
        m=load_model(ROOT/'outputs'/name/'verified_4dgs.npz');a=[];truth=[]
        for i in idx:
            C=torch.tensor(z['camera'][i],device='cuda');R=torch.tensor(z['rot'][i],device='cuda');p=m.render(C,R,float(z['time'][i]),grid,2.45,compact=True).clamp(0,1).cpu().numpy();a.append(p);truth.append(z['images'][i])
        a=np.asarray(a);b=np.asarray(truth);fg=np.linalg.norm(b-BG,axis=-1)>.055
        mse=((a-b)**2).mean(-1)
        f=np.array([mse[i][fg[i]].mean() for i in range(len(a))]);fper=-10*np.log10(np.maximum(f,1e-10))
        ts=np.abs(np.abs(np.diff(a.reshape(2,8,96,96,3),axis=1))-np.abs(np.diff(b.reshape(2,8,96,96,3),axis=1))).mean()
        res[name]={'foreground_PSNR_dB':float(fper.mean()),'foreground_MSE':float(f.mean()),'temporal_change_MAG_MAE':float(ts)}
    (ROOT/'outputs'/'quality_eval.json').write_text(json.dumps(res,indent=2));print(json.dumps(res),flush=True)
run()
