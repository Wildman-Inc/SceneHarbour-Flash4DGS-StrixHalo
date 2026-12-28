"""Same-model Stage18 RDNA2 validation, training-camera selection before held-out use."""
import argparse,ctypes as ct,json,hashlib,time,platform
import torch,numpy as np
from stage18_inference_dispatch import Dispatch,synthetic,exact
from stage14_inference_bench import Indexed,Tuned,parity_sample,sample_measure,measure_pair_full,get_moving_poses,profile
from stage9_compact import native,holdout_camera,measure,reduce_timing
from stage4_train import ROOT,H,W,D
from stage4_evaluate import DATA
OUT=ROOT/'outputs'/'stage18_rdna2';MODEL=ROOT/'outputs'/'stage18_filtered_prune2_250'/'final_4dgs.npz'
def rows_train():
    with np.load(DATA/'sear_steak_full/views.npz',allow_pickle=False) as z:
        assert len(z['train'])==1260 and np.all(z['train'].reshape(21,60)==z['train'][::60,None]);train=z['train'][::60];out={}
        for i in np.flatnonzero(train):
            R=z['rot'][i*60].copy();R[1]*=-1;name=f'cam{i:02d}_0000';f=float(z['focal'][i*60])*H/2;out[name]=dict(img_name=name,position=z['camera'][i*60].tolist(),rotation=R.T.tolist(),width=W,height=H,fx=f,fy=f)
        assert len(out)==20
    rng=np.random.default_rng(611);frames=sorted({int(rng.integers(2,298)) for _ in range(40)})
    return out,frames
class Wave64(Dispatch):
    """Only prefix mode4 is legal here; wave32-specific atomic modes never run."""
    def __init__(self,G,C,O,row,blend=0):
        super().__init__(G,C,O,row,variant=4,blend=blend)
        d=ct.CDLL(str(ROOT/'stage18_inference_dispatch_wave64.dll'))
        for name,attr in [('stage18_render','call'),('stage18_scan_size','scan'),('rdna_stage14_sort_workspace','size')]:
            old=getattr(self,attr);fn=getattr(d,name);fn.argtypes=old.argtypes;fn.restype=old.restype;setattr(self,attr,fn)
        self.nativ=d
def build(G,C,O,row,cfg):
    if cfg[0]=='base':return Indexed(G,C,O,row,bins=128)
    if cfg[0]=='wave64':return Wave64(G,C,O,row,cfg[2])
    return Dispatch(G,C,O,row,variant=cfg[1],blend=cfg[2])
def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2))
@torch.no_grad()
def pcie():
    result={}
    for n in (4*1024**2,64*1024**2):
        gpu=torch.empty(n,device=D,dtype=torch.uint8)
        try:host=torch.empty(n,dtype=torch.uint8,pin_memory=True);pinned=True
        except RuntimeError:host=torch.empty(n,dtype=torch.uint8);pinned=False
        host.fill_(71);gpu.copy_(host);torch.cuda.synchronize()
        for name,dest,src in [('h2d',gpu,host),('d2h',host,gpu)]:
            ms=[];gpu_ms=[];e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True)
            for j in range(8):
                torch.cuda.synchronize();t=time.perf_counter_ns();e0.record();dest.copy_(src,non_blocking=pinned);e1.record();e1.synchronize()
                if j>0:ms.append((time.perf_counter_ns()-t)*1e-6);gpu_ms.append(e0.elapsed_time(e1))
            v=float(np.median(ms));result[f'{n}_{name}']={'pinned':pinned,'bytes':n,'wall_median_ms':v,'event_median_ms':float(np.median(gpu_ms)),'wall_GBps':n/1e6/v}
    return result
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();torch.set_num_threads(4)
    assert torch.version.hip and torch.cuda.is_available();dev=torch.cuda.get_device_properties(0);assert 'gfx1030' in dev.gcnArchName
    OUT.mkdir(exist_ok=True);digest=hashlib.sha256(MODEL.read_bytes()).hexdigest();assert digest=='dd92379aa837f50b37e4e72a19e65b1a996167d797146386bac0606405cbd222'
    with np.load(MODEL,allow_pickle=False) as z:G,C,O=native(dict(z))
    rows,frames=rows_train();row=next(iter(rows.values()));poses=get_moving_poses(row,rows)
    if not a.final:
        b=Indexed(G,C,O,row,bins=128);sy=synthetic([(0,0),(4,0),(4,1)])
        # Reusable device allocation; no per-frame PCIe frame transfers in steady-state render.
        bp=profile(b,np.array(frames[:10])/299.)
        thread_ab=[]
        for nth in (1,4,4,16):
            torch.set_num_threads(nth);thread_ab.append(dict(threads=nth,**sample_measure(b,frames,reps=1)))
        torch.set_num_threads(4)
        result={'model_sha256':digest,'torch':torch.__version__,'hip':torch.version.hip,'device':str(dev),'platform':platform.platform(),'synthetic':sy,'baseline_profile_median_ms':bp,'thread_screen':thread_ab,'pcie':pcie(),'candidates':[]}
        print('DIAGNOSTICS',result,flush=True)
        cfgs=[('wave32',0,0),('wave32',4,0),('wave32',4,1)]
        if (ROOT/'stage18_inference_dispatch_wave64.dll').exists():cfgs.append(('wave64',4,0))
        for cfg in cfgs:
            r=build(G,C,O,row,cfg);b.set_camera(row);r.set_camera(row)
            f=parity_sample(b,r,frames);m=parity_sample(b,r,frames,poses)
            rec={'config':cfg,'fixed':f,'moving':m}
            if exact(f) and exact(m):
                b.set_camera(row);r.set_camera(row)
                for name,pp in [('fixed',None),('moving',poses)]:
                    vals=[sample_measure(b,frames,pp),sample_measure(r,frames,pp),sample_measure(r,frames,pp),sample_measure(b,frames,pp)]
                    rec[name+'_ab']=vals;rec[name+'_ratio']=(vals[0]['mean_ms']+vals[3]['mean_ms'])/(vals[1]['mean_ms']+vals[2]['mean_ms'])
            print('SCREEN',rec,flush=True);result['candidates'].append(rec);write('screen.json',result)
        good=[v for v in result['candidates'] if v.get('fixed_ratio',0)>1.01 and v.get('moving_ratio',0)>.99]
        choice=max(good,key=lambda x:x['fixed_ratio']*x['moving_ratio'])['config'] if good else ['base',-1,0]
        result['selected']=choice;write('screen.json',result);print('SELECT',choice,flush=True);return
    result=json.loads((OUT/'screen.json').read_text());assert result['model_sha256']==digest
    choice=result['selected'];row=dict(holdout_camera(),img_name='cam00_0000');rows[row['img_name']]=row;poses=get_moving_poses(row,rows)
    b=Indexed(G,C,O,row,bins=128);r=build(G,C,O,row,choice);ref=Tuned(G,C,O,row,dll='rdna_official_cps_sentinel.dll')
    gt=np.load(DATA/'official_flash4dgs/sear_steak/cam00_rgb_1352x1014.npy',mmap_mode='r');mse=[];quant=[];maxerr=0.;maxrms=0.
    for i in range(300):
        raw=b.render(i/299.);other=ref.render(i/299.);d=(raw-other).abs();maxerr=max(maxerr,float(d.max()));maxrms=max(maxrms,float(d.square().mean().sqrt()))
        g=torch.as_tensor(np.array(gt[i]),device=D,dtype=torch.float32)/255.;v=raw.clamp(0,1);mse.append(float((v-g).square().mean()));quant.append(float(((v*255).round()/255-g).square().mean()))
    fixed=parity_sample(b,r,list(range(300)));moving=parity_sample(b,r,list(range(300)),poses)
    assert exact(fixed) and exact(moving) and maxerr<.5/255 and maxrms<1e-4
    quality={'mean_psnr_db':float(np.mean(-10*np.log10(mse))),'mean_rgb8_psnr_db':float(np.mean(-10*np.log10(quant))),'sentinel_max_abs':maxerr,'sentinel_max_rmse':maxrms}
    report={'model_sha256':digest,'config':choice,'quality':quality,'fixed_parity':fixed,'moving_parity':moving}
    write('final.json',report);print('QUALITY',report,flush=True)
    b.set_camera(row);r.set_camera(row);report['fixed']=measure_pair_full(b,r,reverse=False);write('final.json',report)
    report['moving']=measure_pair_full(b,r,poses,reverse=True);write('final.json',report)
    b.set_camera(row);r.set_camera(row);report['legacy_protocol_optimized']=reduce_timing(measure(r,16,4));write('final.json',report)
    print('FINAL',report,flush=True)
if __name__=='__main__':main()

