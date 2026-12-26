"""GPU/NPU pipeline overlap test: two independent workers use the same ready barrier.
GPU reconstruct renderer runs previous clip while NPU descriptors process next clip.
No pruning is applied automatically unless held-out quality passes separately.
"""
import argparse, json, os, pathlib, subprocess, time, sys
ROOT=pathlib.Path(__file__).resolve().parent
def barrier(base,kind):
    (base/f'{kind}.ready').write_text('ready')
    deadline=time.time()+60
    while not (base/'go').exists():
        if time.time()>deadline:raise TimeoutError('barrier')
        time.sleep(.005)
def gpu_worker(base,frames):
    import torch
    from benchmark_rdna import HIP,load_model,ROOT
    import numpy as np
    with torch.no_grad():
        assert torch.version.hip and torch.cuda.is_available()
        m=load_model(ROOT/'outputs/tuned_full/verified_4dgs.npz');z=np.load(ROOT/'data_96/views.npz');inds=np.flatnonzero(~z['train']);C=torch.tensor(z['camera'][inds],device='cuda');R=torch.tensor(z['rot'][inds],device='cuda');T=z['time'][inds]
        h=HIP(m,512,'rdna_inference_v3.dll')
        for i in range(8):h.render(C[i],R[i],T[i],16,1)
        torch.cuda.synchronize();barrier(base,'gpu');start=time.time()
        for i in range(frames):
            k=i%len(inds);h.render(C[k],R[k],T[k],16,1)
        torch.cuda.synchronize();end=time.time()
        return {'start':start,'end':end,'seconds':end-start,'frames':frames,'gpu_fps':frames/(end-start),'backend':torch.version.hip}
def training_worker(base,steps):
    import torch
    from types import SimpleNamespace
    from reconstruct import run
    assert torch.version.hip and torch.cuda.is_available()
    (torch.randn(16,device='cuda')**2).sum();torch.cuda.synchronize()
    barrier(base,'gpu');start=time.time()
    name=str(base.relative_to(ROOT/'outputs')/'train')
    run(SimpleNamespace(device='gpu',res=96,points=384,steps=steps,grow_start=60,grow_every=20,radius=.015,margin=1e-4,name=name,compare=False,regenerate=False,uniform_progressive=False,prune_indices=None,geom_lr=.003,color_lr=.006))
    end=time.time();r=json.loads((base/'train'/'metrics.json').read_text())['verified']
    return {'start':start,'end':end,'seconds':end-start,'backend':torch.version.hip,'steps':steps,'train_seconds':r['seconds'],'PSNR':r['mean_PSNR_dB'],'active_fraction':r['active_non_dc_fraction']}
def feat_worker(base,rep,kind):
    import onnxruntime as ort,numpy as np
    z=np.load(ROOT/'data_96/views.npz');xs=np.ascontiguousarray(z['images'][z['train']].transpose(0,3,1,2))
    so=ort.SessionOptions();so.log_severity_level=3;so.enable_profiling=kind=='npu';so.profile_file_prefix=str(base/'ort')
    path=ROOT/'frame_descriptor_int8_relu_96.onnx'
    options=[{'target':'X2','cache_dir':str(ROOT/'npu_cache'),'enable_cache_file_io_in_mem':'0'}] if kind=='npu' else None
    p=['VitisAIExecutionProvider'] if kind=='npu' else ['CPUExecutionProvider']
    s=ort.InferenceSession(str(path),so,providers=p,provider_options=options)
    def infer():return np.stack([s.run(None,{'image':a[None]})[0] for a in xs])
    ref=infer();barrier(base,kind);start=time.time()
    for _ in range(rep):out=infer()
    end=time.time();assert np.array_equal(ref,out)
    result={'start':start,'end':end,'seconds':end-start,'images':len(xs)*rep,'images_per_s':len(xs)*rep/(end-start),'provider':s.get_providers()}
    if kind=='npu':
        tr=json.loads(pathlib.Path(s.end_profiling()).read_text());q={}
        for e in tr:
            p=e.get('args',{}).get('provider')
            if p:q[p]=q.get(p,0)+1
        assert q.get('VitisAIExecutionProvider',0)>0;result['profile_providers']=q
    return result
def orchestrate(frames=4000,repeat=100,training=False):
    from datetime import datetime
    work=ROOT/'outputs'/('pipeline_'+datetime.now().strftime('%Y%m%d_%H%M%S'));work.mkdir()
    home=pathlib.Path.home();gpy=home/'miniforge3'/'python.exe';npenv=home/'miniforge3'/'envs'/'ryzen-ai-1.8.0';npy=npenv/'python.exe'
    cases=[('gpu',),('gpu','npu')] if training else [('gpu',),('cpu',),('npu',),('gpu','cpu'),('gpu','npu')]
    allres={}
    for kinds in cases:
        tag='+'.join(kinds);b=work/tag;b.mkdir();children=[];logs=[]
        for k in kinds:
            exe=gpy if k=='gpu' else npy;env=os.environ.copy()
            if k!='gpu':env['PATH']=str(npenv)+os.pathsep+str(npenv/'Library'/'bin')+os.pathsep+env['PATH']
            log=open(b/f'{k}.log','w',encoding='utf-8');logs.append(log)
            children.append(subprocess.Popen([str(exe),str(__file__),'--worker',k,'--dir',str(b),'--frames',str(frames),'--repeat',str(repeat)]+(['--training'] if training else []),env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW))
        try:
            deadline=time.time()+80
            while not all((b/f'{k}.ready').exists() for k in kinds):
                if any(x.poll() is not None for x in children):raise RuntimeError('worker failed before barrier '+tag+' '+str(b))
                if time.time()>deadline:raise TimeoutError('warm-up')
                time.sleep(.03)
            (b/'go').write_text('go')
            for x in children:
                if x.wait(timeout=120)!=0:raise RuntimeError('worker failed '+tag+' '+str(b))
            res={k:json.loads((b/f'{k}.json').read_text()) for k in kinds};start=min(v['start'] for v in res.values());end=max(v['end'] for v in res.values())
            res['combined_s']=end-start
            if len(kinds)>1:res['overlap_s']=max(0,min(res[k]['end'] for k in kinds)-max(res[k]['start'] for k in kinds))
            allres[tag]=res;print('PIPELINE',tag,json.dumps(res),flush=True)
        finally:
            for x in children:
                if x.poll() is None:x.terminate()
            for log in logs:log.close()
        (work/'summary.json').write_text(json.dumps(allres,indent=2))
    (ROOT/'outputs'/('pipeline_train_summary.json' if training else 'pipeline_summary.json')).write_text(json.dumps(allres,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--worker',choices=['gpu','cpu','npu']);ap.add_argument('--dir');ap.add_argument('--frames',type=int,default=4000);ap.add_argument('--repeat',type=int,default=100);ap.add_argument('--training',action='store_true');a=ap.parse_args()
    if a.worker:
        base=pathlib.Path(a.dir);r=(training_worker(base,a.frames) if a.training else gpu_worker(base,a.frames)) if a.worker=='gpu' else feat_worker(base,a.repeat,a.worker);(base/f'{a.worker}.json').write_text(json.dumps(r))
    else:orchestrate(a.frames,a.repeat,a.training)
