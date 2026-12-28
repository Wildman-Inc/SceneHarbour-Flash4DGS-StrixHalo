"""Exact one-call dispatch, fixed model and tile/depth key protocol."""
import argparse,ctypes as ct,hashlib,json,time
import numpy as np,torch
from stage14_inference_bench import Indexed,ROOT,parity_sample,sample_measure,measure_pair_full,get_moving_poses
from stage9_compact import native,holdout_camera
from stage4_train import Rig,H,W,D
class Dispatch(Indexed):
    def __init__(self,G,C,O,row,bins=128,variant=4,blend=0,initial=1048576):
        super().__init__(G,C,O,row,bins=bins,mode=-1)
        self.variant=variant;self.blend=blend;self.initial=initial;self.growths=0
        self.nativ=ct.CDLL(str(ROOT/'stage18_inference_dispatch.dll'))
        P=ct.c_void_p;I=ct.c_int;S=ct.c_size_t;F=ct.c_float
        f=self.nativ.stage18_render;f.argtypes=[P]*6+[F]*2+[I]*3+[P]*7+[S,P,S]+[P]*3+[I,I,P];f.restype=I
        self.call=f;self.scan=self.nativ.stage18_scan_size;self.scan.argtypes=[P,P,S];self.scan.restype=S
        self.size=self.nativ.rdna_stage14_sort_workspace;self.size.argtypes=[P,P,S];self.size.restype=S
        self.counter=torch.empty(1,device=D,dtype=torch.int64);self.host=ct.c_ulonglong()
    def grow(self,cap):
        assert 0<cap<=32_000_000
        self.capacity=cap;self.keys=torch.empty(cap,device=D,dtype=torch.int64);self.sorted=torch.empty_like(self.keys)
        p=lambda t:t.data_ptr()
        self.scratchcap=max(int(self.size(p(self.keys),p(self.sorted),cap)),int(self.scan(p(self.counts),p(self.cum),len(self.G))))
        assert self.scratchcap>0
        self.scratch=torch.empty(self.scratchcap,device=D,dtype=torch.uint8);self.growths+=1
    def render(self,t,tile=16,profile=False):
        assert tile==16 and not profile
        i=min(self.num_bins-1,max(0,int(t*self.num_bins)));self.selected=self.bins[i] if 0<=t<=1 else self.all;self.n=len(self.selected)
        if not self.capacity:self.grow(self.initial)
        p=lambda a:a.data_ptr();st=torch.cuda.current_stream().cuda_stream
        for trial in range(2):
            rc=self.call(p(self.selected),p(self.G),p(self.C),p(self.O),p(self.cam),p(self.R),t,self.focal,self.n,self.h,self.w,p(self.proj),p(self.depth),p(self.counts),p(self.cum),p(self.counter),p(self.keys),p(self.sorted),self.capacity,p(self.scratch),self.scratchcap,p(self.ranges),p(self.out),ct.byref(self.host),self.variant,self.blend,st)
            self.pairs=int(self.host.value);assert 0<=self.pairs<=32_000_000
            if rc==-1:self.grow(min(32_000_000,max(self.pairs,self.capacity*2)));continue
            if rc:raise RuntimeError(('HIP render',rc))
            return self.out
        raise RuntimeError('capacity recovery failed')

def camera_rows(rig):
    out={}
    for i in range(len(rig.names)):
        R=rig.R[i].cpu().numpy().copy();R[1]*=-1;name=rig.names[i]+'_0000';row=dict(img_name=name,position=rig.c[i].cpu().numpy().tolist(),rotation=R.T.tolist(),width=W,height=H,fx=float(rig.f[i])*H/2,fy=float(rig.f[i])*H/2);out[name]=row
    return out
def exact(g):return g['pass_gate'] and g['max_delta']==0 and g['max_rmse']==0
@torch.no_grad()
def synthetic(conf):
    n=257;G=torch.zeros((n,18),device=D);G[:,2]=3;G[:,3]=.5;G[:,7]=1;G[:,8]=.025
    G[:,9]=.03;G[:,13]=.03;G[:,17]=.03;gen=torch.Generator(device=D).manual_seed(1818);C=torch.rand((n,3),generator=gen,device=D)*2-1
    O=torch.arange(n+1,dtype=torch.int32,device=D);row={'position':[0,0,0],'rotation':[[1,0,0],[0,1,0],[0,0,1]],'width':W,'height':H,'fx':900.,'fy':900.}
    base=Indexed(G,C,O,row,bins=8)
    result=[]
    for mode,blend in conf:
        r=Dispatch(G,C,O,row,bins=8,variant=mode,blend=blend,initial=16)
        g=parity_sample(base,r,[150,150,150]);assert exact(g) and r.growths>=2,(mode,g,r.growths)
        result.append(dict(config=[mode,blend],gate=g,growths=r.growths))
    return result
@torch.no_grad()
def main():
    a=argparse.ArgumentParser();a.add_argument('--holdout',action='store_true');a.add_argument('--initial',action='store_true');args=a.parse_args();assert not(args.holdout and args.initial)
    torch.set_num_threads(4);assert torch.cuda.is_available() and torch.version.hip
    out=ROOT/'outputs'/'stage18_inference_dispatch';out.mkdir(exist_ok=True)
    model=ROOT/'outputs'/'stage18_filtered_prune2_250'/'final_4dgs.npz';digest=hashlib.sha256(model.read_bytes()).hexdigest()
    with np.load(model,allow_pickle=False) as z:G,C,O=native(dict(z))
    rig=Rig();rows=camera_rows(rig);row=list(rows.values())[0];poses=get_moving_poses(row,rows);frames=sorted({t for c,t in rig.val+rig.probe_val})
    path=out/('screen_initial.json' if args.initial else 'screen.json');configs=[(0,0),(1,0),(2,0)] if args.initial else [(4,0),(4,1),(3,1)]
    if not args.holdout:
        sy=synthetic(configs);print('SYNTHETIC',sy,flush=True)
        base=Indexed(G,C,O,row,bins=128);candidates=[];b=sample_measure(base,frames)
        for mode,blend in configs:
            r=Dispatch(G,C,O,row,variant=mode,blend=blend)
            base.set_camera(row);r.set_camera(row)
            fixed=parity_sample(base,r,frames);moving=parity_sample(base,r,frames,poses)
            rec=dict(config=[mode,blend],fixed=fixed,moving=moving)
            if exact(fixed) and exact(moving):
                base.set_camera(row);r.set_camera(row)
                # Alternating short timings (two repeats each fixed and moving).
                rec['fixed_ab']=[sample_measure(base,frames),sample_measure(r,frames),sample_measure(r,frames),sample_measure(base,frames)]
                rec['moving_ab']=[sample_measure(base,frames,poses),sample_measure(r,frames,poses),sample_measure(r,frames,poses),sample_measure(base,frames,poses)]
                def ratio(m):return (m[0]['mean_ms']+m[3]['mean_ms'])/(m[1]['mean_ms']+m[2]['mean_ms'])
                rec['fixed_ratio']=ratio(rec['fixed_ab']);rec['moving_ratio']=ratio(rec['moving_ab'])
            candidates.append(rec);print('SCREEN',rec,flush=True)
        viable=[r for r in candidates if r.get('fixed_ratio',0)>1.01 and r.get('moving_ratio',0)>0.99]
        choice=max(viable,key=lambda r:r['fixed_ratio'])['config'] if viable else None
        result=dict(model_sha256=digest,synthetic=sy,baseline=b,candidates=candidates,choice=choice,training_only=True)
        path.write_text(json.dumps(result,indent=2));print('CHOICE',choice,flush=True)
        if choice is not None:
            base.set_camera(row);opt=Dispatch(G,C,O,row,variant=choice[0],blend=choice[1])
            result['train_full_fixed']=measure_pair_full(base,opt,reverse=True)
            result['train_full_moving']=measure_pair_full(base,opt,poses,reverse=False)
            path.write_text(json.dumps(result,indent=2))
        return
    result=json.loads(path.read_text());assert result['model_sha256']==digest
    choice=result['choice'];assert choice is not None;assert result.get('train_full_fixed')
    base0=result['train_full_fixed']['base'];cand0=result['train_full_fixed']['stage14']
    assert cand0['e2e_fps']>base0['e2e_fps']*1.01
    # Config frozen before any holdout pose/labels access. No GT read: equality inherits selected model's PSNR.
    row=holdout_camera();base=Indexed(G,C,O,row,bins=128);opt=Dispatch(G,C,O,row,variant=choice[0],blend=choice[1])
    # Dynamic pose interpolates held camera position with nearest train cameras, not image labels.
    rows[row.get('img_name','cam00_0000')]=dict(row,img_name=row.get('img_name','cam00_0000'));row=dict(row,img_name=row.get('img_name','cam00_0000'))
    poses=get_moving_poses(row,rows)
    fixed=parity_sample(base,opt,list(range(300)));moving=parity_sample(base,opt,list(range(300)),poses)
    report=dict(model_sha256=digest,config=choice,fixed_gate=fixed,moving_gate=moving,gt_read=False)
    assert exact(fixed) and exact(moving),(fixed,moving)
    base.set_camera(row);opt.set_camera(row);report['fixed']=measure_pair_full(base,opt,reverse=False);report['moving']=measure_pair_full(base,opt,poses,reverse=True)
    (out/'final.json').write_text(json.dumps(report,indent=2));print('FINAL',report,flush=True)
if __name__=='__main__':main()



