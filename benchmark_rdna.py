import argparse, ctypes as ct, json, time
import numpy as np
from reconstruct import *
class HIP:
    def __init__(self, model, n, dll_name='rdna_inference_v2.dll'):
        self.n=n; G=torch.cat([model.mu,model.mt,model.vel,(-model.lt.clamp(-4,1.0)).exp(),model.opacity.sigmoid(),model.cov().reshape(-1,9)],-1)
        self.g=G.contiguous();self.N=len(G);self.proj=torch.empty((self.N,12),device='cuda');self.depth=torch.empty(self.N,device='cuda')
        counts=model.sizes[model.levels].cpu().numpy();self.off=torch.tensor(np.concatenate(([0],np.cumsum(counts))).astype(np.int32),device='cuda');self.coeff=torch.cat([model.beta[i,:int(k)] for i,k in enumerate(counts)]).contiguous()
        self.out=torch.empty((n,n,3),device='cuda')
        dll=ct.CDLL(str(ROOT/dll_name));self.project=dll.rdna_project;self.compose=dll.rdna_compose
        self.count=dll.rdna_pairs_count;self.emit=dll.rdna_pairs_emit;self.bins=dll.rdna_compose_bins
        self.counts=torch.empty(self.N,device='cuda',dtype=torch.int64)
        P=ct.c_void_p;I=ct.c_int;F=ct.c_float
        self.project.argtypes=[P,P,P,P,P,F,F,I,I,P,P,P];self.compose.argtypes=[P,P,I,I,I,P,I,I,P]
        self.project.restype=I;self.compose.restype=I
        self.count.argtypes=[P,I,I,I,I,P,P];self.emit.argtypes=[P,I,I,I,I,P,P,P,P];self.bins.argtypes=[P,P,P,I,I,P,I,P]
        self.count.restype=self.emit.restype=self.bins.restype=I
    def render(self,cam,rot,t,tile=8,cull=1):
        p=lambda x:x.data_ptr();s=torch.cuda.current_stream().cuda_stream
        e=self.project(p(self.g),p(self.coeff),p(self.off),p(cam),p(rot),float(t),2.45,self.N,self.n,p(self.proj),p(self.depth),s)
        if e:raise RuntimeError('project HIP status '+str(e))
        order=self.depth.argsort().contiguous()
        e=self.compose(p(self.proj),p(order),self.N,self.n,self.n,p(self.out),tile,cull,s)
        if e:raise RuntimeError('compose HIP status '+str(e))
        return self.out
    def render_binned(self,cam,rot,t,tile=8):
        p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream
        def check(e):
            if e:raise RuntimeError('HIP status '+str(e))
        check(self.project(p(self.g),p(self.coeff),p(self.off),p(cam),p(rot),float(t),2.45,self.N,self.n,p(self.proj),p(self.depth),st))
        check(self.count(p(self.proj),self.N,self.n,self.n,tile,p(self.counts),st))
        cum=self.counts.cumsum(0);n=int(cum[-1].item())
        if n>32_000_000:raise RuntimeError('tile pair budget exceeded')
        keys=torch.empty(n,device='cuda',dtype=torch.int64);ids=torch.empty(n,device='cuda',dtype=torch.int32)
        if n:check(self.emit(p(self.proj),self.N,self.n,self.n,tile,p(cum),p(keys),p(ids),st))
        keyed,order=keys.sort(stable=True);ids=ids[order].contiguous()
        tc=((self.n+tile-1)//tile)**2
        starts=torch.searchsorted(keyed,torch.arange(tc+1,device='cuda',dtype=torch.int64)<<32).contiguous()
        check(self.bins(p(self.proj),p(ids),p(starts),self.n,self.n,p(self.out),tile,st))
        self.pairs=n
        return self.out
def load_model(path):
    z=np.load(path); N=len(z['mu']); m=Model((z['mu'],z['mt'],np.zeros((N,3),np.float32)),torch.device('cuda'))
    for k in ('mu','mt','vel','ls','off','lt','opacity'):getattr(m,k).copy_(torch.tensor(z[k],device='cuda'))
    m.levels.copy_(torch.tensor(z['levels'].astype(np.int64),device='cuda'));m.beta.zero_()
    for i in range(N):
        rows=z['coefficients'][z['offsets'][i]:z['offsets'][i+1]];m.beta[i,:len(rows)]=torch.tensor(rows,device='cuda')
    return m
def timing(fn,frames=30,batches=3):
    for i in range(4):fn(i)
    torch.cuda.synchronize(); vals=[]
    for j in range(batches):
        now=time.perf_counter()
        for i in range(frames):fn(i)
        torch.cuda.synchronize(); vals.append(1000*(time.perf_counter()-now)/frames)
    return dict(ms_p50=float(np.median(vals)),fps=1000/float(np.median(vals)),batch_ms=vals)
@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='outputs/initial/verified_4dgs.npz');ap.add_argument('--res',nargs='+',type=int,default=[48,128,256]);ap.add_argument('--tag',default='initial');ap.add_argument('--data',default='data/views.npz');ap.add_argument('--dll',default='rdna_inference_v2.dll');ar=ap.parse_args()
    assert torch.version.hip and torch.cuda.is_available()
    m=load_model(ROOT/ar.model); z=np.load(ROOT/ar.data);inds=np.flatnonzero(~z['train']); c=torch.tensor(z['camera'][inds],device='cuda');rot=torch.tensor(z['rot'][inds],device='cuda');ts=z['time'][inds]
    records=[]
    for n in ar.res:
        grid=torch.tensor(pixel_grid(n),device='cuda')
        hip=HIP(m,n,ar.dll)
        print('benchmark',n,len(m.mu),flush=True)
        def ref(i,compact=False):
            k=i%len(inds);return m.render(c[k],rot[k],float(ts[k]),grid,2.45,compact=compact)
        def fast(i,tile,cull):
            k=i%len(inds);return hip.render(c[k],rot[k],ts[k],tile,cull)
        row={'resolution':n,'primitives':len(m.mu),'reference':timing(ref,20),'grouped_prefix':timing(lambda i:ref(i,True),20),'hip':{}}
        for tile,cull in [(8,0),(8,1),(16,0),(16,1)]:
            err=[];rms=[]
            for i in range(len(inds)):
                a=ref(i);b=fast(i,tile,cull);err.append(float((a-b).abs().max()));rms.append(float((a-b).square().mean().sqrt()))
            try: assert max(err)<.5/255 and max(rms)<1e-4
            except: print('parity fail',tile,cull,max(err),flush=True); raise
            h=timing(lambda i:fast(i,tile,cull),60);h.update(max_error=max(err),max_rmse=max(rms))
            row['hip'][f'tile{tile}_cull{cull}']=h
        for tile in (8,16):
            def fbin(i):
                k=i%len(inds);return hip.render_binned(c[k],rot[k],ts[k],tile)
            errs=[];rms=[]
            for i in range(len(inds)):
                diff=ref(i)-fbin(i);errs.append(float(diff.abs().max()));rms.append(float(diff.square().mean().sqrt()))
            assert max(errs)<.5/255 and max(rms)<1e-4
            h=timing(fbin,40);h.update(max_error=max(errs),max_rmse=max(rms),pair_count_last=hip.pairs);row['hip'][f'bin{tile}']=h
        records.append(row);print(json.dumps(row),flush=True)
    (ROOT/'outputs'/f'rdna_benchmark_{ar.tag}.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
