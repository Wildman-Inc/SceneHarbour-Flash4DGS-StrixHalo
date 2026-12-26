"""Throughput scale proxy; not a trained scene or claim of N3DV reproduction."""
import ctypes as ct, json,time,math,argparse
from reconstruct import *
def create(N,sparse,dev='cuda'):
    generator=torch.Generator(device=dev);generator.manual_seed(903)
    rand=lambda *shape:torch.rand(*shape,device=dev,generator=generator)
    mu=(rand(N,3)-.5)*2.;mt=rand(N,1);vel=(rand(N,3)-.5)*.12
    inv=1/(.018+rand(N,1)*.02);opacity=.10+rand(N,1)*.20
    size=.004+rand(N,3)*.008
    cov=torch.diag_embed(size.square()).reshape(N,9)
    g=torch.cat((mu,mt,vel,inv,opacity,cov),-1).contiguous()
    base=(rand(N,4,3)-.5)*.1;base[:,0]=(rand(N,3)-.5)*2
    c=base if sparse else torch.cat((base,torch.zeros(N,44,3,device=dev)),1)
    off=torch.arange(N+1,dtype=torch.int32,device=dev)*(4 if sparse else 48)
    return g,c.contiguous(),off
class Runner:
    def __init__(self,G,C,O,h,w,dll):
        self.G=G;self.C=C;self.O=O;self.h=h;self.w=w;n=len(G);self.n=n
        self.proj=torch.empty((n,12),device='cuda');self.depth=torch.empty(n,device='cuda');self.counts=torch.empty(n,device='cuda',dtype=torch.int64);self.out=torch.empty((h,w,3),device='cuda')
        self.cam=torch.tensor([0.,.2,3.8],device='cuda');_,R=camera(0,.2/3.8);self.R=torch.tensor(R,device='cuda')
        d=ct.CDLL(str(ROOT/dll));P=ct.c_void_p;I=ct.c_int;F=ct.c_float
        self.project=d.rdna_project;self.project.argtypes=[P,P,P,P,P,F,F,I,I,P,P,P]
        self.count=d.rdna_pairs_count;self.count.argtypes=[P,I,I,I,I,P,P]
        self.emit=d.rdna_pairs_emit;self.emit.argtypes=[P,I,I,I,I,P,P,P,P]
        self.compose=d.rdna_compose_bins;self.compose.argtypes=[P,P,P,I,I,P,I,P]
    def render(self,t,tile=16):
        p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream;n=self.n;h=self.h;w=self.w
        def check(e):
            if e:raise RuntimeError('HIP error '+str(e))
        check(self.project(p(self.G),p(self.C),p(self.O),p(self.cam),p(self.R),t,2.45,n,h,p(self.proj),p(self.depth),st))
        check(self.count(p(self.proj),n,h,w,tile,p(self.counts),st))
        cum=self.counts.cumsum(0);pairs=int(cum[-1].item());self.pairs=pairs
        assert pairs<32_000_000
        keys=torch.empty(pairs,device='cuda',dtype=torch.int64);ids=torch.empty(pairs,device='cuda',dtype=torch.int32)
        if pairs:check(self.emit(p(self.proj),n,h,w,tile,p(cum),p(keys),p(ids),st))
        k,order=keys.sort(stable=True);ids=ids[order].contiguous();tiles=((h+tile-1)//tile)*((w+tile-1)//tile)
        starts=torch.searchsorted(k,torch.arange(tiles+1,dtype=torch.int64,device='cuda')<<32).contiguous()
        check(self.compose(p(self.proj),p(ids),p(starts),h,w,p(self.out),tile,st))
        return self.out
def benchmark(r,tile,count=10):
    for i in range(3):r.render(.42+i*.05,tile)
    torch.cuda.synchronize()
    batches=[];pairs=[]
    for b in range(3):
        now=time.perf_counter()
        for i in range(count):
            r.render(.38+.24*i/count,tile);pairs.append(r.pairs)
        torch.cuda.synchronize();batches.append((time.perf_counter()-now)*1000/count)
    return {'ms':float(np.median(batches)),'fps':1000/float(np.median(batches)),'batches_ms':batches,'median_pairs':float(np.median(pairs))}
@torch.no_grad()
def roofline():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    n=64*1024*1024; x=torch.randn(n,device='cuda');y=torch.empty_like(x)
    for _ in range(3):y.copy_(x)
    torch.cuda.synchronize();t=time.perf_counter()
    for i in range(16):y.copy_(x)
    torch.cuda.synchronize();sec=(time.perf_counter()-t)/16
    n=4096;a=torch.randn(n,n,device='cuda');b=torch.randn_like(a)
    for i in range(2):d=a@b
    torch.cuda.synchronize();t=time.perf_counter()
    for i in range(8):d=a@b
    torch.cuda.synchronize();s=(time.perf_counter()-t)/8
    return {'copy_effective_GBps':2*x.numel()*4/sec/1e9,'copy_ms':sec*1000,'fp32_gemm_TFLOPs':2*n**3/s/1e12,'gemm_ms':s*1000,'size':n}
@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--counts',nargs='+',type=int,default=[10000,100000,600000]);ap.add_argument('--frames',type=int,default=10);ap.add_argument('--tag',default='scale');ar=ap.parse_args()
    records=[];rl=roofline();print('ROOFLINE',rl,flush=True)
    for N in ar.counts:
        G,c,o=create(N,True)
        # identical geometry, SH data (inactive rows zero-padded); no fake 4090 timing.
        r0=Runner(G,c,o,1014,1352,'rdna_inference_v2.dll');r1=Runner(G,c,o,1014,1352,'rdna_inference_v3.dll')
        a=r0.render(.5,16).clone();b=r1.render(.5,16).clone()
        diff=float((a-b).abs().max());rms=float((a-b).square().mean().sqrt());print('PARITY',N,diff,rms,flush=True)
        assert float(torch.isfinite(b).all())==1
        row={'gaussians':N,'resolution':[1352,1014],'max_delta_v2_v3':diff,'rmse_v2_v3':rms,'variants':{}}
        for name,r in [('v2_sparse',r0),('v3_sparse',r1)]:
            for tile in (8,16):
                v=benchmark(r,tile,ar.frames);row['variants'][f'{name}_{tile}']=v;print(N,name,tile,v,flush=True)
        dense=torch.cat((c,torch.zeros(N,44,3,device='cuda')),1).contiguous();off=torch.arange(N+1,dtype=torch.int32,device='cuda')*48
        r2=Runner(G,dense,off,1014,1352,'rdna_inference_v3.dll');q=r2.render(.5).clone()
        row['dense_sparse_rmse']=float((q-b).square().mean().sqrt());v=benchmark(r2,16,ar.frames);row['variants']['v3_uniform_16']=v;print(N,'v3_uniform',v,flush=True)
        records.append(row);(ROOT/'outputs'/f'rdna_stress_{ar.tag}.json').write_text(json.dumps({'roofline':rl,'records':records},indent=2))
        del r0,r1,r2,G,c,o,dense,off,a,b,q
if __name__=='__main__':main()
