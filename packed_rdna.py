import ctypes as ct,time,json
import numpy as np
from stress_rdna import Runner,create,benchmark,ROOT,torch
class Packed(Runner):
    def __init__(self,G,C,O,h,w,dll="rdna_inference_v4.dll"):
        super().__init__(G,C,O,h,w,dll)
        d=ct.CDLL(str(ROOT/dll));P=ct.c_void_p;I=ct.c_int;S=ct.c_size_t
        self.pack=d.rdna_emit_packed;self.pack.argtypes=[P,I,I,I,I,P,P,P];self.pack.restype=I
        self.query=d.rdna_sort_workspace;self.query.argtypes=[P,P,S];self.query.restype=S
        self.sort=d.rdna_sort_packed;self.sort.argtypes=[P,S,P,P,S,P];self.sort.restype=I
        self.comp=d.rdna_compose_packed;self.comp.argtypes=[P,P,ct.c_longlong,P,I,I,P,I,P];self.comp.restype=I
        self.capacity=0;self.scratchcap=0;self.focal=2.45
    def render(self,t,tile=16):
        p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream;N=self.n;h=self.h;w=self.w
        def check(e):
            if e:raise RuntimeError(f'HIP error {e}')
        nt=((h+tile-1)//tile)*((w+tile-1)//tile)
        assert N<=2**20 and nt<=8192
        check(self.project(p(self.G),p(self.C),p(self.O),p(self.cam),p(self.R),t,self.focal,N,h,p(self.proj),p(self.depth),st))
        check(self.count(p(self.proj),N,h,w,tile,p(self.counts),st))
        cum=self.counts.cumsum(0);n=int(cum[-1].item());self.pairs=n
        assert n<=32_000_000
        if self.capacity<max(n,1):
            self.capacity=2**(max(n,1)-1).bit_length()
            self.keys=torch.empty(self.capacity,device='cuda',dtype=torch.int64);self.sorted=torch.empty_like(self.keys)
        if n:
            check(self.pack(p(self.proj),N,h,w,tile,p(cum),p(self.keys),st))
            size=self.query(p(self.keys),p(self.sorted),n)
            assert size>0
            if self.scratchcap<size:
                self.scratchcap=size;self.scratch=torch.empty(size,device='cuda',dtype=torch.uint8)
            check(self.sort(p(self.scratch),size,p(self.keys),p(self.sorted),n,st))
        ranges=torch.empty(nt+1,device='cuda',dtype=torch.int64)
        check(self.comp(p(self.proj),p(self.sorted),n,p(ranges),h,w,p(self.out),tile,st))
        return self.out
@torch.no_grad()
def main():
    rec=[]
    for n in (10000,100000,600000):
        g,c,o=create(n,True);ref=Runner(g,c,o,1014,1352,'rdna_inference_v3.dll');opt=Packed(g,c,o,1014,1352)
        a=ref.render(.5).clone();b=opt.render(.5).clone();err=float((a-b).abs().max());rms=float((a-b).square().mean().sqrt());assert err<.5/255 and rms<1e-4
        row={'gaussians':n,'reference_v3':benchmark(ref,16,10),'packed_v4':benchmark(opt,16,10),'max_error':err,'rmse':rms}
        rec.append(row);print('V4',json.dumps(row),flush=True)
        (ROOT/'outputs'/'rdna_packed_benchmark.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':main()
