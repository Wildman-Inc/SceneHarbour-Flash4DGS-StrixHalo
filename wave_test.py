import json,os
from packed_rdna import *
class Wave(Packed):
    def __init__(self,G,C,O,h,w):
        super().__init__(G,C,O,h,w,os.environ.get('WAVE_DLL','rdna_inference_v6a.dll'))
        d=ct.CDLL(str(ROOT/os.environ.get('WAVE_DLL','rdna_inference_v6a.dll')));self.wave=getattr(d,os.environ.get("WAVE_FN","rdna_compose_wave"));P=ct.c_void_p;I=ct.c_int
        self.wave.argtypes=[P,P,ct.c_longlong,P,I,I,P,I,P];self.wave.restype=I
        self.orig=self.comp;self.mode=-1
    def render(self,t,tile=32):
        if self.mode<0:self.comp=self.orig
        else:self.comp=lambda *args:self.wave(*args[:-2],self.mode,args[-1])
        return super().render(t,tile)
@torch.no_grad()
def run():
  out=[]
  for N in [100000,600000]:
    g,c,o=create(N,True);ref=Packed(g,c,o,1014,1352,'rdna_inference_v5.dll');a=Wave(g,c,o,1014,1352)
    expected=[ref.render(t,32).clone() for t in (.39,.5,.61)]
    row={'gaussians':N,'v5':benchmark(ref,32,8),'variants':{}}
    for mode in [-1,0,1,2,3,4,5]:
        a.mode=mode
        err=[];rms=[]
        for t,b in zip((.39,.5,.61),expected):
            c0=a.render(t,32);err.append(float((b-c0).abs().max()));rms.append(float((b-c0).square().mean().sqrt()))
        passed=max(err)<.5/255 and max(rms)<1e-4
        v=benchmark(a,32,8) if passed else {}
        v.update(max_delta=max(err),rmse=max(rms),quality_pass=passed)
        row['variants'][str(mode)]=v;print('WAVE',N,mode,json.dumps(v),flush=True)
    out.append(row);(ROOT/'outputs'/('rdna_wave_benchmark_'+os.environ.get('WAVE_TAG','fullsort')+'.json')).write_text(json.dumps(out,indent=2))
run()
