import ctypes as ct,json,os
from packed_rdna import *
class Alpha(Packed):
    def __init__(self,G,C,O,h,w,dll):
        super().__init__(G,C,O,h,w,dll);d=ct.CDLL(str(ROOT/dll));fn=d.rdna_compose_micro;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
        self.comp=lambda *args:fn(*args[:-2],1,args[-1])
@torch.no_grad()
def main():
    N=600000;g,c,o=create(N,True);r=Packed(g,c,o,1014,1352,'rdna_inference_v5.dll')
    ts=[.37,.43,.50,.57,.63];refs=[r.render(t,32).clone() for t in ts]
    results={}
    for tag in ('1em6','1em5','5em5','1em4','3em4'):
        dll='rdna_alpha_'+tag+'.dll';a=Alpha(g,c,o,1014,1352,dll)
        errs=[];rmse=[];p999=[];psnr=[]
        for t,b in zip(ts,refs):
            q=a.render(t,32);d=(q-b).abs();e=float(d.max());m=float(d.square().mean())
            errs.append(e);rmse.append(m**.5);p999.append(float(torch.quantile(d.flatten(),.999)));psnr.append(-10*np.log10(max(m,1e-20)))
        quality=max(errs)<.5/255 and max(rmse)<1e-4
        v={'quality_pass':quality,'max_delta':max(errs),'max_rmse':max(rmse),'p99_9':max(p999),'min_PSNR_dB':min(psnr),'last_pairs':a.pairs}
        if quality: v.update(benchmark(a,32,10))
        results[tag]=v;print('ALPHA',tag,json.dumps(v),flush=True)
    (ROOT/'outputs'/'rdna_alpha_benchmark.json').write_text(json.dumps(results,indent=2))
main()
