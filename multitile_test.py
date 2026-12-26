import json
from packed_rdna import *
@torch.no_grad()
def run():
  out=[]
  for n in [10000,100000,600000]:
    g,c,o=create(n,True);a=Packed(g,c,o,1014,1352,'rdna_inference_v5.dll')
    img16=a.render(.5,16).clone();img32=a.render(.5,32).clone()
    err=float((img16-img32).abs().max());rmse=float((img16-img32).square().mean().sqrt())
    assert err<.5/255 and rmse<1e-4
    row={'gaussians':n,'tile16':benchmark(a,16,10),'tile32':benchmark(a,32,10),'max_delta':err,'rmse':rmse};out.append(row);print('V5',json.dumps(row),flush=True)
    (ROOT/'outputs'/'rdna_multitile_benchmark.json').write_text(json.dumps(out,indent=2))
run()
