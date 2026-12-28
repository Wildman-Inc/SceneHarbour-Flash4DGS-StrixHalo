"""Separate legacy Python/Torch/ctypes comparator; production C++ executable never imports this."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
from official_cps_eval import ckpt,gaussian,camjson
from official_cps_exact import Indexed
from stage18_inference_dispatch import Dispatch
from stage14_inference_bench import measure_pair_full
def main():
    p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args()
    torch.set_num_threads(4);v,C,O=ckpt('sear_steak');G=gaussian(v,'official')
    row=camjson('sear_steak')['cam00_0000'];base=Indexed(G,C,O,row,bins=128);test=Dispatch(G,C,O,row,variant=4,blend=0)
    def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    rgb=[];keys=[]
    for i in (0,150,299):
        im=base.render(i/299);rgb.append(sha(im));n=int(base.ranges[-1]);keys.append(sha(base.sorted[:n]));assert torch.equal(im,test.render(i/299)) and n==int(test.ranges[-1]) and torch.equal(base.sorted[:n],test.sorted[:n])
    report={'source':'author CPS Sear Steak iteration7000','G_sha256':sha(G),'C_sha256':sha(C),'O_sha256':sha(O),'sample_rgb_sha256':rgb,'sample_keys_sha256':keys,'paired':measure_pair_full(base,test,reverse=False)}
    Path(a.out).write_text(json.dumps(report,indent=2));print('FINAL PYTHON',report,flush=True)
if __name__=='__main__':main()
