import json,statistics,time
from packed_rdna import *
@torch.no_grad()
def stage(r,t,tile):
    p=lambda x:x.data_ptr();st=torch.cuda.current_stream().cuda_stream;N=r.n;h=r.h;w=r.w
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
    def check(e):
        if e:raise RuntimeError(e)
    nt=((h+tile-1)//tile)*((w+tile-1)//tile)
    ev[0].record()
    check(r.project(p(r.G),p(r.C),p(r.O),p(r.cam),p(r.R),t,2.45,N,h,p(r.proj),p(r.depth),st));ev[1].record()
    check(r.count(p(r.proj),N,h,w,tile,p(r.counts),st));cum=r.counts.cumsum(0);ev[2].record();n=int(cum[-1].item())
    if r.capacity<max(1,n):
        r.capacity=2**(max(n,1)-1).bit_length();r.keys=torch.empty(r.capacity,device='cuda',dtype=torch.int64);r.sorted=torch.empty_like(r.keys)
    check(r.pack(p(r.proj),N,h,w,tile,p(cum),p(r.keys),st));ev[3].record()
    size=r.query(p(r.keys),p(r.sorted),n)
    if r.scratchcap<size:r.scratchcap=size;r.scratch=torch.empty(size,device='cuda',dtype=torch.uint8)
    check(r.sort(p(r.scratch),size,p(r.keys),p(r.sorted),n,st));ev[4].record()
    ranges=torch.empty(nt+1,device='cuda',dtype=torch.int64);check(r.comp(p(r.proj),p(r.sorted),n,p(ranges),h,w,p(r.out),tile,st));ev[5].record();torch.cuda.synchronize()
    return dict(zip(['project','count_prefix_sync','emit_pairs','radix_sort','range_and_composite'],[ev[i].elapsed_time(ev[i+1]) for i in range(5)]))
@torch.no_grad()
def main():
    g,c,o=create(600000,True);r=Packed(g,c,o,1014,1352,'rdna_inference_v5.dll')
    outputs={}
    for tile in [16,32]:
        for i in range(3):stage(r,.45+i*.05,tile)
        rr=[stage(r,.38+i*.024,tile) for i in range(10)]
        outputs[tile]={k:statistics.median(q[k] for q in rr) for k in rr[0]}
    (ROOT/'outputs'/'rdna_stage_profile.json').write_text(json.dumps(outputs,indent=2));print(json.dumps(outputs),flush=True)
main()
