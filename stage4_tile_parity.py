import argparse
from stage4_train import *
from stage4_train_dense_tile_reference import render_local as old_render
a=argparse.Namespace(resume='',init=str(BASE/'mvs_full_init.npz'),points=190000,opacity_init=.3)
s=State(a);r=Rig();c,t,y,x,p=r.samples(12,4,256)[0];g=grid(y,x,p,p);ids=s.candidates(r.c[c],r.R[c],t/299.,float(r.f[c]),g)
kwargs=(s.levels[ids],r.c[c],r.R[c],t/299.,float(r.f[c]),g)
local=s.local(ids,1,('beta','opacity'));old=old_render(local,*kwargs);up=torch.randn_like(old)
g0=torch.autograd.grad(old,(local['beta'],local['opacity']),up)
local2=s.local(ids,1,('beta','opacity'));new=render_local(local2,*kwargs);g1=torch.autograd.grad(new,(local2['beta'],local2['opacity']),up)
print('sparse tile parity',len(ids),'pixels',float((old-new).abs().max()),'grad deltas',[float((a-b).abs().max()) for a,b in zip(g0,g1)],flush=True)
