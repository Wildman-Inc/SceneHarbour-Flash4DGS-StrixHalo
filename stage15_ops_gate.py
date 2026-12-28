import math,json,types,torch
from stage4_train import D,KEYS,cov_factor,H,W
from stage15_ops import OfficialAligned,dense_update,coverage
from stage13_native_raster import render,project
def make():
 torch.manual_seed(15001);s=OfficialAligned.__new__(OfficialAligned);n=4;s.N=n
 s.p={k:torch.zeros((n,1 if k in ('mt','lt','opacity') else 3),device=D) for k in KEYS if k!='beta'}
 s.p['mu'][:,2]=3.;s.p['mt'][:]=.5;s.p['lt'][:]=math.log(.035);s.p['ls'][:]=math.log(.02);s.p['opacity'][:]=torch.logit(torch.tensor(.2));s.p['beta']=torch.zeros((n,48,3),device=D)
 s.p['ls'][0]=math.log(.005);s.p['ls'][1]=math.log(.05);s.p['opacity'][2]=torch.logit(torch.tensor(.001))
 s.levels=torch.tensor([0,1,0,0],device=D);s.static=torch.zeros(n,dtype=torch.bool,device=D)
 s.m1={k:torch.zeros_like(v) for k,v in s.p.items()};s.m2={k:torch.zeros_like(v) for k,v in s.p.items()};s.counter={k:torch.zeros(n,dtype=torch.int32,device=D) for k in KEYS};s.init_scores()
 return s
s=make();s.gradscore[:]=torch.tensor([.001,.001,0.,0.],device=D);s.gradcnt[:]=1
old={k:v.clone() for k,v in s.p.items()};s.m1['mu'][:]=.2
mapping,event=s.topology(1,600)
assert event['clones']==1 and event['split_parents']==1 and event['opacity_pruned']==1 and s.N==4+1+2-1-1
assert torch.equal(s.p['mu'][0],old['mu'][0]) and float(s.m1['mu'][0,0])>.19
assert all(torch.count_nonzero(s.m1[k][mapping[3]+1:])==0 for k in KEYS)
assert len(mapping)==4 and mapping[1]==-1 and mapping[2]==-1
# Dense/global Adam test on plain mu: independent torch Adam with gradients for visible rows and zeros elsewhere.
st=make();rp=st.p['mu'].clone().requires_grad_(True);opt=torch.optim.Adam([rp],lr=.00016,eps=1e-15)
lr={k:0. for k in KEYS};lr['mu']=.00016
maxerr=0.
for step in range(1,5):
 ids=torch.tensor([0,2] if step!=3 else [1,3],device=D)
 gr={k:torch.full((2,4,3) if k=='beta' else (2,)+tuple(st.p[k].shape[1:]),.0003*step,device=D) for k in KEYS}
 opt.zero_grad(set_to_none=True);rp.grad=torch.zeros_like(rp);rp.grad[ids]=gr['mu'];opt.step()
 dense_update(st,[(ids,gr)],4,lr,step,step)
 maxerr=max(maxerr,float((rp.detach()-st.p['mu']).abs().max()))
assert maxerr<2e-6
# Single projected primitive, alpha support and high-error region analytically reconstructed.
local={k:v[1:2].clone() for k,v in make().p.items()};lev=torch.zeros(1,dtype=torch.long,device=D);cam=torch.zeros(3,device=D);R=torch.eye(3,device=D);fo=1.4;t=.5
target=torch.zeros((H,W,3),device=D)
counts,_=coverage(local,lev,cam,R,t,fo,target)
im,_=render(local,lev,cam,R,t,fo);err=im.abs().mean(-1);metric=(err-err.min())/(err.max()-err.min()).clamp_min(1e-12)>.1
expected=int(metric.sum());got=int(counts[0]);assert expected>0 and got==expected,(expected,got)
print(json.dumps({'status':'passed','stock_topology':event,'dense_global_adam_max_mu_error':maxerr,'coverage_pixels_expected':expected,'coverage_pixels_native':got},indent=2))
