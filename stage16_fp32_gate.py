import torch,json
from stage16_so4 import physical,factor,rotation
from stage4_train import cov_factor
torch.manual_seed(361);N=10000
p={'vel':torch.randn(N,4),'off':torch.randn(N,4),'ls':torch.rand(N,3)*6.0-7.5,'lt':torch.rand(N,1)*4-5.5}
q=physical(p);d={k:v.double() for k,v in p.items()};A=factor(d);C=A@A.transpose(1,2);ref=C[:,:3,:3]-C[:,:3,3:]*C[:,3:,:3]/C[:,3:,3:];v=C[:,:3,3]/C[:,3,3,None]
a,b,c=q['off'].unbind(-1);x,y,z=q['ls'].exp().unbind(-1);zero=torch.zeros_like(x);L=torch.stack((x,zero,zero,a,y,zero,b,c,z),-1).reshape(-1,3,3).double();cov=L@L.transpose(1,2)
print(json.dumps({'cov_rel_p99':float(((cov-ref).reshape(N,-1).norm(dim=1)/ref.reshape(N,-1).norm(dim=1)).quantile(.99)),'cov_rel_max':float(((cov-ref).reshape(N,-1).norm(dim=1)/ref.reshape(N,-1).norm(dim=1)).max()),'velocity_abs_max':float((q['vel']-v).abs().max()),'physical_ls_min':float(q['ls'].min()),'physical_ls_max':float(q['ls'].max())}))
