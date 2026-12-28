"""Fused active-point Adam update, equivalent to independent Stage4 update."""
import ctypes as ct, time,json,copy
from pathlib import Path
import torch
from stage4_train import State,KEYS
ROOT=Path(__file__).resolve().parent
DLL=None
def dll():
 global DLL
 if DLL is None:
  DLL=ct.CDLL(str(ROOT/'stage14_adam.dll'));f=DLL.stage14_sparse_adam;f.argtypes=[ct.c_void_p]*8+[ct.c_int]*4+[ct.c_float,ct.c_void_p];f.restype=ct.c_int
 return DLL
@torch.no_grad()
def fused_update(st,records,rows,lr,step,grad_keys):
 ids=torch.cat([r[0] for r in records]);unique,inv=torch.unique(ids,sorted=True,return_inverse=True);static=st.static[unique];glist=[];norm=[]
 for k in grad_keys:
  a=torch.cat([r[1][k] for r in records]);g=torch.zeros((len(unique),)+tuple(a.shape[1:]),device=a.device,dtype=torch.float32);g.index_add_(0,inv,a)
  if k in ('mt','lt','vel'):g[static]=0
  glist.append(g.contiguous());norm.append(g.norm())
 assert torch.isfinite(torch.stack(norm)).all(),'nonfinite optimizer gradient norm'
 stream=torch.cuda.current_stream().cuda_stream
 for k,g,norm0 in zip(grad_keys,glist,norm):
  params=st.p[k];assert params.is_contiguous() and st.m1[k].is_contiguous() and st.m2[k].is_contiguous();dim=g[0].numel();stride=params[0].numel();assert 0<dim<=stride
  rc=dll().stage14_sparse_adam(params.data_ptr(),st.m1[k].data_ptr(),st.m2[k].data_ptr(),st.counter[k].data_ptr(),unique.data_ptr(),st.static.data_ptr(),g.data_ptr(),norm0.data_ptr(),len(unique),dim,stride,KEYS.index(k),lr[k],stream)
  if rc:raise RuntimeError(f'Adam HIP error {k}/{rc}')
 return len(unique)
def test():
 import types
 torch.manual_seed(1410);D='cuda';n=50000
 p={k:torch.randn((n,144 if k=='beta' else (1 if k in ('mt','lt','opacity') else 3)),device=D)*.03 for k in KEYS};p['beta']=p['beta'].view(n,48,3)
 p['ls']-=3;p['lt']-=3;p['mt']+=.5;st=types.SimpleNamespace(p=p,m1={k:torch.rand_like(x)*.001 for k,x in p.items()},m2={k:torch.rand_like(x)*.00001 for k,x in p.items()},counter={k:torch.randint(0,7000,(n,),device=D,dtype=torch.int32) for k in KEYS},static=torch.rand(n,device=D)<.15)
 other=copy.deepcopy(st);lr={k:.001 for k in KEYS};rows=4;records=[]
 for _ in range(4):
  ids=torch.randperm(n,device=D)[:12000];g={k:torch.randn((len(ids),)+(tuple(x.shape[1:]) if k!='beta' else (rows,3)),device=D)*.0001 for k,x in p.items()};records.append((ids,g))
 for _ in range(5):State.update(st,records,rows,lr,10,KEYS);fused_update(other,records,rows,lr,10,KEYS)
 results={}
 for k in KEYS:
  e={name:float((getattr(st,name)[k]-getattr(other,name)[k]).abs().max()) for name in ('p','m1','m2','counter')};assert e['p']<3e-6 and e['m1']<3e-8 and e['m2']<3e-8 and e['counter']==0,(k,e);results[k]=e
 times={}
 for name,fn,st0 in [('reference',State.update,st),('native',fused_update,other)]:
  torch.cuda.synchronize();t=time.perf_counter()
  for _ in range(20):fn(st0,records,rows,lr,10,KEYS)
  torch.cuda.synchronize();times[name+'_ms']=(time.perf_counter()-t)*50
 return dict(errors=results,mean_time=times,points=n,views=4,ids_per_view=12000,rows=rows)
if __name__=='__main__':print(json.dumps(test(),indent=2))
