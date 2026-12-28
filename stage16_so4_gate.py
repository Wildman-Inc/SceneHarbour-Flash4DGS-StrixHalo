"""SO4 mathematical regression, independent explicit conditional covariance reference."""
import torch,math,json
from stage16_so4 import rotation,factor,physical
from stage4_train import cov_factor
def main():
    torch.manual_seed(13);N=256;dtype=torch.float64
    p={'vel':torch.randn(N,4,dtype=dtype,requires_grad=True),'off':torch.randn(N,4,dtype=dtype,requires_grad=True),'ls':(torch.rand(N,3,dtype=dtype)*3-5).requires_grad_(),'lt':(torch.rand(N,1,dtype=dtype)*2-4).requires_grad_()}
    Q=rotation(p['vel'],p['off']);I=torch.eye(4,dtype=dtype);A=factor(p);C=A@A.transpose(1,2);ref=C[:,:3,:3]-C[:,:3,3:]*C[:,3:,:3]/C[:,3:,3:];v=C[:,:3,3]/C[:,3,3,None]
    q=physical(p);L=cov_factor(q);cov=L@L.transpose(1,2);assert torch.allclose(ref,cov,rtol=1e-10,atol=1e-12)
    assert torch.allclose(v,q['vel'],rtol=1e-11,atol=1e-12)
    loss=(cov.square().sum()+q['vel'].square().sum()+q['lt'].square().sum());target=ref.square().sum()+v.square().sum()+(.5*C[:,3,3].log()).square().sum()
    g=torch.autograd.grad(loss,p.values());h=torch.autograd.grad(target,p.values());rel=max(float((a-b).norm()/b.norm().clamp_min(1e-20)) for a,b in zip(g,h))
    result={'orthogonality_max':float((Q@Q.transpose(1,2)-I).abs().max().detach()),'determinant_max_delta':float((torch.linalg.det(Q)-1).abs().max().detach()),'covariance_max_abs':float((ref-cov).abs().max().detach()),'velocity_max_abs':float((v-q['vel']).abs().max().detach()),'gradient_max_relative':rel}
    assert rel<1e-9;print(json.dumps(result))
if __name__=='__main__':main()
