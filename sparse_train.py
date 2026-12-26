"""Independently written sparse tile forward/backward using PyTorch ROCm autograd.
No external Gaussian rasterizer. Discrete visibility is detached; all retained
geometry, opacity and SH attributes remain differentiable.
"""
from reconstruct import *
class SparseModel(Model):
    def __init__(self,init,dev,dense=False,tile=16,chunk=8):
        super().__init__(init,dev,dense);self.tile=tile;self.chunk=chunk
    def render(self,cam,R,t,grid,focal,probe=None,j=0,eligible=None,compact=False):
        dt=t-self.mt;mean=self.mu+self.vel*dt;C=self.cov()
        xyz=(mean-cam)@R.T; X,Y,Z=xyz.unbind(-1);Z=Z.clamp(min=.15)
        p=focal*torch.stack([X/Z,Y/Z],-1);o=torch.zeros_like(Z)
        jac=focal*torch.stack([1/Z,o,-X/Z.square(),o,1/Z,-Y/Z.square()],-1).reshape(-1,2,3)
        proj=jac@R@C@R.T@jac.transpose(-1,-2);blur=(1.4/grid.shape[0])**2
        a=proj[:,0,0]+blur;b=proj[:,0,1];c=proj[:,1,1]+blur;det=(a*c-b*b).clamp_min(1e-10)
        ia=c/det;ib=-b/det;ic=a/det
        opacity=(self.opacity.sigmoid()*(-.5*(dt/self.lt.clamp(-4,1.).exp()).square()).exp()).flatten()
        colors=self.color(mean,cam,t,probe,j,eligible,compact)
        H,W=grid.shape[:2];S=self.tile;assert H%S==0 and W%S==0
        tilegrid=grid.reshape(H//S,S,W//S,S,2).permute(0,2,1,3,4).reshape(-1,S*S,2)
        with torch.no_grad():
            order=torch.argsort(Z.detach(),stable=True)
            bound=torch.stack([(40*a).sqrt(),(40*c).sqrt()],-1)
            l=tilegrid.amin(1);u=tilegrid.amax(1)
            ov=(((p+bound)[None,:,:]>=l[:,None,:])&((p-bound)[None,:,:]<=u[:,None,:])).all(-1)
            ov=ov[:,order] & (opacity[order]>1e-10)[None,:]
        out=[]
        bg=torch.as_tensor(BG,device=p.device)
        for k in range(0,len(tilegrid),self.chunk):
            vis=ov[k:k+self.chunk];g=tilegrid[k:k+self.chunk];num=g.shape[0]
            with torch.no_grad():
                counts=vis.sum(1);K=int(counts.max().item())
                if K==0:
                    out.append(bg.expand(num,S*S,3));continue
                coordinates=vis.nonzero();idx=torch.zeros((num,K),dtype=torch.long,device=p.device)
                local=(vis.cumsum(1)-1)[coordinates[:,0],coordinates[:,1]]
                idx[coordinates[:,0],local]=order[coordinates[:,1]]
                mask=torch.arange(K,device=p.device)[None,:]<counts[:,None]
            diff=g[:,None,:,:]-p[idx][:,:,None,:]
            dx,dy=diff.unbind(-1);q=(ia[idx][...,None]*dx.square()+2*ib[idx][...,None]*dx*dy+ic[idx][...,None]*dy.square()).clamp_min(0)
            al=(opacity[idx][...,None]*(-.5*q).exp()).clamp(0,.985)*mask[...,None]
            tr=torch.cat((torch.ones_like(al[:,:1]),1-al[:,:-1]),dim=1).cumprod(1)
            w=al*tr
            rgb=torch.bmm(w.transpose(1,2),colors[idx])+(1-w.sum(1))[...,None]*bg
            out.append(rgb)
        return torch.cat(out,0).reshape(H//S,W//S,S,S,3).permute(0,2,1,3,4).reshape(H,W,3)
