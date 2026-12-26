"""Stage3 experimental training, independent of upstream code. Local-only Sear Steak.
Patch-based multi-view fitting; stable analytic over-compositing gradient; DC fast path.
"""
from reconstruct import *
import argparse, time, json
from pathlib import Path
class Blend(torch.autograd.Function):
    @staticmethod
    def forward(ctx,alpha,colors,bg):
        # alpha [tiles, depth, pixels], RGB offsets from constant background.
        tr=torch.cat((torch.ones_like(alpha[:,:1]),1-alpha[:,:-1]),dim=1).cumprod(dim=1)
        weights=alpha*tr
        c=colors-bg
        rgb=torch.bmm(weights.transpose(1,2),c)+bg
        ctx.save_for_backward(alpha,tr,weights,c)
        return rgb
    @staticmethod
    def backward(ctx,grad):
        alpha,tr,w,c=ctx.saved_tensors
        dot=torch.bmm(c,grad.transpose(1,2))
        # Strictly later contributions, by reverse cumulative sum; never divide by T.
        future=torch.cat((torch.flip(torch.flip((w*dot)[:,1:],[1]).cumsum(dim=1),[1]),torch.zeros_like(dot[:,:1])),dim=1)
        da=tr*dot-future/(1-alpha).clamp_min(.015)
        dc=torch.bmm(w,grad)
        return da,dc,None
class PatchModel(Model):
    def __init__(self,init,dev,chunk=8,tile=16,cut=1e-8):
        super().__init__(init,dev);self.chunk=chunk;self.tile=tile;self.cut=cut
    def render(self,cam,R,t,grid,focal,fullres,sh=0,custom=True,importance=None):
        dt=t-self.mt;mean=self.mu+self.vel*dt;C=self.cov()
        xyz=(mean-cam)@R.T; X,Y,Z=xyz.unbind(-1);Z=Z.clamp(min=.15)
        p=focal*torch.stack([X/Z,Y/Z],-1);o=torch.zeros_like(Z)
        jac=focal*torch.stack([1/Z,o,-X/Z.square(),o,1/Z,-Y/Z.square()],-1).reshape(-1,2,3)
        proj=jac@R@C@R.T@jac.transpose(-1,-2);blur=(1.4/fullres)**2
        a=proj[:,0,0]+blur;b=proj[:,0,1];c=proj[:,1,1]+blur;det=(a*c-b*b).clamp_min(1e-10)
        ia=c/det;ib=-b/det;ic=a/det
        opacity=(self.opacity.sigmoid()*(-.5*(dt/self.lt.clamp(-4,1.).exp()).square()).exp()).flatten()
        if sh==0: colors=.5+.2820947918*self.beta[:,0]
        else: colors=self.color(mean,cam,t)
        H,W=grid.shape[:2];S=self.tile;assert H%S==0 and W%S==0
        tilegrid=grid.reshape(H//S,S,W//S,S,2).permute(0,2,1,3,4).reshape(-1,S*S,2)
        with torch.no_grad():
            order=torch.argsort(Z.detach(),stable=True)
            # Same 40 cap as Stage2. For alpha pruning use a per-primitive maximum.
            qmax=torch.clamp(2*torch.log((opacity/self.cut).clamp_min(1)),max=40.)
            bound=torch.stack([(qmax*a).sqrt(),(qmax*c).sqrt()],-1)
            l=tilegrid.amin(1);u=tilegrid.amax(1)
            ov=(((p+bound)[None,:,:]>=l[:,None,:])&((p-bound)[None,:,:]<=u[:,None,:])).all(-1)
            ov=ov[:,order] & (opacity[order]>self.cut)[None,:]
        out=[];bg=torch.as_tensor(BG,device=p.device)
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
            if importance is not None:
                tr=torch.cat((torch.ones_like(al[:,:1]),1-al[:,:-1]),dim=1).cumprod(1);weight=al*tr
                importance[0].scatter_add_(0,idx.flatten(),weight.sum(2).flatten())
                importance[1].scatter_add_(0,idx.flatten(),mask.float().flatten())
                importance[2].scatter_reduce_(0,idx.flatten(),weight.amax(2).flatten(),reduce="amax",include_self=True)
            if custom:rgb=Blend.apply(al,colors[idx],bg)
            else:
                tr=torch.cat((torch.ones_like(al[:,:1]),1-al[:,:-1]),dim=1).cumprod(1);w=al*tr
                rgb=torch.bmm(w.transpose(1,2),colors[idx]-bg)+bg
            out.append(rgb)
        return torch.cat(out,0).reshape(H//S,W//S,S,S,3).permute(0,2,1,3,4).reshape(H,W,3)
def load(path,dev):
    z=np.load(path);N=len(z['mu']);m=PatchModel((z['mu'],z['mt'],np.zeros((N,3),'f')),dev)
    with torch.no_grad():
        for k in ['mu','mt','vel','ls','off','lt','opacity']:getattr(m,k).copy_(torch.tensor(z[k],device=dev))
        m.levels.copy_(torch.tensor(z['levels'],device=dev,dtype=torch.long))
        b=np.zeros((N,48,3),'f');off=z['offsets']
        for i in range(N): b[i,:off[i+1]-off[i]]=z['coefficients'][off[i]:off[i+1]]
        m.beta.copy_(torch.from_numpy(b).to(dev))
    return m
def save(m,path):
    levels=m.levels.cpu().numpy();b=m.beta.detach().cpu().numpy();counts=np.asarray(BANDS)[levels]
    off=np.concatenate(([0],np.cumsum(counts))).astype(np.int32)
    geom={k:getattr(m,k).detach().cpu().numpy() for k in ('mu','mt','vel','ls','off','lt','opacity')}
    flat=np.concatenate([b[i,:k] for i,k in enumerate(counts)])
    np.savez(path,**geom,levels=levels.astype(np.uint8),offsets=off,coefficients=flat,format='independent-4dgs-cps-v1')
def test_blend():
    torch.manual_seed(1);dev='cuda'
    al=(torch.rand(2,91,64,device=dev)*.9).requires_grad_();cl=torch.randn(2,91,3,device=dev,requires_grad=True);bg=torch.rand(3,device=dev)
    a=Blend.apply(al,cl,bg);g=torch.randn_like(a);ga,gc=torch.autograd.grad(a,(al,cl),g)
    T=torch.cat((torch.ones_like(al[:,:1]),1-al[:,:-1]),dim=1).cumprod(1);r=torch.bmm((al*T).transpose(1,2),cl-bg)+bg
    ra,rc=torch.autograd.grad(r,(al,cl),g)
    v={'forward_max_delta':float((r-a).abs().max()),'alpha_gradient_max_delta':float((ga-ra).abs().max()),'color_gradient_max_delta':float((gc-rc).abs().max())}
    assert v['alpha_gradient_max_delta']<1e-5 and v['color_gradient_max_delta']<1e-5,v
    print('BLEND parity',v,flush=True)
    return v
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--res',type=int,default=224);ap.add_argument('--steps',type=int,default=600);ap.add_argument('--patch',type=int,default=48);ap.add_argument('--batch',type=int,default=3);ap.add_argument('--geom-lr',type=float,default=2e-5);ap.add_argument('--cov-lr',type=float,default=1e-5);ap.add_argument('--color-lr',type=float,default=.004);ap.add_argument('--opacity-lr',type=float,default=.002);ap.add_argument('--warmup',type=int,default=250);ap.add_argument('--checkpoint-every',type=int,default=100)
    ap.add_argument('--name',default='neu3d_sear_steak_stage3');ap.add_argument('--resume',default='outputs/neu3d_sear_steak_full/verified_4dgs.npz');ap.add_argument('--new-init',default='');ap.add_argument('--points',type=int,default=24576);ap.add_argument('--temporal-sigma',type=float,default=.24);ap.add_argument('--opacity-init',type=float,default=1.3);ap.add_argument('--ssim',type=float,default=.05);ap.add_argument('--sh',type=int,default=0);ap.add_argument('--train-cut',type=float,default=1e-8);ap.add_argument('--no-test',action='store_true');ap.add_argument('--save-progress',action='store_true')
    args=ap.parse_args();dev='cuda';assert torch.cuda.is_available() and torch.version.hip
    torch.manual_seed(10);np.random.seed(10);random.seed(10);torch.set_num_threads(4)
    parity=test_blend()
    data=ROOT/'research_data_neu3d'/f'sear_steak_stage3_{args.res}'
    if args.res==112:
        z=np.load(ROOT/'research_data_neu3d/sear_steak_full/views_dense.npz');im=(z['images']*255).round().astype('uint8')
    else:z=np.load(data/'calibration.npz');im=np.load(data/'images_rgb_uint8.npy',mmap_mode='r')
    n=args.res;assert n%16==0 and args.patch%16==0 and args.patch<=n
    frames=torch.from_numpy(np.array(im)).to(device=dev,dtype=torch.uint8);cam=torch.from_numpy(z['camera']).to(dev);rot=torch.from_numpy(z['rot']).to(dev);times=torch.from_numpy(z['time']).to(dev);foc=z['focal'];train=np.flatnonzero(z['train']);test=np.flatnonzero(~z['train']);grid=torch.tensor(pixel_grid(n),device=dev)
    assert np.array_equal(test,np.arange(60)), 'cam00 split expected'
    # Deterministic internal checkpoint set is strictly training-side; excludes all its indices from updates.
    rng=np.random.default_rng(2198);val=np.array([int(i*60+j) for i in range(1,21) for j in [6,33,54]])
    val=rng.choice(val,20,replace=False);tr=np.setdiff1d(train,val)
    assert not set(test)&set(tr) and not set(test)&set(val)
    if args.new_init:
        nz=np.load(ROOT/args.new_init);P,MT,CL,S=nz['init_mu'],nz['init_mt'],nz['init_color'],nz['init_sigma']
        rr=np.random.default_rng(14);groups=np.unique(MT[:,0]);ids=[]
        for j,t in enumerate(groups):
            gs=np.flatnonzero(np.isclose(MT[:,0],t));k=args.points//len(groups)+(args.points%len(groups) if j==len(groups)-1 else 0)
            ids.extend(rr.choice(gs,k,replace=len(gs)<k).tolist())
        m=PatchModel((P[ids],MT[ids],CL[ids]),dev)
        with torch.no_grad():m.ls.copy_(torch.tensor(np.log(S[ids]),device=dev)[:,None].expand(-1,3));m.lt.fill_(math.log(args.temporal_sigma));m.opacity.fill_(args.opacity_init)
    else:m=load(ROOT/args.resume,dev)
    m.cut=args.train_cut
    if args.sh:m.levels.fill_(args.sh)
    groups=[{'params':[m.beta],'lr':args.color_lr},{'params':[m.opacity],'lr':args.opacity_lr},{'params':[m.mu,m.vel,m.mt],'lr':args.geom_lr},{'params':[m.ls,m.off,m.lt],'lr':args.cov_lr}]
    opt=torch.optim.Adam(groups)
    out=ROOT/'outputs'/args.name;out.mkdir(exist_ok=False)
    def render(i,g=grid):return m.render(cam[i],rot[i],times[i],g,float(foc[i]),n,sh=args.sh)
    def target(i):return frames[i].float()/255.
    @torch.no_grad()
    def score(indices):
        errs=[]
        for i in indices:errs.append(float((render(int(i)).clamp(0,1)-target(int(i))).square().mean()))
        a=np.maximum(errs,1e-12)
        return float(np.mean(a)),float(np.mean(-10*np.log10(a)))
    @torch.no_grad()
    def checkpoint(step):
        mse,p=score(val);print('checkpoint',step,'MSE',mse,'PSNR',p,flush=True)
        return {'step':step,'internal_mse':mse,'internal_psnr':p}
    scores=[checkpoint(0)];best=scores[0];best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
    save(m,out/'verified_4dgs.npz')
    trainhist=[];tic=time.perf_counter();r=np.random.default_rng(403)
    schedule=np.concatenate([r.permutation(tr) for _ in range((args.steps*args.batch+len(tr)-1)//len(tr))])[:args.steps*args.batch].reshape(args.steps,args.batch)
    base_lr=[x['lr'] for x in groups]
    for step,indices in enumerate(schedule,1):
        opt.zero_grad(set_to_none=True); losses=[]
        for i0 in indices:
            i=int(i0); y=int(r.integers(0,n-args.patch+1));x=int(r.integers(0,n-args.patch+1))
            with torch.no_grad():g=grid[y:y+args.patch,x:x+args.patch];tar=frames[i,y:y+args.patch,x:x+args.patch].float()/255.
            pred=render(i,g); L=((pred-tar)**2).mean()
            if args.ssim:L=L*(1-args.ssim)+args.ssim*loss(pred,tar)
            (L/args.batch).backward();losses.append(float(L.detach()))
        if step<=args.warmup:
            for p in [m.mu,m.vel,m.mt,m.ls,m.lt,m.off]:p.grad=None
        # Independent clipping; avoid one unstable near-degenerate covariance zeroing all gradients.
        finite=True
        for group in groups:
            nn.utils.clip_grad_norm_(group['params'],.1,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            m.beta[:,0].clamp_(-.5/.2820947918,.5/.2820947918)
            m.mt.clamp_(-.3,1.3);m.ls.clamp_(-5.3,-.35);m.lt.clamp_(-3.,.5);m.off.clamp_(-.2,.2);m.vel.clamp_(-2,2);m.opacity.clamp_(-7,7)
        trainhist.append(float(np.mean(losses)))
        if step%20==0:print('step',step,'patch MSE',float(np.mean(trainhist[-20:])), 'sec',time.perf_counter()-tic,flush=True)
        if step%args.checkpoint_every==0 or step==args.steps:
            sc=checkpoint(step);scores.append(sc)
            if sc['internal_mse']<best['internal_mse']:
                best=sc;best_state={k:v.detach().clone() for k,v in m.state_dict().items()};save(m,out/'verified_4dgs.npz')
            (out/'progress.json').write_text(json.dumps({'steps':step,'best':best,'curves':scores,'args':vars(args),'gradient_parity':parity},indent=2))
    m.load_state_dict(best_state);save(m,out/'verified_4dgs.npz');result={'args':vars(args),'best':best,'curves':scores,'nprims':len(m.mu),'seconds':time.perf_counter()-tic,'train_obs':len(tr),'internal_eval_obs':len(val),'gradient_parity':parity,'test_obs':len(test)}
    if not args.no_test:
        mse,psnr=score(test);result.update(mean_MSE=mse,mean_PSNR_dB=psnr)
        with torch.no_grad():
            panel=Image.new('RGB',(n*4,n*2))
            for k,i in enumerate(test[::15]):
                pred=render(int(i)).clamp(0,1).cpu().numpy();panel.paste(Image.fromarray(im[i]),(n*k,0));panel.paste(Image.fromarray((pred*255).astype('uint8')),(n*k,n))
            panel.save(out/'verified_comparison.png')
    (out/'metrics.json').write_text(json.dumps({'verified':result},indent=2));print('RESULT',json.dumps(result),flush=True)
if __name__=='__main__':main()
