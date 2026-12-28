"""Independent FP64 dense reference plus one train-only real image gate."""
import argparse,json,math,time
import numpy as np,torch
from stage4_train import ROOT,D,H,W,Rig
from stage18_contribution import measure,measure_projected
from stage13_native_raster import NativeRaster

def ref64(P, target, top_fraction, valid_keys):
    h,w=target.shape[:2]; n=len(P); tx=(w+15)//16;ty=(h+15)//16
    yy,xx=np.meshgrid(1-(np.arange(h)+.5)*2/h,(np.arange(w)+.5)*2/w-1,indexing='ij')
    tr=np.ones((h,w));done=np.zeros((h,w),bool);im=np.zeros((h,w,3));allw=np.zeros((n,h,w))
    # The existing compact tile culler defines the candidate support; FP64 independently integrates all pixels within that support.
    support=np.zeros((n,ty,tx),bool)
    for key in valid_keys:
        tile=int(key)>>51; id=int(key)&0xfffff; support[id,tile//tx,tile%tx]=True
    support=support.repeat(16,1).repeat(16,2)[:,:h,:w]
    for i in sorted(range(n),key=lambda j:(P[j,5],j)):
        x,y,ia,ib,ic,z,alpha,r,g,b,rx,ry=P[i];dx=xx-x;dy=yy-y;q=ia*dx**2+2*ib*dx*dy+ic*dy**2;a=np.clip(alpha*np.exp(-.5*np.maximum(q,0)),0,.99)
        good=support[i]&(~done)&(alpha>1/255)&(abs(dx)<=rx)&(abs(dy)<=ry)&(q<=40)&(a>=1/255)
        stop=good&(tr*(1-a)<1e-4);done|=stop;good&=~stop
        ww=np.where(good,tr*a,0);allw[i]=ww;tr=np.where(good,tr*(1-a),tr);im+=ww[...,None]*np.array([r,g,b])
    err=np.mean((im-target)**2,-1);tile=np.array([err[y*16:min(h,(y+1)*16),x*16:min(w,(x+1)*16)].mean() for y in range(ty) for x in range(tx)])
    best=np.argsort(-tile,kind='stable')[:max(1,math.ceil(top_fraction*len(tile)))];tw=np.zeros_like(tile);area=np.array([min(16,h-y*16)*min(16,w-x*16) for y in range(ty) for x in range(tx)]);tw[best]=tile[best]/area[best]
    wm=tw.reshape(ty,tx).repeat(16,0).repeat(16,1)[:h,:w]
    return dict(mass=allw.sum((1,2)),mass2=(allw**2).sum((1,2)),error_mass=(allw*wm).sum((1,2)),visibility=(allw>0).sum((1,2)),image=im,trans=tr,tile_error=tw)

def case(name,P,h,w):
    P=np.asarray(P,np.float32);target=np.random.default_rng(18).random((h,w,3),dtype=np.float32)*.6; top=.5
    gpu=torch.as_tensor(P,device=D);gt=torch.as_tensor(target,device=D);m=measure_projected(gpu,gt,top_fraction=top,debug=True)
    native=NativeRaster.apply(gpu,torch.zeros(len(P),device=D,dtype=torch.bool),h,w)
    assert torch.equal(native,m['image']) and torch.equal(m['trans'],m['replay_trans']),name
    keys=m['keys'].cpu().numpy().view(np.uint64);valid=keys[keys!=np.iinfo(np.uint64).max];assert np.all(valid[:-1]<valid[1:]);r=ref64(P.astype(np.float64),target.astype(np.float64),top,valid)
    assert int(m['pairs_per_point'].sum())==m['valid_pairs']
    res={}
    for k in ('mass','error_mass','mass2','visibility','image','trans','tile_error'):
        v=m[k].cpu().numpy();ref=r[k];delta=float(np.max(np.abs(v-ref)));res[k]=delta
        if k=='visibility':assert np.array_equal(v,ref),(name,k,v,ref)
        else:assert np.allclose(v,ref,atol=2e-5,rtol=3e-5),(name,k,delta)
    conservation=abs(float(m['mass'].sum(dtype=torch.float64))-float(m['sum_mass_expected']))
    assert conservation<2e-5*max(1,float(m['sum_mass_expected'])),(name,conservation)
    res.update(conservation=conservation,replay_trans_exact=True,rgb_exact=True,valid_pairs=m['valid_pairs'])
    print(name,json.dumps(res),flush=True);return res

def synthetic():
    def G(x=0,y=0,alpha=.3,depth=1,r=.4,g=.2,b=.1,ia=1,ic=1,rx=3,ry=3):return [x,y,ia,0,ic,depth,alpha,r,g,b,rx,ry]
    return {name:case(name,p,h,w) for name,p,h,w in [
        ('zero',[G(alpha=.001),G(alpha=0)],17,19),
        ('partial_tiles_ties',[G(depth=2,r=.7),G(depth=1,g=.8),G(depth=1,b=.9),G(x=.3,y=-.2,alpha=.4,ia=9,ic=12)],19,35),
        ('occlusion_early_stop',[G(alpha=.98,depth=1,ia=.01,ic=.01),G(alpha=.99,depth=2,ia=.01,ic=.01),G(alpha=.99,depth=3,ia=.01,ic=.01),G(alpha=.5,depth=4),G(alpha=.8,depth=5)],17,19),
        ('multi_chunk',[G(alpha=.0045,depth=1+i*.1,ia=.0002,ic=.0002) for i in range(270)],17,19)]}

def real():
    from stage15_ops import OfficialAligned
    from stage13_paper_train import full_grid
    from types import SimpleNamespace
    st=OfficialAligned(SimpleNamespace(resume=str(ROOT/'outputs/stage15_selected_official_7k_resume6500/resume_state.npz')))
    rig=Rig();c=0;t=150
    while (c,t) in rig.valset:t+=1
    cam,R,fo=rig.c[c],rig.R[c],float(rig.f[c]);ids=st.candidates(cam,R,t/299.,fo,full_grid());p=st.local(ids,st.rows(),())
    target=torch.as_tensor(np.array(rig.images[c][t]),device=D,dtype=torch.float32)/255
    tick=time.perf_counter();m=measure(p,st.levels[ids],cam,R,t/299.,fo,target,debug=True);torch.cuda.synchronize()
    num=float(m['mass'].sum(dtype=torch.float64));den=float(m['sum_mass_expected']);error=abs(num-den)/max(1,den)
    from stage13_native_raster import render
    native,_=render(p,st.levels[ids],cam,R,t/299.,fo)
    assert torch.equal(native,m['image']) and float(m['replay_trans_max_abs'])==0
    assert error<2e-5 and all(bool(torch.isfinite(m[k]).all()) for k in ('mass','mass2','error_mass','radius'))
    assert int(m['pairs_per_point'].sum())==m['valid_pairs']
    assert bool((m['mass2']<=m['mass']+1e-6).all()) and bool((m['visibility']>=0).all())
    assert bool(((m['visibility']>0)==(m['mass']>0)).all())
    r=dict(camera_index=c,frame=t,candidates=len(ids),drawn=int((m['visibility']>0).sum()),reserved_pairs=m['pairs'],valid_pairs=m['valid_pairs'],expected_mass=den,observed_mass=num,relative_conservation=error,positive_residual_points=int((m['error_mass']>0).sum()),raw_l1=float(m['image_loss']),raw_psnr=float(-10*torch.log10((native-target).square().mean())),seconds=time.perf_counter()-tick,replay_trans_exact=True,rgb_exact=True)
    print('REAL',json.dumps(r),flush=True);return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--real',action='store_true');args=a.parse_args()
    result={'synthetic':synthetic()}
    if args.real:result['real']=real()
    path=ROOT/'outputs/stage18_contribution_gate.json';path.write_text(json.dumps(result,indent=2));print('PASS',path,flush=True)
