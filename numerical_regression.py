"""Independent numerical regression: all 6 prefix levels and both temporal gates."""
import json,math
from reconstruct import *
from benchmark_rdna import HIP
def gate_case(j,multiview=True):
    device=torch.device('cuda')
    init=(np.array([[.0,0,0]],np.float32),np.array([[.5]],np.float32),np.array([[.5,.5,.5]],np.float32))
    m=Model(init,device);g=Model(init,device)
    with torch.no_grad():
        m.levels.fill_(j-1);g.levels.fill_(j)
        m.lt.fill_(math.log(.75));g.lt.copy_(m.lt)
        g.beta[0,BANDS[j-1],0]=.3;g.beta[0,BANDS[j-1],1]=-.22
    grid=torch.tensor(pixel_grid(24),device=device);obs=[]
    for i in range(12):
        C,R=camera(i*2*math.pi/12 if multiview else .4);C=torch.tensor(C,device=device);R=torch.tensor(R,device=device);t=torch.tensor(i/13,device=device)
        with torch.no_grad(): y=g.render(C,R,t,grid,2.45)
        obs.append((C,R,t,y))
    gs=[];eligible=torch.ones(1,dtype=torch.bool,device=device)
    for C,R,t,y in obs[:8]:
        d=torch.zeros((1,BANDS[j]-BANDS[j-1],3),device=device,requires_grad=True)
        a=m.render(C,R,t,grid,2.45);p=m.render(C,R,t,grid,2.45,probe=d,j=j,eligible=eligible)
        assert torch.equal(a,p)
        gs.append(torch.autograd.grad(loss(p,y),d)[0])
    G=torch.stack(gs);summed=G.sum(0);ener=G.square().sum((2,3));rho=((summed.square().sum((1,2))-ener.sum(0))/(7*ener.sum(0))).clamp(-1,1)
    prop=-.05*rho.clamp_min(0).sqrt()[:,None,None]*summed/summed.square().sum((1,2)).sqrt()[:,None,None]
    def pair(items):
        with torch.no_grad():
            a=[];b=[]
            for C,R,t,y in items:
                a.append(float(loss(m.render(C,R,t,grid,2.45),y)))
                b.append(float(loss(m.render(C,R,t,grid,2.45,probe=prop,j=j,eligible=eligible),y)))
        return float(np.mean(a)),float(np.mean(b))
    r=pair(obs[8:10]);v=pair(obs[10:]);accepted=r[1]<r[0]*(1-1e-4) and v[1]<v[0]*(1-1e-4)
    return {'band':j,'rho':float(rho[0]),'check':r,'audit':v,'accepted':accepted}
@torch.no_grad()
def all_levels():
    rng=np.random.default_rng(55);device='cuda';n=48
    init=(rng.uniform(-.3,.3,(n,3)).astype('f'),rng.uniform(0,1,(n,1)).astype('f'),rng.uniform(.2,.8,(n,3)).astype('f'))
    m=Model(init,device);m.levels.copy_(torch.arange(n,device=device)%6)
    m.beta[:,1:]=torch.randn_like(m.beta[:,1:])*.015
    h=HIP(m,64,'rdna_inference_v3.dll');grid=torch.tensor(pixel_grid(64),device=device)
    errors=[]
    for i in range(12):
        C,R=camera(i*2*math.pi/12);C=torch.tensor(C,device=device);R=torch.tensor(R,device=device);t=i/11
        a=m.render(C,R,t,grid,2.45);b=h.render(C,R,t,16,1)
        errors.append(float((a-b).abs().max()))
    assert max(errors)<.5/255
    return {'levels':m.levels.bincount().tolist(),'max_error':max(errors)}
if __name__=='__main__':
    result={'all_levels_HIP':all_levels(),'temporal_gates':[gate_case(4),gate_case(5,False)],'rejection_case':gate_case(5,True)}
    print(json.dumps(result),flush=True)
    assert all(q['accepted'] for q in result['temporal_gates']);assert not result['rejection_case']['accepted']
    (ROOT/'outputs'/'numerical_regression.json').write_text(json.dumps(result,indent=2))
