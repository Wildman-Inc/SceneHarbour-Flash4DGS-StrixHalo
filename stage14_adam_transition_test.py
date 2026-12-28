"""Synthetic Stage14 optimizer/topology/checkpoint regression; no dataset or weights required."""
import copy,json,tempfile,types
from pathlib import Path
import numpy as np
import torch
from stage4_train import KEYS,State,D,atomic_npz
from stage13_paper_train import Fresh
from stage14_adam import fused_update

GROUPS=('p','m1','m2','counter')
LIMITS={'p':3e-6,'m1':3e-8,'m2':3e-8,'counter':0.}
lr={k:.001 for k in KEYS}

def make():
    torch.manual_seed(141414)
    st=Fresh.__new__(Fresh);st.N=8;st.args=types.SimpleNamespace(resume='');st.start=0
    st.static=torch.tensor([False,False,True,False,False,False,False,False],device=D)
    st.levels=torch.tensor([0,1,1,0,1,0,0,1],device=D)
    st.p={k:torch.randn((st.N,1 if k in ('mt','lt','opacity') else 3),device=D)*.01 for k in KEYS if k!='beta'}
    st.p['beta']=torch.randn((st.N,48,3),device=D)*.01
    st.p['ls']-=3;st.p['lt']-=3;st.p['mt']+=.5
    st.p['ls'][1]=torch.tensor([-2.8,-3.4,-4.0],device=D)
    st.m1={k:torch.rand_like(v)*.001 for k,v in st.p.items()}
    st.m2={k:torch.rand_like(v)*.00001 for k,v in st.p.items()}
    st.counter={k:torch.arange(10,18,device=D,dtype=torch.int32) for k in KEYS}
    st.curves=[];st.best={'step':0,'psnr':0};st.events=[];st.init_scores()
    return st

def records(st,ids,rows,seed):
    rng=np.random.default_rng(seed);ret=[]
    for ii in ids:
        idx=torch.tensor(ii,device=D)
        gg={}
        for k,p in st.p.items():
            shape=(len(ii),rows,3) if k=='beta' else (len(ii),)+tuple(p.shape[1:])
            # exercise aggregate gradient clipping plus repeated visibility IDs
            gg[k]=torch.tensor(rng.standard_normal(shape).astype(np.float32)*.02,device=D)
        ret.append((idx,gg))
    return ret

def compare(a,b,exact=False):
    assert a.N==b.N and torch.equal(a.levels,b.levels) and torch.equal(a.static,b.static)
    err={g:max(float((getattr(a,g)[k]-getattr(b,g)[k]).abs().max()) for k in KEYS) for g in GROUPS}
    for g,v in err.items():assert v <= (0 if exact else LIMITS[g]),(g,v)
    return err

def equals_rows(a,b,aids,bids):
    for group in GROUPS:
        for k in KEYS: assert torch.equal(getattr(a,group)[k][aids],getattr(b,group)[k][bids]),(group,k)

def transition(st):
    # select explicit parent ID=1 using actual production split implementation
    before=copy.deepcopy(st)
    st.gradscore[1]=100;st.gradcnt[1]=3;st.time_score[1]=1
    assert st.split_joint(1)==1 and st.N==9
    ids=torch.tensor([1,8],device=D)
    for group in ('m1','m2','counter'):
        for k in KEYS: assert torch.count_nonzero(getattr(st,group)[k][ids]).item()==0,(group,k)
    assert torch.equal(st.p['beta'][1],before.p['beta'][1]) and torch.equal(st.p['beta'][8],before.p['beta'][1])
    nonparent=torch.tensor([0,2,3,4,5,6,7],device=D)
    equals_rows(st,before,nonparent,nonparent)
    assert int(st.levels[-1])==int(before.levels[1])
    before_mask=copy.deepcopy(st)
    keep=torch.ones(9,device=D,dtype=torch.bool);keep[0]=False
    st.mask(keep)
    remap=torch.arange(1,9,device=D);new=torch.arange(8,device=D)
    equals_rows(st,before_mask,new,remap)
    assert torch.equal(st.levels,before_mask.levels[remap]) and torch.equal(st.static,before_mask.static[remap])
    st.levels[0]=2;st.levels[-1]=2
    return [1,2,3,4,5,6,7,8]

def gain_update(gain,opt,grad,step):
    opt.param_groups[0]['lr']=.001*(.1**(step/7000));gain.grad=grad.clone();opt.step()
    with torch.no_grad():gain.sub_(gain.mean(0,keepdim=True));gain.clamp_(-.25,.25);gain.sub_(gain.mean(0,keepdim=True))

def main():
    ref=make();native=copy.deepcopy(ref);orig=copy.deepcopy(ref)
    first=records(ref,[[0,1,2,3],[1,3,4]],4,14)
    State.update(ref,first,4,lr,1,KEYS);fused_update(native,first,4,lr,1,KEYS)
    pre=compare(ref,native)
    # completely invisible IDs 5,6,7 remain untouched (including counter)
    invisible=torch.tensor([5,6,7],device=D)
    equals_rows(native,orig,invisible,invisible);equals_rows(ref,orig,invisible,invisible)
    # Higher SH rows beyond active prefix remain exactly untouched.
    for g in ('p','m1','m2'):
        assert torch.equal(getattr(native,g)['beta'][:,4:],getattr(orig,g)['beta'][:,4:])
    rmap=transition(ref);nmap=transition(native);assert rmap==nmap
    after=compare(ref,native)
    gain=torch.zeros((20,3),device=D,requires_grad=True);gopt=torch.optim.Adam([gain],lr=.001)
    gen=np.random.default_rng(55)
    for i in range(1,4):gain_update(gain,gopt,torch.tensor(gen.standard_normal((20,3)).astype('f'),device=D),i)
    native.gradscore=torch.arange(native.N,device=D,dtype=torch.float32)*.25
    native.gradcnt=native.gradscore+2;native.time_score=native.gradscore+1
    with tempfile.TemporaryDirectory() as td:
        path=Path(td);checkpoint=path/'resume_state.npz'
        native.save_resume(checkpoint,3);atomic_npz(path/'time_score_local.npz',time_score=native.time_score.cpu().numpy())
        atomic_npz(path/'gain_local.npz',gain=gain.detach().cpu().numpy())
        gs=gopt.state[gain];atomic_npz(path/'gain_adam.npz',step=gs['step'].cpu().numpy(),exp_avg=gs['exp_avg'].cpu().numpy(),exp_avg_sq=gs['exp_avg_sq'].cpu().numpy())
        resumed=Fresh(types.SimpleNamespace(resume=str(checkpoint)))
        resumed.time_score=torch.as_tensor(np.load(path/'time_score_local.npz',allow_pickle=False)['time_score'],device=D)
        assert resumed.start==3
        before_reload=compare(native,resumed,True)
        for k in ('gradscore','gradcnt','time_score'): assert torch.equal(getattr(native,k),getattr(resumed,k))
        gr=torch.tensor(np.load(path/'gain_local.npz',allow_pickle=False)['gain'],device=D,requires_grad=True);go=torch.optim.Adam([gr],lr=.001)
        with np.load(path/'gain_adam.npz',allow_pickle=False) as z:go.state[gr]={'step':torch.tensor(float(z['step'])),'exp_avg':torch.as_tensor(z['exp_avg'],device=D),'exp_avg_sq':torch.as_tensor(z['exp_avg_sq'],device=D)}
        assert int(go.state[gr]['step'])==3
        gg=torch.tensor(gen.standard_normal((20,3)).astype('f'),device=D)
        gain_update(gain,gopt,gg,4);gain_update(gr,go,gg,4)
        ge={k:float((gopt.state[gain][k]-go.state[gr][k]).abs().max()) for k in ('step','exp_avg','exp_avg_sq')}
        ge['gain']=float((gain-gr).detach().abs().max());assert max(ge.values())==0
        second=records(native,[[0,2,3,7],[1,4,7]],9,15)
        State.update(ref,second,9,lr,4,KEYS);fused_update(native,second,9,lr,4,KEYS);fused_update(resumed,second,9,lr,4,KEYS)
        post=compare(ref,native);resume=compare(native,resumed,True)
        assert int(native.counter['beta'][0])==1 and int(native.counter['beta'][-1])==1
        assert torch.count_nonzero(native.m1['beta'][-1,:9])>0
        assert torch.count_nonzero(native.m1['beta'][-1,9:])==0 and torch.count_nonzero(native.m2['beta'][-1,9:])==0
        assert resumed.N==8
    return {'status':'passed','tolerances':LIMITS,'first_update':pre,'post_topology':after,'checkpoint_reload':before_reload,'post_update_reference':post,'post_update_resume':resume,'gain_update_resume':ge,'parent_and_child_moments_reset':True,'inactive_rows_and_sh_suffix_preserved':True,'prune_remap_verified':True,'remap_original_ids_with_child_8':rmap,'next_update_parent_child_counter':1,'initial_points':8,'after_split':9,'after_prune':8}

if __name__=='__main__':print(json.dumps(main(),indent=2))
