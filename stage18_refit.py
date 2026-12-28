"""Stage18 budget-preserving surgery and low-rate matched train-only refit."""
import argparse,time,math,json,os
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from stage4_train import ROOT,Rig,D,H,W,KEYS,BANDS,cov_factor,atomic_npz
import stage4_train as s,stage13_paper_train as prior
from stage15_ops import adam_dll,ptr,chk
from stage15_loss import fast_loss
from stage14_full_train import UploadRing
from stage15_official_train import atomic_json
from stage13_paper_train import obs,validate13,gain_value
from stage18_score import base_state,rig_sets,get_gain,image,BASE,OUT,N0
from stage9_compact import native,row_for
from official_cps_exact import Indexed
def render_eval(st,rig,c,t,ring):
    _,_,im,tar,_,_=image(st,rig,c,t,ring,());return im,tar
@torch.no_grad()
def audit_removal(st,rig,ring,audit,donors):
    # Empirical FORA-inspired veto: source views independent of ranking and train validation.
    if not len(donors):return {'pass':True,'mean_delta':0.,'max_tile_delta':0.,'observations':len(audit)}
    before=[]
    for c,t in audit:
        im,tar=render_eval(st,rig,c,t,ring);before.append((im.clamp(0,1)-tar).abs().mean(-1).cpu())
    ids=torch.as_tensor(donors,device=D,dtype=torch.long);old=st.p['opacity'][ids].clone();st.p['opacity'][ids]=-16.
    try:
        ds=[];mx=[]
        for (c,t),b in zip(audit,before):
            im,tar=render_eval(st,rig,c,t,ring);delta=(im.clamp(0,1)-tar).abs().mean(-1)-b.to(D)
            ds.append(float(delta.mean()))
            tile=F.avg_pool2d(delta[None,None],16,16,ceil_mode=True,count_include_pad=False)
            mx.append(float(tile.max()))
    finally:st.p['opacity'][ids]=old
    mean=float(np.mean(ds));maximum=float(max(mx))
    # Eq-informed strict average and local 16x16 tile test; actual FORA uses per-3x3
    # neighborhood veto, adapted here to GPU tile granularity; do not silently bypass.
    return {'pass':mean<=5e-5 and maximum<=.005,'mean_delta':mean,'max_tile_delta':maximum,'observations':len(audit),'worst_observation_mean':max(ds),'thresholds':[5e-5,.005]}
@torch.no_grad()
def surgery(st,donors,parents):
    n=st.N;donors=torch.as_tensor(donors,device=D,dtype=torch.long);parents=torch.as_tensor(parents,device=D,dtype=torch.long)
    assert len(parents)<=len(donors) and not bool(torch.isin(parents,donors).any())
    child={k:st.p[k][parents].clone() for k in KEYS};child_static=st.static[parents].clone();child_levels=st.levels[parents].clone()
    if len(parents):
        # Compact local split preserves approximate compositing alpha. Larger support
        # gets two narrower children; small support gets a modest clone separation.
        L=cov_factor({k:v[parents] for k,v in st.p.items()});cols=L.norm(dim=1);idx=cols.argmax(1);axis=L[torch.arange(len(parents),device=D),:,idx]
        large=cols.amax(1)>.00925
        delta=axis*torch.where(large,.35,.18)[:,None]
        st.p['mu'][parents]-=delta;child['mu']+=delta
        shrink=torch.where(large,1.30,1.0)
        st.p['ls'][parents]-=shrink.log()[:,None];child['ls']-=shrink.log()[:,None]
        st.p['off'][parents]/=shrink[:,None];child['off']/=shrink[:,None]
        # For temporal-sensitive points (short sigma): preserve the marginal center
        # and add symmetric sub-frame temporal diversity without widening total support.
        sig=st.p['lt'][parents].exp();time_split=(sig[:,0]>=3/299)&(sig[:,0]<.025)&large
        dt=.25*sig*time_split[:,None];st.p['mt'][parents]-=dt;child['mt']+=dt
        st.p['mu'][parents]-=st.p['vel'][parents]*dt;child['mu']+=child['vel']*dt
        tscale=torch.where(time_split,1.15,1.0)
        st.p['lt'][parents]-=tscale.log()[:,None];child['lt']-=tscale.log()[:,None]
        alpha=st.p['opacity'][parents].sigmoid();halfa=1-(1-alpha).clamp_min(1e-6).sqrt();logit=torch.logit(halfa.clamp(1e-6,1-1e-6))
        st.p['opacity'][parents]=logit;child['opacity']=logit.clone()
        # Parent parameters that changed do not keep stale optimizer moments.
        for k in ('mu','mt','ls','off','lt','opacity'):
            st.m1[k][parents]=0;st.m2[k][parents]=0;st.counter[k][parents]=0
    keep=torch.ones(n,device=D,dtype=torch.bool);keep[donors]=False;st.mask(keep)
    if len(parents):
        for k in KEYS:
            st.p[k]=torch.cat((st.p[k],child[k]),0);st.m1[k]=torch.cat((st.m1[k],torch.zeros_like(child[k])),0);st.m2[k]=torch.cat((st.m2[k],torch.zeros_like(child[k])),0);st.counter[k]=torch.cat((st.counter[k],torch.zeros(len(parents),device=D,dtype=torch.int32)),0)
            assert not bool(st.m1[k][-len(parents):].any()) and not bool(st.m2[k][-len(parents):].any())
        st.static=torch.cat((st.static,child_static));st.levels=torch.cat((st.levels,child_levels));st.N=len(st.levels);st.init_scores()
    assert st.N==n-len(donors)+len(parents)<=N0
    return {'removed':len(donors),'new':len(parents),'points':st.N,'newborn_adam_zero_verified':True}
@torch.no_grad()
def update(st,recs,rows,step,rest_step):
    # Stage15 dense global Adam, reduced rates on all groups, exact frozen topology.
    lr={'mu':.000003,'mt':.000004,'vel':.00010,'ls':.00050,'off':.00010,'lt':.00050,'opacity':.00250,'beta':.00025}
    ids=torch.cat([r[0] for r in recs]);stream=torch.cuda.current_stream().cuda_stream
    for k in KEYS:
        a=torch.cat([r[1][k] for r in recs]);g=torch.zeros((st.N,)+tuple(a.shape[1:]),device=D);g.index_add_(0,ids,a);assert torch.isfinite(g).all(),k
        p=st.p[k];chk(adam_dll().stage15_dense_adam(ptr(p),ptr(st.m1[k]),ptr(st.m2[k]),ptr(st.counter[k]),ptr(g),ptr(st.levels),ptr(st.p['ls']),ptr(st.p['lt']),st.N,g[0].numel(),p[0].numel(),KEYS.index(k),step,rest_step,lr[k],.000025,stream))
@torch.no_grad()
def speed(model,rig):
    with np.load(model,allow_pickle=False) as z:data=dict(z)
    G,C,O=native(data);r=Indexed(G,C,O,row_for(rig),bins=128,mode=-1)
    indices=np.linspace(0,299,96,dtype=np.int32);elapsed=[];pairs=[];active=[]
    for t in indices[:12]:r.render(t/299.);torch.cuda.synchronize()
    for repeat in range(2):
        for t in indices:
            torch.cuda.synchronize();tt=time.perf_counter();r.render(t/299.);torch.cuda.synchronize()
            elapsed.append(time.perf_counter()-tt);pairs.append(r.pairs);active.append(r.n)
    return {'train_camera_index':0,'frames':len(elapsed),'sync_fps':1/float(np.mean(elapsed)),'p95_ms':float(np.percentile(elapsed,95)*1000),'median_pairs':float(np.median(pairs)),'p95_pairs':float(np.percentile(pairs,95)),'median_active':float(np.median(active)),'p95_active':float(np.percentile(active,95))}
@torch.no_grad()
def val_bins(st,rig,ring,gain):
    vals=[];ga=[];bins=[[] for _ in range(8)]
    for c,t in rig.val:
        im,tar=render_eval(st,rig,c,t,ring);q=-10*math.log10(max(float((im.clamp(0,1)-tar).square().mean()),1e-12))
        vals.append(q);bins[t*8//300].append(q);ga.append(-10*math.log10(max(float(((im*gain[c].exp()).clamp(0,1)-tar).square().mean()),1e-12)))
    return {'raw':float(np.mean(vals)),'gain':float(np.mean(ga)),'time_bin_psnr':[float(np.mean(x)) if x else None for x in bins],'time_bin_counts':[len(x) for x in bins]}
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--arm',choices=['baseline','control','prune1','prune2','neutral','opacity'],required=True);p.add_argument('--steps',type=int,default=250);p.add_argument('--distill',type=float,default=0.);p.add_argument('--filtered',action='store_true');a=p.parse_args()
    assert a.name.startswith('stage18_') and Path(a.name).name==a.name and 0<=a.steps<=500 and a.distill in (0.,.2)
    torch.set_num_threads(4);torch.manual_seed(18018);assert torch.version.hip and torch.cuda.is_available()
    out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False);st=base_state();rig=Rig();scores,audit=rig_sets(rig);gain=get_gain();ring=UploadRing()
    result={'status':'running','arm':a.arm,'steps':a.steps,'distill':a.distill,'observations_excluded_from_refit':len(scores)+len(audit),'holdout_not_read':True,'base':val_bins(st,rig,ring,gain),'curves':[]}
    if a.arm=='baseline':
        result.update(status='finished',completed_steps=0,points=N0,final=result['base'],speed=speed(BASE/'final_4dgs.npz',rig));atomic_json(out/'summary.json',result);print('BASELINE',result,flush=True);return
    donor=np.empty(0,np.int64);recipient=np.empty(0,np.int64)
    if a.arm!='control':
        with np.load(OUT/('plans_safe.npz' if a.filtered else 'plans.npz'),allow_pickle=False) as q:
            donor=q[a.arm+'_donor'];recipient=q[a.arm+'_recipient'] if a.arm in ('neutral','opacity') else recipient
        if not len(donor):
            result.update(status='rejected_no_safe_donors');atomic_json(out/'summary.json',result);return
        result['donor_veto']=audit_removal(st,rig,ring,audit,donor)
        if not result['donor_veto']['pass']:
            result.update(status='rejected_donor_veto',requested_donors=len(donor));atomic_json(out/'summary.json',result);print('DONOR_VETO',result,flush=True);return
    result['surgery']=surgery(st,donor,recipient);result['post_surgery']=val_bins(st,rig,ring,gain);atomic_json(out/'summary.json',result)
    teacher=base_state() if a.distill else None;tick=time.perf_counter();dur=[];rest0=json.loads((BASE/'checkpoint_summary.json').read_text())['rest_step']
    for j in range(1,a.steps+1):
        tt=time.perf_counter();rows=st.rows();recs=[];rng=np.random.default_rng(181337+j*31)
        for c,t in obs(rig,rng,4):
            ids,p,im,tar,draw,proj=image(st,rig,c,t,ring,KEYS)
            loss=fast_loss(im*gain[c].exp(),tar)
            if teacher is not None:
                with torch.no_grad():ti,ttarget=render_eval(teacher,rig,c,t,ring)
                loss=(1-a.distill)*loss+a.distill*fast_loss(im,ti)
            gr=torch.autograd.grad(loss/4,[p[k] for k in KEYS],allow_unused=True)
            recs.append((ids,{k:g.detach() if g is not None else torch.zeros_like(p[k]) for k,g in zip(KEYS,gr)}))
        update(st,recs,rows,6999+j,rest0+j);del recs,ids,p,im,tar,draw,proj,gr,loss
        torch.cuda.synchronize();dur.append(time.perf_counter()-tt)
        if j%25==0 or j==a.steps:
            result['progress']={'step':j,'points':st.N,'seconds':time.perf_counter()-tick,'median_step_seconds':float(np.median(dur[-20:]))};atomic_json(out/'summary.json',result);print('STEP',result['progress'],flush=True)
        if j%250==0 or j==a.steps:
            q=val_bins(st,rig,ring,gain);q['step']=j;result['curves'].append(q);print('VAL',q,flush=True)
    assert st.N<=N0;st.save_model(out/'final_4dgs.npz');result.update(status='finished',completed_steps=a.steps,points=st.N,final=result['curves'][-1],elapsed_seconds=time.perf_counter()-tick,speed=speed(out/'final_4dgs.npz',rig));atomic_json(out/'summary.json',result);print('COMPLETE',result,flush=True)
if __name__=='__main__':main()
