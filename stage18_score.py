"""Stage18 train-only observation scoring and coverage-safe budget plans.
References: Fast4DGS (arXiv:2612.21437 Eq18–22), Prog4DGS (2612.33815 Eq10–12),
FORA (2612.41130 §3.3), Compact Unified (2612.40687 §3.5). Independent maths.
"""
import json,math,time,argparse
from pathlib import Path
import numpy as np,torch
from scipy.spatial import cKDTree
from stage4_train import ROOT,Rig,D,H,W,KEYS,BANDS,atomic_npz,cov_factor
from stage15_ops import OfficialAligned
from stage13_native_raster import NativeRaster,project
from stage13_paper_train import full_grid,obs,gain_value
from stage15_loss import fast_loss
from stage14_full_train import UploadRing
BASE=ROOT/'outputs/stage15_selected_official_7k_resume6500';OUT=ROOT/'outputs/stage18_score'
N0=795611
def base_state():
    st=OfficialAligned(argparse.Namespace(resume=str(BASE/'resume_state.npz')))
    assert st.N==N0 and st.start==7000
    st.time_score=torch.as_tensor(np.load(BASE/'time_score_local.npz',allow_pickle=False)['time_score'],device=D)
    return st
def rig_sets(rig):
    rig.val=rig.val+rig.probe_val;val=set(rig.valset)
    rng=np.random.default_rng(18001);score=[]
    for c in range(20):
        for k in range(3):
            bin=(3*c+k)%8
            while True:
                t=int(rng.integers((bin*300)//8,((bin+1)*300)//8))
                if (c,t) not in val and (c,t) not in score:break
            score.append((c,t))
    for c in (1,6,11,16):
        while True:
            t=int(rng.integers(0,300))
            if (c,t) not in val and (c,t) not in score:break
        score.append((c,t))
    audit=[]
    for b in range(8):
        for k in range(2):
            while True:
                c=int(rng.integers(20));t=int(rng.integers((b*300)//8,((b+1)*300)//8))
                if (c,t) not in val and (c,t) not in score and (c,t) not in audit:break
            audit.append((c,t))
    assert len(score)==64 and len(audit)==16 and len(set(score+audit))==80 and not set(score+audit)&val
    rig.valset|=set(score+audit)
    return score,audit
def get_gain():
    return gain_value(torch.as_tensor(np.load(BASE/'gain_local.npz',allow_pickle=False)['gain'],device=D)).detach()
def image(st,rig,c,t,ring,keys=KEYS):
    tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),full_grid());assert len(ids)>0
    p=st.local(ids,st.rows(),keys);lv=st.levels[ids];proj=project(p,lv,rig.c[c],rig.R[c],tm,float(rig.f[c]))
    drawn=torch.zeros(len(proj),device=D,dtype=torch.bool);im=NativeRaster.apply(proj,drawn,H,W)
    return ids,p,im,ring.target(rig,c,t),drawn,proj
def score_gpu():
    from stage18_contribution import measure
    OUT.mkdir(exist_ok=False);torch.set_num_threads(4);assert torch.version.hip and torch.cuda.is_available()
    st=base_state();rig=Rig();scores,audit=rig_sets(rig);gain=get_gain();ring=UploadRing();tick=time.perf_counter()
    names=('mass','error_mass','mass2','visibility','radius','pairs','gmu','gt','gscreen','alpha')
    acc={k:torch.zeros(st.N,device=D) for k in names};seen=torch.zeros(st.N,device=D);bits=torch.zeros(st.N,device=D,dtype=torch.int64)
    hist=[]
    for ix,(c,t) in enumerate(scores):
        ids,p,im,tar,draw,proj=image(st,rig,c,t,ring,('mu','mt'))
        loss=fast_loss(im*gain[c].exp(),tar);gmu,gt,gs=torch.autograd.grad(loss,[p['mu'],p['mt'],proj])
        # Metric raw target normalized by existing exposure; exact compositing weights,
        # spatial/temporal gradient from gain-adjusted training photometric loss.
        with torch.no_grad():
            m=measure({k:v.detach() for k,v in p.items()},st.levels[ids],rig.c[c],rig.R[c],t/299.,float(rig.f[c]),tar/gain[c].exp())
            used=m['visibility']>0;seen[ids]+=used.float();bits[ids]|=used.long()*(1<<(t*8//300))
            values={'mass':m['mass']/(H*W),'error_mass':m['error_mass'],'mass2':m['mass2']/(H*W),'visibility':m['visibility'].float(),'radius':m['radius']*used,'pairs':m['pairs_per_point'].float(),'gmu':gmu.norm(dim=1)*used,'gt':gt.abs().flatten()*used,'gscreen':gs[:,:2].norm(dim=1)*used,'alpha':st.p['opacity'][ids].sigmoid().flatten()*(-.5*((t/299.-st.p['mt'][ids])/st.p['lt'][ids].exp()).square()).exp().flatten()*used}
            for k,v in values.items():acc[k][ids]+=v.detach().float()
        hist.append({'camera_index':c,'frame':t,'active':len(ids),'pairs':int(m['valid_pairs']),'reserved_pairs':int(m['pairs']),'loss':float(loss.detach())})
        if (ix+1)%8==0:print('SCORE',ix+1,'elapsed',round(time.perf_counter()-tick,2),flush=True)
        del ids,p,im,tar,draw,proj,m,gmu,gt,gs,loss,values
    arrays={k:v.cpu().numpy() for k,v in acc.items()};arrays['seen']=seen.cpu().numpy();arrays['bits']=bits.cpu().numpy()
    atomic_npz(OUT/'metrics.npz',**arrays)
    (OUT/'score_report.json').write_text(json.dumps({'observations':hist,'audit':audit,'seconds':time.perf_counter()-tick,'count':len(scores),'heldout_not_read':True,'pairs_median':float(np.median([x['pairs'] for x in hist])),'pairs_p95':float(np.percentile([x['pairs'] for x in hist],95)),'active_median':float(np.median([x['active'] for x in hist])),'active_p95':float(np.percentile([x['active'] for x in hist],95))},indent=2))
def rank_norm(x,group):
    q=np.zeros_like(x,dtype=np.float64)
    for g in (False,True):
        ix=np.flatnonzero(group==g);v=np.maximum(x[ix],0);s=np.percentile(v,95) if len(v) else 1;q[ix]=np.minimum(v/max(s,1e-20),8)
    return q
def plans_cpu():
    with np.load(BASE/'final_4dgs.npz',allow_pickle=False) as z:
        P=z['mu'].astype(np.float64);t=z['mt'].flatten().astype(np.float64);sig=np.exp(z['lt'].flatten().astype(np.float64));vel=z['vel'].astype(np.float64);scale=np.exp(z['ls']).max(1).astype(np.float64);alpha=1/(1+np.exp(-z['opacity'].flatten()));dc=.5+.282094791773878*z['coefficients'][z['offsets'][:-1]]
    m=dict(np.load(OUT/'metrics.npz',allow_pickle=False));seen=m['seen'];bits=m['bits'];freq=seen/64
    # Pseudo-static classification: broad temporal support and small trajectory displacement.
    dynamic=(sig<.06)|(np.linalg.norm(vel,axis=1)*sig*2.45>.02)
    radius=m['radius']/np.maximum(seen,1);avga=m['alpha']/np.maximum(seen,1)
    gm=rank_norm(m['gmu'],dynamic);gt=rank_norm(m['gt'],dynamic);gs=rank_norm(m['gscreen'],dynamic)
    grad=np.where(dynamic,gt+gm,gs)
    prog=grad*np.sqrt(freq+1e-6)*np.sqrt(radius+1e-6)*np.sqrt(avga+1e-6)
    pn=rank_norm(prog,dynamic);mass=rank_norm(m['mass'],dynamic);err=rank_norm(m['error_mass'],dynamic)
    pair=m['pairs'];pairnorm=rank_norm(pair,dynamic)
    utility=(.45*mass+.35*err+.20*pn)/(1+.3*np.sqrt(pairnorm))
    # Guard temporal support: never delete unseen, unique bins, sub-2-frame support,
    # rare bins and rare classes. Preserve per-bin count cap and protected counterpart.
    bc=np.array([np.count_nonzero(bits&(1<<i)) for i in range(8)]);rare=bc<np.median(bc)*.90
    rb=sum((1<<i) for i in range(8) if rare[i]);protected_rare=(bits&rb)!=0
    observed=(seen>=2)&(sig>=2/299)&(~protected_rare)
    # Independent coverage key: 4D voxel + class. One donor per key and retain superior
    # neighbor whose support covers donor's observed temporal bins.
    vox=np.column_stack((np.floor(P/.012).astype(np.int32),np.floor(t*30).astype(np.int32),dynamic.astype(np.int32)))
    key=[tuple(x) for x in vox]
    tree=cKDTree(np.column_stack((P,t*.50)))
    def donor_list(which,n):
        score=utility if which=='contribution' else alpha.astype(np.float64)
        order=np.argsort(score,kind='stable')
        order=order[observed[order]];order=order[:min(len(order),max(100000,n*20))]
        _,neighbors=tree.query(np.column_stack((P[order],t[order]*.5)),k=20,workers=8)
        deleted=np.zeros(N0,bool);locked=np.zeros(N0,bool);used=set();donors=[];counter=[]
        for i,row in zip(order,neighbors):
            if len(donors)>=n:break
            if locked[i] or key[i] in used:continue
            j=row[(row!=i)&(~deleted[row])]
            if not len(j):continue
            dt=t[i]-t[j];dist=np.linalg.norm(P[j]+vel[j]*dt[:,None]-P[i],axis=1)
            ok=(dynamic[j]==dynamic[i])&(np.abs(dt)+1.1*sig[i]<=2.45*sig[j])&(dist<np.maximum(.008,scale[i]+scale[j]))&((bits[j]&bits[i])==bits[i])&(m['mass'][j]>=m['mass'][i])&(alpha[j]>=.10)&(np.linalg.norm(dc[j]-dc[i],axis=1)<.45)
            if not np.any(ok):continue
            jj=j[ok][np.argmax(m['mass'][j[ok]])]
            deleted[i]=True;locked[jj]=True;used.add(key[i]);donors.append(i);counter.append(jj)
        donor=np.asarray(donors,np.int64);counter=np.asarray(counter,np.int64)
        assert len(donor)==len(np.unique(donor)) and not np.intersect1d(donor,counter).size
        return donor,counter
    maxn=int(.02*N0);d,c=donor_list('contribution',maxn);do,co=donor_list('opacity',int(.0075*N0))
    def recipients(rank,n,donors):
        order=np.argsort(-rank,kind='stable');no=set(donors.tolist());used=set();picked=[]
        for i in order:
            if len(picked)>=n:break
            if i in no or seen[i]<2 or alpha[i]<.14 or key[i] in used or rank[i]<=0:continue
            used.add(key[i]);picked.append(i)
        return np.asarray(picked,np.int64)
    k=min(int(.0075*N0),len(d),len(do));ko=k;d1=d[:min(int(.01*N0),len(d))]
    # High error contribution times projected gradient; rare, fast temporal signals
    # may receive extra rank, but donor must retain local coverage.
    rscore=err*np.sqrt(rank_norm(m['gscreen'],dynamic)+.1)*np.sqrt(pn+.1)/(1+.1*pairnorm)
    rec=recipients(rscore,k,d[:k]);rco=recipients(gs,ko,do[:ko]);k=min(k,len(rec),len(rco));ko=k
    plans={'prune1_donor':d1,'prune1_counter':c[:len(d1)],'prune2_donor':d,'prune2_counter':c,'neutral_donor':d[:k],'neutral_counter':c[:k],'neutral_recipient':rec[:k],'opacity_donor':do[:ko],'opacity_counter':co[:ko],'opacity_recipient':rco[:ko]}
    atomic_npz(OUT/'plans.npz',**plans)
    report={'point_count':N0,'dynamic_proxy_count':int(dynamic.sum()),'rare_bins':np.flatnonzero(rare).tolist(),'bin_visibility_counts':bc.tolist(),'seen_zero':int((seen==0).sum()),'protected_rare_count':int(protected_rare.sum()),'eligible_donor':int(observed.sum()),'requested_prune1':int(.01*N0),'requested_prune2':maxn,'plans':{k:len(v) for k,v in plans.items()},'median_mass_donor':float(np.median(m['mass'][d])) if len(d) else None,'median_mass_all':float(np.median(m['mass'])),'median_mass_eligible':float(np.median(m['mass'][observed])),'confidence':'heuristic coverage candidates; independent rendering audit still required'}
    (OUT/'plan_report.json').write_text(json.dumps(report,indent=2));print('PLAN',report,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['score','plan'],required=True);a=p.parse_args();score_gpu() if a.mode=='score' else plans_cpu()
