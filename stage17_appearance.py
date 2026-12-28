"""Stage17 bounded fixed-geometry appearance refit.
Clone final Stage15 checkpoint/Adam; NEVER change geometry, opacity, topology, or SH prefix.
Train-only reserved validation, no cam00 access.
"""
import argparse,time,math,json,os
from pathlib import Path
import numpy as np,torch
from stage4_train import ROOT,Rig,D,H,W,KEYS,BANDS,atomic_npz
import stage4_train as s,stage13_paper_train as prior
from stage13_native_raster import NativeRaster,project
from stage14_full_train import UploadRing
from stage15_loss import fast_loss
from stage15_ops import OfficialAligned,adam_dll,ptr,chk
from stage15_official_train import atomic_json
from stage13_paper_train import obs,full_grid,gain_value,validate13
BASE=ROOT/'outputs/stage15_selected_official_7k_resume6500'
def check_fixed(model):
    with np.load(BASE/'final_4dgs.npz',allow_pickle=False) as b,np.load(model,allow_pickle=False) as a:
        for k in ('mu','mt','vel','ls','off','lt','opacity','levels','offsets','static'):
            assert np.array_equal(a[k],b[k]),k
        assert len(a['levels'])==795611
def save_appearance(st,path,step,rest_step):
    lv=st.levels.cpu().numpy();counts=np.asarray(BANDS)[lv];off=np.r_[0,np.cumsum(counts)].astype(np.int32)
    arrays={'step':np.array(step),'rest_step':np.array(rest_step),'offsets':off,'counter':st.counter['beta'].cpu().numpy()}
    for name,g in [('beta',st.p),('m1',st.m1),('m2',st.m2)]:
        src=g['beta'].cpu().numpy();q=np.empty((int(off[-1]),3),np.float32)
        for k,n in enumerate(BANDS):
            ix=np.flatnonzero(lv==k)
            if len(ix):
                assert not np.any(src[ix,n:])
                q[off[ix,None]+np.arange(n)]=src[ix,:n]
        arrays[name]=q
    atomic_npz(path,**arrays)
def load_appearance(st,path):
    lv=st.levels.cpu().numpy()
    with np.load(path,allow_pickle=False) as z:
        off=z['offsets'];assert np.array_equal(np.diff(off),np.asarray(BANDS)[lv])
        for name,g in [('beta',st.p),('m1',st.m1),('m2',st.m2)]:
            g['beta'].zero_()
            for k,n in enumerate(BANDS):
                ix=np.flatnonzero(lv==k)
                if len(ix):g['beta'][ix,:n]=torch.as_tensor(z[name][off[ix,None]+np.arange(n)],device=D)
        st.counter['beta']=torch.as_tensor(z['counter'],device=D);return int(z['step']),int(z['rest_step'])
@torch.no_grad()
def update_beta(st,recs,rows,step,rest_step):
    ids=torch.cat([x[0] for x in recs]);gr=torch.cat([x[1] for x in recs])
    g=torch.zeros((st.N,rows,3),device=D);g.index_add_(0,ids,gr);assert torch.isfinite(g).all()
    p=st.p['beta'];m=st.m1['beta'];v=st.m2['beta'];stream=torch.cuda.current_stream().cuda_stream
    chk(adam_dll().stage15_dense_adam(ptr(p),ptr(m),ptr(v),ptr(st.counter['beta']),ptr(g),ptr(st.levels),ptr(st.p['ls']),ptr(st.p['lt']),st.N,rows*3,48*3,KEYS.index('beta'),step,rest_step,.00025,.000025,stream))
def main():
    q=argparse.ArgumentParser();q.add_argument('--name',required=True);q.add_argument('--gain-strength',type=float,required=True);q.add_argument('--steps',type=int,required=True);q.add_argument('--appearance-resume',default='');a=q.parse_args()
    assert a.name.startswith('stage17_') and Path(a.name).name==a.name and a.gain_strength in (.5,1.) and 0<a.steps<=1000
    torch.set_num_threads(4);torch.manual_seed(17017);assert torch.cuda.is_available() and torch.version.hip
    out=ROOT/'outputs'/a.name;out.mkdir(exist_ok=False)
    st=OfficialAligned(argparse.Namespace(resume=str(BASE/'resume_state.npz')));assert st.start==7000 and st.N==795611
    initial_rest=json.loads((BASE/'checkpoint_summary.json').read_text())['rest_step'];rest_step=initial_rest;start=0
    if a.appearance_resume:start,rest_step=load_appearance(st,Path(a.appearance_resume));assert start==500
    rig=Rig();rig.val=rig.val+rig.probe_val;gain=torch.as_tensor(np.load(BASE/'gain_local.npz',allow_pickle=False)['gain'],device=D)
    gain=gain_value(gain).detach();grid=full_grid();ring=UploadRing();s.paper_loss=fast_loss
    def image(st,rig,c,t,keys,propose=False):
        assert not propose;tm=t/299.;ids=st.candidates(rig.c[c],rig.R[c],tm,float(rig.f[c]),grid);assert len(ids)>0
        p=st.local(ids,st.rows(),keys);lv=st.levels[ids];proj=project(p,lv,rig.c[c],rig.R[c],tm,float(rig.f[c]))
        drawn=torch.zeros(len(proj),device=D,dtype=torch.bool);im=NativeRaster.apply(proj,drawn,H,W);tar=ring.target(rig,c,t)
        return ids,p,im,tar,drawn
    prior.image=image
    result={'status':'running','seed':'Stage15 final iteration7000, original optimizer and gain state','gain_strength':a.gain_strength,'start_extra_step':start,'target_extra_step':a.steps,'points':st.N,'dc_lr':.00025,'rest_lr':.000025,'freeze':'all geometry/time/opacity/levels; only existing SH coefficient rows','curves':[],'holdout_not_read':True}
    b,bg=validate13(st,rig,gain);result['baseline']={'step':start,'train_raw_psnr':b,'train_gain_psnr':bg};print('BASELINE',result['baseline'],flush=True)
    tick=time.perf_counter();dur=[];best=-100
    for j in range(start+1,a.steps+1):
        tt=time.perf_counter();rows=st.rows();recs=[]
        rng=np.random.default_rng(171337+j*31)
        for c,t in obs(rig,rng,4):
            ids,p,im,tar,drawn=image(st,rig,c,t,('beta',))
            pred=im*(gain[c]*a.gain_strength).exp()
            gr=torch.autograd.grad(fast_loss(pred,tar)/4,p['beta'])[0]
            recs.append((ids,gr.detach()))
        rest_step+=1;update_beta(st,recs,rows,6999+j,rest_step)
        del ids,p,im,tar,drawn,pred,gr,recs
        torch.cuda.synchronize();dur.append(time.perf_counter()-tt)
        if j%20==0 or j==a.steps:
            result['progress']={'extra_step':j,'elapsed_seconds':time.perf_counter()-tick,'median_step_seconds':float(np.median(dur[-20:])),'remaining_seconds_est':float(np.median(dur[-20:]))*(a.steps-j),'gpu_allocated_bytes':torch.cuda.memory_allocated()};atomic_json(out/'summary.json',result);print('STEP',result['progress'],flush=True)
        if j%250==0 or j==a.steps:
            q,qg=validate13(st,rig,gain);row={'step':j,'train_raw_psnr':q,'train_gain_psnr':qg};result['curves'].append(row);print('VAL',row,flush=True)
            if q>best:
                best=q;result['best']=row;st.save_model(out/'best_4dgs.npz');check_fixed(out/'best_4dgs.npz')
            if j==a.steps:
                st.save_model(out/'final_4dgs.npz');check_fixed(out/'final_4dgs.npz');save_appearance(st,out/'appearance_state.npz',j,rest_step)
            atomic_json(out/'summary.json',result)
    result['status']='finished';result['elapsed_seconds']=time.perf_counter()-tick;result['fixed_fields_exact']=True;result['completed_steps']=a.steps
    atomic_json(out/'summary.json',result);print('COMPLETE',result['curves'][-1],flush=True)
if __name__=='__main__':main()
