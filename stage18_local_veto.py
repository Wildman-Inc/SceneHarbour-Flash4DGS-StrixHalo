"""Stage18 FORA-inspired local empirical donor trimming.
Do not relax predeclared thresholds. Remove donors intersecting failed audit tiles,
then independently rerender the actual retained set and enforce the same global/local gates.
"""
import json,numpy as np,torch
import torch.nn.functional as F
from stage4_train import D,H,W,atomic_npz
from stage18_score import base_state,rig_sets,image,OUT
from stage4_train import Rig
from stage14_full_train import UploadRing
from stage13_native_raster import project
@torch.no_grad()
def main():
    torch.set_num_threads(4);st=base_state();rig=Rig();_,audit=rig_sets(rig);ring=UploadRing()
    baseline=[]
    for c,t in audit:
        _,_,im,tar,_,_=image(st,rig,c,t,ring,());baseline.append((im.clamp(0,1)-tar).abs().mean(-1))
    plan=dict(np.load(OUT/'plans.npz',allow_pickle=False));safe={};rep={}
    for arm in ('prune1','prune2','neutral','opacity'):
        oldids=plan[arm+'_donor'];cur=np.arange(len(oldids));hist=[]
        for attempt in range(4):
            ids=torch.as_tensor(oldids[cur],device=D,dtype=torch.long);original=st.p['opacity'][ids].clone();bad=torch.zeros(len(ids),device=D,dtype=torch.bool);ds=[];maxes=[]
            st.p['opacity'][ids]=-16.
            try:
                for (c,t),b in zip(audit,baseline):
                    _,_,im,tar,_,_=image(st,rig,c,t,ring,())
                    delta=(im.clamp(0,1)-tar).abs().mean(-1)-b
                    tiles=F.avg_pool2d(delta[None,None],16,16,ceil_mode=True,count_include_pad=False)[0,0]
                    ds.append(float(delta.mean()));maxes.append(float(tiles.max()))
                    fail=torch.nonzero(tiles>.005,as_tuple=False)
                    if len(fail):
                        st.p['opacity'][ids]=original
                        loc=st.local(ids,st.rows(),());p=project(loc,st.levels[ids],rig.c[c],rig.R[c],t/299.,float(rig.f[c]))
                        x=(p[:,0]+1)*W*.5-.5;y=(1-p[:,1])*H*.5-.5;rx=p[:,10]*W*.5;ry=p[:,11]*H*.5
                        for yy,xx in fail:
                            hit=(p[:,6]>0)&(x+rx>=xx*16-1)&(x-rx<(xx+1)*16+1)&(y+ry>=yy*16-1)&(y-ry<(yy+1)*16+1)
                            bad|=hit
                        st.p['opacity'][ids]=-16.
            finally:st.p['opacity'][ids]=original
            mean=float(np.mean(ds));maximum=max(maxes);ok=mean<=5e-5 and maximum<=.005
            row={'attempt':attempt,'donors':len(cur),'mean_delta':mean,'max_tile_delta':maximum,'localized_veto_count':int(bad.sum()),'passed':ok};hist.append(row);print(arm,row,flush=True)
            if ok:break
            if mean>5e-5 or not bool(bad.any()):cur=np.empty(0,np.int64);break
            cur=cur[~bad.cpu().numpy()]
            if not len(cur):break
        if not hist[-1]['passed']:cur=np.empty(0,np.int64)
        safe[arm+'_donor']=oldids[cur];safe[arm+'_counter']=plan[arm+'_counter'][cur]
        if arm in ('neutral','opacity'):safe[arm+'_recipient']=plan[arm+'_recipient'][:len(cur)]
        rep[arm]={'original':len(oldids),'safe':len(cur),'audit':hist}
    # Compare neutral allocation policies under equal count; real refit audits the
    # exact truncated sets again rather than assuming monotonic compositing errors.
    n=min(len(safe['neutral_donor']),len(safe['opacity_donor']))
    for arm in ('neutral','opacity'):
        for kind in ('donor','counter','recipient'):safe[arm+'_'+kind]=safe[arm+'_'+kind][:n]
        rep[arm]['matched_count']=n
    atomic_npz(OUT/'plans_safe.npz',**safe);(OUT/'local_veto_report.json').write_text(json.dumps(rep,indent=2));print('FILTERED',rep,flush=True)
if __name__=='__main__':main()
