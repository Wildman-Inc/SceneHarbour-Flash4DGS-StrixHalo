"""Stage16 sequential factorial pilots. Train-only selection, no shared GPU overlap."""
import json,os,sys,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root);out=root/'outputs'
def run(name,cov,seed,steps,resume=''):
    if (out/name).exists():
        old=json.loads((out/name/'summary.json').read_text())
        assert old['status']=='finished' and old['completed_steps']==steps and old['args']['cov']==cov and old['args']['init_model']==seed
        print('REUSE verified completed',name,flush=True)
        return old
    args=['--name',name,'--cov',cov,'--init-model',seed,'--steps',str(steps)]
    if resume:args+=['--resume',resume]
    print('START',name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    with (out/(name+'_stdout.log')).open('x') as stdout,(out/(name+'_stderr.log')).open('x') as stderr:
        proc=subprocess.Popen([sys.executable,'-u','stage16_train.py',*args],stdout=stdout,stderr=stderr);(out/(name+'.pid')).write_text(str(proc.pid));rc=proc.wait()
    if rc:raise RuntimeError((name,rc))
    s=json.loads((out/name/'summary.json').read_text());assert s['status']=='finished' and s['completed_steps']==steps
    print('END',name,s['curves'][-1],flush=True);return s
def main():
    D='outputs/stage14_initialization/first300k_spatial_knn.npz'
    M='outputs/stage16_init/dense_stereo_D_matched.npz';O='outputs/stage16_init/dense_stereo_official_initialization.npz'
    control=json.loads((out/'stage15_D_official_800/summary.json').read_text())
    trials=[{'name':'stage15_D_official_800','cov':'conditional','seed':D,'at_800':control['curves'][-1],'elapsed_seconds':control['elapsed_seconds'],'historical_control':True}]
    arms=[('stage16_SO4_D_800','so4',D),('stage16_cond_M_800','conditional',M),('stage16_SO4_M_800','so4',M),('stage16_SO4_O_800','so4',O),('stage16_SO4_H_800','so4','outputs/stage16_init/dense_hybrid_D_matched.npz')]
    for name,cov,seed in arms:
        s=run(name,cov,seed,800)
        trials.append({'name':name,'cov':cov,'seed':seed,'at_800':s['curves'][-1],'elapsed_seconds':s['elapsed_seconds']})
    matched_so4=trials[1]['at_800']['train_raw_psnr']
    # Densely initialized SO4 arms must at least equal SO4/D; otherwise their
    # geometry change fails its matched covariance gate. Conditional/M similarly
    # must equal Stage15 conditional/D. SO4/D can still test covariance dynamics.
    eligible=[trials[1]]
    for x in trials[2:]:
        threshold=trials[0]['at_800']['train_raw_psnr'] if x['cov']=='conditional' else matched_so4
        x['matched_geometry_gate_db']=threshold;x['geometry_pass']=x['at_800']['train_raw_psnr']>=threshold
        if x['geometry_pass']:eligible.append(x)
    chosen=max(eligible,key=lambda a:a['at_800']['train_raw_psnr'])
    doc={'criterion':'highest exact step-800 raw train-only validation among modified variants passing matched D-only geometry gate (SO4/D itself remains eligible covariance trial); historical unchanged Stage15 D control; if even best is >0.30dB below historical control pause for review, else resume to 7000 and holdout once. O arm uses official opacity and uniform time in addition to dense stereo geometry; M isolates geometry under matched D time/opacity; H uses coverage-aware D+M hybrid. Added hybrid after diagnosing M-only background gap, before heldout and before final selection.','trials':trials,'chosen':chosen}
    (out/'stage16_selection.json').write_text(json.dumps(doc,indent=2));print('SELECTED',doc,flush=True)
    if chosen['at_800']['train_raw_psnr']<trials[0]['at_800']['train_raw_psnr']-.30:
        print('REVIEW_GATE',flush=True);return
    name='stage16_selected_7k';s=run(name,chosen['cov'],chosen['seed'],7000,str(out/chosen['name']/'resume_state.npz'))
    assert s['final_iteration']['step']==7000
    with (out/(name+'_eval_stdout.log')).open('x') as stdout,(out/(name+'_eval_stderr.log')).open('x') as stderr:
        proc=subprocess.Popen([sys.executable,'-u','stage16_eval.py','--run',name],stdout=stdout,stderr=stderr);(out/(name+'_eval.pid')).write_text(str(proc.pid));rc=proc.wait()
    if rc:raise RuntimeError(('eval',rc))
    print('STAGE16_FULL_COMPLETE',flush=True)
if __name__=='__main__':main()
