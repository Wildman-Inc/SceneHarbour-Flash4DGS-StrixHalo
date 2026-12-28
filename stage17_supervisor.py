"""Fixed Stage17 selection: two 500-step arms, at most one additional 500-step segment."""
import json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root);out=root/'outputs'
def launch(name,gain,steps,resume=''):
    assert not (out/name).exists()
    args=['--name',name,'--gain-strength',str(gain),'--steps',str(steps)]
    if resume:args+=['--appearance-resume',resume]
    print('START',name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    with (out/(name+'_stdout.log')).open('x') as so,(out/(name+'_stderr.log')).open('x') as se:
        p=subprocess.Popen([sys.executable,'-u','stage17_appearance.py',*args],stdout=so,stderr=se);(out/(name+'.pid')).write_text(str(p.pid));rc=p.wait()
    if rc:raise RuntimeError((name,rc))
    s=json.loads((out/name/'summary.json').read_text());assert s['status']=='finished' and s['completed_steps']==steps and s['fixed_fields_exact']
    print('END',name,s['curves'][-1],flush=True);return s
def main():
    arms=[('stage17_fixed_gain_500',1.),('stage17_half_gain_500',.5)];trials=[]
    for name,gain in arms:
        s=launch(name,gain,500)
        trials.append({'name':name,'gain_strength':gain,'baseline':s['baseline'],'at_500':s['curves'][-1],'elapsed_seconds':s['elapsed_seconds']})
    assert abs(trials[0]['baseline']['train_raw_psnr']-trials[1]['baseline']['train_raw_psnr'])<1e-5
    baseline=trials[0]['baseline']['train_raw_psnr'];winner=max(trials,key=lambda r:r['at_500']['train_raw_psnr'])
    sel={'criterion':'fixed 40 train-camera observations raw PSNR, choose exact step500 winner if +.03dB vs Stage15 validation; optional additional500 steps, choose step1000 if raw >= step500, otherwise retain step500; no heldout used','trials':trials,'baseline_raw_psnr':baseline,'selected':None}
    if winner['at_500']['train_raw_psnr']<baseline+.03:
        sel['status']='train_quality_gate_rejected';(out/'stage17_selection.json').write_text(json.dumps(sel,indent=2));print('REJECTED',sel,flush=True);return
    s=launch('stage17_selected_1000',winner['gain_strength'],1000,str(out/winner['name']/'appearance_state.npz'))
    sel['extra_candidate']={'name':'stage17_selected_1000','at_1000':s['curves'][-1],'elapsed_seconds':s['elapsed_seconds']}
    sel['selected']='stage17_selected_1000' if s['curves'][-1]['train_raw_psnr']>=winner['at_500']['train_raw_psnr'] else winner['name']
    sel['status']='selected_before_holdout';(out/'stage17_selection.json').write_text(json.dumps(sel,indent=2));print('SELECTED',sel,flush=True)
    name=sel['selected']
    with (out/(name+'_eval_stdout.log')).open('x') as so,(out/(name+'_eval_stderr.log')).open('x') as se:
        p=subprocess.Popen([sys.executable,'-u','stage17_eval.py','--run',name],stdout=so,stderr=se);(out/(name+'_eval.pid')).write_text(str(p.pid));rc=p.wait()
    if rc:raise RuntimeError(('eval',rc))
    print('STAGE17_COMPLETE',flush=True)
if __name__=='__main__':main()
