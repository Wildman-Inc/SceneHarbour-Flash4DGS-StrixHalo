"""Stage18 sequential bounded ablation; no simultaneous GPU processes."""
import json,os,sys,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root);out=root/'outputs'
def run(name,arm,steps=250,distill=0.,filtered=False):
    if (out/name).exists():
        old=json.loads((out/name/'summary.json').read_text());assert old['status']!='running';print('REUSE',name,old['status'],flush=True);return old
    args=['--name',name,'--arm',arm,'--steps',str(steps),'--distill',str(distill)]
    if filtered:args+=['--filtered']
    print('START',name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    with (out/(name+'_stdout.log')).open('x') as so,(out/(name+'_stderr.log')).open('x') as se:
        p=subprocess.Popen([sys.executable,'-u','stage18_refit.py',*args],stdout=so,stderr=se);(out/(name+'.pid')).write_text(str(p.pid));rc=p.wait()
    if rc:raise RuntimeError((name,rc))
    s=json.loads((out/name/'summary.json').read_text());print('END',name,s['status'],s.get('final'),s.get('speed'),flush=True)
    return s
def main():
    base=run('stage18_train_baseline','baseline',0);trials=[]
    for arm in ('control','prune1','prune2','neutral','opacity'):
        name='stage18_'+arm+'_250';s=run(name,arm)
        row={'name':name,'arm':arm,'status':s['status'],'donor_veto':s.get('donor_veto'),'surgery':s.get('surgery')}
        if s['status']=='finished':
            row.update(final=s['final'],speed=s['speed'],points=s['points'],elapsed_seconds=s['elapsed_seconds'])
        trials.append(row)
    # Reuse completed teacher control and append actual locally-veto-filtered
    # topology experiments. Original full sets and rejection reports stay intact.
    sf=out/'stage18_score'/'plans_safe.npz';assert sf.is_file()
    for arm in ('prune1','prune2','neutral','opacity'):
        name='stage18_filtered_'+arm+'_250';s=run(name,arm,filtered=True)
        row={'name':name,'arm':arm,'filtered':True,'status':s['status'],'donor_veto':s.get('donor_veto'),'surgery':s.get('surgery')}
        if s['status']=='finished':row.update(final=s['final'],speed=s['speed'],points=s['points'],elapsed_seconds=s['elapsed_seconds'])
        trials.append(row)
    name='stage18_distill_control_250';s=run(name,'control',250,.2)
    row={'name':name,'arm':'control','distill':.2,'status':s['status'],'surgery':s.get('surgery')}
    if s['status']=='finished':row.update(final=s['final'],speed=s['speed'],points=s['points'],elapsed_seconds=s['elapsed_seconds'])
    trials.append(row)
    def gate(x):
        if x['status']!='finished':return False
        raw=x['final']['raw'];pairs=x['speed']['median_pairs'];active=x['speed']['p95_active']
        d=[a-b for a,b in zip(x['final']['time_bin_psnr'],base['final']['time_bin_psnr']) if a is not None and b is not None]
        x['gate_delta_raw']=raw-base['final']['raw'];x['gate_min_time_bin_delta']=min(d);x['gate_pairs_ratio']=pairs/base['speed']['median_pairs'];x['gate_active_p95_ratio']=active/base['speed']['p95_active']
        # Require quality improvement and no material pair/active increase, plus rare-bin guard.
        return x['gate_delta_raw']>=.02 and x['gate_pairs_ratio']<=1.005 and x['gate_active_p95_ratio']<=1.005 and min(d)>=-.15
    candidates=[]
    for x in trials:
        x['gate_pass']=gate(x)
        if x['gate_pass'] and (x['arm'] in ('prune1','prune2','neutral') or x.get('distill')==.2):candidates.append(x)
    # If contribution-aware topology failed, test Prog4DGS-style GT+0.2 frozen
    # Stage15 teacher on best safe contribution topology, or fixed geometry control
    # if no topology passed donor audit. This is a bounded same-model adaptation.
    if not candidates and any(x['status']=='finished' and x.get('filtered') and x['arm'] in ('prune1','prune2','neutral') for x in trials):
        viable=[x for x in trials if x['status']=='finished' and x['arm'] in ('prune1','prune2','neutral')]
        arm=max(viable,key=lambda x:x['final']['raw'])['arm'] if viable else 'control'
        name='stage18_distill_filtered_'+arm+'_250';s=run(name,arm,250,.2,filtered=True)
        row={'name':name,'arm':arm,'distill':.2,'status':s['status'],'donor_veto':s.get('donor_veto'),'surgery':s.get('surgery')}
        if s['status']=='finished':row.update(final=s['final'],speed=s['speed'],points=s['points'],elapsed_seconds=s['elapsed_seconds'])
        row['gate_pass']=gate(row);trials.append(row)
        if row['gate_pass']:candidates.append(row)
    sel={'criterion':'raw train-only PSNR >= baseline+.02dB, median pairs and p95 active <=1.005× baseline, all occupied temporal validation bins no worse than -.15dB; original exact raw ranking amended before any heldout to 0.005dB practical equivalence band around best raw; within band minimize p95 pairs, then median pairs, p95 active, then point count, then highest raw. Control and matched opacity/gradient arms for comparison only. No heldout used.','baseline':{'final':base['final'],'speed':base['speed'],'points':base['points']},'trials':trials,'selected':None}
    if not candidates:
        sel['status']='train_quality_speed_gate_rejected';(out/'stage18_selection.json').write_text(json.dumps(sel,indent=2));print('REJECTED',sel,flush=True);return
    best_raw=max(x['final']['raw'] for x in candidates);equivalent=[x for x in candidates if x['final']['raw']>=best_raw-.005];best=min(equivalent,key=lambda x:(x['speed']['p95_pairs'],x['speed']['median_pairs'],x['speed']['p95_active'],x['points'],-x['final']['raw']));sel['pareto_equivalence_band_db']=.005;sel['equivalent_candidates']=[x['name'] for x in equivalent];sel['selected']=best['name'];sel['status']='selected_before_holdout';(out/'stage18_selection.json').write_text(json.dumps(sel,indent=2));print('SELECTED',best,flush=True)
    with (out/(best['name']+'_eval_stdout.log')).open('x') as so,(out/(best['name']+'_eval_stderr.log')).open('x') as se:
        p=subprocess.Popen([sys.executable,'-u','stage18_eval.py','--run',best['name']],stdout=so,stderr=se);(out/(best['name']+'_eval.pid')).write_text(str(p.pid));rc=p.wait()
    if rc:raise RuntimeError(('eval',rc))
    print('STAGE18_COMPLETE',flush=True)
if __name__=='__main__':main()
