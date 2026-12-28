"""Select a seed only using train-side pilot metrics, then 7000 steps and one heldout evaluation."""
import os,sys,subprocess,json,time
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root);out=root/'outputs';name='stage14_selected_full_7k'
pilot_names=['stage14_A_615k_pilot','stage14_B_300k_pilot','stage14_C_first300k_pilot','stage14_D_spatial_knn_pilot','stage14_E_temporal_knn_pilot','stage14_F_reference_recipe_pilot']
pilot=[]
for n in pilot_names:
 s=json.loads((out/n/'summary.json').read_text(encoding='utf8'));assert s['status']=='finished' and s['completed_steps']==250
 pilot.append({'arm':n,'init':s['args']['init_model'],'initial_points':s['initial_points'],'train_raw_psnr':s['best']['train_raw_psnr'],'train_gain_psnr':s['best']['train_gain_psnr'],'median_step_seconds':s['median_step_seconds']})
chosen=max(pilot,key=lambda p:p['train_raw_psnr'])
adam=json.loads((out/'stage14_adam_gate.json').read_text())['adam_eligible']
assert not (out/name).exists()
selection={'criteria':'maximum gain-free independent train validation PSNR at 250 steps (frozen seed set), no holdout; all arms same optimizer','pilots':pilot,'chosen':chosen,'optimizer':'native' if adam else 'reference','full_run':name}
with (out/'stage14_selection.json').open('x',encoding='utf8') as f:json.dump(selection,f,indent=2)
print('SELECTED',json.dumps(selection),flush=True)
args=['--name',name,'--init-model',chosen['init'],'--steps','7000','--schedule-steps','7000','--loss','native','--uploads','ring','--optimizer',selection['optimizer'],'--save-resume']
with (out/(name+'_stdout.log')).open('x') as stdout,(out/(name+'_stderr.log')).open('x') as stderr:
 child=subprocess.Popen([sys.executable,'-u','stage14_full_train.py',*args],stdout=stdout,stderr=stderr)
 (out/(name+'.pid')).write_text(str(child.pid))
 print('TRAIN_PID',child.pid,flush=True);code=child.wait()
if code:raise RuntimeError(f'training exit code {code}; inspect logs before any retry')
modelroot=out/name;s=json.loads((modelroot/'summary.json').read_text())
if s['status']!='finished' or s['completed_steps']!=7000:raise RuntimeError(f'training incomplete {s.get("stop_reason")}; do not evaluate')
print('EVALUATE',name,flush=True)
with (out/(name+'_eval_stdout.log')).open('x') as stdout,(out/(name+'_eval_stderr.log')).open('x') as stderr:
 child=subprocess.Popen([sys.executable,'-u','stage14_evaluate.py','--run',name],stdout=stdout,stderr=stderr)
 (out/(name+'_eval.pid')).write_text(str(child.pid));code=child.wait()
 if code:raise RuntimeError(f'evaluation exit code {code}')
print('STAGE14_FULL_AND_EVAL_COMPLETE',flush=True)
