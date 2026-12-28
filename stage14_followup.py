"""Sequential GPU follow-ups after pilots/inference handoff; validates optimizer, tests seed controls."""
import os,sys,subprocess,time,json
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root)
def invoke(script,name,args):
 print('START',name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
 with open('outputs/'+name+'_stdout.log','w') as stdout,open('outputs/'+name+'_stderr.log','w') as stderr:ret=subprocess.run([sys.executable,'-u',script,*args],stdout=stdout,stderr=stderr)
 print('END',name,ret.returncode,flush=True);return ret.returncode
def train(name,init,steps,optimizer=None):
 if optimizer is None:script='stage14_train.py';extra=[]
 else:script='stage14_full_train.py';extra=['--optimizer',optimizer]
 args=['--name',name,'--init-model',init,'--steps',str(steps),'--schedule-steps','7000','--loss','native','--uploads','ring','--pilot',*extra]
 if invoke(script,name,args):raise RuntimeError(name)
 return json.loads((root/'outputs'/name/'summary.json').read_text(encoding='utf-8'))
res={}
rc=invoke('stage14_adam.py','stage14_adam_parity',[])
res['adam_synthetic_pass']=rc==0
if rc==0:
 res['adam_synthetic']=json.loads((root/'outputs'/'stage14_adam_parity_stdout.log').read_text(encoding='utf8'))
 try:
  t=train('stage14_native_adam60','outputs/stage13_paper_fresh/initial_model.npz',60,'native')
  reference=json.loads((root/'outputs'/'stage14_reference60_retry'/'summary.json').read_text(encoding='utf8'));res['adam_real']={'native_psnr':t['best']['train_raw_psnr'],'reference_psnr':reference['best']['train_raw_psnr'],'native_recent_mse':t['progress']['recent_mse'],'reference_recent_mse':reference['progress']['recent_mse'],'native_median_step':t['median_step_seconds'],'reference_median_step':reference['median_step_seconds']}
  res['adam_eligible']=(abs(t['best']['train_raw_psnr']-reference['best']['train_raw_psnr'])<=.02 and abs(t['progress']['recent_mse']-reference['progress']['recent_mse'])<=1e-5 and res['adam_synthetic']['mean_time']['native_ms']<.95*res['adam_synthetic']['mean_time']['reference_ms'])
 except Exception as e:res['adam_eligible']=False;res['adam_real_error']=str(e)
else:res['adam_eligible']=False
(root/'outputs'/'stage14_adam_gate.json').write_text(json.dumps(res,indent=2))
for name,init in [
 ('stage14_D_spatial_knn_pilot','outputs/stage14_initialization/first300k_spatial_knn.npz'),
 ('stage14_E_temporal_knn_pilot','outputs/stage14_initialization/first300k_active_knn.npz'),
 ('stage14_F_reference_recipe_pilot','outputs/stage14_initialization/first300k_reference_recipe.npz')]:
 train(name,init,250)
print('FOLLOWUPS_COMPLETE',flush=True)
