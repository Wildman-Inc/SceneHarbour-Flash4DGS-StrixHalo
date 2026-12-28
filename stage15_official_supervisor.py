"""Sequential Stage15 D/F seed pilot, exact resume to 7k, held-out once."""
import json,os,sys,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root);out=root/'outputs'
def run(name,seed,steps,resume=''):
 assert not (out/name).exists()
 args=['--name',name,'--init-model',seed,'--steps',str(steps)]
 if resume:args+=['--resume',resume]
 print('START',name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
 with (out/(name+'_stdout.log')).open('x') as stdout,(out/(name+'_stderr.log')).open('x') as stderr:
  proc=subprocess.Popen([sys.executable,'-u','stage15_official_train.py',*args],stdout=stdout,stderr=stderr)
  (out/(name+'.pid')).write_text(str(proc.pid));rc=proc.wait()
 if rc:raise RuntimeError((name,rc))
 s=json.loads((out/name/'summary.json').read_text());assert s['status']=='finished' and s['completed_steps']==steps
 print('END',name,s['curves'][-1],flush=True);return s
def main():
 arms=[('stage15_D_official_800','outputs/stage14_initialization/first300k_spatial_knn.npz'),('stage15_F_official_800','outputs/stage14_initialization/first300k_reference_recipe.npz')]
 trials=[]
 for name,seed in arms:
  s=run(name,seed,800)
  trials.append({'name':name,'seed':seed,'at_800':s['curves'][-1],'elapsed_seconds':s['elapsed_seconds']})
 chosen=max(trials,key=lambda x:x['at_800']['train_raw_psnr'])
 selection={'criterion':'raw train-only validation PSNR at exactly 800 steps, identical official-aligned recipe; no cam00; selected pilot resumed to 7000','trials':trials,'chosen':chosen}
 (out/'stage15_official_selection.json').write_text(json.dumps(selection,indent=2));print('SELECTED',selection,flush=True)
 name='stage15_selected_official_7k';s=run(name,chosen['seed'],7000,str(out/chosen['name']/'resume_state.npz'))
 assert s['final_iteration']['step']==7000
 print('EVAL_FINAL_ONLY',flush=True)
 with (out/(name+'_eval_stdout.log')).open('x') as stdout,(out/(name+'_eval_stderr.log')).open('x') as stderr:
  proc=subprocess.Popen([sys.executable,'-u','stage15_eval_final.py','--run',name],stdout=stdout,stderr=stderr);(out/(name+'_eval.pid')).write_text(str(proc.pid));rc=proc.wait()
 if rc:raise RuntimeError(('eval',rc))
 print('STAGE15_FULL_COMPLETE',flush=True)
if __name__=='__main__':main()
