from pathlib import Path
import json,subprocess,sys
root=Path(__file__).resolve().parent;out=root/'outputs';name='stage7_time_split_3k'
if (out/name).exists():raise RuntimeError('run exists')
with (out/(name+'_stdout.log')).open('w') as log,(out/(name+'_stderr.log')).open('w') as err:
 p=subprocess.Popen([sys.executable,'-u','stage7_time_split.py'],cwd=root,stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
 (out/(name+'.pid')).write_text(str(p.pid))
 print('TRAIN_PID',p.pid,flush=True)
 if p.wait()!=0:raise RuntimeError('trainer failed')
m=json.loads((out/name/'metrics.json').read_text())
if m['best']['psnr']<m['run_info']['baseline_psnr']+.05:
 print('REJECTED_TRAIN_GATE',flush=True);sys.exit(0)
with (out/(name+'_eval_stdout.log')).open('w') as log,(out/(name+'_eval_stderr.log')).open('w') as err:
 p=subprocess.Popen([sys.executable,'-u','stage4_evaluate.py','--name',name],cwd=root,stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
 (out/(name+'_eval.pid')).write_text(str(p.pid))
 if p.wait()!=0:raise RuntimeError('evaluation failed')
print('COMPLETE',flush=True)
