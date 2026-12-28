import subprocess,sys,json,time
from pathlib import Path
out=Path('outputs');name='stage15_selected_official_7k_resume6500';old=out/'stage15_selected_official_7k';seed='outputs/stage14_initialization/first300k_spatial_knn.npz'
assert not (out/name).exists()
print('RESUME_6500',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
with (out/(name+'_stdout.log')).open('x') as stdout,(out/(name+'_stderr.log')).open('x') as stderr:
 p=subprocess.Popen([sys.executable,'-u','stage15_official_train.py','--name',name,'--init-model',seed,'--steps','7000','--resume',str(old/'resume_state.npz')],stdout=stdout,stderr=stderr)
 (out/(name+'.pid')).write_text(str(p.pid));rc=p.wait()
if rc:raise RuntimeError(('resume',rc))
s=json.loads((out/name/'summary.json').read_text());assert s['status']=='finished' and s['completed_steps']==7000
with (out/(name+'_eval_stdout.log')).open('x') as stdout,(out/(name+'_eval_stderr.log')).open('x') as stderr:
 p=subprocess.Popen([sys.executable,'-u','stage15_eval_final.py','--run',name],stdout=stdout,stderr=stderr);(out/(name+'_eval.pid')).write_text(str(p.pid));rc=p.wait()
if rc:raise RuntimeError(('eval',rc))
subprocess.run([sys.executable,'-u','stage15_finalize_local.py'],check=True)
print('STAGE15_FULL_COMPLETE',flush=True)
