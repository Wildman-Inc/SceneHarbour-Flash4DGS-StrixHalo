import os,sys,subprocess,json,time
from pathlib import Path
r=Path(__file__).resolve().parent;os.chdir(r);o=r/'outputs'
seed='outputs/stage14_initialization/first300k_spatial_knn.npz'
for name,lr in [('stage15_opacity003_800',.003),('stage15_opacity025_800',.025)]:
 print('START',name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
 assert not (o/name).exists()
 with (o/(name+'_stdout.log')).open('x') as stdout,(o/(name+'_stderr.log')).open('x') as stderr:
  child=subprocess.Popen([sys.executable,'-u','stage15_opacity_train.py','--name',name,'--init-model',seed,'--steps','800','--schedule-steps','7000','--loss','native','--uploads','ring','--optimizer','native','--opacity-lr',str(lr),'--pilot','--save-resume'],stdout=stdout,stderr=stderr)
  (o/(name+'.pid')).write_text(str(child.pid));code=child.wait()
 if code:raise RuntimeError((name,code))
 s=json.loads((o/name/'summary.json').read_text());assert s['status']=='finished' and s['completed_steps']==800
 print('END',name,s['best'],flush=True)
 print('FINAL_AT_800',s['curves'][-1],flush=True)
print('OPACITY_COMPARISON_COMPLETE',flush=True)
