import os,sys,subprocess,time,json
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root)
arms=[('stage14_reference60_retry','outputs/stage13_paper_fresh/initial_model.npz',60,'reference','reference'),
('stage14_A_615k_pilot','outputs/stage13_paper_fresh/initial_model.npz',250,'native','ring'),
('stage14_B_300k_pilot','outputs/stage14_initialization/subset300k.npz',250,'native','ring'),
('stage14_C_first300k_pilot','outputs/stage14_initialization/first300k_timecontrol.npz',250,'native','ring')]
for name,init,steps,loss,upload in arms:
 print('START',name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
 assert not (root/'outputs'/name).exists(),name
 with open('outputs/'+name+'_stdout.log','w') as stdout,open('outputs/'+name+'_stderr.log','w') as stderr:
  ret=subprocess.run([sys.executable,'-u','stage14_train.py','--name',name,'--init-model',init,'--steps',str(steps),'--schedule-steps','7000','--loss',loss,'--uploads',upload,'--pilot'],stdout=stdout,stderr=stderr)
 print('END',name,ret.returncode,flush=True)
 if ret.returncode:sys.exit(ret.returncode)
print('ALL_PILOTS_COMPLETE',flush=True)
