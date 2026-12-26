"""Wait for a successful 7000-step run, then benchmark the best train-selected checkpoint."""
from pathlib import Path
import os,subprocess,sys,time,json
root=Path(__file__).resolve().parent;name='stage4_fullres_190k_512_7k';out=root/'outputs'/name;pidfile=root/'outputs'/(name+'.pid')
def alive(pid):
 try:
  r=subprocess.run(['powershell','-NoProfile','-Command',f'if(Get-Process -Id {pid} -ErrorAction SilentlyContinue){{exit 0}}else{{exit 1}}'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  return r.returncode==0
 except Exception:return True
while True:
 if (out/'metrics.json').is_file() and (out/'last_4dgs.npz').is_file():
  m=json.loads((out/'metrics.json').read_text())
  if int(m['run_info']['args']['steps'])==7000:
   print('training completed, evaluating',flush=True);break
 if pidfile.is_file() and not alive(int(pidfile.read_text(encoding='utf-8-sig').strip())):
  print('TRAIN_PROCESS_EXITED_WITHOUT_COMPLETION; waiting for resume PID update',flush=True)
 time.sleep(30)
subprocess.run([sys.executable,'-u','stage4_evaluate.py','--name',name,'--require-complete'],cwd=root,check=True)
