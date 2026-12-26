from pathlib import Path
import json,subprocess,sys,time,os
root=Path(__file__).resolve().parent; outputs=root/'outputs';pilot='stage5_sh_pilot';name='stage5_sh_densify'
def alive(pid):
 return subprocess.run(['powershell','-NoProfile','-Command',f'if(Get-Process -Id {pid} -ErrorAction SilentlyContinue){{exit 0}}else{{exit 1}}'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
def pid(n):return int((outputs/(n+'.pid')).read_text(encoding='utf-8-sig').strip())
while alive(pid(pilot)):time.sleep(10)
m=outputs/pilot/'metrics.json'
if not m.exists():raise RuntimeError('Pilot incomplete; inspect pilot stderr')
a=json.loads(m.read_text());base=a['curves'][0]['psnr'];best=a['best']['psnr'];print('PILOT_RESULT',base,best,flush=True)
if best<base+.01:raise RuntimeError('Pilot did not meet internal +0.01dB gate; investigate before densifying')
out=outputs/name
if out.exists():raise RuntimeError('Stage5 output already exists; prevent duplicate training')
with (outputs/(name+'_stdout.log')).open('w') as log,(outputs/(name+'_stderr.log')).open('w') as err:
 p=subprocess.Popen([sys.executable,'-u','stage5_train.py','--name',name,'--steps','4800'],cwd=root,stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
 (outputs/(name+'.pid')).write_text(str(p.pid))
 print('TRAIN_PID',p.pid,flush=True)
 ret=p.wait()
 if ret:raise RuntimeError(f'Training exited {ret}; resume manually from checkpoint')
if not (out/'metrics.json').exists():raise RuntimeError('Missing completion marker')
subprocess.run([sys.executable,'-u','stage4_evaluate.py','--name',name],cwd=root,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
print('COMPLETE',flush=True)
