from pathlib import Path
import json,sys,subprocess,time
root=Path(__file__).resolve().parent;out=root/'outputs';name='stage9_compact'
def alive(pid):
 return subprocess.run(['powershell','-NoProfile','-Command',f'if(Get-Process -Id {pid} -ErrorAction SilentlyContinue){{exit 0}}else{{exit 1}}'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
pid=int((out/'stage8_supervisor.pid').read_text(encoding='utf-8-sig'))
while alive(pid):time.sleep(10)
if (out/name).exists():raise RuntimeError('duplicate run')
m=json.loads((out/'stage8_coverage_2500'/'metrics.json').read_text())
if m['best']['psnr']>=m['run_info']['baseline_psnr']+.05:
 if not (out/'stage8_coverage_2500'/'evaluation'/'stage4_summary.json').exists():raise RuntimeError('Stage8 eval unexpectedly missing')
 source='stage8_coverage_2500'
else:source='stage7_time_split_3k'
with (out/(name+'_stdout.log')).open('w') as log,(out/(name+'_stderr.log')).open('w') as err:
 p=subprocess.Popen([sys.executable,'-u','stage9_compact.py','--source',source],cwd=root,stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
 (out/(name+'.pid')).write_text(str(p.pid))
 print('COMPACT_PID',p.pid,'SOURCE',source,flush=True)
 if p.wait()!=0:raise RuntimeError('compaction failed')
print('COMPLETE',flush=True)
