"""Extract only expected official N3DV video/calibration files to local NC data folder."""
from pathlib import Path,PurePosixPath
import zipfile,re,shutil,argparse
p=argparse.ArgumentParser();p.add_argument('scene',choices=['coffee_martini','sear_steak']);a=p.parse_args()
base=Path(__file__).resolve().parent/'research_data_neu3d';out=base/a.scene;out.mkdir(exist_ok=True)
with zipfile.ZipFile(base/(a.scene+'.zip')) as z:
 for info in z.infolist():
  name=PurePosixPath(info.filename).name
  if not re.fullmatch(r'cam\d\d\.mp4|poses_bounds\.npy',name):continue
  assert info.file_size<300_000_000
  target=out/name
  if target.exists() and target.stat().st_size==info.file_size:continue
  assert not target.exists(),f'refusing overwrite {target}'
  with z.open(info) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
print(out)
