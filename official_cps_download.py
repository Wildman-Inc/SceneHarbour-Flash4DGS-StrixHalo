import requests,pathlib,hashlib,concurrent.futures
ROOT=pathlib.Path(__file__).resolve().parent
BASE='https://huggingface.co/laputazz/Flash4DGS/resolve/main/n3dv/'
files=[]
for scene,sz,sha in [('coffee_martini',86792688,'6db0935bb1efd0f5a773b2ee3c3bc799d36af4974b2d83a4421d9ce133d13c85'),('sear_steak',48995166,'99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077')]:
 dest=ROOT/'research_data_neu3d'/'official_flash4dgs'/scene;dest.mkdir(parents=True,exist_ok=True)
 for rel in ['point_cloud/iteration_7000/cps_export.npz','cameras.json','backend_config.json','exposure.json','cfg_args']:
  files.append((BASE+scene+'/'+rel,dest/pathlib.Path(rel).name,sz if rel.endswith('.npz') else None,sha if rel.endswith('.npz') else None))
files.append(('https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/coffee_martini.zip',ROOT/'research_data_neu3d'/'coffee_martini.zip',None,None))
def dl(x):
 u,p,want,dig=x
 if p.exists():
  if want:assert p.stat().st_size==want and hashlib.sha256(p.read_bytes()).hexdigest()==dig
  print('existing',p.name,p.stat().st_size,flush=True);return
 h=hashlib.sha256();n=0;tmp=p.with_suffix(p.suffix+'.partial')
 with requests.get(u,stream=True,timeout=(20,120)) as r:
  r.raise_for_status();cl=r.headers.get('content-length')
  with open(tmp,'wb') as fp:
   for b in r.iter_content(4*1024*1024):
    fp.write(b);h.update(b);n+=len(b)
    if p.suffix=='.zip' and n//(100*1024*1024)!=(n-len(b))//(100*1024*1024):print('coffee zip',n,cl,flush=True)
 if want:assert n==want and h.hexdigest()==dig,(p,n,h.hexdigest())
 if cl and r.headers.get('content-encoding','') in ['','identity']:assert n==int(cl),(p,n,cl)
 tmp.rename(p);print('downloaded',p,n,h.hexdigest(),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as p:
 for v in p.map(dl,files):pass
