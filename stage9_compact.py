"""Train-only model compaction sweep; final holdout only after selection."""
from pathlib import Path
import argparse,json,math,time,numpy as np,torch
from stage4_train import ROOT,KEYS,BANDS,D,H,W,Rig,Native,cov_factor,atomic_json,atomic_npz
from official_cps_exact import Tuned,Indexed,profile
from official_cps_benchmark import measure
from stage4_evaluate import holdout_camera

def arrays(z,keep,levels):
 ids=np.flatnonzero(keep);lv=levels[ids];counts=np.asarray(BANDS)[lv]
 off=np.r_[0,np.cumsum(counts)].astype(np.int32);cf=np.empty((int(off[-1]),3),np.float32)
 for level,count in enumerate(BANDS):
  k=np.flatnonzero(lv==level)
  if len(k):cf[off[k,None]+np.arange(count)]=z['coefficients'][z['offsets'][ids[k],None]+np.arange(count)]
 data={k:z[k][ids] for k in (*[k for k in KEYS if k!='beta'],'static')}
 data.update(levels=lv.astype(np.uint8),offsets=off,coefficients=cf,format='independent-4dgs-cps-v1')
 return data

def native(z):
 p={k:torch.as_tensor(z[k],device=D) for k in KEYS if k!='beta'};L=cov_factor(p);C=(L@L.transpose(-1,-2)).reshape(-1,9)
 return torch.cat((p['mu'],p['mt'],p['vel'],(-p['lt']).exp(),p['opacity'].sigmoid(),C),-1).contiguous(),torch.as_tensor(z['coefficients'],device=D).contiguous(),torch.as_tensor(z['offsets'],device=D,dtype=torch.int32).contiguous()

@torch.no_grad()
def train_quality(data,rig):
 G,C,O=native(data);r=Native(G,C,O,h=H,w=W,dll='rdna_official_cps_sentinel.dll',mode=-1);errors=[]
 for i,t in rig.val:
  r.cam=rig.c[i];r.R=rig.R[i];r.focal=float(rig.f[i]);im=r.render(t/299.,16).clamp(0,1)
  gt=torch.as_tensor(np.array(rig.images[i][t]),device=D,dtype=torch.float32)/255.
  errors.append(float((im-gt).square().mean()))
 return float(np.mean(-10*np.log10(np.maximum(errors,1e-12))))

def row_for(rig):
 i=0;R=rig.R[i].cpu().numpy().copy();R[1]*=-1
 return {'position':rig.c[i].cpu().numpy().tolist(),'rotation':R.T.tolist(),'width':W,'height':H,'fx':float(rig.f[i])*H/2,'fy':float(rig.f[i])*H/2}

def reduce_timing(t):
 return {k:v for k,v in t.items() if not k.endswith('_ms_per_frame')}

@torch.no_grad()
def speed(data,row,with_profile=False,bins=128,mode=-1):
 G,C,O=native(data);r=Indexed(G,C,O,row,bins=bins,mode=mode);t=measure(r,16,4)
 ret=reduce_timing(t);ret['index_setup_seconds']=r.setup_seconds
 ret['gpu_p95_ms']=float(np.percentile(np.asarray(t['gpu_stream_ms_per_frame']).ravel(),95));ret['e2e_p95_ms']=float(np.percentile(np.asarray(t['e2e_ms_per_frame']).ravel(),95))
 if with_profile:ret['profile_ms_median']=profile(r,np.arange(0,300,10)/299.)
 return ret

def candidates(z):
 n=len(z['levels']);lv=z['levels'].copy();alpha=1/(1+np.exp(-z['opacity'].flatten()));sigma=np.exp(z['lt'].flatten())
 # Rough contribution rank, not an exact visibility bound. No image or holdout labels.
 extent=np.exp(z['ls']).mean(1);weight=alpha*extent**2*np.where(z['static'],1,np.minimum(1,2*sigma))
 order=np.argsort(weight)
 tail=np.zeros((n,len(BANDS)),np.float32)
 for level,count in enumerate(BANDS):
  ids=np.flatnonzero(lv==level)
  if not len(ids):continue
  vals=z['coefficients'][z['offsets'][ids,None]+np.arange(count)]
  for lower in range(level):
   tail[ids,lower]=np.max(np.abs(vals[:,BANDS[lower]:]),axis=(1,2))*alpha[ids]
 for thresh in (0.001,0.003,0.006,0.012,0.025,0.05):
  small=lv.copy()
  for lower in reversed(range(len(BANDS)-1)):
   chosen=(lv>lower)&(tail[:,lower]<thresh);small[chosen]=lower
  yield f'sh_{thresh}',np.ones(n,bool),small
 for frac in (.05,.10,.20,.30,.40):
  keep=np.ones(n,bool);keep[order[:int(n*frac)]]=False
  yield f'point_{frac}',keep,lv
 for frac,thresh in ((.10,.006),(.20,.006),(.30,.012),(.40,.012)):
  keep=np.ones(n,bool);keep[order[:int(n*frac)]]=False
  small=lv.copy()
  for lower in reversed(range(len(BANDS)-1)):small[(lv>lower)&(tail[:,lower]<thresh)]=lower
  yield f'combined_{frac}_{thresh}',keep,small

@torch.no_grad()
def final(data,out,bins=128,mode=-1):
 G,C,O=native(data);row=holdout_camera();ref=Tuned(G,C,O,row,dll='rdna_official_cps_sentinel.dll');r=Indexed(G,C,O,row,bins=bins,mode=mode)
 from stage4_evaluate import DATA
 gt=np.load(DATA/'official_flash4dgs/sear_steak/cam00_rgb_1352x1014.npy',mmap_mode='r');errors=[];deltas=[];rms=[]
 for i in range(300):
  t=i/299.;b=ref.render(t,16).clone();im=r.render(t,16);d=(im-b).abs();deltas.append(float(d.max()));rms.append(float(d.square().mean().sqrt()))
  g=torch.as_tensor(np.array(gt[i]),device=D,dtype=torch.float32)/255.;errors.append(float((im.clamp(0,1)-g).square().mean()))
 t=measure(r,16,4);doc={'resolution':[W,H],'holdout':'cam00 all 300 frames, train-side-selected model only','frames':300,'mean_psnr_db':float(np.mean(-10*np.log10(np.maximum(errors,1e-12)))),'mean_rgb_mse':float(np.mean(errors)),'timing':reduce_timing(t),'gpu_p95_ms':float(np.percentile(np.asarray(t['gpu_stream_ms_per_frame']).ravel(),95)),'e2e_p95_ms':float(np.percentile(np.asarray(t['e2e_ms_per_frame']).ravel(),95)),'parity':{'frames':300,'max_delta':max(deltas),'max_rmse':max(rms),'quality_pass':max(deltas)<.5/255 and max(rms)<1e-4},'index_setup_seconds':r.setup_seconds,'bins':bins,'mode':mode}
 assert doc['parity']['quality_pass'];atomic_json(out/'final_summary.json',doc);print('FINAL',doc,flush=True)

@torch.no_grad()
def renderer_sweep(data,row):
 G,C,O=native(data);ref=Indexed(G,C,O,row,bins=128,mode=-1);ts=np.arange(0,300,10)/299.
 refs=[ref.render(float(t),16).clone() for t in ts];torch.cuda.synchronize()
 out=[]
 for bins,mode in [(128,-1),(64,-1),(256,-1),(512,-1)]+[(128,x) for x in range(6)]:
  r=Indexed(G,C,O,row,bins=bins,mode=mode)
  de=[];rm=[]
  for t,b in zip(ts,refs):
   im=r.render(float(t),16);d=(im-b).abs();de.append(float(d.max()));rm.append(float(d.square().mean().sqrt()))
  v={'bins':bins,'mode':mode,'max_delta':max(de),'max_rmse':max(rm),'quality_pass':max(de)<.5/255 and max(rm)<1e-4}
  if v['quality_pass']:
   times=measure(r,16,4);v['timing']=reduce_timing(times)
  out.append(v);print('RENDERER_VARIANT',v,flush=True)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',default='stage8_coverage_2500');a=p.parse_args();torch.set_num_threads(4)
 out=ROOT/'outputs'/'stage9_compact';out.mkdir(exist_ok=False)
 z=dict(np.load(ROOT/'outputs'/a.source/'best_4dgs.npz',allow_pickle=False));rig=Rig();rig.val=rig.val+rig.probe_val;row=row_for(rig)
 controls={}
 for name in ('stage6_finetune_2k','stage7_time_split_3k'):
  if name==a.source:continue
  v=dict(np.load(ROOT/'outputs'/name/'best_4dgs.npz',allow_pickle=False))
  controls[name]=speed(v,row,True);print('CONTROL',name,controls[name],flush=True);del v
 q0=train_quality(z,rig);base=speed(z,row,True);log=[{'name':'baseline','train_psnr_db':q0,'N':len(z['levels']),'coeff_rows':len(z['coefficients']),'timing':base}]
 print('BASELINE',log[0],flush=True);atomic_json(out/'progress.json',{'source':a.source,'candidates':log})
 best=base['gpu_stream_fps'];selected='baseline';bestdata=None
 for name,keep,lv in candidates(z):
  data=arrays(z,keep,lv);q=train_quality(data,rig);entry={'name':name,'train_psnr_db':q,'loss_db':q0-q,'N':len(data['levels']),'coeff_rows':len(data['coefficients']),'quality_gate':q>=q0-.05}
  if entry['quality_gate']:
   t=speed(data,row);entry['timing']=t
   if t['gpu_stream_fps']>best*1.01:
    best=t['gpu_stream_fps'];selected=name;bestdata=data;atomic_npz(out/'best_4dgs.npz',**data)
  log.append(entry);print('CANDIDATE',entry,flush=True);atomic_json(out/'progress.json',{'source':a.source,'candidates':log,'selected':selected})
 # Confirm compact model first under same renderer. If not repeatable, retain base.
 control=speed(z,row,True)
 if bestdata is not None:
  confirm=speed(bestdata,row,True)
  gain=confirm['gpu_stream_fps']/control['gpu_stream_fps']-1
  if gain<.02:selected='baseline';bestdata=None
 else:gain=0.
 model=z if bestdata is None else bestdata
 # Exact renderer-only variants; use train-side parity and throughput for selection.
 variants=renderer_sweep(model,row)
 opt=max((v for v in variants if v['quality_pass']),key=lambda v:v['timing']['gpu_stream_fps'])
 confirm=speed(model,row,True,opt['bins'],opt['mode']);control=speed(z,row,True)
 improvement=confirm['gpu_stream_fps']/control['gpu_stream_fps']-1
 result={'source':a.source,'controls':controls,'candidates':log,'selected':selected,'compaction_repeat_gain':gain,'renderer_variants':variants,'selected_renderer':{'bins':opt['bins'],'mode':opt['mode']},'confirmed_selected':confirm,'confirmed_baseline':control,'confirmed_gpu_gain':improvement,'accepted':improvement>=.02}
 atomic_json(out/'summary.json',result)
 if result['accepted']:final(model,out,opt['bins'],opt['mode'])
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
