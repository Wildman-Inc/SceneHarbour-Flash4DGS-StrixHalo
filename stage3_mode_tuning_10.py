from stage3_evaluate import *
import time,json
@torch.no_grad()
def main():
 path=ROOT/'outputs/stage3_pruned_14336_cost6/verified_4dgs.npz';m=load_model(path);zz=np.load(path)
 z=np.load(ROOT/'research_data_neu3d/sear_steak_full/views.npz');ids=np.flatnonzero(~z['train']);ts=z['time'][ids][::2]
 C=torch.tensor(z['camera'][ids[0]],device='cuda');R=torch.tensor(z['rot'][ids[0]],device='cuda');F=float(z['focal'][ids[0]])
 G=torch.cat([m.mu,m.mt,m.vel,(-m.lt.clamp(-4,1.)).exp(),m.opacity.sigmoid(),m.cov().reshape(-1,9)],-1).contiguous();coeff=torch.tensor(zz['coefficients'],device='cuda').contiguous();off=torch.tensor(zz['offsets'],device='cuda').contiguous()
 def make(dll):
  r=Native(G,coeff,off,1014,1014,dll,micro=True);r.cam=C;r.R=R;r.focal=F;return r
 ref=Native(G,coeff,off,1014,1014,'rdna_inference_v5.dll');ref.cam=C;ref.R=R;ref.focal=F
 base=[ref.render(float(t),32).clone() for t in ts]
 out={}
 for tag in ('1em5','5em5','1em4'):
  dll='rdna_alpha_'+tag+'.dll';r=make(dll);d=ct.CDLL(str(ROOT/dll));fn=d.rdna_compose_micro
  fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
  for mode in (1,2,4,3,5,0):
   r.comp=lambda *args:fn(*args[:-2],mode,args[-1])
   errs=[];rms=[]
   for t,b in zip(ts,base):
    delta=(r.render(float(t),32)-b).abs();errs.append(float(delta.max()));rms.append(float(delta.square().mean().sqrt()))
   v=benchmark(r,32,10);full=[]
   for _ in range(3):
    t0=time.perf_counter()
    for t in ts:r.render(float(t),32)
    torch.cuda.synchronize();full.append((time.perf_counter()-t0)*1000/len(ts))
   v.update(full_timeline_fps=1000/float(np.median(full)),max_delta=max(errs),max_rmse=max(rms),quality_pass=max(errs)<.5/255 and max(rms)<1e-4)
   out[tag+':'+str(mode)]=v;print(tag,mode,json.dumps(v),flush=True)
   (ROOT/'rocm_upgrade_10_2/stage3_mode_tuning_10.json').write_text(json.dumps(out,indent=2))
main()
