"""Paired same-weight test of released Stage14 wave6_c1 on train-selected D model."""
from stage14_inference_bench import *
from stage9_compact import native
from stage4_evaluate import holdout_camera
@torch.no_grad()
def main():
 out=ROOT/'outputs'/'stage14_inference';out.mkdir(exist_ok=True)
 zpath=ROOT/'outputs'/'stage14_selected_full_7k'/'best_4dgs.npz'
 with np.load(zpath,allow_pickle=False) as z:data=dict(z)
 G,C,O=native(data);row=holdout_camera();row['img_name']='cam00_0000'
 z=np.load(DATA/'sear_steak_full/views.npz',allow_pickle=False);cams={}
 for i,(C0,R0,fo) in enumerate(zip(z['camera'],z['rot'],z['focal'])):
  rc=R0.copy();rc[1]*=-1;k=f'cam{i:02d}_0000';cams[k]={'img_name':k,'position':C0.tolist(),'rotation':rc.T.tolist(),'width':W,'height':H,'fx':float(fo)*H/2,'fy':float(fo)*H/2}
 poses=get_moving_poses(row,cams);gt=np.load(DATA/'official_flash4dgs'/'sear_steak'/'cam00_rgb_1352x1014.npy',mmap_mode='r')
 config=(6,1);base=Indexed(G,C,O,row,bins=128);test=make14(G,C,O,row,config,initial=620000)
 ga=parity_sample(base,test,list(range(300)),targets=gt);mg=parity_sample(base,test,list(range(300)),poses)
 exact=lambda g:g['pass_gate'] and g['max_delta']==0. and g['max_rmse']==0.
 result={'model':'Stage14 D train-selected 7000-step model','config':config,'fixed_gate':ga,'moving_gate':mg,'timing':None}
 if exact(ga) and exact(mg):
  base.set_camera(row);test.set_camera(row);result['timing']={'fixed':measure_pair_full(base,test,reverse=True),'moving':measure_pair_full(base,test,poses,reverse=True)}
 (out/'independent_stage14_release_paired.json').write_text(json.dumps(result,indent=2));print('INDEPENDENT D RELEASE',result,flush=True)
if __name__=='__main__':
 torch.set_num_threads(4);assert torch.version.hip and torch.cuda.is_available();main()
