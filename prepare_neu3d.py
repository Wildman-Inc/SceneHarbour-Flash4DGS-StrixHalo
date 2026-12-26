"""Noncommercial research only: official Meta Neural_3D_Video sear_steak.
Independent LLFF calibration conversion + SIFT triangulation. No upstream 4DGS implementation.
"""
import pathlib,sys,subprocess,json,hashlib,argparse
import numpy as np
from PIL import Image
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor_cv'))
import cv2
def video_decode(path,nframes,stride,res,h,w):
    crop=min(h,w)
    vf=f"select=not(mod(n\\,{stride})),crop={crop}:{crop}:(iw-{crop})/2:(ih-{crop})/2,scale={res}:{res}:flags=lanczos"
    count=(nframes-1)//stride+1
    # Input videos are synchronized and fixed rate; decode only the requested beginning.
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-threads','2','-i',str(path),'-vf',vf,'-frames:v',str(count),'-fps_mode','vfr','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    im=np.frombuffer(result.stdout,np.uint8)
    assert len(im)==count*res*res*3,(path,len(im),count)
    return im.reshape(count,res,res,3).copy()
def project(c,r,f,n):
    # [right, down, toward scene] for pixel-coordinate triangulation.
    rc=r.copy();rc[1]*=-1
    K=np.array([[f,0,n/2-.5],[0,f,n/2-.5],[0,0,1]])
    return K@np.column_stack((rc,-rc@c))
def triangulate(img,C,R,foc,train,anchors):
    sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.02)
    match=cv2.BFMatcher(cv2.NORM_L2)
    n=img.shape[-2];pointsets=[]
    P=[project(c,r,f,n) for c,r,f in zip(C,R,foc)]
    for t in anchors:
        feat={}
        for i in train:
            kp,d=sift.detectAndCompute(cv2.cvtColor(img[i,t],cv2.COLOR_RGB2GRAY),None)
            feat[i]=(np.array([k.pt for k in kp],np.float64),d)
        pts=[];colors=[]
        # Nearest views with distinct baselines; prevent duplicate pair processing.
        pairs=set()
        for i in train:
            ds=np.linalg.norm(C-C[i],axis=1);nbr=sorted([j for j in train if j!=i],key=lambda j:float(ds[j]))[:3]
            for j in nbr:pairs.add(tuple(sorted((i,j))))
        for i,j in sorted(pairs):
            ka,da=feat[i];kb,db=feat[j]
            if da is None or db is None or len(da)<2 or len(db)<2:continue
            good=[]
            for a,b in match.knnMatch(da,db,k=2):
                if a.distance<.78*b.distance:good.append(a)
            if len(good)<12:continue
            x=np.asarray([ka[m.queryIdx] for m in good]);y=np.asarray([kb[m.trainIdx] for m in good])
            H=cv2.triangulatePoints(P[i],P[j],x.T,y.T).T
            valid=np.abs(H[:,3])>1e-8;X=H[:,:3]/np.where(valid,H[:,3],1)[:,None]
            xa=(X-C[i])@R[i].T;xb=(X-C[j])@R[j].T
            axy=np.stack([xa[:,0]/np.maximum(xa[:,2],1e-6)*foc[i]+n/2-.5,-xa[:,1]/np.maximum(xa[:,2],1e-6)*foc[i]+n/2-.5],1)
            bxy=np.stack([xb[:,0]/np.maximum(xb[:,2],1e-6)*foc[j]+n/2-.5,-xb[:,1]/np.maximum(xb[:,2],1e-6)*foc[j]+n/2-.5],1)
            goodmask=valid&(xa[:,2]>3)&(xb[:,2]>3)&(xa[:,2]<65)&(xb[:,2]<65)&(np.linalg.norm(axy-x,axis=1)<2.5)&(np.linalg.norm(bxy-y,axis=1)<2.5)
            ij=np.clip(np.round(x[goodmask]).astype(int),0,n-1)
            pts.extend(X[goodmask]);colors.extend(img[i,t,ij[:,1],ij[:,0]]/255.)
        points=np.asarray(pts,np.float32);clr=np.asarray(colors,np.float32)
        assert len(points)>100,(t,len(points))
        pointsets.append((points,clr));print('triangulated anchors',t,len(points),flush=True)
    return pointsets
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--res',type=int,default=112);ap.add_argument('--frames',type=int,default=60);ap.add_argument('--stride',type=int,default=5);ap.add_argument('--max-cam',type=int,default=12);ap.add_argument('--name',default='sear_steak_pilot');a=ap.parse_args()
    src=ROOT/'research_data_neu3d/sear_steak';poses=np.load(src/'poses_bounds.npy')[:,:15].reshape(-1,3,5)
    vids=sorted(src.glob('cam*.mp4'));assert len(vids)==len(poses)==21
    # cam00 is the canonical held-out camera; choose evenly distributed training cameras.
    train0=np.unique(np.round(np.linspace(1,len(vids)-1,a.max_cam)).astype(int));ids=np.concatenate(([0],train0))
    data=[];C=[];R=[];F=[]
    for i in ids:
        pose=poses[i];h,w,f=pose[:,4];h=int(h);w=int(w);C.append(pose[:,3]);R.append(np.stack([pose[:,1],-pose[:,0],-pose[:,2]]));F.append(f*512/min(h,w))
        data.append(video_decode(vids[i],a.frames,a.stride,512,h,w));print('decoded',vids[i].name,flush=True)
    imgs=np.stack(data);C=np.asarray(C);R=np.asarray(R);F=np.asarray(F);times=np.arange(imgs.shape[1],dtype=np.float32)*a.stride/max(1,(imgs.shape[1]-1)*a.stride)
    assert (np.abs(np.linalg.det(R)+1)<1e-3).all() or (np.abs(np.linalg.det(R)-1)<1e-3).all()
    anchors=[0,len(times)//2,len(times)-1];points=triangulate(imgs,C,R,F,list(range(1,len(ids))),anchors)
    merged=np.concatenate([x for x,_ in points]);origin=np.median(merged,axis=0);dd=np.linalg.norm(merged-origin,axis=1)
    scale=max(1.,float(np.quantile(dd,.90))/1.7)
    print('scene origin/scale',origin.tolist(),scale,flush=True)
    rng=np.random.default_rng(880);mu=[];mt=[];color=[]
    for (p,clr),t in zip(points,anchors):
        q=(p-origin)/scale;good=np.linalg.norm(q,axis=-1)<4.8;q=q[good];clr=clr[good]
        # Deduplicate in 3D using a small spatial voxel at each anchor.
        _,indices=np.unique(np.round(q/.025).astype(int),axis=0,return_index=True)
        indices=np.asarray(indices);rng.shuffle(indices)
        q=q[indices];clr=clr[indices]
        mu.append(q);mt.append(np.full((len(q),1),times[t],np.float32));color.append(clr)
    mu=np.concatenate(mu).astype('f');mt=np.concatenate(mt).astype('f');color=np.concatenate(color).astype('f')
    rows=[];cams=[];rots=[];focs=[];ts=[];tr=[]
    for i in range(len(ids)):
        for j,t in enumerate(times):
            rows.append(cv2.resize(imgs[i,j],(a.res,a.res),interpolation=cv2.INTER_AREA)/255.);cams.append((C[i]-origin)/scale);rots.append(R[i]);focs.append(F[i]*2/512);ts.append(t);tr.append(i!=0)
    out=ROOT/'research_data_neu3d'/a.name;out.mkdir(exist_ok=True)
    np.savez_compressed(out/'views.npz',images=np.array(rows,dtype='f'),camera=np.array(cams,dtype='f'),rot=np.array(rots,dtype='f'),focal=np.array(focs,dtype='f'),time=np.array(ts,dtype='f'),train=np.array(tr),init_mu=mu,init_mt=mt,init_color=color)
    # Local-only preview and metadata for validation. Do not redistribute NC dataset.
    Image.fromarray(imgs[0,0]).save(out/'holdout_first.png')
    meta={'dataset':'Neural 3D Video Sear Steak','source':'https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0','license':'CC-BY-NC-4.0, research evaluation only','official_asset_bytes':(ROOT/'research_data_neu3d/sear_steak.zip').stat().st_size,'original_resolution':[2704,2028],'selected_camera_ids':[vids[i].stem for i in ids],'holdout':'cam00','frame_indices':list(range(0,a.frames,a.stride)),'processed_res':a.res,'center_crop':True,'original_frame_rate':30,'triangulated_points':len(mu),'world_origin':origin.tolist(),'world_scale':scale,'normalized_focal_range':[float(min(focs)),float(max(focs))]}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));print('NEU3D',json.dumps(meta),flush=True)
if __name__=='__main__':main()
