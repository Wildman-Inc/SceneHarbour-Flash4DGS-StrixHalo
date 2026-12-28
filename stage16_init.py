"""Stage16 train-only fixed-pose dense stereo fusion CPU fallback for COLMAP CUDA.
Same first-frame protocol and 300k cap; independent rectified SGBM, not exact COLMAP.
"""
import json,time,math,numpy as np
from scipy.spatial import cKDTree
from stage4_init import BASE,ROOT,cv2
from stage4_train import atomic_npz
def main():
    cv2.setNumThreads(8);out=ROOT/'outputs/stage16_init';out.mkdir(exist_ok=True);assert not (out/'report.json').exists()
    q=np.load(BASE/'calibration_train.npz');names=q['camera_names'].tolist();assert 'cam00' not in names and len(names)==20
    C=q['camera'].astype('d');R=q['rot'].astype('d');R[:,1,:]*=-1
    f=q['focal']*1014/2;W,H=1352,1014;K=np.stack([np.array([[ff,0,W/2-.5],[0,ff,H/2-.5],[0,0,1.]]) for ff in f])
    im=[np.asarray(np.load(BASE/f'{n}_rgb_1352x1014.npy',mmap_mode='r')[0]) for n in names];gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in im]
    P=[];RGB=[];info=[];seen=set();tick=time.perf_counter()
    for i in range(len(C)):
        d=np.linalg.norm(C-C[i],axis=1);vec=(C-C[i])@R[i].T
        order=sorted(range(len(C)),key=lambda j:abs(float(d[j])-.22))
        js=[j for j in order if j!=i and .055<d[j]<.55 and abs(vec[j,0])>1.6*abs(vec[j,1])]
        if not js:continue
        j=js[0];pair=tuple(sorted((i,j)))
        if pair in seen:continue
        seen.add(pair)
        ri,rj,p1,p2,Q,roi1,roi2=cv2.stereoRectify(K[i],np.zeros(5),K[j],np.zeros(5),(W,H),R[j]@R[i].T,(R[j]@(C[i]-C[j])).reshape(3,1),flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
        if abs(p2[0,3])<abs(p2[1,3]):continue
        mi=cv2.initUndistortRectifyMap(K[i],None,ri,p1,(W,H),cv2.CV_32FC1);mj=cv2.initUndistortRectifyMap(K[j],None,rj,p2,(W,H),cv2.CV_32FC1)
        a=cv2.remap(gray[i],*mi,cv2.INTER_LINEAR);b=cv2.remap(gray[j],*mj,cv2.INTER_LINEAR)
        n=int(np.ceil(min(512,max(128,abs(p2[0,3])/.35))/16)*16)
        sign=1 if p2[0,3]<0 else -1
        def match(g1,g2,s):
            md=0 if s==1 else -n
            m=cv2.StereoSGBM_create(minDisparity=md,numDisparities=n,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,speckleWindowSize=60,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            return m.compute(g1,g2).astype('f')/16
        disp=match(a,b,sign);back=match(b,a,-sign)
        y,x=np.indices((H,W));xr=np.rint(x-disp).astype('i');valid=(xr>=0)&(xr<W)&(sign*disp>1)&(np.abs(disp+back[y,np.clip(xr,0,W-1)])<1.5)
        xyz=cv2.reprojectImageTo3D(disp,Q);valid &= (xyz[:,:,2]>.2)&(xyz[:,:,2]<9)&np.isfinite(xyz).all(2)
        # Exact calibrated world conversion and color from first exposure.
        xyz=xyz[valid]@ri@R[i]+C[i];rgb=cv2.remap(im[i],*mi,cv2.INTER_LINEAR)[valid]
        good=np.isfinite(xyz).all(1)&(np.linalg.norm(xyz,axis=1)<30)
        P.append(xyz[good].astype('f'));RGB.append(rgb[good])
        info.append({'pair':[names[i],names[j]],'n':int(good.sum()),'baseline':float(d[j]),'disparities':n});print(info[-1],flush=True)
    P=np.concatenate(P);RGB=np.concatenate(RGB);n0=len(P)
    # 3.5mm voxel fusion, centroid/color means; reject isolation via 3-neighbour support.
    vox=np.round(P/.0035).astype('i');_,inv,cnt=np.unique(vox,axis=0,return_inverse=True,return_counts=True)
    xyz=np.stack([np.bincount(inv,weights=P[:,k])/cnt for k in range(3)],1).astype('f')
    rgb=np.stack([np.bincount(inv,weights=RGB[:,k])/cnt for k in range(3)],1).astype('f')/255
    dd,_=cKDTree(xyz).query(xyz,k=4,workers=8);keep=(dd[:,3]<.035)&np.isfinite(dd[:,3]);xyz=xyz[keep];rgb=rgb[keep];assert len(xyz)>=300000,len(xyz)
    take=np.random.default_rng(0).choice(len(xyz),300000,replace=False);xyz=xyz[take];rgb=rgb[take];dd,_=cKDTree(xyz).query(xyz,k=4,workers=8);scale=np.sqrt(np.maximum(1e-7,np.mean(dd[:,1:]**2,1)))
    with np.load(ROOT/'outputs/stage14_initialization/first300k_spatial_knn.npz',allow_pickle=False) as z:arr={k:z[k].copy() for k in z.files}
    arr.update(mu=xyz,coefficients=((rgb-.5)/.282094791773878).astype('f'),ls=np.log(np.repeat(scale[:,None],3,1)).astype('f'))
    atomic_npz(out/'dense_stereo_D_matched.npz',**arr)
    arr['opacity'].fill(np.log(.1/.9));arr['mt']=np.random.default_rng(1304).uniform(-.1,1.1,(len(xyz),1)).astype('f');atomic_npz(out/'dense_stereo_official_initialization.npz',**arr)
    report={'raw':n0,'voxel':len(cnt),'after_isolation':len(keep.nonzero()[0]),'selected':len(xyz),'scales':np.quantile(scale,[.01,.5,.99]).tolist(),'pairs':info,'seconds':time.perf_counter()-tick,'method':'CPU SGBM known poses, first train timestamp, LR consistency, fused voxels, KNN3; CUDA COLMAP unavailable'}
    (out/'report.json').write_text(json.dumps(report,indent=2));print('COMPLETE',report,flush=True)
if __name__=='__main__':main()
