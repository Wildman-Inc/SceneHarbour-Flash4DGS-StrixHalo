"""Hybrid training-only dense stereoscopic seed plus D prior where full coverage is absent."""
import json,numpy as np
from scipy.spatial import cKDTree
from stage4_train import ROOT,atomic_npz
def main():
    base=ROOT/'outputs/stage14_initialization/first300k_spatial_knn.npz';m=ROOT/'outputs/stage16_init/dense_stereo_D_matched.npz';out=ROOT/'outputs/stage16_init'
    with np.load(base,allow_pickle=False) as z:arr={k:z[k].copy() for k in z.files}
    rng=np.random.default_rng(16)
    with np.load(m,allow_pickle=False) as z:
        d,_=cKDTree(z['mu']).query(arr['mu'],k=1,workers=8)
        far=np.flatnonzero(d>.05);near=np.flatnonzero(d<=.05)
        assert len(far)<300000 and len(near)>0
        # Preserve provenance of coverage-only points exactly; replace the matched region
        # with stereo geometry. Uniform random sampling in that region is deterministic.
        remain=300000-len(far);take=rng.choice(len(z['mu']),remain,replace=False)
        xyz=np.concatenate((arr['mu'][far],z['mu'][take]));rgb=np.concatenate((arr['coefficients'][arr['offsets'][far]],z['coefficients'][z['offsets'][take]]))
        # A fixed random permutation removes time correlation with source subset without
        # changing the matched D temporal multiset or opacity.
        perm=rng.permutation(len(xyz));xyz=xyz[perm];rgb=rgb[perm]
    dd,_=cKDTree(xyz).query(xyz,k=4,workers=8);scale=np.sqrt(np.maximum(1e-7,np.mean(dd[:,1:]**2,1)))
    arr.update(mu=xyz,coefficients=rgb.astype('f'),ls=np.log(np.repeat(scale[:,None],3,1)).astype('f'))
    atomic_npz(out/'dense_hybrid_D_matched.npz',**arr)
    report={'D_source_count':len(far),'M_source_count':remain,'distance_threshold':.05,'D_to_M_quantile':np.quantile(d,[.1,.5,.9,.99]).tolist(),'scale_quantiles':np.quantile(scale,[.01,.5,.99]).tolist(),'method':'coverage-aware first-frame fusion; D points more than .05 from validated SGBM seed retained, same D opacity/time multiset'}
    (out/'hybrid_report.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
