import numpy as np,math
from stage4_train import ROOT,atomic_npz
o=ROOT/'outputs/stage14_initialization'
with np.load(o/'first300k_spatial_knn.npz',allow_pickle=False) as z,np.load(o/'first300k.npz',allow_pickle=False) as u:
 a={k:z[k].copy() for k in z.files};a['mt']=u['mt'].copy();a['opacity'].fill(np.float32(math.log(.1/.9)));atomic_npz(o/'first300k_reference_recipe.npz',**a)
print('official recipe-inspired independent seed ready')
