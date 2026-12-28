"""Match temporal centers between 300k count-control and first-frame geometry arm."""
import numpy as np
from stage4_train import ROOT,atomic_npz
out=ROOT/'outputs/stage14_initialization'
with np.load(out/'first300k.npz',allow_pickle=False) as f,np.load(out/'subset300k.npz',allow_pickle=False) as s:
 a={k:f[k].copy() for k in f.files}
 a['mt']=s['mt'][np.random.default_rng(1414).permutation(len(a['mt']))].copy()
 assert np.array_equal(np.sort(a['mt'].flatten()),np.sort(s['mt'].flatten()))
 atomic_npz(out/'first300k_timecontrol.npz',**a)
print('matched temporal center distribution: 300000')
