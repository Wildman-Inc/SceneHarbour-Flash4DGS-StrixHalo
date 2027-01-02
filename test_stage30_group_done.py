import numpy as np
rng = np.random.default_rng(301)
def blend(a, color, early):
    # Native half transmittance/weight and float accumulation; compare same
    # arithmetic with vs without packet-level termination.
    T=np.full(128,128,dtype=np.float16); rgb=np.zeros((128,3),np.float32)
    for i in range(a.shape[0]):
        alpha=np.where(a[i]<np.float16(1/255),np.float16(0),a[i])
        w=np.asarray(T*alpha,dtype=np.float16); after=np.asarray(T-w,dtype=np.float16)
        closed=after<np.float16(.0128);w=np.where(closed,np.float16(0),w);T=np.where(closed,np.float16(0),after)
        rgb += w.astype(np.float32)[:,None]*color[i]
        if early and (i+1)%32==0 and not T.any(): break
    return rgb
cases=0
for n in [0,1,31,32,33,127,128,129,512,2048]:
  for mode in range(3):
    a=rng.uniform(0,.99,(n,128)).astype(np.float16)
    if mode==1:a[:]=np.float16(.8)
    if mode==2:a[:,0::3]=0
    c=rng.uniform(0,1,(n,3)).astype(np.float32)
    assert np.array_equal(blend(a,c,True),blend(a,c,False))
    cases+=1
print('group done cases',cases,'all identical')
