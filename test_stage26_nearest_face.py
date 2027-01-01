"""Stage26 mathematical diagnostic, not part of the inference pipeline."""
import numpy as np
r=np.random.default_rng(17)
n=1_000_000
a=np.exp(r.uniform(-3,3,n))
c=np.exp(r.uniform(-3,3,n))
b=np.sqrt(a*c)*r.uniform(-.999,.999,n)
ax,bx=np.sort(r.uniform(-5,5,(2,n)),axis=0)
ay,by=np.sort(r.uniform(-5,5,(2,n)),axis=0)
def q(x,y):
    return a*x*x+2*b*x*y+c*y*y
reference=np.minimum.reduce([
    q(ax,np.clip(-b*ax/c,ay,by)),q(bx,np.clip(-b*bx/c,ay,by)),
    q(np.clip(-b*ay/a,ax,bx),ay),q(np.clip(-b*by/a,ax,bx),by)])
xx=np.where(ax>0,ax,bx)
yy=np.where(ay>0,ay,by)
qx=np.where((ax>0)|(bx<0),q(xx,np.clip(-b*xx/c,ay,by)),np.inf)
qy=np.where((ay>0)|(by<0),q(np.clip(-b*yy/a,ax,bx),yy),np.inf)
inside=(ax<=0)&(bx>=0)&(ay<=0)&(by>=0)
reference=np.where(inside,0.,reference)
nearest=np.where(inside,0.,np.minimum(qx,qy))
delta=np.abs(reference-nearest)
print(f"random positive-definite {n}; max difference {delta.max():.17g}; mismatches >1e-10 {np.count_nonzero(delta>1e-10)}")
assert np.all(delta<=1e-10)
