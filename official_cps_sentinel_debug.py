from official_cps_exact import *
@torch.no_grad()
def main():
 base,G,C,O,row=setup('sear_steak','rdna_official_cps_v2.dll',-1)
 b=make('baseline',G,C,O,row);s=make('sentinel',G,C,O,row)
 for i in range(0,300,10):
  x=b.render(i/299.,16).clone();y=s.render(i/299.,16).clone();d=(x-y).abs();mx=float(d.max())
  if mx<.5/255:continue
  n=b.pairs;vs=int(s.ranges[-1].item());assert n==vs
  k=b.sorted[:n].clone();q=s.sorted[:n].clone()
  print('frame',i,'max',mx,'PSNR',-10*math.log10(float(d.square().mean())),'valid',n)
  print('proj max diff',float((b.proj-s.proj).abs().max()),'keys neq',int((k!=q).sum()),'major neq',int(((k>>20)!=(q>>20)).sum()))
  mask=torch.where(k!=q)[0];print('first key mismatches',[(int(j),int(k[j]),int(q[j])) for j in mask[:12].cpu()])
  ij=torch.where(d==d.max());print('worst pixel',tuple(int(a[0]) for a in ij))
  break
if __name__=='__main__':main()
