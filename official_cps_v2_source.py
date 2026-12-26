from pathlib import Path
p=Path('rdna_official_cps.hip');s=p.read_text()
s=s.replace('#ifndef T_EARLY','#ifndef COMPACT_MULT\n#define COMPACT_MULT 0.5f\n#endif\n#ifndef T_EARLY')
s=s.replace('float invlen=rsqrtf(fmaxf(dot3(v,v),1e-12f));float sh[16]','float sv[3]={a[0]-cam[0],a[1]-cam[1],a[2]-cam[2]};float invlen=rsqrtf(fmaxf(dot3(sv,sv),1e-12f));float sh[16]').replace('real_sh(v[0]*invlen,v[1]*invlen,v[2]*invlen,sh,count)','real_sh(sv[0]*invlen,sv[1]*invlen,sv[2]*invlen,sh,count)')
s=s.replace('int tx=(w+tile-1)/tile,ty=(h+tile-1)/tile;\n  x0=max','int tx=(w+tile-1)/tile,ty=(h+tile-1)/tile;float bx=g.rx*sqrtf(COMPACT_MULT),by=g.ry*sqrtf(COMPACT_MULT);\n  x0=max')
s=s.replace('(g.x-g.rx+1)','(g.x-bx+1)').replace('(g.x+g.rx+1)','(g.x+bx+1)').replace('(1-g.y-g.ry)','(1-g.y-by)').replace('(1-g.y+g.ry)','(1-g.y+by)')
s=s.replace('return q<=maxq(g.alpha)+.001f;','return q<=COMPACT_MULT*maxq(g.alpha)+.001f;')
# Original raster terminates before the crossing contribution (black background).
s=s.replace('if(a<ALPHACUT)continue;float w=tr*a;','if(a<ALPHACUT||tr==0)continue;if(tr*(1-a)<T_EARLY){tr=0;continue;}float w=tr*a;')
s=s.replace('if(a<ALPHACUT)continue;float w=tr[i]*a;','if(a<ALPHACUT||tr[i]==0)continue;if(tr[i]*(1-a)<T_EARLY){tr[i]=0;continue;}float w=tr[i]*a;')
s=s.replace('if(op<ALPHACUT)continue;float w=tr[p]*op;','if(op<ALPHACUT||tr[p]==0)continue;if(tr[p]*(1-op)<T_EARLY){tr[p]=0;continue;}float w=tr[p]*op;')
Path('rdna_official_cps_v2.hip').write_text(s)
