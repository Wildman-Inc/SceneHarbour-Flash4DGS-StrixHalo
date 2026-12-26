from pathlib import Path
s=Path('rdna_official_cps_opt.hip').read_text()
# Keep the exact compact ellipse predicate in emission. The first pass now counts the
# inexpensive bounding rectangles. Invalid rectangle candidates get the UINT64_MAX
# sentinel; the terminal tile lower-bound ignores those entries, preserving all valid lists.
old='long long ntiles=0;for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)ntiles+=hit_tile(gs[i],x,y,h,w,tile);counts[i]=ntiles;'
new='counts[i]=(long long)max(0,x1-x0+1)*max(0,y1-y0+1);'
assert old in s;s=s.replace(old,new)
old='for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)if(hit_tile(gs[i],x,y,h,w,tile))keys[k++]=((uint64_t)(y*tx+x)<<51)|low;'
new='''// Every slot receives a key. Exact ellipse test is unchanged.
  Proj g=gs[i];
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)
     keys[k++]=hit_tile(g,x,y,h,w,tile)?(((uint64_t)(y*tx+x)<<51)|low):~0ull;'''
assert old in s;s=s.replace(old,new)
s=s.replace('if(i==nt){starts[i]=n;return;}uint64_t key=(uint64_t)i<<51;','uint64_t key=(uint64_t)i<<51;')
Path('rdna_official_cps_sentinel.hip').write_text(s)
