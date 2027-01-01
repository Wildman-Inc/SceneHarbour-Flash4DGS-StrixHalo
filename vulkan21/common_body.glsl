struct Proj { float x,y,ia,ib,ic,z,alpha,r,g,b,rx,ry; };
layout(std140,binding=8) uniform Frame {
 vec4 cam; vec4 r0; vec4 r1; vec4 r2;
 float t; float focal; uint n; uint ofs; uint w; uint h; uint tilesX; uint tilesY;
} pc;
layout(std430,binding=0) readonly buffer Geom {float G[];};
layout(std430,binding=1) readonly buffer Coeff {float C[];};
layout(std430,binding=2) readonly buffer Offsets {int O[];};
layout(std430,binding=3) readonly buffer Index {int I[];};
#ifdef RASTER_READ
layout(std430,binding=4) readonly buffer Projected {Proj P[];};
#else
layout(std430,binding=4) buffer Projected {Proj P[];};
#endif
layout(std430,binding=5) buffer Counts {uint N[];};
layout(std430,binding=6) buffer Lists {uint L[];};
layout(std430,binding=7) buffer Img {float RGB[];};
const float AC=1.0/255.0;
#ifndef TILE_CAP
#define TILE_CAP 4096
#endif
#ifndef SHARDS
#define SHARDS 1
#endif
const uint CAP=TILE_CAP;
float maxq(float a){return clamp(-2.*log(AC/max(a,AC)),0.,40.);}
