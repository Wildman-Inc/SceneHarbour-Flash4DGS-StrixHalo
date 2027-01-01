#version 450
#extension GL_GOOGLE_include_directive : require
#define RASTER_READ
#include "common_body.glsl"
layout(std430,binding=10) readonly buffer Flat {uvec2 pairs[];};
layout(location=0) flat out vec4 p0;
layout(location=1) flat out vec4 p1;
layout(location=2) flat out vec4 p2;
void main(){
 uvec2 pair=pairs[gl_InstanceIndex];Proj g=P[pair.y];uint tx=pair.x%pc.tilesX,ty=pair.x/pc.tilesX;
 float ww=pc.w,hh=pc.h;
 float x0=max(float(tx*16),(.5*(g.x-g.rx+1.))*ww),x1=min(float(min((tx+1)*16,pc.w)),(.5*(g.x+g.rx+1.))*ww);
 float y0=max(float(ty*16),(.5*(1.-g.y-g.ry))*hh),y1=min(float(min((ty+1)*16,pc.h)),(.5*(1.-g.y+g.ry))*hh);
 // Expand by a tiny subpixel tolerance; fragment test preserves exact AABB.
 x0=max(float(tx*16),x0-.001);x1=min(float(min((tx+1)*16,pc.w)),x1+.001);
 y0=max(float(ty*16),y0-.001);y1=min(float(min((ty+1)*16,pc.h)),y1+.001);
 if(x0>x1||y0>y1){gl_Position=vec4(2.,2.,0.,1.);return;}
 float x=(gl_VertexIndex&1)!=0?x1:x0,y=(gl_VertexIndex&2)!=0?y1:y0;
 gl_Position=vec4(x/ww*2.-1.,y/hh*2.-1.,0.,1.);
 p0=vec4(g.x,g.y,g.rx,g.ry);p1=vec4(g.ia,g.ib,g.ic,g.alpha);p2=vec4(g.r,g.g,g.b,0.);
}
