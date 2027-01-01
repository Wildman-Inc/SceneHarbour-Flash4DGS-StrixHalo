#version 450
#extension GL_GOOGLE_include_directive : require
#include "common_body.glsl"
layout(location=0) flat in vec4 p0;
layout(location=1) flat in vec4 p1;
layout(location=2) flat in vec4 p2;
layout(location=0) out vec4 color;
void main(){
 float px=gl_FragCoord.x/pc.w*2.-1.,py=1.-gl_FragCoord.y/pc.h*2.;
 float dx=px-p0.x,dy=py-p0.y;if(abs(dx)>p0.z||abs(dy)>p0.w)discard;
 float q=max(0.,p1.x*dx*dx+2.*p1.y*dx*dy+p1.z*dy*dy);if(q>40.)discard;
 float a=clamp(p1.w*exp(-.5*q),0.,.99);if(a<AC)discard;
 color=vec4(a*p2.rgb,a);
}
