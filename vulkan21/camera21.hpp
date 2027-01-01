#pragma once
#include "../stage19_cps_io.hpp"
// Same deterministic moving trajectory for HIP and Vulkan. A small translated
// orbit and yaw in the reference camera frame, continuous with period 1.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
inline cps19::Camera stage21_camera(const cps19::Camera& base,double t,bool moving){
 if(!moving)return base;
 cps19::Camera c=base;double angle=6.2831853071795864769*t;
 float dx=float(.045*std::sin(angle)),dy=float(.018*std::sin(2*angle)),dz=float(.012*(1-std::cos(angle)));
 float yaw=float(.042*std::sin(angle)),co=std::cos(yaw),si=std::sin(yaw);
 for(int k=0;k<3;k++){c.pos[k]=base.pos[k]+dx*base.R[k]+dy*base.R[3+k]+dz*base.R[6+k];c.R[k]=co*base.R[k]+si*base.R[6+k];c.R[6+k]=-si*base.R[k]+co*base.R[6+k];}
 return c;
}

inline std::string stage21_camera_path_sha(const cps19::Camera& base,bool moving){
 std::vector<float> bytes;bytes.reserve(300*13);
 for(int j=0;j<300;j++){auto c=stage21_camera(base,double(j)/299,moving);bytes.insert(bytes.end(),c.pos.begin(),c.pos.end());bytes.insert(bytes.end(),c.R.begin(),c.R.end());bytes.push_back(c.focal);}
 return cps19::hash(bytes);
}
