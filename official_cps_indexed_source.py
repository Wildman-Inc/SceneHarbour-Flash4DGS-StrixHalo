from pathlib import Path
s=Path('rdna_official_cps_sentinel.hip').read_text()
s=s.replace('__global__ void project(const float* __restrict__ G','__global__ void project(const int* indices,const float* __restrict__ G')
s=s.replace('int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;\n  // 3 mean','int slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=N)return;int i=indices?indices[slot]:slot;\n  // 3 mean')
# Only projection writes are indexed by the output slot (key payload then uses that slot).
s=s.replace('out[i]=p;depth[i]=p.z','out[slot]=p;depth[slot]=p.z').replace('out[i]=p;depth[i]=Z','out[slot]=p;depth[slot]=Z')
s=s.replace('),0,(hipStream_t)stream,g,c,off,cam,r,t,f,n,h,w,','),0,(hipStream_t)stream,nullptr,g,c,off,cam,r,t,f,n,h,w,').replace('),0,(hipStream_t)stream,g,c,off,cam,r,t,f,n,h,4*h/3,','),0,(hipStream_t)stream,nullptr,g,c,off,cam,r,t,f,n,h,4*h/3,')
new='''extern "C" __declspec(dllexport) int rdna_project_indexed(const int* indices,const float* g,const float* c,const int* off,const float* cam,const float* r,float t,float f,int n,int h,int w,void* proj,float* depth,void* stream){
  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,indices,g,c,off,cam,r,t,f,n,h,w,(Proj*)proj,depth);return (int)hipGetLastError();
}
'''
s=s+'\n'+new
Path('rdna_official_cps_indexed.hip').write_text(s)
