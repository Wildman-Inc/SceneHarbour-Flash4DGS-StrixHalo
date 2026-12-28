// Independent per-active-point Adam for RDNA. Same update as Stage4 State.update,
// inspired by upstream Flash4DGS native batch-step architecture; no upstream code used.
#include <hip/hip_runtime.h>
#include <cmath>
__device__ float cl(float x,float lo,float hi){return fminf(hi,fmaxf(lo,x));}
__global__ void update(float* __restrict__ p,float* __restrict__ m,float* __restrict__ v,int* __restrict__ ct,const long long* __restrict__ ids,const bool* __restrict__ stat,const float* __restrict__ g,const float* norm,int n,int dim,int stride,int kind,float lr){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;
 long long id=ids[j];int c=++ct[id];float b1=1-powf(.9f,float(c)),b2=1-powf(.999f,float(c));
 float f=fminf(1.f,.1f/fmaxf(1e-12f,*norm));bool fixed=stat[id];
 for(int k=0;k<dim;k++){
  long long offset=id*stride+k;float gg=g[j*dim+k]*f;
  float mm=.9f*m[offset]+.1f*gg,vv=.999f*v[offset]+.001f*gg*gg;
  float xx=p[offset]-lr*(mm/b1)/(sqrtf(vv/b2)+1e-8f);
  if(kind==1)xx=fixed?.5f:cl(xx,-.2f,1.2f); // mt
  if(kind==2)xx=fixed?0.f:cl(xx,-1.5f,1.5f); // vel
  if(kind==3)xx=cl(xx,-8.f,-.4f); // ls
  if(kind==4)xx=cl(xx,-.15f,.15f); // off
  if(kind==5)xx=fixed?logf(1.4f):cl(xx,-4.f,.5f); // lt
  if(kind==6)xx=cl(xx,-8.f,8.f); // opacity
  if(kind==7)xx=k<3?cl(xx,-.5f/.2820947918f,4.f/.2820947918f):cl(xx,-3.f,3.f); // beta
  p[offset]=xx;m[offset]=mm;v[offset]=vv;
 }
}
extern "C" __declspec(dllexport) int stage14_sparse_adam(float* p,float* m,float* v,int* ct,const long long* ids,const bool* stat,const float* g,const float* norm,int n,int dim,int stride,int kind,float lr,hipStream_t stream){
 if(n<=0)return 0;update<<<(n+255)/256,256,0,stream>>>(p,m,v,ct,ids,stat,g,norm,n,dim,stride,kind,lr);
 return hipGetLastError();
}
