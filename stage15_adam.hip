// Independent dense main-group Adam, active-prefix SH Adam (global group step).
// Conditional Cholesky/velocity coordinates require scaled geometry safeguards;
// rotation LR is a dimensionless proxy, not the official SO(4) quaternion update.
#include <hip/hip_runtime.h>
#include <cmath>
__device__ float clampv(float x,float lo,float hi){return fminf(hi,fmaxf(lo,x));}
__global__ void adam(float* p,float* m,float* v,int* counter,const float* g,const long long* levels,const float* ls,const float* lt,int N,int dim,int stride,int kind,int step,int restStep,float lr,float restLR){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
 const int bands[6]={1,4,9,16,32,48};int width=kind==7?min(dim,bands[levels[i]]*3):dim;
 float b1=1-powf(.9f,float(step)),b2=1-powf(.999f,float(step));
 float br1=1-powf(.9f,float(max(restStep,1))),br2=1-powf(.999f,float(max(restStep,1)));
 float scale=(expf(ls[i*3])+expf(ls[i*3+1])+expf(ls[i*3+2]))/3;
 float geom=kind==4?clampv(scale,.001f,.3f):(kind==2?clampv(scale/expf(lt[i]),.1f,10.f):1.f);
 for(int k=0;k<width;k++){
  long long at=(long long)i*stride+k;float grad=g[(long long)i*dim+k],mm=.9f*m[at]+.1f*grad,vv=.999f*v[at]+.001f*grad*grad;
  bool rest=kind==7&&k>=3;float x=p[at]-(rest?restLR:lr*geom)*(mm/(rest?br1:b1))/(sqrtf(vv/(rest?br2:b2))+1e-15f);
  if(kind==1)x=clampv(x,-.2f,1.2f);
  if(kind==2)x=clampv(x,-1.5f,1.5f);
  if(kind==3)x=clampv(x,-8.f,-.4f);
  if(kind==4)x=clampv(x,-.15f,.15f);
  if(kind==5)x=clampv(x,-6.f,.5f);
  if(kind==6)x=clampv(x,-16.f,16.f);
  p[at]=x;m[at]=mm;v[at]=vv;
 }
 counter[i]=step;
}
extern "C" __declspec(dllexport) int stage15_dense_adam(float* p,float* m,float* v,int* counter,const float* g,const long long* levels,const float* ls,const float* lt,int N,int dim,int stride,int kind,int step,int restStep,float lr,float restLR,hipStream_t stream){
 adam<<<(N+255)/256,256,0,stream>>>(p,m,v,counter,g,levels,ls,lt,N,dim,stride,kind,step,restStep,lr,restLR);return hipGetLastError();}
