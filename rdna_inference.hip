// Original HIP inference implementation. Paper equations only; no upstream kernels.
#include <hip/hip_runtime.h>
#include <cmath>
struct Proj {float x,y,ia,ib,ic,z,alpha,r,g,b,rx,ry;};
__device__ inline float dot3(const float *a,const float *b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
__device__ void real_sh(float x,float y,float z,float* out) {
  z=fminf(.999999f,fmaxf(-.999999f,z)); float az=atan2f(y,x),root=sqrtf(fmaxf(1-z*z,1e-8f));
  float p[4][4]={};p[0][0]=1;
  for(int m=1;m<4;m++)p[m][m]=-(2*m-1)*root*p[m-1][m-1];
  for(int m=0;m<3;m++){p[m+1][m]=(2*m+1)*z*p[m][m];for(int l=m+2;l<4;l++)p[l][m]=((2*l-1)*z*p[l-1][m]-(l+m-1)*p[l-2][m])/(l-m);}
  const float f[7]={1,1,2,6,24,120,720};int i=0;
  for(int l=0;l<4;l++)for(int m=-l;m<=l;m++){int a=m<0?-m:m;float v=p[l][a]*sqrtf((2*l+1)*f[l-a]/(12.566370614359f*f[l+a]));if(m<0)v*=1.41421356237f*sinf(a*az);if(m>0)v*=1.41421356237f*cosf(a*az);out[i++]=v;}
}
__global__ void project(const float* __restrict__ G,const float* __restrict__ coeff,const int* offsets,const float* cam,const float* R,float t,float f,int N,int H,Proj* out,float* depth) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
  // 3 mean, meanT, 3 slope, inverse sigmaT, alpha, conditional covariance 3x3
  const float* a=G+i*18;float dt=t-a[3];float v[3]={a[0]+a[4]*dt-cam[0],a[1]+a[5]*dt-cam[1],a[2]+a[6]*dt-cam[2]};
  float X=dot3(v,R),Y=dot3(v,R+3),Z=fmaxf(.15f,dot3(v,R+6));
  float j0[3],j1[3];for(int k=0;k<3;k++){j0[k]=f*(R[k]/Z-X*R[6+k]/(Z*Z));j1[k]=f*(R[3+k]/Z-Y*R[6+k]/(Z*Z));}
  float c0[3],c1[3];for(int k=0;k<3;k++){c0[k]=dot3(a+9+3*k,j0);c1[k]=dot3(a+9+3*k,j1);}
  float blur=(1.4f/H)*(1.4f/H);float A=dot3(j0,c0)+blur,B=dot3(j0,c1),C=dot3(j1,c1)+blur,D=fmaxf(A*C-B*B,1e-10f);
  float invlen=rsqrtf(fmaxf(dot3(v,v),1e-12f));float sh[16];real_sh(v[0]*invlen,v[1]*invlen,v[2]*invlen,sh);
  float ft=6.28318530718f*dt,c1t=cosf(ft),c2t=cosf(2*ft);
  float rgb[3]={.5f,.5f,.5f};int begin=offsets[i],count=offsets[i+1]-begin;
  for(int k=0;k<count;k++){float phi=sh[k&15];if(k>=32)phi*=c2t;else if(k>=16)phi*=c1t;const float* c=coeff+3*(begin+k);for(int q=0;q<3;q++)rgb[q]+=phi*c[q];}
  Proj p={f*X/Z,f*Y/Z,C/D,-B/D,A/D,Z,a[8]*expf(-.5f*dt*dt*a[7]*a[7]),rgb[0],rgb[1],rgb[2],sqrtf(40*A),sqrtf(40*C)};
  out[i]=p;depth[i]=Z;
}
template<int TILE,bool CULL> __global__ void compose(const Proj* P,const long long* order,int N,int H,int W,float* out) {
  __shared__ Proj block[TILE*TILE];__shared__ int valid[TILE*TILE]; const int local=threadIdx.y*TILE+threadIdx.x;
  int x=blockIdx.x*TILE+threadIdx.x,y=blockIdx.y*TILE+threadIdx.y;
  float px=((x+.5f)/W)*2-1,py=1-((y+.5f)/H)*2;
  float minx=((blockIdx.x*TILE+.5f)/W)*2-1,maxx=((blockIdx.x*TILE+TILE-.5f)/W)*2-1;
  float maxy=1-((blockIdx.y*TILE+.5f)/H)*2,miny=1-((blockIdx.y*TILE+TILE-.5f)/H)*2;
  float tr=1,red=0,green=0,blue=0;
  for(int base=0;base<N;base+=TILE*TILE) {
    int k=base+local;valid[local]=0;
    if(k<N){Proj g=P[order[k]];block[local]=g;valid[local]=!CULL||(g.x+g.rx>=minx&&g.x-g.rx<=maxx&&g.y+g.ry>=miny&&g.y-g.ry<=maxy);}
    __syncthreads();
    if(x<W&&y<H)for(int j=0;j<TILE*TILE&&base+j<N;j++){if(!valid[j])continue;Proj g=block[j]; float dx=px-g.x,dy=py-g.y;
      if(CULL&&(fabsf(dx)>g.rx||fabsf(dy)>g.ry))continue;
      float q=fmaxf(0,g.ia*dx*dx+2*g.ib*dx*dy+g.ic*dy*dy); if(CULL&&q>40)continue;
      float a=fminf(.985f,fmaxf(0,g.alpha*expf(-.5f*q)));float w=tr*a;
      red+=w*g.r;green+=w*g.g;blue+=w*g.b;tr*=1-a;
    }
    __syncthreads();
  }
  if(x<W&&y<H){int at=3*(y*W+x);out[at]=red+tr*.035f;out[at+1]=green+tr*.047f;out[at+2]=blue+tr*.075f;}
}
extern "C" __declspec(dllexport) int rdna_project(const float* g,const float* c,const int* off,const float* cam,const float* r,float t,float f,int n,int h,void* proj,float* depth,void* stream){
  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,g,c,off,cam,r,t,f,n,h,(Proj*)proj,depth);return (int)hipGetLastError();
}
extern "C" __declspec(dllexport) int rdna_compose(void* proj,const long long* order,int n,int h,int w,float* out,int tile,int cull,void* stream){
  hipStream_t st=(hipStream_t)stream;
  if(tile==16){if(cull)hipLaunchKernelGGL((compose<16,true>),dim3((w+15)/16,(h+15)/16),dim3(16,16),0,st,(Proj*)proj,order,n,h,w,out);else hipLaunchKernelGGL((compose<16,false>),dim3((w+15)/16,(h+15)/16),dim3(16,16),0,st,(Proj*)proj,order,n,h,w,out);}
  else {if(cull)hipLaunchKernelGGL((compose<8,true>),dim3((w+7)/8,(h+7)/8),dim3(8,8),0,st,(Proj*)proj,order,n,h,w,out);else hipLaunchKernelGGL((compose<8,false>),dim3((w+7)/8,(h+7)/8),dim3(8,8),0,st,(Proj*)proj,order,n,h,w,out);}
  return (int)hipGetLastError();
}


// GPU binning: one compact pair per projected Gaussian/tile. The CPU never reads
// individual bounds. Keys use tile and positive IEEE float depth.
__device__ void rect(const Proj& g,int h,int w,int tile,int& x0,int& x1,int& y0,int& y1){
  int tx=(w+tile-1)/tile,ty=(h+tile-1)/tile;
  x0=max(0,(int)floorf((g.x-g.rx+1)*.5f*w/tile));
  x1=min(tx-1,(int)floorf((g.x+g.rx+1)*.5f*w/tile));
  y0=max(0,(int)floorf((1-g.y-g.ry)*.5f*h/tile));
  y1=min(ty-1,(int)floorf((1-g.y+g.ry)*.5f*h/tile));
}
__global__ void count_pairs(const Proj* gs,int n,int h,int w,int tile,long long* counts){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  int x0,x1,y0,y1;rect(gs[i],h,w,tile,x0,x1,y0,y1);
  counts[i]=x1>=x0&&y1>=y0?(long long)(x1-x0+1)*(y1-y0+1):0;
}
__global__ void emit_pairs(const Proj* gs,int n,int h,int w,int tile,const long long* cumulative,long long* keys,int* ids){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  int x0,x1,y0,y1;rect(gs[i],h,w,tile,x0,x1,y0,y1);
  long long k=i==0?0:cumulative[i-1];int tx=(w+tile-1)/tile;
  unsigned int depth=__float_as_uint(gs[i].z);
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){keys[k]=((long long)(y*tx+x)<<32)|depth;ids[k++]=i;}
}
template<int TILE> __global__ void compose_bins(const Proj* P,const int* ids,const long long* start,int H,int W,float* out){
  __shared__ Proj block[TILE*TILE];const int local=threadIdx.y*TILE+threadIdx.x;
  int x=blockIdx.x*TILE+threadIdx.x,y=blockIdx.y*TILE+threadIdx.y;
  int tile=blockIdx.y*gridDim.x+blockIdx.x;long long first=start[tile],last=start[tile+1];
  float px=((x+.5f)/W)*2-1,py=1-((y+.5f)/H)*2;
  float tr=1,red=0,green=0,blue=0;
  for(long long base=first;base<last;base+=TILE*TILE){
    long long k=base+local;if(k<last)block[local]=P[ids[k]];__syncthreads();
    if(x<W&&y<H)for(int j=0;j<TILE*TILE&&base+j<last;j++){
      Proj g=block[j];float dx=px-g.x,dy=py-g.y;if(fabsf(dx)>g.rx||fabsf(dy)>g.ry)continue;
      float q=fmaxf(0,g.ia*dx*dx+2*g.ib*dx*dy+g.ic*dy*dy);if(q>40)continue;
      float a=fminf(.985f,fmaxf(0,g.alpha*expf(-.5f*q)));float w=tr*a;
      red+=w*g.r;green+=w*g.g;blue+=w*g.b;tr*=1-a;
    }__syncthreads();
  }
  if(x<W&&y<H){int at=3*(y*W+x);out[at]=red+tr*.035f;out[at+1]=green+tr*.047f;out[at+2]=blue+tr*.075f;}
}
extern "C" __declspec(dllexport) int rdna_pairs_count(void* proj,int n,int h,int w,int tile,long long* counts,void* stream){
  hipLaunchKernelGGL(count_pairs,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,(Proj*)proj,n,h,w,tile,counts);return (int)hipGetLastError();
}
extern "C" __declspec(dllexport) int rdna_pairs_emit(void* proj,int n,int h,int w,int tile,const long long* cumulative,long long* keys,int* ids,void* stream){
  hipLaunchKernelGGL(emit_pairs,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,(Proj*)proj,n,h,w,tile,cumulative,keys,ids);return (int)hipGetLastError();
}
extern "C" __declspec(dllexport) int rdna_compose_bins(void* proj,const int* ids,const long long* starts,int h,int w,float* out,int tile,void* stream){
  hipStream_t s=(hipStream_t)stream;
  if(tile==16)hipLaunchKernelGGL((compose_bins<16>),dim3((w+15)/16,(h+15)/16),dim3(16,16),0,s,(Proj*)proj,ids,starts,h,w,out);
  else hipLaunchKernelGGL((compose_bins<8>),dim3((w+7)/8,(h+7)/8),dim3(8,8),0,s,(Proj*)proj,ids,starts,h,w,out);
  return (int)hipGetLastError();
}
