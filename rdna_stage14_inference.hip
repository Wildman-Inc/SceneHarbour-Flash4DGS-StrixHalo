// SceneHarbour independent renderer: official CPS-format numeric weights, rectangular camera and 4DGS marginal/filter semantics. No upstream kernels.
#include <hip/hip_runtime.h>
#include <cmath>
#ifndef ALPHACUT
#define ALPHACUT (1.0f/255.0f)
#endif
#ifndef MARGINAL_CUT
#define MARGINAL_CUT 0.05f
#endif
#ifndef FILTER_VAR
#define FILTER_VAR 0.3f
#endif
#ifndef COMPACT_MULT
#define COMPACT_MULT 0.5f
#endif
#ifndef T_EARLY
#define T_EARLY 0.0001f
#endif
__device__ inline float maxq(float a){return fminf(40.0f,fmaxf(0.f,-2.0f*logf(ALPHACUT/fmaxf(a,ALPHACUT))));}
struct Proj {float x,y,ia,ib,ic,z,alpha,r,g,b,rx,ry;};
__device__ inline float dot3(const float *a,const float *b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
// Real SH polynomial, evaluate only active angular orders.
__device__ void real_sh(float x,float y,float z,float* b,int count) {
 b[0]=.282094791773878f;if(count==1)return;
 b[1]=-.4886025119f*y;b[2]=.4886025119f*z;b[3]=-.4886025119f*x;if(count==4)return;
 float xx=x*x,yy=y*y,zz=z*z;
 b[4]=1.09254843059f*x*y;b[5]=-1.09254843059f*y*z;b[6]=.31539156525f*(3*zz-1);b[7]=-1.09254843059f*x*z;b[8]=.5462742153f*(xx-yy);if(count==9)return;
 b[9]=-.59004358993f*y*(3*xx-yy);b[10]=2.89061144264f*x*y*z;b[11]=-.45704579946f*y*(5*zz-1);
 b[12]=.37317633259f*z*(5*zz-3);b[13]=-.45704579946f*x*(5*zz-1);b[14]=1.44530572132f*z*(xx-yy);b[15]=-.59004358993f*x*(xx-3*yy);
}
__global__ void project(const int* indices,const float* __restrict__ G,const float* __restrict__ coeff,const int* offsets,const float* cam,const float* R,float t,float f,int N,int H,int W,Proj* out,float* depth) {
  int slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=N)return;int i=indices?indices[slot]:slot;
  // 3 mean, meanT, 3 slope, inverse sigmaT, alpha, conditional covariance 3x3
  const float* a=G+i*18;float dt=t-a[3];float time_weight=expf(-.5f*dt*dt*a[7]*a[7]);float opacity=a[8]*time_weight;if(time_weight<MARGINAL_CUT||opacity<=ALPHACUT){Proj p={};p.z=1e10f;out[slot]=p;depth[slot]=p.z;return;}float v[3]={a[0]+a[4]*dt-cam[0],a[1]+a[5]*dt-cam[1],a[2]+a[6]*dt-cam[2]};
  float X=dot3(v,R),Y=dot3(v,R+3),Z=dot3(v,R+6);if(Z<=.2f){Proj p={};p.z=1e10f;out[slot]=p;depth[slot]=p.z;return;}float fx=f*H/W,fy=f;float cx=fminf(1.3f/fx,fmaxf(-1.3f/fx,X/Z)),cy=fminf(1.3f/fy,fmaxf(-1.3f/fy,Y/Z));
  float j0[3],j1[3];for(int k=0;k<3;k++){j0[k]=fx*(R[k]-cx*R[6+k])/Z;j1[k]=fy*(R[3+k]-cy*R[6+k])/Z;}
  float c0[3],c1[3];for(int k=0;k<3;k++){c0[k]=dot3(a+9+3*k,j0);c1[k]=dot3(a+9+3*k,j1);}
  float blurx=4*FILTER_VAR/(W*(float)W),blury=4*FILTER_VAR/(H*(float)H);float A=dot3(j0,c0)+blurx,B=dot3(j0,c1),C=dot3(j1,c1)+blury,D=fmaxf(A*C-B*B,1e-24f);
  float sh[16];int begin=offsets[i],count=offsets[i+1]-begin;if(count==1){sh[0]=.282094791773878f;}else{float sv[3]={a[0]-cam[0],a[1]-cam[1],a[2]-cam[2]};float invlen=rsqrtf(fmaxf(dot3(sv,sv),1e-12f));real_sh(sv[0]*invlen,sv[1]*invlen,sv[2]*invlen,sh,count);}
  float ft=6.28318530718f*dt,c1t=count>16?cosf(ft):0,c2t=count>32?cosf(2*ft):0;
  float rgb[3]={.5f,.5f,.5f};
  for(int k=0;k<count;k++){float phi=sh[k&15];if(k>=32)phi*=c2t;else if(k>=16)phi*=c1t;const float* c=coeff+3*(begin+k);for(int q=0;q<3;q++)rgb[q]+=phi*c[q];}
  Proj p={fx*X/Z,fy*Y/Z,C/D,-B/D,A/D,Z,opacity,fmaxf(0,rgb[0]),fmaxf(0,rgb[1]),fmaxf(0,rgb[2]),sqrtf(maxq(opacity)*A),sqrtf(maxq(opacity)*C)};
  out[slot]=p;depth[slot]=Z;
}
__device__ __forceinline__ Proj stage14_project_one(int i,const float* __restrict__ G,const float* __restrict__ coeff,const int* offsets,const float* cam,const float* R,float t,float f,int H,int W) {
  // 3 mean, meanT, 3 slope, inverse sigmaT, alpha, conditional covariance 3x3
  const float* a=G+i*18;float dt=t-a[3];float time_weight=expf(-.5f*dt*dt*a[7]*a[7]);float opacity=a[8]*time_weight;if(time_weight<MARGINAL_CUT||opacity<=ALPHACUT){Proj p={};p.z=1e10f;return p;}float v[3]={a[0]+a[4]*dt-cam[0],a[1]+a[5]*dt-cam[1],a[2]+a[6]*dt-cam[2]};
  float X=dot3(v,R),Y=dot3(v,R+3),Z=dot3(v,R+6);if(Z<=.2f){Proj p={};p.z=1e10f;return p;}float fx=f*H/W,fy=f;float cx=fminf(1.3f/fx,fmaxf(-1.3f/fx,X/Z)),cy=fminf(1.3f/fy,fmaxf(-1.3f/fy,Y/Z));
  float j0[3],j1[3];for(int k=0;k<3;k++){j0[k]=fx*(R[k]-cx*R[6+k])/Z;j1[k]=fy*(R[3+k]-cy*R[6+k])/Z;}
  float c0[3],c1[3];for(int k=0;k<3;k++){c0[k]=dot3(a+9+3*k,j0);c1[k]=dot3(a+9+3*k,j1);}
  float blurx=4*FILTER_VAR/(W*(float)W),blury=4*FILTER_VAR/(H*(float)H);float A=dot3(j0,c0)+blurx,B=dot3(j0,c1),C=dot3(j1,c1)+blury,D=fmaxf(A*C-B*B,1e-24f);
  float sh[16];int begin=offsets[i],count=offsets[i+1]-begin;if(count==1){sh[0]=.282094791773878f;}else{float sv[3]={a[0]-cam[0],a[1]-cam[1],a[2]-cam[2]};float invlen=rsqrtf(fmaxf(dot3(sv,sv),1e-12f));real_sh(sv[0]*invlen,sv[1]*invlen,sv[2]*invlen,sh,count);}
  float ft=6.28318530718f*dt,c1t=count>16?cosf(ft):0,c2t=count>32?cosf(2*ft):0;
  float rgb[3]={.5f,.5f,.5f};
  for(int k=0;k<count;k++){float phi=sh[k&15];if(k>=32)phi*=c2t;else if(k>=16)phi*=c1t;const float* c=coeff+3*(begin+k);for(int q=0;q<3;q++)rgb[q]+=phi*c[q];}
  Proj p={fx*X/Z,fy*Y/Z,C/D,-B/D,A/D,Z,opacity,fmaxf(0,rgb[0]),fmaxf(0,rgb[1]),fmaxf(0,rgb[2]),sqrtf(maxq(opacity)*A),sqrtf(maxq(opacity)*C)};
  return p;
}
extern "C" __declspec(dllexport) int rdna_project_rect(const float* g,const float* c,const int* off,const float* cam,const float* r,float t,float f,int n,int h,int w,void* proj,float* depth,void* stream){
  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,nullptr,g,c,off,cam,r,t,f,n,h,w,(Proj*)proj,depth);return (int)hipGetLastError();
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
      float a=fminf(.99f,fmaxf(0,g.alpha*expf(-.5f*q)));if(a<ALPHACUT||tr==0)continue;if(tr*(1-a)<T_EARLY){tr=0;continue;}float w=tr*a;
      red+=w*g.r;green+=w*g.g;blue+=w*g.b;tr*=1-a;
    }
    __syncthreads();
  }
  if(x<W&&y<H){int at=3*(y*W+x);out[at]=red+0;out[at+1]=green+0;out[at+2]=blue+0;}
}
extern "C" __declspec(dllexport) int rdna_project(const float* g,const float* c,const int* off,const float* cam,const float* r,float t,float f,int n,int h,void* proj,float* depth,void* stream){
  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,nullptr,g,c,off,cam,r,t,f,n,h,4*h/3,(Proj*)proj,depth);return (int)hipGetLastError();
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
  int tx=(w+tile-1)/tile,ty=(h+tile-1)/tile;float bx=g.rx*sqrtf(COMPACT_MULT),by=g.ry*sqrtf(COMPACT_MULT);
  x0=max(0,(int)floorf((g.x-bx+1)*.5f*w/tile));
  x1=min(tx-1,(int)floorf((g.x+bx+1)*.5f*w/tile));
  y0=max(0,(int)floorf((1-g.y-by)*.5f*h/tile));
  y1=min(ty-1,(int)floorf((1-g.y+by)*.5f*h/tile));
}
// Conservative exact ellipse/rectangle intersection for the existing q <= 40
// acceptance rule. A tiny safety margin protects float roundoff at the boundary.
__device__ inline float cq(const Proj& g,float x,float y){return fmaxf(0,g.ia*x*x+2*g.ib*x*y+g.ic*y*y);}
__device__ inline float clampf2(float x,float lo,float hi){return fminf(hi,fmaxf(lo,x));}
__device__ inline bool hit_tile(const Proj& g,int tx,int ty,int H,int W,int size){
 float ax=2*(tx*size+.5f)/W-1-g.x;
 float bx=2*(min((tx+1)*size,W)-.5f)/W-1-g.x;
 float by=1-2*(ty*size+.5f)/H-g.y;
 float ay=1-2*(min((ty+1)*size,H)-.5f)/H-g.y;
 if(ax<=0&&bx>=0&&ay<=0&&by>=0)return true;
 float q=fminf(cq(g,ax,clampf2(-g.ib*ax/g.ic,ay,by)),cq(g,bx,clampf2(-g.ib*bx/g.ic,ay,by)));
 q=fminf(q,cq(g,clampf2(-g.ib*ay/g.ia,ax,bx),ay));
 q=fminf(q,cq(g,clampf2(-g.ib*by/g.ia,ax,bx),by));return q<=COMPACT_MULT*maxq(g.alpha)+.001f;
}
__global__ void count_pairs(const Proj* gs,int n,int h,int w,int tile,long long* counts){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  if(gs[i].alpha<=ALPHACUT){counts[i]=0;return;}int x0,x1,y0,y1;rect(gs[i],h,w,tile,x0,x1,y0,y1);
  counts[i]=(long long)max(0,x1-x0+1)*max(0,y1-y0+1);
}
__global__ void emit_pairs(const Proj* gs,int n,int h,int w,int tile,const long long* cumulative,long long* keys,int* ids){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  if(gs[i].alpha<=ALPHACUT)return;int x0,x1,y0,y1;rect(gs[i],h,w,tile,x0,x1,y0,y1);
  long long k=i==0?0:cumulative[i-1];int tx=(w+tile-1)/tile;
  unsigned int depth=__float_as_uint(gs[i].z);
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)if(hit_tile(gs[i],x,y,h,w,tile)){keys[k]=((long long)(y*tx+x)<<32)|depth;ids[k++]=i;}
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
      float a=fminf(.99f,fmaxf(0,g.alpha*expf(-.5f*q)));if(a<ALPHACUT||tr==0)continue;if(tr*(1-a)<T_EARLY){tr=0;continue;}float w=tr*a;
      red+=w*g.r;green+=w*g.g;blue+=w*g.b;tr*=1-a;
    }__syncthreads();
  }
  if(x<W&&y<H){int at=3*(y*W+x);out[at]=red+0;out[at+1]=green+0;out[at+2]=blue+0;}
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


#include <rocprim/rocprim.hpp>
using FastSortConfig=rocprim::radix_sort_config<rocprim::default_config,rocprim::default_config,rocprim::default_config,0>;
#include <stdint.h>
// Packed uint64 tile/depth/id keys. No sort-value writes or gather required.
// Limited to <= 1,048,576 Gaussians and <= 8192 tiles (validated in wrapper).
__global__ void emit_packed(const Proj* gs,int n,int h,int w,int tile,const long long* cumulative,uint64_t* keys) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||gs[i].alpha<=ALPHACUT)return;
  int x0,x1,y0,y1;rect(gs[i],h,w,tile,x0,x1,y0,y1);
  long long k=i==0?0:cumulative[i-1];int tx=(w+tile-1)/tile;
  uint64_t low=((uint64_t)__float_as_uint(gs[i].z)<<20)|(uint64_t)i;
  // Every slot receives a key. Exact ellipse test is unchanged.
  Proj g=gs[i];
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)
     keys[k++]=hit_tile(g,x,y,h,w,tile)?(((uint64_t)(y*tx+x)<<51)|low):~0ull;
}
__global__ void ranges(const uint64_t* sorted,long long n,int nt,long long* starts){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>nt)return;
  uint64_t key=(uint64_t)i<<51;
  long long l=0,r=n;while(l<r){long long m=l+(r-l)/2;if(sorted[m]<key)l=m+1;else r=m;}starts[i]=l;
}
template<int TILE> __global__ void compose_packed(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
  __shared__ Proj block[TILE*TILE];int loc=threadIdx.y*TILE+threadIdx.x,x=blockIdx.x*TILE+threadIdx.x,y=blockIdx.y*TILE+threadIdx.y;
  int tile=blockIdx.y*gridDim.x+blockIdx.x;long long first=start[tile],last=start[tile+1];
  float px=((x+.5f)/W)*2-1,py=1-((y+.5f)/H)*2;float tr=1,red=0,green=0,blue=0;
  for(long long base=first;base<last;base+=TILE*TILE){
    long long k=base+loc;if(k<last)block[loc]=P[keys[k]&0xfffff];__syncthreads();
    if(x<W&&y<H)for(int j=0;j<TILE*TILE&&base+j<last;j++){
      Proj g=block[j];float dx=px-g.x,dy=py-g.y;if(fabsf(dx)>g.rx||fabsf(dy)>g.ry)continue;
      float q=fmaxf(0,g.ia*dx*dx+2*g.ib*dx*dy+g.ic*dy*dy);if(q>40)continue;
      float a=fminf(.99f,fmaxf(0,g.alpha*expf(-.5f*q)));if(a<ALPHACUT||tr==0)continue;if(tr*(1-a)<T_EARLY){tr=0;continue;}float w=tr*a;
      red+=w*g.r;green+=w*g.g;blue+=w*g.b;tr*=1-a;
    }__syncthreads();
  }
  if(x<W&&y<H){int at=3*(y*W+x);out[at]=red+0;out[at+1]=green+0;out[at+2]=blue+0;}
}

// 32x32 tiles with 256 threads, four pixels per lane. Reduces duplicate tile keys.
// Each 256-thread block cooperatively loads 256 projected Gaussians.
__global__ void compose32(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
 __shared__ Proj sh[256];int loc=threadIdx.y*16+threadIdx.x;int tile=blockIdx.y*gridDim.x+blockIdx.x;
 int xx[4],yy[4];float px[4],py[4],tr[4],red[4],grn[4],blu[4];bool ok[4];
 #pragma unroll
 for(int i=0;i<4;i++){xx[i]=blockIdx.x*32+threadIdx.x+(i&1)*16;yy[i]=blockIdx.y*32+threadIdx.y+(i>>1)*16;px[i]=((xx[i]+.5f)/W)*2-1;py[i]=1-((yy[i]+.5f)/H)*2;ok[i]=xx[i]<W&&yy[i]<H;tr[i]=1;red[i]=grn[i]=blu[i]=0;}
 long long first=start[tile],last=start[tile+1];
 for(long long base=first;base<last;base+=256){
  long long k=base+loc;if(k<last)sh[loc]=P[keys[k]&0xfffff];__syncthreads();
  for(int j=0;j<256&&base+j<last;j++){
   Proj g=sh[j];
   #pragma unroll
   for(int i=0;i<4;i++){
    if(!ok[i])continue;float dx=px[i]-g.x,dy=py[i]-g.y;
    if(fabsf(dx)>g.rx||fabsf(dy)>g.ry)continue;
    float q=fmaxf(0,g.ia*dx*dx+2*g.ib*dx*dy+g.ic*dy*dy);if(q>40)continue;
    float a=fminf(.99f,fmaxf(0,g.alpha*expf(-.5f*q)));if(a<ALPHACUT||tr[i]==0)continue;if(tr[i]*(1-a)<T_EARLY){tr[i]=0;continue;}float w=tr[i]*a;
    red[i]+=w*g.r;grn[i]+=w*g.g;blu[i]+=w*g.b;tr[i]*=1-a;
   }
  }__syncthreads();
 }
 #pragma unroll
 for(int i=0;i<4;i++)if(ok[i]){int at=3*(yy[i]*W+xx[i]);out[at]=red[i]+0;out[at+1]=grn[i]+0;out[at+2]=blu[i]+0;}
}

// Wave32-coherent 8x16 microtiles inside a 32x32 block.
// Adjacent 2x2 pixels per lane, shared-memory SoA, per-wave rectangle rejection.
template<int BATCH,bool INCREMENT,bool EARLY,bool USE_FASTEXP> __global__ void compose_wave32(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
 __shared__ float SX[BATCH],SY[BATCH],SA[BATCH],SB[BATCH],SC[BATCH],SO[BATCH],SR[BATCH],SG[BATCH],SZ[BATCH],RX[BATCH],RY[BATCH];
 int local=threadIdx.y*16+threadIdx.x,wave=local>>5,lane=local&31,tile=blockIdx.y*gridDim.x+blockIdx.x;
 const int wx=(wave&3)*8,wy=(wave>>2)*16;
 const int baseX=blockIdx.x*32+wx+(lane&3)*2,baseY=blockIdx.y*32+wy+(lane>>2)*2;
 const float stepx=2.0f/W,stepy=-2.0f/H;
 float x0=(baseX+.5f)*stepx-1,y0=1+(baseY+.5f)*stepy;
 const float wminx=(blockIdx.x*32+wx+.5f)*stepx-1,wmaxx=wminx+7*stepx;
 const float wmaxy=1+(blockIdx.y*32+wy+.5f)*stepy,wminy=wmaxy+15*stepy;
 float tr[4]={1,1,1,1},r[4]={},g[4]={},b[4]={};bool ok[4];
 #pragma unroll
 for(int p=0;p<4;p++)ok[p]=baseX+(p&1)<W&&baseY+(p>>1)<H;
 long long first=start[tile],last=start[tile+1];
 for(long long base=first;base<last;base+=BATCH){
  for(int k=local;k<BATCH&&base+k<last;k+=256){
   Proj v=P[keys[base+k]&0xfffff];SX[k]=v.x;SY[k]=v.y;SA[k]=v.ia;SB[k]=v.ib;SC[k]=v.ic;SO[k]=v.alpha;SR[k]=v.r;SG[k]=v.g;SZ[k]=v.b;RX[k]=v.rx;RY[k]=v.ry;
  }__syncthreads();
  for(int j=0;j<BATCH&&base+j<last;j++){
   float gx=SX[j],gy=SY[j],rx=RX[j],ry=RY[j];
   if(gx+rx<wminx||gx-rx>wmaxx||gy+ry<wminy||gy-ry>wmaxy)continue;
   float dx=x0-gx,dy=y0-gy; if(dx>rx||dx+stepx<-rx||dy+stepy>ry||dy<-ry)continue;
   float a=SA[j],bb=SB[j],c=SC[j],alpha=SO[j];
   float qbase=0,addx=0,addy=0,addxy=0;
   if(INCREMENT){qbase=a*dx*dx+2*bb*dx*dy+c*dy*dy;addx=stepx*(2*a*dx+2*bb*dy+a*stepx);addy=stepy*(2*c*dy+2*bb*dx+c*stepy);addxy=2*bb*stepx*stepy;}
   #pragma unroll
   for(int p=0;p<4;p++){
    if(!ok[p]||(EARLY&&tr[p]<T_EARLY))continue;
    float xx=dx+(p&1)*stepx,yy=dy+(p>>1)*stepy;
    if(fabsf(xx)>rx||fabsf(yy)>ry)continue;
    float q=INCREMENT?qbase+(p&1)*addx+(p>>1)*addy+((p==3)?addxy:0):a*xx*xx+2*bb*xx*yy+c*yy*yy;
    q=fmaxf(0,q);if(q>40)continue;
    float expv=USE_FASTEXP?__expf(-.5f*q):expf(-.5f*q);
    float op=fminf(.99f,fmaxf(0,alpha*expv));if(op<ALPHACUT||tr[p]==0)continue;if(tr[p]*(1-op)<T_EARLY){tr[p]=0;continue;}float w=tr[p]*op;
    r[p]+=w*SR[j];g[p]+=w*SG[j];b[p]+=w*SZ[j];tr[p]*=1-op;
   }
  }__syncthreads();
 }
 #pragma unroll
 for(int p=0;p<4;p++)if(ok[p]){int x=baseX+(p&1),y=baseY+(p>>1),at=3*(y*W+x);out[at]=r[p]+0;out[at+1]=g[p]+0;out[at+2]=b[p]+0;}
}
extern "C" __declspec(dllexport) int rdna_compose_wave(void* proj,const uint64_t* sorted,long long pairs,long long* starts,int h,int w,float* out,int mode,void* stream){
 hipStream_t s=(hipStream_t)stream;int tx=(w+31)/32,ty=(h+31)/32,nt=tx*ty;hipLaunchKernelGGL(ranges,dim3((nt+128)/128),dim3(128),0,s,sorted,pairs,nt,starts);
 if(mode==0)hipLaunchKernelGGL((compose_wave32<256,false,false,false>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==1)hipLaunchKernelGGL((compose_wave32<256,true,false,false>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==2)hipLaunchKernelGGL((compose_wave32<128,true,false,false>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==3)hipLaunchKernelGGL((compose_wave32<256,true,true,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==4)hipLaunchKernelGGL((compose_wave32<512,true,false,false>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else hipLaunchKernelGGL((compose_wave32<64,true,false,false>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 return (int)hipGetLastError();
}

// Each wave owns an 8x16 microtile, compacts its intersecting Gaussian
// indices cooperatively in depth order. Stable ballot compaction reduces
// the inner pixel loop instead of merely adding branches.
template<int BATCH,bool FAST,bool EARLY> __global__ void compose_micro32(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
 __shared__ float SX[BATCH],SY[BATCH],SA[BATCH],SB[BATCH],SC[BATCH],SO[BATCH],SR[BATCH],SG[BATCH],SZ[BATCH],RX[BATCH],RY[BATCH];
 __shared__ unsigned short list[8][BATCH];
 int local=threadIdx.y*16+threadIdx.x,wave=local>>5,lane=local&31,tile=blockIdx.y*gridDim.x+blockIdx.x;
 int wx=(wave&3)*8,wy=(wave>>2)*16;
 int baseX=blockIdx.x*32+wx+(lane&3)*2,baseY=blockIdx.y*32+wy+(lane>>2)*2;
 const float stepx=2.0f/W,stepy=-2.0f/H;
 float x0=(baseX+.5f)*stepx-1,y0=1+(baseY+.5f)*stepy;
 float wminx=(blockIdx.x*32+wx+.5f)*stepx-1,wmaxx=wminx+7*stepx,wmaxy=1+(blockIdx.y*32+wy+.5f)*stepy,wminy=wmaxy+15*stepy;
 float tr[4]={1,1,1,1},r[4]={},g[4]={},b[4]={};bool ok[4];
 #pragma unroll
 for(int p=0;p<4;p++)ok[p]=baseX+(p&1)<W&&baseY+(p>>1)<H;
 long long first=start[tile],last=start[tile+1];
 for(long long base=first;base<last;base+=BATCH){
  for(int k=local;k<BATCH&&base+k<last;k+=256){
   Proj v=P[keys[base+k]&0xfffff];SX[k]=v.x;SY[k]=v.y;SA[k]=v.ia;SB[k]=v.ib;SC[k]=v.ic;SO[k]=v.alpha;SR[k]=v.r;SG[k]=v.g;SZ[k]=v.b;RX[k]=v.rx;RY[k]=v.ry;
  }__syncthreads();
  int count=0;
  #pragma unroll 2
  for(int batch=0;batch<BATCH;batch+=32){
   int j=batch+lane;bool valid=base+j<last;
   if(valid){float gx=SX[j],gy=SY[j],rx=RX[j],ry=RY[j];valid=!(gx+rx<wminx||gx-rx>wmaxx||gy+ry<wminy||gy-ry>wmaxy);}
   unsigned long long votes=__ballot(valid);int before=__popcll(votes&((1ull<<lane)-1ull));
   if(valid)list[wave][count+before]=(unsigned short)j;
   count+=__popcll(votes);
  }
  __syncthreads();
  for(int k=0;k<count;k++){
   int j=list[wave][k];float dx=x0-SX[j],dy=y0-SY[j],rx=RX[j],ry=RY[j];
   if(dx>rx||dx+stepx<-rx||dy+stepy>ry||dy<-ry)continue;
   float a=SA[j],bb=SB[j],c=SC[j],alpha=SO[j],rr=SR[j],gg=SG[j],bl=SZ[j];
   float qbase=a*dx*dx+2*bb*dx*dy+c*dy*dy,addx=stepx*(2*a*dx+2*bb*dy+a*stepx),addy=stepy*(2*c*dy+2*bb*dx+c*stepy),addxy=2*bb*stepx*stepy;
   #pragma unroll
   for(int p=0;p<4;p++){
    if(!ok[p]||(EARLY&&tr[p]<T_EARLY))continue;
    float xx=dx+(p&1)*stepx,yy=dy+(p>>1)*stepy;if(fabsf(xx)>rx||fabsf(yy)>ry)continue;
    float q=fmaxf(0,qbase+(p&1)*addx+(p>>1)*addy+((p==3)?addxy:0));if(q>40)continue;
    float op=fminf(.99f,fmaxf(0,alpha*(FAST?__expf(-.5f*q):expf(-.5f*q))));if(op<ALPHACUT||tr[p]==0)continue;if(tr[p]*(1-op)<T_EARLY){tr[p]=0;continue;}float w=tr[p]*op;
    r[p]+=w*rr;g[p]+=w*gg;b[p]+=w*bl;tr[p]*=1-op;
   }
  }__syncthreads();
 }
 #pragma unroll
 for(int p=0;p<4;p++)if(ok[p]){int x=baseX+(p&1),y=baseY+(p>>1),at=3*(y*W+x);out[at]=r[p]+0;out[at+1]=g[p]+0;out[at+2]=b[p]+0;}
}
extern "C" __declspec(dllexport) int rdna_compose_micro(void* proj,const uint64_t* sorted,long long pairs,long long* starts,int h,int w,float* out,int mode,void* stream){
 hipStream_t s=(hipStream_t)stream;int tx=(w+31)/32,ty=(h+31)/32,nt=tx*ty;hipLaunchKernelGGL(ranges,dim3((nt+128)/128),dim3(128),0,s,sorted,pairs,nt,starts);
 if(mode==0)hipLaunchKernelGGL((compose_micro32<256,false,false>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==1)hipLaunchKernelGGL((compose_micro32<256,true,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==2)hipLaunchKernelGGL((compose_micro32<128,true,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==3)hipLaunchKernelGGL((compose_micro32<512,true,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==4)hipLaunchKernelGGL((compose_micro32<64,true,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 else hipLaunchKernelGGL((compose_micro32<1024,true,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
 return (int)hipGetLastError();
}
extern "C" __declspec(dllexport) int rdna_emit_packed(void* proj,int n,int h,int w,int tile,const long long* cum,uint64_t* keys,void* stream){
  hipLaunchKernelGGL(emit_packed,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,(Proj*)proj,n,h,w,tile,cum,keys);return (int)hipGetLastError();
}
extern "C" __declspec(dllexport) size_t rdna_sort_workspace(uint64_t* keys,uint64_t* out,size_t count){
  size_t bytes=0;hipError_t e=rocprim::radix_sort_keys<FastSortConfig>(nullptr,bytes,keys,out,count,20,64);return e==hipSuccess?bytes:0;
}
extern "C" __declspec(dllexport) int rdna_sort_packed(void* workspace,size_t bytes,uint64_t* keys,uint64_t* sorted,size_t count,void* stream){
  return (int)rocprim::radix_sort_keys<FastSortConfig>(workspace,bytes,keys,sorted,count,20,64,(hipStream_t)stream);
}
extern "C" __declspec(dllexport) int rdna_compose_packed(void* proj,const uint64_t* sorted,long long pairs,long long* starts,int h,int w,float* out,int tile,void* stream){
  hipStream_t s=(hipStream_t)stream;int tx=(w+tile-1)/tile,ty=(h+tile-1)/tile,nt=tx*ty;
  hipLaunchKernelGGL(ranges,dim3((nt+128)/128),dim3(128),0,s,sorted,pairs,nt,starts);
  if(tile==32)hipLaunchKernelGGL(compose32,dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
  else if(tile==16)hipLaunchKernelGGL((compose_packed<16>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,sorted,starts,h,w,out);
  else hipLaunchKernelGGL((compose_packed<8>),dim3(tx,ty),dim3(8,8),0,s,(Proj*)proj,sorted,starts,h,w,out);
  return (int)hipGetLastError();
}

template<int BATCH,bool FAST,bool EARLY> __global__ void compose_micro16(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
 __shared__ float SX[BATCH],SY[BATCH],SA[BATCH],SB[BATCH],SC[BATCH],SO[BATCH],SR[BATCH],SG[BATCH],SZ[BATCH],RX[BATCH],RY[BATCH];
 __shared__ unsigned short list[2][BATCH];
 int local=threadIdx.y*8+threadIdx.x,wave=local>>5,lane=local&31,tile=blockIdx.y*gridDim.x+blockIdx.x;
 int wx=wave*8,wy=0;
 int baseX=blockIdx.x*16+wx+(lane&3)*2,baseY=blockIdx.y*16+wy+(lane>>2)*2;
 const float stepx=2.0f/W,stepy=-2.0f/H;
 float x0=(baseX+.5f)*stepx-1,y0=1+(baseY+.5f)*stepy;
 float wminx=(blockIdx.x*16+wx+.5f)*stepx-1,wmaxx=wminx+7*stepx,wmaxy=1+(blockIdx.y*16+wy+.5f)*stepy,wminy=wmaxy+15*stepy;
 float tr[4]={1,1,1,1},r[4]={},g[4]={},b[4]={};bool ok[4];
 #pragma unroll
 for(int p=0;p<4;p++)ok[p]=baseX+(p&1)<W&&baseY+(p>>1)<H;
 long long first=start[tile],last=start[tile+1];
 for(long long base=first;base<last;base+=BATCH){
  for(int k=local;k<BATCH&&base+k<last;k+=64){
   Proj v=P[keys[base+k]&0xfffff];SX[k]=v.x;SY[k]=v.y;SA[k]=v.ia;SB[k]=v.ib;SC[k]=v.ic;SO[k]=v.alpha;SR[k]=v.r;SG[k]=v.g;SZ[k]=v.b;RX[k]=v.rx;RY[k]=v.ry;
  }__syncthreads();
  int count=0;
  #pragma unroll 2
  for(int batch=0;batch<BATCH;batch+=32){
   int j=batch+lane;bool valid=base+j<last;
   if(valid){float gx=SX[j],gy=SY[j],rx=RX[j],ry=RY[j];valid=!(gx+rx<wminx||gx-rx>wmaxx||gy+ry<wminy||gy-ry>wmaxy);}
   unsigned long long votes=__ballot(valid);int before=__popcll(votes&((1ull<<lane)-1ull));
   if(valid)list[wave][count+before]=(unsigned short)j;
   count+=__popcll(votes);
  }
  __syncthreads();
  for(int k=0;k<count;k++){
   int j=list[wave][k];float dx=x0-SX[j],dy=y0-SY[j],rx=RX[j],ry=RY[j];
   if(dx>rx||dx+stepx<-rx||dy+stepy>ry||dy<-ry)continue;
   float a=SA[j],bb=SB[j],c=SC[j],alpha=SO[j],rr=SR[j],gg=SG[j],bl=SZ[j];
   float qbase=a*dx*dx+2*bb*dx*dy+c*dy*dy,addx=stepx*(2*a*dx+2*bb*dy+a*stepx),addy=stepy*(2*c*dy+2*bb*dx+c*stepy),addxy=2*bb*stepx*stepy;
   #pragma unroll
   for(int p=0;p<4;p++){
    if(!ok[p]||(EARLY&&tr[p]<T_EARLY))continue;
    float xx=dx+(p&1)*stepx,yy=dy+(p>>1)*stepy;if(fabsf(xx)>rx||fabsf(yy)>ry)continue;
    float q=fmaxf(0,qbase+(p&1)*addx+(p>>1)*addy+((p==3)?addxy:0));if(q>40)continue;
    float op=fminf(.99f,fmaxf(0,alpha*(FAST?__expf(-.5f*q):expf(-.5f*q))));if(op<ALPHACUT||tr[p]==0)continue;if(tr[p]*(1-op)<T_EARLY){tr[p]=0;continue;}float w=tr[p]*op;
    r[p]+=w*rr;g[p]+=w*gg;b[p]+=w*bl;tr[p]*=1-op;
   }
  }__syncthreads();
 }
 #pragma unroll
 for(int p=0;p<4;p++)if(ok[p]){int x=baseX+(p&1),y=baseY+(p>>1),at=3*(y*W+x);out[at]=r[p]+0;out[at+1]=g[p]+0;out[at+2]=b[p]+0;}
}
template<int BATCH,bool FAST,bool EARLY> __global__ void compose_half16(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
 __shared__ float SX[BATCH],SY[BATCH],SA[BATCH],SB[BATCH],SC[BATCH],SO[BATCH],SR[BATCH],SG[BATCH],SZ[BATCH],RX[BATCH],RY[BATCH];
 __shared__ unsigned short list[4][BATCH];
 int local=threadIdx.y*16+threadIdx.x,wave=local>>5,lane=local&31,tile=blockIdx.y*gridDim.x+blockIdx.x;
 int wx=(wave&1)*8,wy=(wave>>1)*8;
 int baseX=blockIdx.x*16+wx+(lane&3)*2,baseY=blockIdx.y*16+wy+(lane>>2);
 const float stepx=2.0f/W,stepy=-2.0f/H;
 float x0=(baseX+.5f)*stepx-1,y0=1+(baseY+.5f)*stepy;
 float wminx=(blockIdx.x*16+wx+.5f)*stepx-1,wmaxx=wminx+7*stepx,wmaxy=1+(blockIdx.y*16+wy+.5f)*stepy,wminy=wmaxy+7*stepy;
 float tr[2]={1,1},r[2]={},g[2]={},b[2]={};bool ok[2];
 #pragma unroll
 for(int p=0;p<2;p++)ok[p]=baseX+(p&1)<W&&baseY+(p>>1)<H;
 long long first=start[tile],last=start[tile+1];
 for(long long base=first;base<last;base+=BATCH){
  for(int k=local;k<BATCH&&base+k<last;k+=128){
   Proj v=P[keys[base+k]&0xfffff];SX[k]=v.x;SY[k]=v.y;SA[k]=v.ia;SB[k]=v.ib;SC[k]=v.ic;SO[k]=v.alpha;SR[k]=v.r;SG[k]=v.g;SZ[k]=v.b;RX[k]=v.rx;RY[k]=v.ry;
  }__syncthreads();
  int count=0;
  #pragma unroll 2
  for(int batch=0;batch<BATCH;batch+=32){
   int j=batch+lane;bool valid=base+j<last;
   if(valid){float gx=SX[j],gy=SY[j],rx=RX[j],ry=RY[j];valid=!(gx+rx<wminx||gx-rx>wmaxx||gy+ry<wminy||gy-ry>wmaxy);}
   unsigned long long votes=__ballot(valid);int before=__popcll(votes&((1ull<<lane)-1ull));
   if(valid)list[wave][count+before]=(unsigned short)j;
   count+=__popcll(votes);
  }
  __syncthreads();
  for(int k=0;k<count;k++){
   int j=list[wave][k];float dx=x0-SX[j],dy=y0-SY[j],rx=RX[j],ry=RY[j];
   if(dx>rx||dx+stepx<-rx||dy+stepy>ry||dy<-ry)continue;
   float a=SA[j],bb=SB[j],c=SC[j],alpha=SO[j],rr=SR[j],gg=SG[j],bl=SZ[j];
   float qbase=a*dx*dx+2*bb*dx*dy+c*dy*dy,addx=stepx*(2*a*dx+2*bb*dy+a*stepx),addy=stepy*(2*c*dy+2*bb*dx+c*stepy),addxy=2*bb*stepx*stepy;
   #pragma unroll
   for(int p=0;p<2;p++){
    if(!ok[p]||(EARLY&&tr[p]<T_EARLY))continue;
    float xx=dx+(p&1)*stepx,yy=dy+(p>>1)*stepy;if(fabsf(xx)>rx||fabsf(yy)>ry)continue;
    float q=fmaxf(0,qbase+(p&1)*addx+(p>>1)*addy+((p==3)?addxy:0));if(q>40)continue;
    float op=fminf(.99f,fmaxf(0,alpha*(FAST?__expf(-.5f*q):expf(-.5f*q))));if(op<ALPHACUT||tr[p]==0)continue;if(tr[p]*(1-op)<T_EARLY){tr[p]=0;continue;}float w=tr[p]*op;
    r[p]+=w*rr;g[p]+=w*gg;b[p]+=w*bl;tr[p]*=1-op;
   }
  }__syncthreads();
 }
 #pragma unroll
 for(int p=0;p<2;p++)if(ok[p]){int x=baseX+(p&1),y=baseY+(p>>1),at=3*(y*W+x);out[at]=r[p]+0;out[at+1]=g[p]+0;out[at+2]=b[p]+0;}
}

extern "C" __declspec(dllexport) int rdna_compose_micro16(void* proj,const uint64_t* sorted,long long pairs,long long* starts,int h,int w,float* out,int mode,void* stream){
 hipStream_t st=(hipStream_t)stream;int tx=(w+15)/16,ty=(h+15)/16,nt=tx*ty;hipLaunchKernelGGL(ranges,dim3((nt+128)/128),dim3(128),0,st,sorted,pairs,nt,starts);
 if(mode==0)hipLaunchKernelGGL((compose_micro16<64,true,true>),dim3(tx,ty),dim3(8,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==1)hipLaunchKernelGGL((compose_micro16<128,true,true>),dim3(tx,ty),dim3(8,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==2)hipLaunchKernelGGL((compose_micro16<256,true,true>),dim3(tx,ty),dim3(8,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==3)hipLaunchKernelGGL((compose_half16<64,true,true>),dim3(tx,ty),dim3(16,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else if(mode==4)hipLaunchKernelGGL((compose_half16<128,true,true>),dim3(tx,ty),dim3(16,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 else hipLaunchKernelGGL((compose_half16<256,true,true>),dim3(tx,ty),dim3(16,8),0,st,(Proj*)proj,sorted,starts,h,w,out);
 return (int)hipGetLastError();
}

extern "C" __declspec(dllexport) int rdna_project_indexed(const int* indices,const float* g,const float* c,const int* off,const float* cam,const float* r,float t,float f,int n,int h,int w,void* proj,float* depth,void* stream){
  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,(hipStream_t)stream,indices,g,c,off,cam,r,t,f,n,h,w,(Proj*)proj,depth);return (int)hipGetLastError();
}


// Stage14: independently developed wave32 reservation, conservative exact tile
// masks, complete-key sorting, FP32 split blend. Design reference: Apache-2.0
// Flash4DGS f7fb06749a4bed65e61614422fa6e565e253f08f, forward.cu / tile_schedule.cuh.
// No CUDA or InstantGS source copied.
template<bool FUSED, bool COMPACT>
__global__ void stage14_emit_wave(const int* indices,const float* G,const float* C,const int* offsets,
 const float* cam,const float* R,float t,float f,int n,int h,int w,Proj* proj,float* depth,
 unsigned long long* counter,uint64_t* keys,unsigned long long capacity) {
 int slot=blockIdx.x*blockDim.x+threadIdx.x;
 int lane=threadIdx.x&31;
 int x0=0,x1=-1,y0=0,y1=-1,tx=(w+15)/16;
 unsigned int count=0,boxcount=0;uint64_t mask=0;
 Proj p={};
 bool compact=false;
 if(slot<n){
   if constexpr(FUSED){
     p=stage14_project_one(indices?indices[slot]:slot,G,C,offsets,cam,R,t,f,h,w);
     proj[slot]=p;depth[slot]=p.z;
   }else{p=proj[slot];}
   if(p.alpha>ALPHACUT){
     rect(p,h,w,16,x0,x1,y0,y1);
     boxcount=(unsigned int)(max(0,x1-x0+1)*max(0,y1-y0+1));
     count=boxcount;
     if constexpr(COMPACT){
       if(boxcount>0 && boxcount<=64){
         compact=true;unsigned int bit=0;
         for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++,bit++)
           if(hit_tile(p,x,y,h,w,16))mask|=(uint64_t(1)<<bit);
         count=(unsigned int)__popcll(mask);
       }
     }
   }
 }
 // Every lane participates, including the padded last wave. One reservation
 // per non-empty wave; full integer key later breaks depth ties by slot ID.
 unsigned int inc=count;
 #pragma unroll
 for(int step=1;step<32;step*=2){
   unsigned int v=__shfl_up(inc,step,32);if(lane>=step)inc+=v;
 }
 unsigned int total=__shfl(inc,31,32);
 unsigned long long base=0;
 if(lane==31&&total)base=atomicAdd(counter,(unsigned long long)total);
 unsigned int blo=__shfl((unsigned int)base,31,32);
 unsigned int bhi=__shfl((unsigned int)(base>>32),31,32);
 base=((unsigned long long)bhi<<32)|blo;
 unsigned long long k=base+inc-count;
 if(!count || k+count>capacity)return;
 uint64_t low=((uint64_t)__float_as_uint(p.z)<<20)|(uint64_t)slot;
 if(compact){
   const int columns=x1-x0+1;
   while(mask){
     unsigned int bit=(unsigned int)(__ffsll((long long)mask)-1);mask&=mask-1;
     int y=y0+int(bit)/columns,x=x0+int(bit)%columns;
     keys[k++]=((uint64_t)(y*tx+x)<<51)|low;
   }
 }else{
   for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)
     keys[k++]=hit_tile(p,x,y,h,w,16)?(((uint64_t)(y*tx+x)<<51)|low):~0ull;
 }
}

extern "C" __declspec(dllexport) int rdna_stage14_emit(const int* idx,const float* g,const float* c,const int* o,
 const float* cam,const float* r,float t,float f,int n,int h,int w,void* proj,float* depth,
 unsigned long long* counter,uint64_t* keys,unsigned long long cap,int mode,void* stream){
 hipStream_t st=(hipStream_t)stream;
 if(n<1||n>1048576||((w+15)/16)*((h+15)/16)>8192||h<1||w<1||mode<0||mode>3)
    return (int)hipErrorInvalidValue;
 hipError_t e=hipMemsetAsync(counter,0,sizeof(unsigned long long),st);if(e!=hipSuccess)return (int)e;
 if(mode<2){
  if(mode==0)hipLaunchKernelGGL((stage14_emit_wave<true,false>),dim3((n+127)/128),dim3(128),0,st,idx,g,c,o,cam,r,t,f,n,h,w,(Proj*)proj,depth,counter,keys,cap);
  else hipLaunchKernelGGL((stage14_emit_wave<true,true>),dim3((n+127)/128),dim3(128),0,st,idx,g,c,o,cam,r,t,f,n,h,w,(Proj*)proj,depth,counter,keys,cap);
 }else{
  hipLaunchKernelGGL(project,dim3((n+127)/128),dim3(128),0,st,idx,g,c,o,cam,r,t,f,n,h,w,(Proj*)proj,depth);
  if(mode==2)hipLaunchKernelGGL((stage14_emit_wave<false,false>),dim3((n+127)/128),dim3(128),0,st,idx,g,c,o,cam,r,t,f,n,h,w,(Proj*)proj,depth,counter,keys,cap);
  else hipLaunchKernelGGL((stage14_emit_wave<false,true>),dim3((n+127)/128),dim3(128),0,st,idx,g,c,o,cam,r,t,f,n,h,w,(Proj*)proj,depth,counter,keys,cap);
 }
 return (int)hipGetLastError();
}
// Fixed-capacity path initializes unused keys to sentinel, allowing sort and
// blend before the pair count host readback. A caller checks overflow only
// after completion and discards/retries the draw if capacity was exceeded.
extern "C" __declspec(dllexport) int rdna_stage14_clear_keys(uint64_t* keys,unsigned long long cap,void* stream){
 return (int)hipMemsetAsync(keys,0xff,cap*sizeof(uint64_t),(hipStream_t)stream);
}
extern "C" __declspec(dllexport) size_t rdna_stage14_sort_workspace(uint64_t* keys,uint64_t* out,size_t count){
 size_t bytes=0;hipError_t e=rocprim::radix_sort_keys<FastSortConfig>(nullptr,bytes,keys,out,count,0,64);return e==hipSuccess?bytes:0;
}
extern "C" __declspec(dllexport) int rdna_stage14_sort(void* workspace,size_t bytes,uint64_t* keys,uint64_t* out,size_t count,void* stream){
 return (int)rocprim::radix_sort_keys<FastSortConfig>(workspace,bytes,keys,out,count,0,64,(hipStream_t)stream);
}
template<int BY,int BATCH,bool EARLY>
__global__ void stage14_compose_exact(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
 __shared__ Proj block[BATCH];
 const int local=threadIdx.y*16+threadIdx.x;
 const int x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*BY+threadIdx.y;
 const int tile=blockIdx.y/(16/BY)*gridDim.x+blockIdx.x;
 const long long first=start[tile],last=start[tile+1];
 const bool inside=x<W&&y<H;
 const float px=((x+.5f)/W)*2-1,py=1-((y+.5f)/H)*2;
 float tr=1,red=0,green=0,blue=0;
 for(long long base=first;base<last;base+=BATCH){
   if constexpr(EARLY){if(!__syncthreads_or(inside&&tr!=0))break;}
   for(int j=local;j<BATCH;j+=16*BY){
      long long k=base+j;if(k<last)block[j]=P[keys[k]&0xfffff];
   }
   __syncthreads();
   if(inside)for(int j=0;j<BATCH&&base+j<last;j++){
     Proj g=block[j];float dx=px-g.x,dy=py-g.y;if(fabsf(dx)>g.rx||fabsf(dy)>g.ry)continue;
     float q=fmaxf(0,g.ia*dx*dx+2*g.ib*dx*dy+g.ic*dy*dy);if(q>40)continue;
     float a=fminf(.99f,fmaxf(0,g.alpha*expf(-.5f*q)));if(a<ALPHACUT||tr==0)continue;
     if(tr*(1-a)<T_EARLY){tr=0;continue;}float weight=tr*a;
     red+=weight*g.r;green+=weight*g.g;blue+=weight*g.b;tr*=1-a;
   }
   __syncthreads();
 }
 if(inside){int at=3*(y*W+x);out[at]=red;out[at+1]=green;out[at+2]=blue;}
}

// Exact replacement for the earlier approximate microtile q recurrence:
// each lane evaluates its 2/4 pixels with the same coordinates, FP32 exponent,
// and depth order as the baseline. Wave lists only skip a conservative AABB.
template<int BATCH,int PIXELS>
__global__ void stage14_micro_exact(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,float* out){
 constexpr int LX=16/2;constexpr int LY=(PIXELS==2?16:8);constexpr int NT=LX*LY;
 constexpr int WAVES=NT/32;
 __shared__ Proj splat[BATCH];
 __shared__ unsigned short list[WAVES][BATCH];
 const int loc=threadIdx.y*LX+threadIdx.x,lane=loc&31,wave=loc>>5;
 const int wx=(wave&1)*8,wy=PIXELS==2?(wave>>1)*8:0;
 const int x0=blockIdx.x*16+wx+(lane&3)*2;
 const int y0=blockIdx.y*16+wy+(lane>>2)*(PIXELS==4?2:1);
 const int maxdy=PIXELS==4?15:7;
 const float minx=((blockIdx.x*16+wx+.5f)/W)*2-1;
 const float maxx=((blockIdx.x*16+wx+7.5f)/W)*2-1;
 const float maxy=1-((blockIdx.y*16+wy+.5f)/H)*2;
 const float miny=1-((blockIdx.y*16+wy+maxdy+.5f)/H)*2;
 constexpr float margin=2e-6f;
 float px[PIXELS],py[PIXELS],tr[PIXELS],red[PIXELS],green[PIXELS],blue[PIXELS];bool inside[PIXELS];
 #pragma unroll
 for(int j=0;j<PIXELS;j++){
   int x=x0+(j&1),y=y0+(j>>1);
   px[j]=((x+.5f)/W)*2-1;py[j]=1-((y+.5f)/H)*2;
   tr[j]=1;red[j]=green[j]=blue[j]=0;inside[j]=x<W&&y<H;
 }
 const int tile=blockIdx.y*gridDim.x+blockIdx.x;
 const long long first=start[tile],last=start[tile+1];
 for(long long base=first;base<last;base+=BATCH){
   bool any=false;
   #pragma unroll
   for(int j=0;j<PIXELS;j++)any|=inside[j]&&tr[j]!=0;
   if(!__syncthreads_or(any))break;
   for(int j=loc;j<BATCH;j+=NT)if(base+j<last)splat[j]=P[keys[base+j]&0xfffff];
   __syncthreads();
   int count=0;
   for(int b=0;b<BATCH;b+=32){
     int j=b+lane;
     bool hit=base+j<last;
     if(hit){
       Proj g=splat[j];
       hit=!(g.x+g.rx+margin<minx||g.x-g.rx-margin>maxx||g.y+g.ry+margin<miny||g.y-g.ry-margin>maxy);
     }
     unsigned long long votes=__ballot(hit);
     int left=__popcll(votes&((1ull<<lane)-1ull));
     if(hit)list[wave][count+left]=(unsigned short)j;
     count+=__popcll(votes);
   }
   __syncthreads();
   if(any)for(int k=0;k<count;k++){
     Proj g=splat[list[wave][k]];
     #pragma unroll
     for(int j=0;j<PIXELS;j++){
       if(!inside[j]||tr[j]==0)continue;
       float dx=px[j]-g.x,dy=py[j]-g.y;
       if(fabsf(dx)>g.rx||fabsf(dy)>g.ry)continue;
       float q=fmaxf(0,g.ia*dx*dx+2*g.ib*dx*dy+g.ic*dy*dy);if(q>40)continue;
       float a=fminf(.99f,fmaxf(0,g.alpha*expf(-.5f*q)));if(a<ALPHACUT)continue;
       if(tr[j]*(1-a)<T_EARLY){tr[j]=0;continue;}float weight=tr[j]*a;
       red[j]+=weight*g.r;green[j]+=weight*g.g;blue[j]+=weight*g.b;tr[j]*=1-a;
     }
   }
   __syncthreads();
 }
 #pragma unroll
 for(int j=0;j<PIXELS;j++)if(inside[j]){
    int x=x0+(j&1),y=y0+(j>>1),at=3*(y*W+x);
    out[at]=red[j];out[at+1]=green[j];out[at+2]=blue[j];
 }
}
extern "C" __declspec(dllexport) int rdna_stage14_compose(void* proj,const uint64_t* keys,long long pairs,long long* starts,int h,int w,float* out,int mode,void* stream){
 hipStream_t s=(hipStream_t)stream;int tx=(w+15)/16,ty=(h+15)/16,nt=tx*ty;
 hipLaunchKernelGGL(ranges,dim3((nt+128)/128),dim3(128),0,s,keys,pairs,nt,starts);
 if(mode==0)hipLaunchKernelGGL((compose_packed<16>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==1)hipLaunchKernelGGL((stage14_compose_exact<16,256,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==2)hipLaunchKernelGGL((stage14_compose_exact<8,128,true>),dim3(tx,(h+7)/8),dim3(16,8),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==3)hipLaunchKernelGGL((stage14_compose_exact<8,64,true>),dim3(tx,(h+7)/8),dim3(16,8),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==4)hipLaunchKernelGGL((stage14_compose_exact<16,128,true>),dim3(tx,ty),dim3(16,16),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==5)hipLaunchKernelGGL((stage14_micro_exact<64,2>),dim3(tx,ty),dim3(8,16),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==6)hipLaunchKernelGGL((stage14_micro_exact<128,2>),dim3(tx,ty),dim3(8,16),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==7)hipLaunchKernelGGL((stage14_micro_exact<64,4>),dim3(tx,ty),dim3(8,8),0,s,(Proj*)proj,keys,starts,h,w,out);
 else if(mode==8)hipLaunchKernelGGL((stage14_micro_exact<128,4>),dim3(tx,ty),dim3(8,8),0,s,(Proj*)proj,keys,starts,h,w,out);
 else return (int)hipErrorInvalidValue;
 return (int)hipGetLastError();
}
