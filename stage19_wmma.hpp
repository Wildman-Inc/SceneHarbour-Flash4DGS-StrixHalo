// Optional RDNA3.5 matrix-core camera transform. Independent implementation using
// public ROCm rocWMMA API. 4 block-diagonal 3x3 camera rotations per 16x16 tile,
// 64 scene positions per wave; FP16 input, FP32 accumulation. Experimental modes
// never replace strict FP32 default. Mode 7 uses WMMA only for conservative cull.
#pragma once
#include <rocwmma/rocwmma.hpp>
__device__ __forceinline__ Proj stage19_project_xyz(int i,const float* __restrict__ G,const float* __restrict__ coeff,const int* offsets,const float* cam,const float* R,float t,float f,int H,int W,float X,float Y,float Z) {
  // 3 mean, meanT, 3 slope, inverse sigmaT, alpha, conditional covariance 3x3
  const float* a=G+i*18;float dt=t-a[3];float time_weight=expf(-.5f*dt*dt*a[7]*a[7]);float opacity=a[8]*time_weight;if(time_weight<MARGINAL_CUT||opacity<=ALPHACUT){Proj p={};p.z=1e10f;return p;}
  if(Z<=.2f){Proj p={};p.z=1e10f;return p;}float fx=f*H/W,fy=f;float cx=fminf(1.3f/fx,fmaxf(-1.3f/fx,X/Z)),cy=fminf(1.3f/fy,fmaxf(-1.3f/fy,Y/Z));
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

template<int MODE>
__global__ void stage19_wmma_project(const int* ix,const float* G,const float* coeff,const int* off,const float* cam,const float* R,float t,float f,int n,int h,int w,Proj* out,float* depth){
 using namespace rocwmma;
 __shared__ float16_t ah[256],bh[256],al[256],bl[256];
 __shared__ float dst[256];
 const int lane=threadIdx.x,base=blockIdx.x*64;
 for(int k=lane;k<256;k+=32){
  int rr=k/16,cc=k%16,group=cc/4,component=cc%4,slot=base+rr*4+group;float v=0;
  if(slot<n&&component<3){const float* a=G+ix[slot]*18;v=a[component]+a[4+component]*(t-a[3])-cam[component];}
  float16_t hv=float16_t(v);ah[k]=hv;if constexpr(MODE==6)al[k]=float16_t(v-float(hv));
  float z=(rr/4==cc/4&&rr%4<3&&cc%4<3)?R[(cc%4)*3+rr%4]:0.f;
  float16_t hz=float16_t(z);bh[k]=hz;if constexpr(MODE==6)bl[k]=float16_t(z-float(hz));
 }
 __syncthreads();
 fragment<matrix_a,16,16,16,float16_t,row_major> A;
 fragment<matrix_b,16,16,16,float16_t,row_major> B;
 fragment<accumulator,16,16,16,float32_t> C;
 load_matrix_sync(A,ah,16);load_matrix_sync(B,bh,16);fill_fragment(C,0.0f);mma_sync(C,A,B,C);
 if constexpr(MODE==6){
  fragment<matrix_a,16,16,16,float16_t,row_major> AL;
  fragment<matrix_b,16,16,16,float16_t,row_major> BL;
  load_matrix_sync(AL,al,16);load_matrix_sync(BL,bl,16);mma_sync(C,AL,B,C);mma_sync(C,A,BL,C);
 }
 store_matrix_sync(dst,C,16,mem_row_major);__syncthreads();
 for(int k=lane;k<64;k+=32){
  int slot=base+k;if(slot>=n)continue;int i=ix[slot],off0=(k/4)*16+(k%4)*4;
  float X=dst[off0],Y=dst[off0+1],Z=dst[off0+2];Proj p;
  if constexpr(MODE==7){
   // For finite IEEE binary16 normal/subnormal inputs and |R|<=1, error from
   // rounded input/products and FP32 accumulation is < 0.002*L1(v)+1e-5.
   // Nonfinite/overflow values and uncertain near-plane cases use exact path.
   const float* a=G+i*18;float dt=t-a[3],vx=a[0]+a[4]*dt-cam[0],vy=a[1]+a[5]*dt-cam[1],vz=a[2]+a[6]*dt-cam[2];
   float l=fabsf(vx)+fabsf(vy)+fabsf(vz),bound=.002f*l+1e-5f;
   bool safe=isfinite(Z)&&isfinite(l)&&fabsf(vx)<65500.f&&fabsf(vy)<65500.f&&fabsf(vz)<65500.f&&fabsf(R[6])<=1.f&&fabsf(R[7])<=1.f&&fabsf(R[8])<=1.f;
   if(safe&&Z+bound<=.2f){p={};p.z=1e10f;}else p=stage14_project_one(i,G,coeff,off,cam,R,t,f,h,w);
  }else {
   if(!(isfinite(X)&&isfinite(Y)&&isfinite(Z)))p=stage14_project_one(i,G,coeff,off,cam,R,t,f,h,w);
   else p=stage19_project_xyz(i,G,coeff,off,cam,R,t,f,h,w,X,Y,Z);
  }
  out[slot]=p;depth[slot]=p.z;
 }
}
inline int stage19_wmma_render(const int* ix,const float* G,const float* C,const int* O,const float* cam,const float* R,float t,float fo,int n,int h,int w,Proj* proj,float* depth,long long* counts,long long* cum,uint64_t* keys,uint64_t* sorted,size_t capacity,void* scratch,size_t scratchbytes,long long* ranges,float* out,unsigned long long* host_count,int mode,hipStream_t st){
 #define WCHK(x) do{int rc=int(x);if(rc)return rc;}while(0)
 dim3 grid((n+63)/64),block(32);
 if(mode==5)hipLaunchKernelGGL((stage19_wmma_project<5>),grid,block,0,st,ix,G,C,O,cam,R,t,fo,n,h,w,proj,depth);
 else if(mode==6)hipLaunchKernelGGL((stage19_wmma_project<6>),grid,block,0,st,ix,G,C,O,cam,R,t,fo,n,h,w,proj,depth);
 else if(mode==7)hipLaunchKernelGGL((stage19_wmma_project<7>),grid,block,0,st,ix,G,C,O,cam,R,t,fo,n,h,w,proj,depth);
 else return hipErrorInvalidValue;
 WCHK(hipGetLastError());WCHK(rdna_pairs_count(proj,n,h,w,16,counts,st));
 size_t scanbytes=scratchbytes;WCHK(rocprim::inclusive_scan(scratch,scanbytes,counts,cum,n,rocprim::plus<long long>(),st));
 WCHK(hipMemcpyAsync(host_count,cum+n-1,sizeof(*host_count),hipMemcpyDeviceToHost,st));WCHK(hipStreamSynchronize(st));
 size_t k=*host_count;if(k>capacity)return -1;
 if(k){WCHK(rdna_emit_packed(proj,n,h,w,16,cum,keys,st));size_t b=scratchbytes;WCHK(rocprim::radix_sort_keys<FastSortConfig>(scratch,b,keys,sorted,k,20,64,st));}
 WCHK(rdna_stage14_compose(proj,sorted,k,ranges,h,w,out,0,st));return hipSuccess;
 #undef WCHK
}
