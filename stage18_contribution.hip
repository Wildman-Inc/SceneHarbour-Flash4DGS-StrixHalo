// Independent Stage18 training-raster contribution replay. No upstream code.
#include "rdna_train_raster.hip"
__global__ void contribution(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,const int* last_used,const float* tile_error,float* mass,float* residual,float* mass2,unsigned int* visible,float* replay_trans){
 __shared__ Proj sh[256]; __shared__ int ids[256];
 const int loc=threadIdx.y*16+threadIdx.x,x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y;
 const int tile=blockIdx.y*gridDim.x+blockIdx.x;
 const long long first=start[tile],last=start[tile+1];
 const bool valid=x<W&&y<H; const int at=valid?y*W+x:0;
 const int lastidx=valid?last_used[at]:-1;
 // Identical arithmetic and actual last-used cutoff to train_forward.
 const float px=((x+.5f)/W)*2-1,py=1-((y+.5f)/H)*2;
 float tr=1;
 for(long long base=first;base<last;base+=256){
  long long k=base+loc;if(k<last){ids[loc]=(int)(keys[k]&0xfffff);sh[loc]=P[ids[loc]];}__syncthreads();
  for(int j=0;j<256&&base+j<last;j++){
   float dx,dy,q,e,raw,a;
   bool active=valid&&(base+j-first)<=lastidx&&eval_train(sh[j],px,py,dx,dy,q,e,raw,a);
   float w=0;
   if(active){const float nt=tr*(1-a);w=tr*a;tr=nt;}
   unsigned n=(unsigned)__popcll(__ballot(active));
   float sw=wave_sum(w),sw2=wave_sum(w*w);
   if(loc%warpSize==0&&n){const int i=ids[j];atomicAdd(mass+i,sw);atomicAdd(residual+i,sw*tile_error[tile]);atomicAdd(mass2+i,sw2);atomicAdd(visible+i,n);}
  }__syncthreads();
 }
 if(valid)replay_trans[at]=tr;
}
extern "C" __declspec(dllexport) int stage18_contribution(void* p,const uint64_t* keys,const long long* ranges,int h,int w,const int* last,const float* tile_error,float* mass,float* residual,float* mass2,unsigned int* visible,float* replay_trans,void* stream){
 hipLaunchKernelGGL(contribution,dim3((w+15)/16,(h+15)/16),dim3(16,16),0,(hipStream_t)stream,(Proj*)p,keys,ranges,h,w,last,tile_error,mass,residual,mass2,visible,replay_trans);
 return (int)hipGetLastError();
}
