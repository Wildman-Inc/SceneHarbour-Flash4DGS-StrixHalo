// Independent exact per-high-error-pixel coverage count using existing HIP raster support.
#include "rdna_train_raster.hip"
__global__ void metric_count(const Proj* P,const uint64_t* keys,const long long* start,int H,int W,const int* last_used,const unsigned char* metric,unsigned int* counts){
 __shared__ Proj sh[256];__shared__ int ids[256];int loc=threadIdx.y*16+threadIdx.x,x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y;
 int tile=blockIdx.y*gridDim.x+blockIdx.x;long long first=start[tile],last=start[tile+1];bool valid=x<W&&y<H;int at=valid?y*W+x:0;
 bool count_pixel=valid&&metric[at];int lastidx=count_pixel?last_used[at]:-1;float px=(x+.5f)*2/W-1,py=1-(y+.5f)*2/H;
 for(long long base=first;base<last;base+=256){long long k=base+loc;if(k<last){ids[loc]=(int)(keys[k]&0xfffff);sh[loc]=P[ids[loc]];}__syncthreads();
 for(int j=0;j<256&&base+j<last;j++){Proj v=sh[j];float dx,dy,q,e,raw,a;bool good=count_pixel&&(base+j-first)<=lastidx&&eval_train(v,px,py,dx,dy,q,e,raw,a);unsigned s=(unsigned)__popcll(__ballot(good));if(loc%warpSize==0&&s)atomicAdd(counts+ids[j],s);}
 __syncthreads();}
}
extern "C" __declspec(dllexport) int stage15_metric_count(void* p,const uint64_t* keys,const long long* ranges,int h,int w,const int* last,const unsigned char* metric,unsigned int* counts,void* stream){
 hipStream_t s=(hipStream_t)stream;hipLaunchKernelGGL(metric_count,dim3((w+15)/16,(h+15)/16),dim3(16,16),0,s,(Proj*)p,keys,ranges,h,w,last,metric,counts);return (int)hipGetLastError();}
