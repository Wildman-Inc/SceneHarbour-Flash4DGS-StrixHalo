"""Generate stage14 HIP from Wildman's own indexed renderer. No upstream source copied.
Design references (Apache-2.0): BinCVER/Flash4DGS f7fb06749a4bed65e61614422fa6e565e253f08f
rasterizer/csrc/rasterizer/forward.cu aggregate pair allocation and
rasterizer/csrc/rasterizer/tile_schedule.cuh split blend tiles.
The new path preserves full FP32 arithmetic and exact existing tile acceptance.
"""
from pathlib import Path
R=Path(__file__).resolve().parent
s=(R/'rdna_official_cps_indexed.hip').read_text()
start=s.index('__global__ void project(')
end=s.index('extern "C"',start)
original=s[start:end]
body=original[original.index('  // 3 mean,'):original.index('  out[slot]=p;depth[slot]=Z;')]
body=body.replace('out[slot]=p;depth[slot]=p.z;return;','return p;')
assert body.count('return p;')==2
helper='''__device__ __forceinline__ Proj stage14_project_one(int i,const float* __restrict__ G,const float* __restrict__ coeff,const int* offsets,const float* cam,const float* R,float t,float f,int H,int W) {
'''+body+'  return p;\n}\n'
s=s[:end]+helper+s[end:]
s+='''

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
'''
(R/'rdna_stage14_inference.hip').write_text(s)
