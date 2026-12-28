// Optional exact native host-dispatch experiment: avoid mid-frame readback with
// adaptive bounded padded prefix emission/sort. Overflow is discarded and retried.
#pragma once
__global__ void stage19_emit_padded(const Proj* gs,int n,int h,int w,const long long* cumulative,uint64_t* keys,size_t cap){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||gs[i].alpha<=ALPHACUT)return;
 int x0,x1,y0,y1;rect(gs[i],h,w,16,x0,x1,y0,y1);
 long long k=i==0?0:cumulative[i-1];if(uint64_t(cumulative[i])>cap)return;int tx=(w+15)/16;
 Proj g=gs[i];uint64_t low=(uint64_t(__float_as_uint(g.z))<<20)|uint64_t(i);
 for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++)keys[k++]=hit_tile(g,x,y,h,w,16)?((uint64_t(y*tx+x)<<51)|low):~0ull;
}
inline int stage19_padded_render(const int* ix,const float* G,const float* C,const int* O,const float* cam,const float* R,float t,float fo,int n,int h,int w,Proj* proj,float* depth,long long* counts,long long* cum,uint64_t* keys,uint64_t* sorted,size_t capacity,void* scratch,size_t scratchbytes,long long* ranges,float* out,unsigned long long* host_count,hipStream_t st){
 #define PCHK(x) do{int rc=int(x);if(rc)return rc;}while(0)
 size_t prev=*host_count?size_t(*host_count):620000;size_t cap=std::min(capacity,((prev+prev/20+32767)/32768)*32768);
 PCHK(hipMemsetAsync(keys,0xff,cap*sizeof(uint64_t),st));
 PCHK(rdna_project_indexed(ix,G,C,O,cam,R,t,fo,n,h,w,proj,depth,st));
 PCHK(rdna_pairs_count(proj,n,h,w,16,counts,st));size_t sb=scratchbytes;
 PCHK(rocprim::inclusive_scan(scratch,sb,counts,cum,n,rocprim::plus<long long>(),st));
 hipLaunchKernelGGL(stage19_emit_padded,dim3((n+127)/128),dim3(128),0,st,proj,n,h,w,cum,keys,cap);PCHK(hipGetLastError());
 sb=scratchbytes;PCHK(rocprim::radix_sort_keys<FastSortConfig>(scratch,sb,keys,sorted,cap,20,64,st));
 PCHK(rdna_stage14_compose(proj,sorted,cap,ranges,h,w,out,0,st));
 // Host reads the exact pair count after all GPU work; a too-small cap is never exposed.
 PCHK(hipMemcpyAsync(host_count,cum+n-1,sizeof(*host_count),hipMemcpyDeviceToHost,st));PCHK(hipStreamSynchronize(st));
 return *host_count>cap?-1:hipSuccess;
 #undef PCHK
}
