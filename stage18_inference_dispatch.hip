// Stage18 renderer dispatch optimization; reuse only independent Stage14 HIP implementation.
#include "rdna_stage14_inference.hip"
extern "C" __declspec(dllexport) size_t stage18_scan_size(long long* counts,long long* cum,size_t n){
 size_t size=0;return rocprim::inclusive_scan(nullptr,size,counts,cum,n,rocprim::plus<long long>())==hipSuccess?size:0;
}
extern "C" __declspec(dllexport) int stage18_render(
 const int* indices,const float* G,const float* C,const int* O,const float* cam,const float* R,
 float t,float fo,int n,int h,int w,void* proj,float* depth,long long* counts,long long* cum,
 unsigned long long* counter,uint64_t* keys,uint64_t* sorted,size_t capacity,void* scratch,size_t scratchbytes,
 long long* ranges,float* out,unsigned long long* host_count,int mode,int compose_mode,void* stream){
 hipStream_t st=(hipStream_t)stream; hipError_t e;
 if(n<1||n>1048576||h<1||w<1||((h+15)/16)*((w+15)/16)>8192||mode<0||mode>4)return hipErrorInvalidValue;
 #define SCHECK(x) do{int rc=(int)(x);if(rc)return rc;}while(0)
 if(mode==0||mode==4){
  SCHECK(rdna_project_indexed(indices,G,C,O,cam,R,t,fo,n,h,w,proj,depth,stream));
  SCHECK(rdna_pairs_count(proj,n,h,w,16,counts,stream));
  size_t scanbytes=scratchbytes;SCHECK(rocprim::inclusive_scan(scratch,scanbytes,counts,cum,n,rocprim::plus<long long>(),st));
  SCHECK(hipMemcpyAsync(host_count,cum+n-1,sizeof(*host_count),hipMemcpyDeviceToHost,st));SCHECK(hipStreamSynchronize(st));
 }else{
  SCHECK(rdna_stage14_emit(indices,G,C,O,cam,R,t,fo,n,h,w,proj,depth,counter,keys,capacity,mode==1?1:mode==2?3:0,stream));
  SCHECK(hipMemcpyAsync(host_count,counter,sizeof(*host_count),hipMemcpyDeviceToHost,st));SCHECK(hipStreamSynchronize(st));
 }
 const size_t k=*host_count;if(k>capacity)return -1;
 if(k){
  if(mode==0||mode==4)SCHECK(rdna_emit_packed(proj,n,h,w,16,cum,keys,stream));
  // Prefix emits in increasing point-slot order. Stable radix sort of bits 20..63 preserves exact low-bit tie order.
  if(mode==4){size_t b=scratchbytes;SCHECK(rocprim::radix_sort_keys<FastSortConfig>(scratch,b,keys,sorted,k,20,64,st));}
  else SCHECK(rdna_stage14_sort(scratch,scratchbytes,keys,sorted,k,stream));
 }
 SCHECK(rdna_stage14_compose(proj,sorted,k,ranges,h,w,out,compose_mode,stream));
 return hipSuccess;
 #undef SCHECK
}

