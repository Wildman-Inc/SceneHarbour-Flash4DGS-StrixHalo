#include "temporal.hpp"
#include <immintrin.h>
namespace temporal21 {
void scan_avx512(const double* lo,const double* hi,size_t n,double a,double b,std::vector<int>& o){
 const __m512d va=_mm512_set1_pd(a),vb=_mm512_set1_pd(b);size_t i=0;
 const __m512i lanes=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
 for(;i+16<=n;i+=16){
  unsigned low=_mm512_cmp_pd_mask(_mm512_loadu_pd(lo+i),vb,_CMP_LE_OQ)&_mm512_cmp_pd_mask(_mm512_loadu_pd(hi+i),va,_CMP_GE_OQ);
  unsigned high=_mm512_cmp_pd_mask(_mm512_loadu_pd(lo+i+8),vb,_CMP_LE_OQ)&_mm512_cmp_pd_mask(_mm512_loadu_pd(hi+i+8),va,_CMP_GE_OQ);
  __mmask16 mask=(__mmask16)(low|(high<<8));
  unsigned k=(unsigned)__popcnt(mask);if(k){size_t at=o.size();o.resize(at+k);_mm512_mask_compressstoreu_epi32(o.data()+at,mask,_mm512_add_epi32(_mm512_set1_epi32((int)i),lanes));}
 }
 for(;i<n;i++)if(lo[i]<=b&&hi[i]>=a)o.push_back((int)i);
}
void bounds_avx512_fma(const double* mu,const double* sig,double* lo,double* hi,size_t n,double e){
 const __m512d v=_mm512_set1_pd(e),eps=_mm512_set1_pd(1e-6);size_t i=0;
 for(;i+8<=n;i+=8){auto m=_mm512_loadu_pd(mu+i),s=_mm512_loadu_pd(sig+i);_mm512_storeu_pd(lo+i,_mm512_sub_pd(_mm512_fnmadd_pd(v,s,m),eps));_mm512_storeu_pd(hi+i,_mm512_add_pd(_mm512_fmadd_pd(v,s,m),eps));}
 for(;i<n;i++){lo[i]=std::fma(-e,sig[i],mu[i])-1e-6;hi[i]=std::fma(e,sig[i],mu[i])+1e-6;}
}
}
