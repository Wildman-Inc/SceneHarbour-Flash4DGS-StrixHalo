#include "temporal.hpp"
#include <immintrin.h>
namespace temporal21 {
void scan_avx2(const double* lo,const double* hi,size_t n,double a,double b,std::vector<int>& o){
 const __m256d va=_mm256_set1_pd(a),vb=_mm256_set1_pd(b);size_t i=0;
 for(;i+4<=n;i+=4){unsigned mask=(unsigned)_mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(_mm256_loadu_pd(lo+i),vb,_CMP_LE_OQ),_mm256_cmp_pd(_mm256_loadu_pd(hi+i),va,_CMP_GE_OQ)));while(mask){unsigned long k;_BitScanForward(&k,mask);o.push_back((int)(i+k));mask&=mask-1;}}
 for(;i<n;i++)if(lo[i]<=b&&hi[i]>=a)o.push_back((int)i);
}
}
