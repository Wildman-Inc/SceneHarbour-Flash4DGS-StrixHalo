#include "temporal.hpp"
#include <immintrin.h>
namespace temporal21 {
void scan_sse2(const double* lo,const double* hi,size_t n,double a,double b,std::vector<int>& o){
 const __m128d va=_mm_set1_pd(a),vb=_mm_set1_pd(b);size_t i=0;
 for(;i+2<=n;i+=2){int mask=_mm_movemask_pd(_mm_and_pd(_mm_cmple_pd(_mm_loadu_pd(lo+i),vb),_mm_cmpge_pd(_mm_loadu_pd(hi+i),va)));if(mask&1)o.push_back((int)i);if(mask&2)o.push_back((int)i+1);}
 for(;i<n;i++)if(lo[i]<=b&&hi[i]>=a)o.push_back((int)i);
}
}
