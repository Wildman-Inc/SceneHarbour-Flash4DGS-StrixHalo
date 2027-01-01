#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
namespace resident28 {
using u64=uint64_t;
constexpr u64 GiB=1024ull*1024*1024;
constexpr u64 positive(u64 a,u64 b){return a>b?a-b:0;}
struct Budget {u64 availablePhysical{},totalPhysical{},availableCommit{},heapBudget{},heapUsage{};bool reported{};};
inline u64 allowance(const Budget& b){
 if(!b.reported)return 0;
 const u64 reserveOS=std::max(8*GiB,b.totalPhysical/10);
 const u64 reserveHeap=std::max(2*GiB,b.heapBudget/10);
 return std::min({positive(b.availablePhysical,reserveOS),positive(b.availableCommit,reserveOS),positive(positive(b.heapBudget,b.heapUsage),reserveHeap),b.availablePhysical/2});
}
inline bool fits(const Budget& b,u64 bytes,u64 maxStorage){return bytes>0&&bytes<=maxStorage&&bytes<=allowance(b);}
inline bool pack_geometry(float* dst,size_t dstFloats,const float* model,size_t points,const int* ids,size_t n){
 if(!dst||!model||!ids||n>std::numeric_limits<size_t>::max()/18||n*18>dstFloats||points>std::numeric_limits<size_t>::max()/18)return false;
 for(size_t j=0;j<n;j++)if(ids[j]<0||size_t(ids[j])>=points)return false;
 for(size_t c=0;c<18;c++)for(size_t j=0;j<n;j++)dst[c*n+j]=model[size_t(ids[j])*18+c];
 return true;
}
}
