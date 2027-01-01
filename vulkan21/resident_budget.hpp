#pragma once
#include <algorithm>
#include <cstdint>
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
}
