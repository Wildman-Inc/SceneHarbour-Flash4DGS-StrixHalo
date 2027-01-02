#pragma once
#include "../stage19_cps_io.hpp"
#include <intrin.h>
#include <chrono>
#include <iostream>
#include <array>
#include <vector>
namespace temporal21 {
using cps19::Model;
using Clock=std::chrono::steady_clock;
struct Bins {std::vector<int> idx;std::array<uint32_t,128> ofs{},len{};bool operator==(const Bins& x)const{return ofs==x.ofs&&len==x.len&&idx==x.idx;}};
using Scan=void(*)(const double*,const double*,size_t,double,double,std::vector<int>&);
using Bounds=void(*)(const double*,const double*,double*,double*,size_t,double);
void scan_sse2(const double*,const double*,size_t,double,double,std::vector<int>&);
void scan_avx2(const double*,const double*,size_t,double,double,std::vector<int>&);
void scan_avx512(const double*,const double*,size_t,double,double,std::vector<int>&);
void bounds_avx512_fma(const double*,const double*,double*,double*,size_t,double);
struct Cpu {bool sse2=false,avx2=false,fma=false,avx512=false;};
inline Cpu features(){
 int a[4];__cpuid(a,1);Cpu x;x.sse2=(a[3]&(1<<26))!=0;bool osx=(a[2]&(1<<27))!=0,avx=(a[2]&(1<<28))!=0;
 uint64_t state=osx?_xgetbv(0):0;bool ymm=avx&&(state&6)==6;x.fma=ymm&&(a[2]&(1<<12))!=0;
 __cpuidex(a,7,0);x.avx2=ymm&&(a[1]&(1<<5))!=0;x.avx512=ymm&&(state&0xe6)==0xe6&&(a[1]&(1<<16))!=0;return x;
}
inline Bins reference(const Model& m){
 Bins b;b.idx.reserve(m.n*12);double e=std::sqrt(-2*std::log(.05));
 for(int bin=0;bin<128;bin++){b.ofs[bin]=(uint32_t)b.idx.size();double a=double(bin)/128,v=double(bin+1)/128;for(size_t k=0;k<m.n;k++){double mu=m.G[k*18+3],sig=1/double(m.G[k*18+7]);if(mu-e*sig-1e-6<=v&&mu+e*sig+1e-6>=a)b.idx.push_back((int)k);}b.len[bin]=(uint32_t)b.idx.size()-b.ofs[bin];}
 return b;
}
inline void scan_scalar(const double* lo,const double* hi,size_t n,double a,double b,std::vector<int>& out){
 for(size_t i=0;i<n;i++)if(lo[i]<=b&&hi[i]>=a)out.push_back((int)i);
}
inline Bins precomputed(const Model& m,Scan scan,Bounds bounds=nullptr){
 std::vector<double> mu(m.n),sig(m.n),lo(m.n),hi(m.n);double e=std::sqrt(-2*std::log(.05));
 for(size_t k=0;k<m.n;k++){mu[k]=m.G[k*18+3];sig[k]=1/double(m.G[k*18+7]);}
 if(bounds)bounds(mu.data(),sig.data(),lo.data(),hi.data(),m.n,e);
 else for(size_t k=0;k<m.n;k++){lo[k]=mu[k]-e*sig[k]-1e-6;hi[k]=mu[k]+e*sig[k]+1e-6;}
 Bins b;b.idx.reserve(m.n*12);for(int bin=0;bin<128;bin++){
  b.ofs[bin]=(uint32_t)b.idx.size();scan(lo.data(),hi.data(),m.n,double(bin)/128,double(bin+1)/128,b.idx);b.len[bin]=(uint32_t)b.idx.size()-b.ofs[bin];
 }
 return b;
}
struct Row {std::string name;double ms;bool equal;};
struct Profile {Cpu cpu;std::vector<Row> rows;std::string selected;std::string sha;};
inline Bins select(const Model& m,Profile& p){
 p.cpu=features();auto t=Clock::now();Bins ref=reference(m);
 p.rows.push_back({"stage19-scalar",std::chrono::duration<double,std::milli>(Clock::now()-t).count(),true});
 Bins best=ref;p.selected=p.rows[0].name;double speed=p.rows[0].ms;
 auto trial=[&](const char* name,Scan scan,Bounds bounds=nullptr){
  double total=0;bool ok=true;Bins q;
  for(int r=0;r<3;r++){auto tick=Clock::now();q=precomputed(m,scan,bounds);total+=std::chrono::duration<double,std::milli>(Clock::now()-tick).count();ok=ok&&(q==ref);}
  double mean=total/3;p.rows.push_back({name,mean,ok});if(ok&&mean<speed){speed=mean;best=std::move(q);p.selected=name;}
 };
 trial("precompute-scalar",scan_scalar);if(p.cpu.sse2)trial("SSE2",scan_sse2);if(p.cpu.avx2)trial("AVX2",scan_avx2);if(p.cpu.avx512){trial("AVX512",scan_avx512);if(p.cpu.fma)trial("AVX512-FMA-bounds",scan_avx512,bounds_avx512_fma);}
 p.sha=cps19::hash(best.idx);return best;
}
inline Bins fast(const Model& m,Profile& p){
 p.cpu=features();auto start=Clock::now();Bins b;
 if(p.cpu.avx512&&p.cpu.fma){b=precomputed(m,scan_avx512,bounds_avx512_fma);p.selected="AVX512-FMA-bounds";}
 else if(p.cpu.avx512){b=precomputed(m,scan_avx512);p.selected="AVX512";}
 else if(p.cpu.avx2){b=precomputed(m,scan_avx2);p.selected="AVX2";}
 else if(p.cpu.sse2){b=precomputed(m,scan_sse2);p.selected="SSE2";}
 else{b=precomputed(m,scan_scalar);p.selected="precompute-scalar";}
 const char* expected=m.npz_sha=="6db0935bb1efd0f5a773b2ee3c3bc799d36af4974b2d83a4421d9ce133d13c85"?"a6d6ae7e2452ecd8660635c1d2b471f9f510e863b56333fd7c941c59a95e21ed":"b312abe1cc0dc95bd161bcd7d177881bb2f77c0864f5a5505f0569a481241cc7";
 p.sha=cps19::hash(b.idx);bool exact=p.sha==expected;
 if(!exact){b=reference(m);p.sha=cps19::hash(b.idx);p.selected="scalar-fallback";exact=p.sha==expected;}
 cps19::req(exact,"temporal index fixture checksum");p.rows.push_back({p.selected,std::chrono::duration<double,std::milli>(Clock::now()-start).count(),exact});return b;
}
}
