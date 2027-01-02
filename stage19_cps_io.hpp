#pragma once
// Native numeric CPS reader for the author's ZIP_STORED export. No pickle, Python,
// third-party model loader, or external data access. Bounds/CRC/shape checks.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib,"bcrypt.lib")
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace cps19 {
using Byte=uint8_t; using Bytes=std::vector<Byte>;
inline void req(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
inline Bytes read(const std::filesystem::path& p){std::ifstream f(p,std::ios::binary|std::ios::ate);req(bool(f),"open file");auto n=f.tellg();req(n>=0&&uint64_t(n)<(1ull<<32),"file size guard");Bytes b(size_t(n),0);f.seekg(0);f.read((char*)b.data(),b.size());req(bool(f),"read file");return b;}
inline uint16_t u16(const Bytes& b,size_t o){req(o+2<=b.size(),"uint16 bounds");return uint16_t(b[o])|uint16_t(b[o+1])<<8;}
inline uint32_t u32(const Bytes& b,size_t o){req(o+4<=b.size(),"uint32 bounds");return uint32_t(b[o])|uint32_t(b[o+1])<<8|uint32_t(b[o+2])<<16|uint32_t(b[o+3])<<24;}
inline uint32_t crc32(const Byte* p,size_t n){static const auto tab=[](){std::array<uint32_t,256> t{};for(unsigned i=0;i<256;++i){uint32_t c=i;for(int j=0;j<8;++j)c=(c>>1)^(0xedb88320u&uint32_t(-(int)(c&1)));t[i]=c;}return t;}();uint32_t c=~0u;for(size_t i=0;i<n;i++)c=(c>>8)^tab[(c^p[i])&255];return ~c;}
inline std::string sha256(const void* p,size_t n){
 BCRYPT_ALG_HANDLE alg=nullptr;BCRYPT_HASH_HANDLE h=nullptr;DWORD len=0,got=0;std::array<Byte,32> digest{};
 auto check=[](NTSTATUS r){req(r>=0,"BCrypt SHA256");};
 check(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0));
 check(BCryptGetProperty(alg,BCRYPT_OBJECT_LENGTH,(PUCHAR)&len,sizeof(len),&got,0));Bytes buf(len);
 check(BCryptCreateHash(alg,&h,buf.data(),len,nullptr,0,0));
 const Byte* q=(const Byte*)p;while(n){ULONG k=ULONG(std::min<size_t>(n,64u<<20));check(BCryptHashData(h,const_cast<PUCHAR>(q),k,0));q+=k;n-=k;}
 check(BCryptFinishHash(h,digest.data(),(ULONG)digest.size(),0));BCryptDestroyHash(h);BCryptCloseAlgorithmProvider(alg,0);
 std::ostringstream o;for(auto x:digest)o<<std::hex<<std::setfill('0')<<std::setw(2)<<int(x);return o.str();
}
inline std::string file_sha256(const std::filesystem::path& p){
 std::ifstream f(p,std::ios::binary);req(bool(f),"hash file open");
 BCRYPT_ALG_HANDLE alg=nullptr;BCRYPT_HASH_HANDLE h=nullptr;DWORD len=0,got=0;std::array<Byte,32> digest{};
 auto check=[](NTSTATUS r){req(r>=0,"BCrypt stream SHA256");};
 check(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0));
 check(BCryptGetProperty(alg,BCRYPT_OBJECT_LENGTH,(PUCHAR)&len,sizeof(len),&got,0));Bytes buf(len),chunk(4u<<20);
 check(BCryptCreateHash(alg,&h,buf.data(),len,nullptr,0,0));
 while(f){f.read((char*)chunk.data(),chunk.size());auto n=f.gcount();if(n)check(BCryptHashData(h,chunk.data(),ULONG(n),0));}
 req(f.eof(),"file hash read error");check(BCryptFinishHash(h,digest.data(),ULONG(digest.size()),0));BCryptDestroyHash(h);BCryptCloseAlgorithmProvider(alg,0);
 std::ostringstream o;for(auto x:digest)o<<std::hex<<std::setfill('0')<<std::setw(2)<<int(x);return o.str();
}
template<class T> std::string hash(const std::vector<T>& v){return sha256(v.data(),v.size()*sizeof(T));}
struct Npy {std::string dtype;std::vector<size_t> shape;size_t offset=0;};
inline Npy npy_header(const Byte* p,size_t n){
 req(n>=12&&p[0]==0x93&&std::memcmp(p+1,"NUMPY",5)==0,"NPY magic");
 uint32_t len=0;size_t head=0;if(p[6]==1){head=10;len=uint32_t(p[8])|uint32_t(p[9])<<8;}else if(p[6]==2||p[6]==3){head=12;len=uint32_t(p[8])|uint32_t(p[9])<<8|uint32_t(p[10])<<16|uint32_t(p[11])<<24;}else throw std::runtime_error("unsupported NPY version");
 req(head+len<=n&&len<65536,"NPY header bounds");std::string s((const char*)p+head,len);Npy a;a.offset=head+len;
 req(s.find("False",s.find("fortran_order"))!=std::string::npos,"NPY Fortran rejected");
 auto d=s.find("descr");req(d!=std::string::npos,"dtype field");d=s.find(':',d);auto q=s.find_first_of("'\"",d+1);auto end=s.find(s[q],q+1);a.dtype=s.substr(q+1,end-q-1);
 auto k=s.find("shape");req(k!=std::string::npos,"shape field");k=s.find('(',k)+1;auto e=s.find(')',k);req(e!=std::string::npos,"shape tuple");while(k<e){if(s[k]>='0'&&s[k]<='9'){size_t z=0;while(k<e&&s[k]>='0'&&s[k]<='9'){req(z<1000000000,"shape guard");z=z*10+s[k++]-'0';}a.shape.push_back(z);}else ++k;}
 return a;
}
struct Entry {size_t pos,size;};
inline std::map<std::string,Entry> zip_stored(const Bytes& b,unsigned expected_fields=11){
 req(b.size()>22,"ZIP truncated");size_t e=b.size()-22,lower=b.size()>65557?b.size()-65557:0;
 while(e>lower&&u32(b,e)!=0x06054b50)--e;req(u32(b,e)==0x06054b50,"ZIP EOCD");
 req(u16(b,e+4)==0&&u16(b,e+6)==0,"multidisk ZIP");auto n=u16(b,e+10);size_t k=u32(b,e+16);req(n==expected_fields,"unexpected CPS field count");
 std::map<std::string,Entry> out;
 for(unsigned i=0;i<n;i++){
  req(u32(b,k)==0x02014b50,"ZIP central header");req(u16(b,k+10)==0,"compressed NPZ unsupported (original checkpoint is STORED)");req((u16(b,k+8)&1)==0,"encrypted ZIP");
  uint32_t crc=u32(b,k+16),cs=u32(b,k+20),us=u32(b,k+24);req(cs==us,"stored ZIP size");
  auto nl=u16(b,k+28),xl=u16(b,k+30),cl=u16(b,k+32);size_t l=u32(b,k+42);req(k+46+nl+xl+cl<=b.size(),"ZIP central bounds");
  std::string name((const char*)b.data()+k+46,nl);req(name.find('/')==std::string::npos&&name.find('\\')==std::string::npos,"unexpected ZIP path");
  req(u32(b,l)==0x04034b50&&u16(b,l+8)==0,"ZIP local header");size_t pos=l+30+u16(b,l+26)+u16(b,l+28);req(pos<=b.size()&&us<=b.size()-pos,"ZIP local bounds");
  req(crc32(b.data()+pos,us)==crc,"ZIP CRC mismatch");req(out.emplace(name,Entry{pos,us}).second,"duplicate ZIP member");k+=46+nl+xl+cl;
 }
 return out;
}
template<class T> std::vector<T> arr(const Bytes& b,const std::map<std::string,Entry>& zip,const std::string& name,const std::string& dtype,const std::vector<size_t>& shape){
 auto e=zip.at(name+".npy");Npy a=npy_header(b.data()+e.pos,e.size);req(a.dtype==dtype&&a.shape==shape,"NPY dtype/shape mismatch");
 size_t cnt=1;for(auto n:shape){req(n&&cnt<=1000000000/n,"array size guard");cnt*=n;}req(a.offset+sizeof(T)*cnt==e.size,"array payload length");std::vector<T> v(cnt);std::memcpy(v.data(),b.data()+e.pos+a.offset,cnt*sizeof(T));return v;
}
struct Model {std::vector<float> G,C;std::vector<int> O;size_t n;std::string npz_sha;};
// Keep host normalization FP64 multiply/add order explicit; GPU kernel compilation
// retains original contraction behavior. Exact normalized hash is checked before render.
#pragma clang fp contract(off)
inline Model model(const std::filesystem::path& p,bool coffee_ok=false){
 Bytes b=read(p);Model m;m.npz_sha=hash(b);req(m.npz_sha=="99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077"||(coffee_ok&&m.npz_sha=="6db0935bb1efd0f5a773b2ee3c3bc799d36af4974b2d83a4421d9ce133d13c85"),"unexpected official CPS SHA");
 auto z=zip_stored(b);auto e=z.at("levels.npy");Npy a=npy_header(b.data()+e.pos,e.size);req(a.shape.size()==1,"levels dims");m.n=a.shape[0];const size_t n=m.n;req(n>0&&n<=1048576,"point count");
 auto chain=arr<int16_t>(b,z,"chain","<i2",{5});req(chain==std::vector<int16_t>({3,5,7,16,16}),"CPS chain");
 auto levels=arr<uint8_t>(b,z,"levels","|u1",{n});m.O.resize(n+1);m.O[0]=0;const int bands[]={1,4,9,16,32,48};for(size_t i=0;i<n;i++){req(levels[i]<6,"SH level");m.O[i+1]=m.O[i]+bands[levels[i]];}
 auto dc=arr<float>(b,z,"dc","<f4",{n,3});auto sh=arr<float>(b,z,"sh_packed","<f4",{size_t(m.O[n])-n,3});
 m.C.resize(size_t(m.O[n])*3);size_t si=0;for(size_t i=0;i<n;i++){for(int k=0;k<3;k++)m.C[3*m.O[i]+k]=dc[3*i+k];for(int j=m.O[i]+1;j<m.O[i+1];j++)for(int k=0;k<3;k++)m.C[3*j+k]=sh[si++];}req(si==sh.size(),"SH packing");
 auto xyz=arr<float>(b,z,"xyz","<f4",{n,3}),scale=arr<float>(b,z,"scale","<f4",{n,3}),rot=arr<float>(b,z,"rot","<f4",{n,4}),qr=arr<float>(b,z,"rquat","<f4",{n,4});
 auto opacity=arr<float>(b,z,"opacity","<f4",{n,1}),tmean=arr<float>(b,z,"t_mean","<f4",{n,1}),tscale=arr<float>(b,z,"t_scale","<f4",{n,1});
 m.G.resize(n*18);
 for(size_t i=0;i<n;i++){
  double q[4],r[4],lq=0,lr=0;for(int k=0;k<4;k++){q[k]=rot[i*4+k];r[k]=qr[i*4+k];lq+=q[k]*q[k];lr+=r[k]*r[k];}lq=std::sqrt(lq);lr=std::sqrt(lr);req(lq>0&&lr>0,"quaternion zero");for(int k=0;k<4;k++){q[k]/=lq;r[k]/=lr;}
  double A=q[0],B=q[1],C=q[2],D=q[3],P=r[0],Q=r[1],R=r[2],S=r[3];
  double L[4][4]={{A,-B,-C,-D},{B,A,-D,C},{C,D,A,-B},{D,-C,B,A}};
  double M[4][4]={{P,-Q,-R,-S},{Q,P,S,-R},{R,-S,P,Q},{S,R,-Q,P}};
  double sc[4]={std::exp(double(scale[3*i])),std::exp(double(scale[3*i+1])),std::exp(double(scale[3*i+2])),std::exp(double(tscale[i]))};
  double F[4][4];for(int x=0;x<4;x++)for(int y=0;y<4;y++){double sum=0;for(int k=0;k<4;k++)sum+=L[3-x][k]*M[3-y][k];F[x][y]=sum*sc[y];}
  double tv=0;for(int k=0;k<4;k++)tv+=F[3][k]*F[3][k];req(tv>0&&std::isfinite(tv),"conditional time variance");
  double v[3]{},cond[3][4];for(int x=0;x<3;x++){for(int k=0;k<4;k++)v[x]+=F[x][k]*F[3][k];v[x]/=tv;for(int k=0;k<4;k++)cond[x][k]=F[x][k]-v[x]*F[3][k];}
  float* g=m.G.data()+i*18;for(int k=0;k<3;k++)g[k]=xyz[3*i+k];g[3]=tmean[i];for(int k=0;k<3;k++)g[4+k]=float(v[k]);g[7]=float(1/std::sqrt(tv));g[8]=float(1/(1+std::exp(-double(opacity[i]))));
  for(int x=0;x<3;x++)for(int y=0;y<3;y++){double s=0;for(int k=0;k<4;k++)s+=cond[x][k]*cond[y][k];g[9+3*x+y]=float(s);}
 }
 for(float x:m.G)req(std::isfinite(x),"nonfinite Gaussian");for(float x:m.C)req(std::isfinite(x),"nonfinite SH");
 return m;
}

inline Model independent_model(const std::filesystem::path& p){
 Bytes b=read(p);Model m;m.npz_sha=hash(b);req(m.npz_sha=="dd92379aa837f50b37e4e72a19e65b1a996167d797146386bac0606405cbd222","unexpected Stage18 model SHA");auto z=zip_stored(b,12);const size_t n=779726;m.n=n;
 auto mu=arr<float>(b,z,"mu","<f4",{n,3}),mt=arr<float>(b,z,"mt","<f4",{n,1}),vel=arr<float>(b,z,"vel","<f4",{n,3}),ls=arr<float>(b,z,"ls","<f4",{n,3}),off=arr<float>(b,z,"off","<f4",{n,3}),lt=arr<float>(b,z,"lt","<f4",{n,1}),opacity=arr<float>(b,z,"opacity","<f4",{n,1});
 auto lv=arr<uint8_t>(b,z,"levels","|u1",{n});m.O=arr<int>(b,z,"offsets","<i4",{n+1});m.C=arr<float>(b,z,"coefficients","<f4",{1652764,3});
 const int bands[]={1,4,9,16,32,48};req(m.O[0]==0&&m.O[n]==1652764,"independent SH offsets");m.G.resize(n*18);
 for(size_t i=0;i<n;i++){
  req(lv[i]<6&&m.O[i+1]-m.O[i]==bands[lv[i]],"independent SH bands");
  float x=std::exp(std::clamp(ls[3*i],-8.f,-.1f)),y=std::exp(std::clamp(ls[3*i+1],-8.f,-.1f)),w=std::exp(std::clamp(ls[3*i+2],-8.f,-.1f));float L[3][3]={{x,0,0},{off[3*i],y,0},{off[3*i+1],off[3*i+2],w}};
  float* g=m.G.data()+18*i;for(int k=0;k<3;k++){g[k]=mu[3*i+k];g[4+k]=vel[3*i+k];}g[3]=mt[i];g[7]=std::exp(-lt[i]);g[8]=1.f/(1.f+std::exp(-opacity[i]));
  for(int a=0;a<3;a++)for(int c=0;c<3;c++){float s=0.f;for(int k=0;k<3;k++)s+=L[a][k]*L[c][k];g[9+a*3+c]=s;}
 }
 for(float x:m.G)req(std::isfinite(x),"nonfinite independent Gaussian");for(float x:m.C)req(std::isfinite(x),"nonfinite independent SH");return m;
}
#pragma clang fp contract(on)
struct Camera{std::array<float,3> pos;std::array<float,9> R;float focal;};

inline std::pair<Camera,std::string> independent_camera(const std::filesystem::path& p){
 auto b=read(p);std::array<float,13> a{};
 if(b.size()==52){std::memcpy(a.data(),b.data(),b.size());}
 else{
  req(hash(b)=="58faa4fdf12da5034cdff0792a602a0f263ac534487fb363eff95ea19ec392c3","independent views SHA");auto z=zip_stored(b,4);
  auto c=arr<float>(b,z,"camera","<f4",{1260,3}),r=arr<float>(b,z,"rot","<f4",{1260,3,3}),f=arr<float>(b,z,"focal","<f4",{1260});auto t=arr<uint8_t>(b,z,"train","|b1",{1260});req(!t[0],"expected held-out view");
  std::copy_n(c.begin(),3,a.begin());std::copy_n(r.begin(),9,a.begin()+3);a[12]=f[0];
 }
 auto h=sha256(a.data(),sizeof(a));req(h=="79dd5648e7e30caa9c2a6147ba7f1bfbd29dbaed0ad8829b6626b7e281435c04","independent cam00 float32 SHA");
 Camera out{};std::copy_n(a.begin(),3,out.pos.begin());std::copy_n(a.begin()+3,9,out.R.begin());out.focal=a[12];return {out,h};
}
inline std::vector<double> json_numbers(const std::string& o,const char* key,size_t count){
 auto k=o.find(std::string("\"")+key+"\"");req(k!=std::string::npos,"missing camera field");k=o.find(':',k)+1;
 std::vector<double> v;while(v.size()<count&&k<o.size()){char c=o[k];if(c=='-'||c=='+'||c=='.'||(c>='0'&&c<='9')){size_t consumed=0;double x=std::stod(o.substr(k),&consumed);req(consumed>0&&std::isfinite(x),"camera number");v.push_back(x);k+=consumed;}else{req(c!='}'&&c!='"',"camera field bounds");++k;}}
 req(v.size()==count,"camera field count");return v;
}
inline Camera parse_camera(const std::string& o){auto p=json_numbers(o,"position",3),r=json_numbers(o,"rotation",9),fy=json_numbers(o,"fy",1),fx=json_numbers(o,"fx",1),h=json_numbers(o,"height",1);req(fy[0]==fx[0]&&h[0]>0,"focal assumption");Camera c;for(int i=0;i<3;i++)c.pos[i]=float(p[i]);for(int i=0;i<3;i++)for(int j=0;j<3;j++)c.R[i*3+j]=float(r[j*3+i])*(i==1?-1.f:1.f);c.focal=float(2*fy[0]/h[0]);return c;}
inline std::pair<Camera,std::string> camera(const std::filesystem::path& p,int cam=0,bool coffee_ok=false){
 auto b=read(p);auto h=hash(b);req(h=="8e4c31672af8e3e884f3d45ee1c0b057083eb3ff6324c3d79e1a3826b275b052"||(coffee_ok&&h=="18696e320193f8e5c504edaec64f4f19471e2ec9ee9d00a3ae6ef4f7b2c698a7"),"official camera JSON SHA");std::string s((char*)b.data(),b.size());
 Camera base{};for(int i=0;i<300;i++){char name[32];snprintf(name,sizeof(name),"cam%02d_%04d",cam,i);auto k=s.find(std::string("\"")+name+"\"");req(k!=std::string::npos,"camera frame absent");auto a=s.rfind('{',k),e=s.find('}',k);req(a!=std::string::npos&&e!=std::string::npos,"camera object");Camera c=parse_camera(s.substr(a,e-a+1));if(i==0)base=c;else req(c.pos==base.pos&&c.R==base.R&&c.focal==base.focal,"camera not fixed");}return {base,h};
}
struct Ground {std::ifstream f;size_t offset;size_t frame_bytes=1352ull*1014*3;Ground(const std::filesystem::path& p):f(p,std::ios::binary){req(bool(f),"GT open");Bytes b(65536);f.read((char*)b.data(),b.size());req(bool(f),"GT read header");auto a=npy_header(b.data(),b.size());req(a.dtype=="|u1"&&a.shape==std::vector<size_t>({300,1014,1352,3}),"GT dtype/shape");offset=a.offset;f.seekg(0,std::ios::end);req(uint64_t(f.tellg())==offset+300*frame_bytes,"GT bytes");}
 void get(int i,Bytes& buf){req(i>=0&&i<300,"GT frame");buf.resize(frame_bytes);f.seekg(std::streamoff(offset+i*frame_bytes));f.read((char*)buf.data(),buf.size());req(bool(f),"GT read");}
};
}
