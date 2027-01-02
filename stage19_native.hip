// Standalone C++/HIP native inference. No Python/Torch/ctypes runtime.
#define NOMINMAX
#include "stage18_inference_dispatch.hip"
#include "stage19_cps_io.hpp"
#ifndef STAGE19_NO_WMMA
#include "stage19_wmma.hpp"
#else
// RDNA2 has no native WMMA path. This stub cannot launch a matrix kernel.
inline int stage19_wmma_render(const int*,const float*,const float*,const int*,const float*,const float*,float,float,int,int,int,Proj*,float*,long long*,long long*,uint64_t*,uint64_t*,size_t,void*,size_t,long long*,float*,unsigned long long*,int,hipStream_t){return hipErrorNotSupported;}
#endif
#include "stage19_padded.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <memory>
using namespace cps19;
using Clock=std::chrono::steady_clock;
constexpr int W19=1352,H19=1014,BINS19=128;constexpr size_t pixels19=3ull*W19*H19;
// Stage32 diagnostics: preserve exactly one evaluation of each API; no extra GPU operations.
static void hc_checked(hipError_t e,const char* expr,int line){if(e!=hipSuccess)throw std::runtime_error(std::string("HIP code ")+std::to_string(int(e))+" "+hipGetErrorString(e)+" at "+expr+" (line "+std::to_string(line)+")");}
static void rc_checked(int e,const char* expr,int line){if(e)throw std::runtime_error("render status "+std::to_string(e)+" at "+expr+" (line "+std::to_string(line)+")");}
#define hc(expr) hc_checked((expr),#expr,__LINE__)
#define rc(expr) rc_checked((expr),#expr,__LINE__)
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
template<class T> struct Dev {
 T* p=nullptr;size_t n=0;Dev()=default;explicit Dev(size_t k){resize(k);}Dev(const Dev&)=delete;Dev& operator=(const Dev&)=delete;
 ~Dev(){if(p)(void)hipFree(p);}void resize(size_t k){if(k==n)return;if(p)hc(hipFree(p));p=nullptr;n=0;if(k){hc(hipMalloc((void**)&p,k*sizeof(T)));n=k;}}
 void put(const T* x,size_t k){req(k<=n,"device upload bound");hc(hipMemcpy(p,x,k*sizeof(T),hipMemcpyHostToDevice));}
 void get(T* x,size_t k)const{req(k<=n,"device read bound");if(k)hc(hipMemcpy(x,p,k*sizeof(T),hipMemcpyDeviceToHost));}
};
struct Inputs19 {
 Dev<float> G,C,cam,R;Dev<int> O,indices;std::array<int,BINS19> lengths{},offsets{};int n;float focal;
 Inputs19(const Model& m,const Camera& c):G(m.G.size()),C(m.C.size()),cam(3),R(9),O(m.O.size()),n(int(m.n)),focal(c.focal){
  G.put(m.G.data(),m.G.size());C.put(m.C.data(),m.C.size());O.put(m.O.data(),m.O.size());camera(c);
  std::vector<int> all;all.reserve(m.n*12);double e=std::sqrt(-2*std::log(.05));
  for(int bin=0;bin<BINS19;bin++){offsets[bin]=(int)all.size();double a=double(bin)/BINS19,b=double(bin+1)/BINS19;
   for(int i=0;i<n;i++){double mu=m.G[18*i+3],sig=1/double(m.G[18*i+7]);if(mu-e*sig-1e-6<=b&&mu+e*sig+1e-6>=a)all.push_back(i);}
   lengths[bin]=(int)all.size()-offsets[bin];req(lengths[bin]>0&&lengths[bin]<=1048576,"bin count");}
  indices.resize(all.size());indices.put(all.data(),all.size());
 }
 void camera(const Camera& c){cam.put(c.pos.data(),3);R.put(c.R.data(),9);focal=c.focal;}
};
struct Render19 {
 Inputs19& in;int mode,blend;size_t capacity=0,scratchbytes=0;unsigned long long host_count=0;int active=0;
 Dev<Proj> proj;Dev<float> depth,out;Dev<long long> counts,cum,ranges;Dev<unsigned long long> counter;Dev<uint64_t> keys,sorted;Dev<Byte> scratch;
 Render19(Inputs19& x,int m,int b=0):in(x),mode(m),blend(b),proj(x.n),depth(x.n),out(pixels19),counts(x.n),cum(x.n),ranges(((W19+15)/16)*((H19+15)/16)+1),counter(1){grow(1<<20);}
 void grow(size_t cap){req(cap>0&&cap<=32000000,"pair capacity guard");capacity=cap;keys.resize(cap);sorted.resize(cap);scratchbytes=std::max(stage18_scan_size(counts.p,cum.p,in.n),rdna_stage14_sort_workspace(keys.p,sorted.p,cap));req(scratchbytes>0,"scratch query");scratch.resize(scratchbytes);}
 void render(double t){
  req(t>=0&&t<=1,"timestamp bounds");int bin=std::min(BINS19-1,int(t*BINS19));active=in.lengths[bin];const int* ix=in.indices.p+in.offsets[bin];
  for(int k=0;k<2;k++){
   int e=mode==8?stage19_padded_render(ix,in.G.p,in.C.p,in.O.p,in.cam.p,in.R.p,float(t),in.focal,active,H19,W19,proj.p,depth.p,counts.p,cum.p,keys.p,sorted.p,capacity,scratch.p,scratchbytes,ranges.p,out.p,&host_count,nullptr):mode>=5?stage19_wmma_render(ix,in.G.p,in.C.p,in.O.p,in.cam.p,in.R.p,float(t),in.focal,active,H19,W19,proj.p,depth.p,counts.p,cum.p,keys.p,sorted.p,capacity,scratch.p,scratchbytes,ranges.p,out.p,&host_count,mode,nullptr):stage18_render(ix,in.G.p,in.C.p,in.O.p,in.cam.p,in.R.p,float(t),in.focal,active,H19,W19,proj.p,depth.p,counts.p,cum.p,counter.p,keys.p,sorted.p,capacity,scratch.p,scratchbytes,ranges.p,out.p,&host_count,mode,blend,nullptr);
   req(host_count<=32000000,"pair overflow");
   if(e==-1){if(host_count>capacity||mode!=8)grow(std::max<size_t>(host_count,std::min<size_t>(32000000,capacity*2)));continue;}rc(e);return;
  }throw std::runtime_error("capacity retry failed");
 }
 long long valid(){long long k=0;hc(hipMemcpy(&k,ranges.p+ranges.n-1,sizeof(k),hipMemcpyDeviceToHost));req(k>=0&&uint64_t(k)<=host_count,"valid pair count");return k;}
};
struct Samples19 {
 std::vector<double> plain,eventwall,gpu,pairs;std::vector<double> plain_pass,event_pass,gpu_pass;
};
static double mean(const std::vector<double>& x){return std::accumulate(x.begin(),x.end(),0.)/x.size();}
static double pct(std::vector<double> x,double p){std::sort(x.begin(),x.end());double pos=p*(x.size()-1);size_t a=size_t(pos);return x[a]+(pos-a)*(x[std::min(a+1,x.size()-1)]-x[a]);}
static void arr(std::ostream& o,const std::vector<double>& v){o<<"[";for(size_t i=0;i<v.size();i++)o<<(i?",":"")<<v[i];o<<"]";}
static void timing_json(std::ostream& o,const Samples19&s){
 o<<"{\"passes\":"<<s.gpu_pass.size()<<",\"discard_first\":11,\"frames_included\":"<<s.gpu.size();
 if(!s.plain.empty())o<<",\"plain_fps\":"<<1000/mean(s.plain)<<",\"plain_mean_ms\":"<<mean(s.plain)<<",\"plain_p95_ms\":"<<pct(s.plain,.95);
 if(!s.gpu.empty())o<<",\"gpu_stream_fps\":"<<1000/mean(s.gpu)<<",\"gpu_mean_ms\":"<<mean(s.gpu)<<",\"gpu_p95_ms\":"<<pct(s.gpu,.95)<<",\"event_wall_fps\":"<<1000/mean(s.eventwall)<<",\"event_wall_mean_ms\":"<<mean(s.eventwall)<<",\"event_wall_p95_ms\":"<<pct(s.eventwall,.95)<<",\"median_pairs\":"<<pct(s.pairs,.5);
 o<<",\"plain_per_pass_fps\":";arr(o,s.plain_pass);o<<",\"gpu_per_pass_fps\":";arr(o,s.gpu_pass);o<<",\"event_wall_per_pass_fps\":";arr(o,s.event_pass);o<<"}";
}
static void timed_pass(Render19& r,Samples19& s,bool event,bool warm=true){
 if(warm){auto tick=Clock::now();int j=0;while(ms(tick,Clock::now())<1000){r.render(double(j%300)/299);hc(hipDeviceSynchronize());++j;}}
 hipEvent_t a=nullptr,b=nullptr;if(event){hc(hipEventCreate(&a));hc(hipEventCreate(&b));}std::vector<double> wall,dev;
 for(int i=0;i<300;i++){
  hc(hipDeviceSynchronize());auto tick=Clock::now();
  if(event){hc(hipEventRecord(a));r.render(double(i)/299);hc(hipEventRecord(b));hc(hipEventSynchronize(b));}
  else{r.render(double(i)/299);hc(hipDeviceSynchronize());}
  double w=ms(tick,Clock::now());float g=0;if(event)hc(hipEventElapsedTime(&g,a,b));
  if(i>=11){wall.push_back(w);if(event){dev.push_back(g);s.pairs.push_back(double(r.host_count));}}
 }
 if(event){hc(hipEventDestroy(a));hc(hipEventDestroy(b));s.eventwall.insert(s.eventwall.end(),wall.begin(),wall.end());s.gpu.insert(s.gpu.end(),dev.begin(),dev.end());s.event_pass.push_back(1000/mean(wall));s.gpu_pass.push_back(1000/mean(dev));}
 else{s.plain.insert(s.plain.end(),wall.begin(),wall.end());s.plain_pass.push_back(1000/mean(wall));}
 std::cout<<"TIMING native mode "<<r.mode<<" "<<(event?"event":"plain")<<" wall "<<1000/mean(wall)<<" GPU "<<(event?1000/mean(dev):0)<<"\n"<<std::flush;
}
struct Quality19 {double psnr=0,quant=0,max_rgb=0,max_rmse=0;int count_bad=0,key_bad=0,frames=0;std::array<std::string,3> sample_rgb{},sample_keys{};};
static Quality19 quality(Render19& base,Render19& cand,Ground& gt){
 Quality19 q;Bytes target;std::vector<float> a(pixels19),b(pixels19);std::vector<uint64_t> ka,kb;
 for(int i=0;i<300;i++){
  double t=double(i)/299;base.render(t);base.out.get(a.data(),a.size());long long na=base.valid();ka.resize(size_t(na));base.sorted.get(ka.data(),ka.size());
  cand.render(t);cand.out.get(b.data(),b.size());long long nb=cand.valid();kb.resize(size_t(nb));cand.sorted.get(kb.data(),kb.size());q.count_bad+=na!=nb;q.key_bad+=ka!=kb;gt.get(i,target);
  double se=0,sq=0,delta2=0;for(size_t k=0;k<a.size();k++){float diff=std::abs(a[k]-b[k]);q.max_rgb=std::max(q.max_rgb,double(diff));delta2+=double(diff)*diff;float p=std::clamp(a[k],0.f,1.f),y=float(target[k])/255.f,d=p-y,dq=std::nearbyint(p*255.f)/255.f-y;se+=double(d*d);sq+=double(dq*dq);}
  q.max_rmse=std::max(q.max_rmse,std::sqrt(delta2/a.size()));q.psnr+=-10*std::log10(std::max(se/a.size(),1e-12));q.quant+=-10*std::log10(std::max(sq/a.size(),1e-12));++q.frames;
  if(i==0||i==150||i==299){int j=i==0?0:i==150?1:2;q.sample_rgb[j]=hash(a);q.sample_keys[j]=hash(ka);}
  if(i%100==0)std::cout<<"QUALITY "<<i<<" "<<-10*std::log10(se/a.size())<<"\n"<<std::flush;
 }
 q.psnr/=q.frames;q.quant/=q.frames;return q;
}
static void qjson(std::ostream& o,const Quality19& q){
 o<<"{\"frames\":"<<q.frames<<",\"mean_psnr_db\":"<<q.psnr<<",\"mean_rgb8_psnr_db\":"<<q.quant<<",\"max_rgb_delta\":"<<q.max_rgb<<",\"max_rmse\":"<<q.max_rmse<<",\"key_count_mismatch_frames\":"<<q.count_bad<<",\"key_mismatch_frames\":"<<q.key_bad;
 o<<",\"sample_frames\":[0,150,299],\"sample_rgb_sha256\":[";for(int i=0;i<3;i++)o<<(i?",\"":"\"")<<q.sample_rgb[i]<<"\"";o<<"],\"sample_keys_sha256\":[";for(int i=0;i<3;i++)o<<(i?",\"":"\"")<<q.sample_keys[i]<<"\"";o<<"]}";
}
static void synth(){
 Model m;m.n=257;m.G.resize(m.n*18);m.O.resize(m.n+1);m.C.resize(m.n*3);
 for(int i=0;i<257;i++){float*g=m.G.data()+i*18;g[2]=3;g[3]=.5;g[7]=1;g[8]=.025f;g[9]=g[13]=g[17]=.03f;m.O[i]=i;for(int j=0;j<3;j++)m.C[i*3+j]=float(((i*17+j*11)%39)-19)/19.f;}m.O[257]=257;
 Camera c{{0,0,0},{1,0,0,0,-1,0,0,0,1},1800.f/H19};Inputs19 in(m,c);Render19 a(in,0),b(in,4);b.grow(16);
 std::vector<float> va(pixels19),vb(pixels19);for(int i=0;i<3;i++){a.render(.5);b.render(.5);long long na=a.valid(),nb=b.valid();req(na>0&&na==nb,"synthetic ties count");std::vector<uint64_t> ka(size_t(na),0),kb(size_t(nb),0);a.sorted.get(ka.data(),ka.size());b.sorted.get(kb.data(),kb.size());a.out.get(va.data(),va.size());b.out.get(vb.data(),vb.size());req(ka==kb&&va==vb,"synthetic order/RGB");}
 std::cout<<"SYNTHETIC equal depth and forced overflow exact\n";
}
struct WGate19 {
 int frames=0,key_bad=0,count_bad=0;double max_rgb=0,max_rmse=0,base_psnr=0,cand_psnr=0;std::vector<double> baseline,variant;
};
static bool exact_gate(const WGate19& g){return g.key_bad==0&&g.count_bad==0&&g.max_rgb==0&&g.max_rmse==0;}
static void compare_wmma(Render19& a,Render19& b,double t,const Bytes* target,WGate19& g){
 std::vector<float> va(pixels19),vb(pixels19);a.render(t);a.out.get(va.data(),va.size());long long na=a.valid();std::vector<uint64_t> ka(size_t(na),0);a.sorted.get(ka.data(),ka.size());b.render(t);b.out.get(vb.data(),vb.size());long long nb=b.valid();std::vector<uint64_t> kb(size_t(nb),0);b.sorted.get(kb.data(),kb.size());
 g.count_bad+=na!=nb;g.key_bad+=ka!=kb;g.frames++;double err=0,ea=0,eb=0;for(size_t k=0;k<va.size();k++){double d=double(va[k])-vb[k];g.max_rgb=std::max(g.max_rgb,std::abs(d));err+=d*d;if(target){float x=float((*target)[k])/255.f;float fa=std::clamp(va[k],0.f,1.f)-x,fb=std::clamp(vb[k],0.f,1.f)-x;ea+=double(fa*fa);eb+=double(fb*fb);}}
 g.max_rmse=std::max(g.max_rmse,std::sqrt(err/va.size()));if(target){g.base_psnr+=-10*std::log10(std::max(ea/va.size(),1e-12));g.cand_psnr+=-10*std::log10(std::max(eb/va.size(),1e-12));}
}
static void wgjson(std::ostream& o,const WGate19&g){o<<"{\"frames\":"<<g.frames<<",\"key_bad\":"<<g.key_bad<<",\"count_bad\":"<<g.count_bad<<",\"max_rgb\":"<<g.max_rgb<<",\"max_rmse\":"<<g.max_rmse<<",\"base_psnr_db\":"<<g.base_psnr/g.frames<<",\"candidate_psnr_db\":"<<g.cand_psnr/g.frames<<",\"exact\":"<<(exact_gate(g)?"true":"false");if(!g.baseline.empty())o<<",\"base_plain_fps\":"<<1000/mean(g.baseline)<<",\"candidate_plain_fps\":"<<1000/mean(g.variant);o<<"}";}
static WGate19 synthetic_wmma(int mode){
 Model m;m.n=260;m.G.resize(m.n*18);m.O.resize(m.n+1);m.C.resize(m.n*3);
 for(int i=0;i<260;i++){float*g=m.G.data()+i*18;g[0]=.01f*float(i%3);g[1]=.01f*float(i%5);g[2]=i>=257?(i==257?-3.f:i==258?.199999f:.200001f):3;g[3]=.5;g[7]=1;g[8]=.025f;g[9]=g[13]=g[17]=.03f;m.O[i]=i;for(int j=0;j<3;j++)m.C[i*3+j]=float(((i*17+j*11)%39)-19)/19.f;}m.O[260]=260;
 Camera c{{0,0,0},{1,0,0,0,-1,0,0,0,1},1800.f/H19};Inputs19 in(m,c);Render19 a(in,4),b(in,mode);b.grow(16);WGate19 g;for(int i=0;i<3;i++)compare_wmma(a,b,.5,nullptr,g);return g;
}
static void wmma_experiment(Inputs19& in,const std::filesystem::path& data,const std::filesystem::path& dst,int first=5,int last=7){
 // Train cameras only, no cam00 image used for candidate selection. Local train
 // labels from the same Neural 3D Video footage; same labels for both renderers.
 auto train=data.parent_path().parent_path()/"sear_steak_stage4_fullres";const int camids[]={1,8,15};const int times[]={2,27,51,76,102,127,152,177,202,227,252,277};
 std::ofstream o(dst);req(bool(o),"WMMA report");o<<std::setprecision(15)<<"{\"train_only\":true,\"cameras\":[1,8,15],\"modes\":[";
 Render19 base(in,4);
 for(int mode=first;mode<=last;mode++){
  WGate19 sy=synthetic_wmma(mode),g;Render19 opt(in,mode);
  for(int c:camids){
   auto row=camera(data/"cameras.json",c).first;in.camera(row);char name[64];snprintf(name,sizeof(name),"cam%02d_rgb_1352x1014.npy",c);Ground gt(train/name);Bytes target;
   for(int i:times){gt.get(i,target);compare_wmma(base,opt,double(i)/299,&target,g);}
   // Alternating short A/B (same time/pose) measures full sync; rejected modes are diagnostic only.
   for(int rep=0;rep<2;rep++)for(int k=0;k<2;k++){
    bool candidate=bool((rep+k)%2);Render19& r=candidate?opt:base;auto tick=Clock::now();int j=0;while(ms(tick,Clock::now())<250){r.render(double(times[j++%12])/299);hc(hipDeviceSynchronize());}
    for(int f:times){hc(hipDeviceSynchronize());auto t=Clock::now();r.render(double(f)/299);hc(hipDeviceSynchronize());double w=ms(t,Clock::now());(candidate?g.variant:g.baseline).push_back(w);}
   }
  }
  bool accepted=exact_gate(sy)&&exact_gate(g)&&mean(g.variant)<mean(g.baseline)*.99; // strict exact + repeatable faster train gate
  if(mode!=first)o<<",";o<<"{\"mode\":"<<mode<<",\"synthetic\":";wgjson(o,sy);o<<",\"train\":";wgjson(o,g);o<<",\"accepted\":"<<(accepted?"true":"false")<<"}";
  std::cout<<(mode==8?"HOST_PADDED ":"WMMA ")<<mode<<" train PSNR "<<g.base_psnr/g.frames<<" -> "<<g.cand_psnr/g.frames<<" RGB "<<g.max_rgb<<" keys bad "<<g.key_bad<<" plain "<<1000/mean(g.baseline)<<" -> "<<1000/mean(g.variant)<<" accepted "<<accepted<<"\n"<<std::flush;
 }
 o<<"]}\n";
}

int main(int argc,char** argv){try{
 req(argc>=3,"usage: stage19_native.exe <official Sear directory> <report.json> [--timing-only] [--quality-only] [--passes N] [--blend 0|1] [--independent <model.npz> --independent-camera <views.npz>]");std::filesystem::path data=argv[1],dst=argv[2],ind,indcam;bool do_quality=true,do_timing=true,do_wmma=false,do_padded=false;int passes=4,blend=0;for(int i=3;i<argc;i++){std::string a=argv[i];if(a=="--timing-only")do_quality=false;else if(a=="--quality-only")do_timing=false;else if(a=="--wmma-gate")do_wmma=true;else if(a=="--padded-gate")do_padded=true;else if(a=="--passes"&&i+1<argc)passes=std::stoi(argv[++i]);else if(a=="--blend"&&i+1<argc)blend=std::stoi(argv[++i]);else if(a=="--independent"&&i+1<argc)ind=argv[++i];else if(a=="--independent-camera"&&i+1<argc)indcam=argv[++i];else throw std::runtime_error("unknown argument");}req(passes>=1&&passes<=4&&blend>=0&&blend<=1,"passes/blend");
 req(ind.empty()==indcam.empty(),"independent model and camera both required");req(ind.empty()||(!do_wmma&&!do_padded),"not supported for independent model");
 hipDeviceProp_t prop{};hc(hipGetDeviceProperties(&prop,0));
#ifdef STAGE19_NO_WMMA
 req(std::string(prop.gcnArchName).find("gfx1030")!=std::string::npos,"expected gfx1030 RDNA2");req(!do_wmma,"WMMA unsupported on gfx1030");
#else
 req(std::string(prop.gcnArchName).find("gfx1151")!=std::string::npos,"expected gfx1151");
#endif
 auto begin=Clock::now();auto m=ind.empty()?model(data/"cps_export.npz"):independent_model(ind);auto cam=ind.empty()?camera(data/"cameras.json"):independent_camera(indcam);auto hg=hash(m.G),hC=hash(m.C),ho=hash(m.O);
 if(ind.empty())req(hg=="b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643"&&hC=="03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf"&&ho=="68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501","normalized byte hash");
 Inputs19 in(m,cam.first);if(do_wmma){wmma_experiment(in,data,dst);return 0;}if(do_padded){wmma_experiment(in,data,dst,8,8);return 0;}Render19 base(in,0),test(in,4,blend);double setup=ms(begin,Clock::now());Quality19 q;
 if(do_quality){synth();req(file_sha256(data/"cam00_rgb_1352x1014.npy")=="1e46dea84611e169ea4a1eabc02c1bb3d4188e628eb624366ea8fffedc03fd27","GT SHA mismatch");Ground gt(data/"cam00_rgb_1352x1014.npy");q=quality(base,test,gt);req(q.count_bad==0&&q.key_bad==0&&q.max_rgb==0&&q.max_rmse==0,"quality parity");}
 Samples19 a,b;if(do_timing)for(bool ev:{false,true})for(int rep=0;rep<passes;rep++){if(rep%2){timed_pass(test,b,ev);timed_pass(base,a,ev);}else{timed_pass(base,a,ev);timed_pass(test,b,ev);}}
 std::ofstream o(dst);req(bool(o),"report write");o<<std::setprecision(15)<<"{\"renderer\":\"native C++ HIP\",\"model_sha256\":\""<<m.npz_sha<<"\",\"model_source\":\""<<(ind.empty()?"official CPS":"independent Stage18")<<"\",\"G_sha256\":\""<<hg<<"\",\"C_sha256\":\""<<hC<<"\",\"O_sha256\":\""<<ho<<"\",\"camera_sha256\":\""<<cam.second<<"\",\"points\":"<<m.n<<",\"coeff_rows\":"<<m.C.size()/3<<",\"blend\":"<<blend<<",\"setup_ms\":"<<setup<<",\"quality\":";
 if(do_quality)qjson(o,q);else o<<"null";o<<",\"base_mode0\":";timing_json(o,a);o<<",\"stable_mode4\":";timing_json(o,b);o<<"}\n";std::cout<<"FINAL native report written\n";return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}}
