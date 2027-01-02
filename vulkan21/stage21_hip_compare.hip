#define main stage19_main_unused
#include "../stage19_native.hip"
#undef main
#include "camera21.hpp"
#include "stage21_identity.hpp"
#include "resident_budget.hpp"
static void exact_write(HANDLE h,const void* src,size_t size){
 const char* p=(const char*)src;while(size){DWORD got=0,k=(DWORD)std::min<size_t>(size,1u<<20);req(WriteFile(h,p,k,&got,nullptr)!=0&&got>0,"reference pipe write");p+=got;size-=got;}
}
static void exact_read(HANDLE h,void* dst,size_t size){char* p=(char*)dst;while(size){DWORD got=0,k=(DWORD)std::min<size_t>(size,1u<<20);req(ReadFile(h,p,k,&got,nullptr)!=0&&got>0,"reference pipe read");p+=got;size-=got;}}
static HANDLE connect_ref(const std::string& p){auto until=Clock::now()+std::chrono::seconds(120);do{HANDLE h=CreateFileA(p.c_str(),GENERIC_READ,0,nullptr,OPEN_EXISTING,0,nullptr);if(h!=INVALID_HANDLE_VALUE)return h;DWORD e=GetLastError();req(e==ERROR_FILE_NOT_FOUND||e==ERROR_PIPE_BUSY,"reference pipe open");Sleep(100);}while(Clock::now()<until);throw std::runtime_error("reference pipe timeout");}
static std::pair<std::string,bool> runtime_identity(){wchar_t module[32768],exe[32768];auto h=GetModuleHandleW(L"amdhip64_7.dll");req(h!=nullptr,"HIP module missing");DWORD n=GetModuleFileNameW(h,module,32768),k=GetModuleFileNameW(nullptr,exe,32768);req(n>0&&n<32768&&k>0&&k<32768,"HIP module path");std::filesystem::path path(module),expected=std::filesystem::path(exe).parent_path()/L"amdhip64_7.dll";bool local=std::filesystem::exists(expected)&&std::filesystem::equivalent(path,expected);
#ifdef STAGE33_REQUIRE_APP_LOCAL
 req(local,"HIP runtime is not app-local");
#endif
 return {file_sha256(path),local};}
static void pass21(Inputs19& in,Render19& r,const Camera& c,bool moving,Samples19& s,bool event,int count){
 auto warm=Clock::now();int j=0;while(ms(warm,Clock::now())<1000){double t=double(j++%300)/299;if(moving)in.camera(stage21_camera(c,t,true));r.render(t);hc(hipDeviceSynchronize());}
 hipEvent_t a=nullptr,b=nullptr;if(event){hc(hipEventCreate(&a));hc(hipEventCreate(&b));}
 std::vector<double> wall,dev;
 for(int i=0;i<count;i++){
  int frame=count==1?0:i*299/(count-1);double t=double(frame)/299;hc(hipDeviceSynchronize());auto tick=Clock::now();if(event)hc(hipEventRecord(a));
  if(moving)in.camera(stage21_camera(c,t,true));r.render(t);
  if(event){hc(hipEventRecord(b));hc(hipEventSynchronize(b));}else hc(hipDeviceSynchronize());
  double w=ms(tick,Clock::now());float g=0;if(event)hc(hipEventElapsedTime(&g,a,b));
  if(i>=std::min(11,count/2)){wall.push_back(w);if(event){dev.push_back(g);s.pairs.push_back(double(r.host_count));}}
 }
 if(event){hc(hipEventDestroy(a));hc(hipEventDestroy(b));s.eventwall.insert(s.eventwall.end(),wall.begin(),wall.end());s.gpu.insert(s.gpu.end(),dev.begin(),dev.end());s.event_pass.push_back(1000/mean(wall));s.gpu_pass.push_back(1000/mean(dev));}
 else{s.plain.insert(s.plain.end(),wall.begin(),wall.end());s.plain_pass.push_back(1000/mean(wall));}
 std::cout<<"HIP "<<(moving?"moving":"fixed")<<" "<<(event?"event":"plain")<<" wall "<<1000/mean(wall)<<" GPU "<<(event?1000/mean(dev):0)<<"\n"<<std::flush;
}
int main(int argc,char** argv){const char* phase="parse";try{
 auto mark=[&](const char* value){phase=value;std::cerr<<"PHASE "<<phase<<"\n"<<std::flush;};
 req(argc>=3,"usage stage21_hip_compare data report [--moving] [--frames N] [--passes N] [--pipe name|--reference-pipe name] [--probe-device|--single-frame]");
 std::filesystem::path data=argv[1],dst=argv[2];bool moving=false,probe=false,single=false;int count=300,passes=4;std::string pipe,referencePipe;
 for(int i=3;i<argc;i++){std::string a=argv[i];if(a=="--moving")moving=true;else if(a=="--probe-device")probe=true;else if(a=="--single-frame")single=true;else if(a=="--frames"&&i+1<argc)count=std::stoi(argv[++i]);else if(a=="--passes"&&i+1<argc)passes=std::stoi(argv[++i]);else if(a=="--pipe"&&i+1<argc)pipe=argv[++i];else if(a=="--reference-pipe"&&i+1<argc)referencePipe=argv[++i];else throw std::runtime_error("unknown argument");}
 req(count>=1&&count<=300&&passes>=1&&passes<=5,"bounds");req(!(probe&&single)&&((!probe&&!single)||(pipe.empty()&&referencePipe.empty()))&&(pipe.empty()||referencePipe.empty()),"exclusive smoke/pipe mode");if(single)count=1;
 mark("runtime_module_identity");auto runtimeId=runtime_identity();
 mark("device_properties");hipDeviceProp_t prop{};hc(hipGetDeviceProperties(&prop,0));
#ifdef STAGE19_NO_WMMA
 req(std::string(prop.gcnArchName).find("gfx1030")!=std::string::npos,"expected gfx1030");
#else
 req(std::string(prop.gcnArchName).find("gfx1151")!=std::string::npos,"expected gfx1151");
#endif
mark("runtime_version");int runtime=0;hc(hipRuntimeGetVersion(&runtime));if(probe){std::ofstream f(dst);req(bool(f),"probe report write");f<<"{\"probe_only\":true,\"runtime\":"<<runtime<<",\"runtime_dll_sha256\":\""<<runtimeId.first<<"\",\"runtime_app_local\":"<<(runtimeId.second?"true":"false")<<",\"arch\":\""<<prop.gcnArchName<<"\",\"total_global_bytes\":"<<prop.totalGlobalMem<<"}\n";return 0;}
 mark("model_identity_and_normalization");auto coldStart=Clock::now();auto m=model(data/"cps_export.npz",true);auto c=camera(data/"cameras.json",0,true);auto g=hash(m.G),h=hash(m.C),o=hash(m.O);auto gtSha=verify_stage21_identity(m,c.second,g,h,o);auto prepared=Clock::now();
 mark("memory_before");size_t hipFreeBefore=0,hipTotalBefore=0,hipFreeAfter=0,hipTotalAfter=0;hc(hipMemGetInfo(&hipFreeBefore,&hipTotalBefore));
 mark("model_upload_and_bins");Inputs19 in(m,c.first);mark("render_buffer_setup");Render19 r(in,4);mark("setup_sync");hc(hipDeviceSynchronize());auto ready=Clock::now();double normalizeMS=ms(coldStart,prepared),renderSetupMS=ms(prepared,ready),firstDraw=0;Samples19 s;hc(hipMemGetInfo(&hipFreeAfter,&hipTotalAfter));MEMORYSTATUSEX mem{};mem.dwLength=sizeof(mem);req(GlobalMemoryStatusEx(&mem),"OS memory status");resident28::Budget b{mem.ullAvailPhys,mem.ullTotalPhys,mem.ullAvailPageFile,hipTotalAfter,hipTotalAfter>hipFreeAfter?hipTotalAfter-hipFreeAfter:0,true};
 double psnr=0,refPsnr=0,rmse=0,maxRmse=0,maxDelta=0;int refFrames=0;std::array<std::string,3> sampleHashes{};
 if(!pipe.empty()){mark("reference_pipe_render");
  HANDLE ph=CreateNamedPipeA(pipe.c_str(),PIPE_ACCESS_OUTBOUND,PIPE_TYPE_BYTE|PIPE_READMODE_BYTE|PIPE_WAIT|PIPE_REJECT_REMOTE_CLIENTS,1,1u<<20,1u<<20,0,nullptr);req(ph!=INVALID_HANDLE_VALUE,"pipe create");
  req(ConnectNamedPipe(ph,nullptr)||GetLastError()==ERROR_PIPE_CONNECTED,"pipe connect");std::vector<float> rgb(pixels19);
  for(int i=0;i<count;i++){uint32_t fr=count==1?0:uint32_t(i*299/(count-1));double t=double(fr)/299;if(moving)in.camera(stage21_camera(c.first,t,true));r.render(t);r.out.get(rgb.data(),rgb.size());exact_write(ph,&fr,sizeof(fr));exact_write(ph,rgb.data(),rgb.size()*sizeof(float));}
  FlushFileBuffers(ph);DisconnectNamedPipe(ph);CloseHandle(ph);
 }else if(!referencePipe.empty()){mark("reference_compare");std::unique_ptr<Ground> gt;if(!moving){req(file_sha256(data/"cam00_rgb_1352x1014.npy")==gtSha,"GT SHA mismatch");gt.reset(new Ground(data/"cam00_rgb_1352x1014.npy"));}HANDLE ph=connect_ref(referencePipe);std::vector<float> rgb(pixels19),ref(pixels19);Bytes target;
  for(int i=0;i<count;i++){uint32_t fr=count==1?0:uint32_t(i*299/(count-1)),index=0;double t=double(fr)/299;exact_read(ph,&index,sizeof(index));req(index==fr,"reference frame mismatch");exact_read(ph,ref.data(),ref.size()*sizeof(float));if(moving)in.camera(stage21_camera(c.first,t,true));r.render(t);r.out.get(rgb.data(),rgb.size());if(gt)gt->get(fr,target);double se=0,re=0,old=0;for(size_t k=0;k<rgb.size();k++){req(std::isfinite(rgb[k])&&std::isfinite(ref[k]),"nonfinite pixel");double d=double(rgb[k])-ref[k];re+=d*d;maxDelta=std::max(maxDelta,std::abs(d));if(gt){float y=float(target[k])/255.f,da=std::clamp(rgb[k],0.f,1.f)-y,db=std::clamp(ref[k],0.f,1.f)-y;se+=double(da*da);old+=double(db*db);}}double e=std::sqrt(re/rgb.size());rmse+=e;maxRmse=std::max(maxRmse,e);if(gt){psnr+=-10*std::log10(std::max(se/rgb.size(),1e-12));refPsnr+=-10*std::log10(std::max(old/rgb.size(),1e-12));}if(fr==0||fr==150||fr==299)sampleHashes[fr==0?0:fr==150?1:2]=hash(rgb);++refFrames;if(i%50==0)std::cout<<"QUALITY "<<fr<<" refRMSE "<<e<<"\n"<<std::flush;}
  CloseHandle(ph);req(refFrames==count,"reference frame count");psnr/=count;refPsnr/=count;rmse/=count;
 }else {mark("first_sync_draw");auto tick=Clock::now();if(moving)in.camera(stage21_camera(c.first,0,true));r.render(0);hc(hipDeviceSynchronize());firstDraw=ms(tick,Clock::now());if(!single){mark("warm_timed_passes");for(bool event:{false,true})for(int rep=0;rep<passes;rep++)pass21(in,r,c.first,moving,s,event,count);}}
 mark("write_report");std::ofstream f(dst);req(bool(f),"report write");f<<std::setprecision(15)<<"{\"renderer\":\"HIP mode4 (runtime version reported separately)\",\"runtime\":"<<runtime<<",\"runtime_dll_sha256\":\""<<runtimeId.first<<"\",\"runtime_app_local\":"<<(runtimeId.second?"true":"false")<<",\"model_normalize_ms\":"<<normalizeMS<<",\"renderer_setup_ms\":"<<renderSetupMS<<",\"first_sync_draw_ms\":"<<firstDraw<<",\"time_to_first_frame_ms\":"<<(firstDraw>0?normalizeMS+renderSetupMS+firstDraw:0)<<",\"moving\":"<<(moving?"true":"false")<<",\"model_sha256\":\""<<m.npz_sha<<"\",\"G_sha256\":\""<<g<<"\",\"C_sha256\":\""<<h<<"\",\"O_sha256\":\""<<o<<"\",\"camera_path_sha256\":\""<<stage21_camera_path_sha(c.first,moving)<<"\",\"frames\":"<<count;
 f<<",\"memory_budget\":{\"hip_free_before\":"<<hipFreeBefore<<",\"hip_total_before\":"<<hipTotalBefore<<",\"hip_free_after\":"<<hipFreeAfter<<",\"hip_total_after\":"<<hipTotalAfter<<",\"os_available_physical\":"<<b.availablePhysical<<",\"os_available_commit\":"<<b.availableCommit<<",\"allowed_incremental_bytes\":"<<resident28::allowance(b)<<"}";
 if(single)f<<",\"single_frame_only\":true";else if(!referencePipe.empty()){f<<",\"quality\":{\"frames\":"<<refFrames<<",\"mean_pixel_rmse_vs_hip10\":"<<rmse<<",\"max_frame_rmse_vs_hip10\":"<<maxRmse<<",\"max_rgb_delta_vs_hip10\":"<<maxDelta;if(!moving)f<<",\"mean_psnr_db\":"<<psnr<<",\"hip10_mean_psnr_db\":"<<refPsnr;f<<",\"sample_rgb_sha256\":[\""<<sampleHashes[0]<<"\",\""<<sampleHashes[1]<<"\",\""<<sampleHashes[2]<<"\"]}";}else if(pipe.empty()){f<<",\"timing\":";timing_json(f,s);}f<<"}\n";return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR phase="<<phase<<" "<<e.what()<<"\n";return 1;}}
