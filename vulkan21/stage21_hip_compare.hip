#define main stage19_main_unused
#include "../stage19_native.hip"
#undef main
#include "camera21.hpp"
#include "resident_budget.hpp"
static void exact_write(HANDLE h,const void* src,size_t size){
 const char* p=(const char*)src;while(size){DWORD got=0,k=(DWORD)std::min<size_t>(size,1u<<20);req(WriteFile(h,p,k,&got,nullptr)!=0&&got>0,"reference pipe write");p+=got;size-=got;}
}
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
int main(int argc,char** argv){try{
 req(argc>=3,"usage stage21_hip_compare data report [--moving] [--frames N] [--passes N] [--pipe name]");
 std::filesystem::path data=argv[1],dst=argv[2];bool moving=false;int count=300,passes=4;std::string pipe;
 for(int i=3;i<argc;i++){std::string a=argv[i];if(a=="--moving")moving=true;else if(a=="--frames"&&i+1<argc)count=std::stoi(argv[++i]);else if(a=="--passes"&&i+1<argc)passes=std::stoi(argv[++i]);else if(a=="--pipe"&&i+1<argc)pipe=argv[++i];else throw std::runtime_error("unknown argument");}
 req(count>=1&&count<=300&&passes>=1&&passes<=4,"bounds");
 hipDeviceProp_t prop{};hc(hipGetDeviceProperties(&prop,0));req(std::string(prop.gcnArchName).find("gfx1151")!=std::string::npos,"expected gfx1151");int runtime=0;hc(hipRuntimeGetVersion(&runtime));
 auto m=model(data/"cps_export.npz");auto c=camera(data/"cameras.json");auto g=hash(m.G),h=hash(m.C),o=hash(m.O);req(g=="b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643"&&h=="03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf"&&o=="68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501","normalized hash");
 size_t hipFreeBefore=0,hipTotalBefore=0,hipFreeAfter=0,hipTotalAfter=0;hc(hipMemGetInfo(&hipFreeBefore,&hipTotalBefore));
 Inputs19 in(m,c.first);Render19 r(in,4);Samples19 s;hc(hipMemGetInfo(&hipFreeAfter,&hipTotalAfter));MEMORYSTATUSEX mem{};mem.dwLength=sizeof(mem);req(GlobalMemoryStatusEx(&mem),"OS memory status");resident28::Budget b{mem.ullAvailPhys,mem.ullTotalPhys,mem.ullAvailPageFile,hipTotalAfter,hipTotalAfter>hipFreeAfter?hipTotalAfter-hipFreeAfter:0,true};
 if(!pipe.empty()){
  HANDLE ph=CreateNamedPipeA(pipe.c_str(),PIPE_ACCESS_OUTBOUND,PIPE_TYPE_BYTE|PIPE_READMODE_BYTE|PIPE_WAIT|PIPE_REJECT_REMOTE_CLIENTS,1,1u<<20,1u<<20,0,nullptr);req(ph!=INVALID_HANDLE_VALUE,"pipe create");
  req(ConnectNamedPipe(ph,nullptr)||GetLastError()==ERROR_PIPE_CONNECTED,"pipe connect");std::vector<float> rgb(pixels19);
  for(int i=0;i<count;i++){uint32_t fr=count==1?0:uint32_t(i*299/(count-1));double t=double(fr)/299;if(moving)in.camera(stage21_camera(c.first,t,true));r.render(t);r.out.get(rgb.data(),rgb.size());exact_write(ph,&fr,sizeof(fr));exact_write(ph,rgb.data(),rgb.size()*sizeof(float));}
  FlushFileBuffers(ph);DisconnectNamedPipe(ph);CloseHandle(ph);
 }else for(bool event:{false,true})for(int rep=0;rep<passes;rep++)pass21(in,r,c.first,moving,s,event,count);
 std::ofstream f(dst);req(bool(f),"report write");f<<std::setprecision(15)<<"{\"renderer\":\"ROCm10.4 HIP mode4\",\"runtime\":"<<runtime<<",\"moving\":"<<(moving?"true":"false")<<",\"model_sha256\":\""<<m.npz_sha<<"\",\"G_sha256\":\""<<g<<"\",\"C_sha256\":\""<<h<<"\",\"O_sha256\":\""<<o<<"\",\"camera_path_sha256\":\""<<stage21_camera_path_sha(c.first,moving)<<"\",\"frames\":"<<count;
 f<<",\"memory_budget\":{\"hip_free_before\":"<<hipFreeBefore<<",\"hip_total_before\":"<<hipTotalBefore<<",\"hip_free_after\":"<<hipFreeAfter<<",\"hip_total_after\":"<<hipTotalAfter<<",\"os_available_physical\":"<<b.availablePhysical<<",\"os_available_commit\":"<<b.availableCommit<<",\"allowed_incremental_bytes\":"<<resident28::allowance(b)<<"}";
 if(pipe.empty()){f<<",\"timing\":";timing_json(f,s);}f<<"}\n";return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}}
