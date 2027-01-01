#include "../stage19_cps_io.hpp"
#include <vulkan/vulkan.h>
#include <chrono>
#include <iostream>
#include <memory>
#include <iomanip>
using namespace cps19;
using Clock=std::chrono::steady_clock;
constexpr uint32_t W=1352,H=1014,TX=(W+15)/16,TY=(H+15)/16,NT=TX*TY,CAP=4096;
constexpr size_t PIX=3ull*W*H;
static void ck(VkResult r,const char* what){if(r!=VK_SUCCESS)throw std::runtime_error(std::string(what)+": "+std::to_string(r));}
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
struct Frame {float cam[4]{},r0[4]{},r1[4]{},r2[4]{};float t,focal;uint32_t n,ofs,w=W,h=H,tilesX=TX,tilesY=TY;};
static_assert(sizeof(Frame)==96,"push constants");
struct Storage {VkBuffer b{};VkDeviceMemory mem{};void* map{};VkDeviceSize bytes{};bool local{};};
static void basis(float x,float y,float z,float* b) {
 b[0]=.282094791773878f;b[1]=-.4886025119f*y;b[2]=.4886025119f*z;b[3]=-.4886025119f*x;
 float xx=x*x,yy=y*y,zz=z*z;
 b[4]=1.09254843059f*x*y;b[5]=-1.09254843059f*y*z;b[6]=.31539156525f*(3*zz-1);b[7]=-1.09254843059f*x*z;b[8]=.5462742153f*(xx-yy);
 b[9]=-.59004358993f*y*(3*xx-yy);b[10]=2.89061144264f*x*y*z;b[11]=-.45704579946f*y*(5*zz-1);b[12]=.37317633259f*z*(5*zz-3);b[13]=-.45704579946f*x*(5*zz-1);b[14]=1.44530572132f*z*(xx-yy);b[15]=-.59004358993f*x*(xx-3*yy);
}
static std::vector<float> angular_cache(const Model& m,const Camera& c){
 std::vector<float> v(m.n*9,0.f);
 for(size_t i=0;i<m.n;i++){
  float x=m.G[i*18]-c.pos[0],y=m.G[i*18+1]-c.pos[1],z=m.G[i*18+2]-c.pos[2];float inv=1.f/std::sqrt(std::max(1e-12f,x*x+y*y+z*z));
  float b[16];basis(x*inv,y*inv,z*inv,b);float* q=v.data()+9*i;q[0]=q[1]=q[2]=.5f;
  for(int k=0;k<m.O[i+1]-m.O[i];k++)for(int rgb=0;rgb<3;rgb++)q[(k/16)*3+rgb]+=b[k&15]*m.C[3*(m.O[i]+k)+rgb];
 }
 return v;
}
struct VkRender {
 VkInstance instance{};VkPhysicalDevice pd{};VkDevice device{};VkQueue queue{};
 VkPhysicalDeviceProperties props{};VkPhysicalDeviceMemoryProperties memprops{};
 VkDescriptorSetLayout dsl{};VkDescriptorPool pool{};VkDescriptorSet set{};
 VkPipelineLayout layout{};VkPipeline pipes[3]{};VkCommandPool cp{};VkCommandBuffer cmd{};
 VkQueryPool qp{};VkFence fence{};uint32_t family{},tsbits{};
 Storage buf[9];Frame frame{};uint32_t shards=1,tilecap=CAP;
 std::array<uint32_t,128> offsets{},lengths{};
 uint32_t count_peak{},capacity_overflows{};
 VkRender(const Model& m,const Camera& camera,const std::filesystem::path& shaders,bool cached,uint32_t sh):shards(sh),tilecap(sh==1?CAP:2048){
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.pApplicationName="SceneHarbour Vulkan Stage20";ai.apiVersion=VK_API_VERSION_1_2;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ii.pApplicationInfo=&ai;ck(vkCreateInstance(&ii,nullptr,&instance),"instance");
  uint32_t n=0;ck(vkEnumeratePhysicalDevices(instance,&n,nullptr),"devices");std::vector<VkPhysicalDevice> p(n);ck(vkEnumeratePhysicalDevices(instance,&n,p.data()),"devices");
  for(auto x:p){VkPhysicalDeviceProperties a;vkGetPhysicalDeviceProperties(x,&a);if(a.vendorID==0x1002&&std::string(a.deviceName).find("8060S")!=std::string::npos){pd=x;props=a;break;}}
  req(pd!=VK_NULL_HANDLE,"AMD 8060S not found");vkGetPhysicalDeviceMemoryProperties(pd,&memprops);
  req(props.limits.maxComputeSharedMemorySize>=CAP*8&&props.limits.maxPushConstantsSize>=sizeof(Frame),"required shared memory/push support");
  uint32_t qn=0;vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,nullptr);std::vector<VkQueueFamilyProperties> qs(qn);vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,qs.data());
  bool found=false;for(uint32_t i=0;i<qn;i++)if(qs[i].queueFlags&VK_QUEUE_COMPUTE_BIT&&qs[i].timestampValidBits){family=i;tsbits=qs[i].timestampValidBits;found=true;break;}req(found,"compute queue timestamp support");
  float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;ck(vkCreateDevice(pd,&di,nullptr,&device),"device");vkGetDeviceQueue(device,family,0,&queue);
  std::vector<int> idx;idx.reserve(m.n*12);double e=std::sqrt(-2*std::log(.05));
  for(int bin=0;bin<128;bin++){offsets[bin]=(uint32_t)idx.size();double a=double(bin)/128,b=double(bin+1)/128;for(size_t k=0;k<m.n;k++){double mu=m.G[k*18+3],sig=1/double(m.G[k*18+7]);if(mu-e*sig-1e-6<=b&&mu+e*sig+1e-6>=a)idx.push_back((int)k);}lengths[bin]=(uint32_t)idx.size()-offsets[bin];req(lengths[bin]>0&&lengths[bin]<=1048576,"temporal bin");}
  make(0,m.G.size()*sizeof(float),m.G.data());if(cached){auto v=angular_cache(m,camera);make(1,v.size()*sizeof(float),v.data());}else make(1,m.C.size()*sizeof(float),m.C.data());make(2,m.O.size()*sizeof(int),m.O.data());make(3,idx.size()*sizeof(int),idx.data());make(4,m.n*48);make(5,(NT*shards+1)*sizeof(uint32_t));make(6,size_t(NT)*tilecap*sizeof(uint32_t));make(7,PIX*sizeof(float));make(8,PIX*sizeof(float),nullptr,true);
  for(int k=0;k<3;k++){frame.cam[k]=camera.pos[k];frame.r0[k]=camera.R[k];frame.r1[k]=camera.R[3+k];frame.r2[k]=camera.R[6+k];}frame.focal=camera.focal;
  VkDescriptorSetLayoutBinding bs[8]{};for(int k=0;k<8;k++){bs[k].binding=k;bs[k].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bs[k].descriptorCount=1;bs[k].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=8;li.pBindings=bs;ck(vkCreateDescriptorSetLayout(device,&li,nullptr,&dsl),"descriptor layout");
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,8};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=1;pi.poolSizeCount=1;pi.pPoolSizes=&ps;ck(vkCreateDescriptorPool(device,&pi,nullptr,&pool),"descriptor pool");
  VkDescriptorSetAllocateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};si.descriptorPool=pool;si.descriptorSetCount=1;si.pSetLayouts=&dsl;ck(vkAllocateDescriptorSets(device,&si,&set),"descriptors");VkDescriptorBufferInfo bi[8];VkWriteDescriptorSet wr[8]{};
  for(int k=0;k<8;k++){bi[k]={buf[k].b,0,buf[k].bytes};wr[k].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;wr[k].dstSet=set;wr[k].dstBinding=k;wr[k].descriptorCount=1;wr[k].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[k].pBufferInfo=&bi[k];}vkUpdateDescriptorSets(device,8,wr,0,nullptr);
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Frame)};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&dsl;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&range;ck(vkCreatePipelineLayout(device,&pl,nullptr,&layout),"pipeline layout");
  std::string suffix=shards==1?"":("_s"+std::to_string(shards));std::string names[]={(cached?"project_cached":"project")+suffix+".spv","sort"+suffix+".spv","compose"+suffix+".spv"};for(int k=0;k<3;k++){auto bytes=read(shaders/names[k]);req(bytes.size()%4==0,"SPIRV bytes");VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=bytes.size();sm.pCode=(const uint32_t*)bytes.data();VkShaderModule mod;ck(vkCreateShaderModule(device,&sm,nullptr,&mod),"shader module");VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[k]),"compute pipeline");vkDestroyShaderModule(device,mod,nullptr);}
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;cpi.queueFamilyIndex=family;ck(vkCreateCommandPool(device,&cpi,nullptr,&cp),"command pool");VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cb.commandPool=cp;cb.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cb.commandBufferCount=1;ck(vkAllocateCommandBuffers(device,&cb,&cmd),"command buffer");VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};ck(vkCreateFence(device,&fi,nullptr,&fence),"fence");VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qpi.queryType=VK_QUERY_TYPE_TIMESTAMP;qpi.queryCount=4;ck(vkCreateQueryPool(device,&qpi,nullptr,&qp),"query pool");
 }
 void make(int k,VkDeviceSize bytes,const void* data=nullptr,bool cached=false){
  req(bytes<=props.limits.maxStorageBufferRange,"storage buffer range");auto& s=buf[k];s.bytes=bytes;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=bytes;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;ck(vkCreateBuffer(device,&bi,nullptr,&s.b),"buffer");VkMemoryRequirements mr;vkGetBufferMemoryRequirements(device,s.b,&mr);
  int type=-1;const auto want=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|(cached?VK_MEMORY_PROPERTY_HOST_CACHED_BIT:0);
  // Prefer genuinely device-local UMA data while retaining direct host readout.
  for(uint32_t i=0;i<memprops.memoryTypeCount;i++)if((mr.memoryTypeBits&(1u<<i))&&(memprops.memoryTypes[i].propertyFlags&want)==want){type=int(i);if(memprops.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT){s.local=true;break;}}
  req(type>=0,"host visible coherent memory unavailable");VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.allocationSize=mr.size;mi.memoryTypeIndex=uint32_t(type);ck(vkAllocateMemory(device,&mi,nullptr,&s.mem),"memory");ck(vkBindBufferMemory(device,s.b,s.mem,0),"bind");ck(vkMapMemory(device,s.mem,0,bytes,0,&s.map),"map");if(data)std::memcpy(s.map,data,size_t(bytes));
 }
 void barrier(VkPipelineStageFlags from,VkPipelineStageFlags to,VkAccessFlags src,VkAccessFlags dst){VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=src;b.dstAccessMask=dst;vkCmdPipelineBarrier(cmd,from,to,0,1,&b,0,nullptr,0,nullptr);}
 void dispatch(int p,uint32_t x,uint32_t y=1){vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[p]);vkCmdDispatch(cmd,x,y,1);}
 std::array<double,4> run(double t,bool timing=true,bool validate=false){
  uint32_t bin=std::min(127u,uint32_t(t*128));frame.t=float(t);frame.n=lengths[bin];frame.ofs=offsets[bin];
  auto start=Clock::now();ck(vkResetFences(device,1,&fence),"fence reset");ck(vkResetCommandBuffer(cmd,0),"reset command");VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;ck(vkBeginCommandBuffer(cmd,&begin),"begin");
  if(timing){vkCmdResetQueryPool(cmd,qp,0,4);vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  vkCmdFillBuffer(cmd,buf[5].b,0,VK_WHOLE_SIZE,0);barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
  vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Frame),&frame);
  dispatch(0,(frame.n+127)/128);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  dispatch(1,NT);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,2);
  dispatch(2,TX,TY*2);if(validate){barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);VkBufferCopy c{0,0,buf[7].bytes};vkCmdCopyBuffer(cmd,buf[7].b,buf[8].b,1,&c);barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);}barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,qp,3);
  ck(vkEndCommandBuffer(cmd),"end");VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&cmd;ck(vkQueueSubmit(queue,1,&sub,fence),"submit");ck(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX),"fence wait");double wall=ms(start,Clock::now());
  auto counts=(const uint32_t*)buf[5].map;capacity_overflows+=counts[NT*shards];req(counts[NT*shards]==0,"per tile capacity overflow: output rejected");if(validate)for(size_t i=0;i<NT;i++)count_peak=std::max(count_peak,counts[i*shards]);
  if(!timing)return {wall,0,0,0};
  uint64_t times[4];ck(vkGetQueryPoolResults(device,qp,0,4,sizeof(times),times,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp");uint64_t mask=tsbits==64?UINT64_MAX:((1ull<<tsbits)-1);double scale=props.limits.timestampPeriod/1e6;return {wall,double((times[1]-times[0])&mask)*scale,double((times[2]-times[1])&mask)*scale,double((times[3]-times[2])&mask)*scale};
 }
 ~VkRender(){if(device){vkDeviceWaitIdle(device);vkDestroyFence(device,fence,nullptr);vkDestroyQueryPool(device,qp,nullptr);vkDestroyCommandPool(device,cp,nullptr);for(auto p:pipes)vkDestroyPipeline(device,p,nullptr);vkDestroyPipelineLayout(device,layout,nullptr);vkDestroyDescriptorPool(device,pool,nullptr);vkDestroyDescriptorSetLayout(device,dsl,nullptr);for(auto& s:buf){if(s.map)vkUnmapMemory(device,s.mem);vkDestroyBuffer(device,s.b,nullptr);vkFreeMemory(device,s.mem,nullptr);}vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
};
static double mean(const std::vector<double>& v){return std::accumulate(v.begin(),v.end(),0.)/v.size();}
static double pct(std::vector<double> v,double p){std::sort(v.begin(),v.end());return v[size_t(p*(v.size()-1))];}
int main(int argc,char** argv){try{
 req(argc>=4,"usage vulkan.exe <official Sear directory> <shader folder> <report.json> [--frames N] [--passes N] [--timing-only] [--shards 1|4|8] [--cached]");
 std::filesystem::path data=argv[1],shaders=argv[2],out=argv[3];int count=300,passes=4;bool quality=true,cached=false;int shards=8;
 for(int i=4;i<argc;i++){std::string a=argv[i];if(a=="--frames"&&i+1<argc)count=std::stoi(argv[++i]);else if(a=="--passes"&&i+1<argc)passes=std::stoi(argv[++i]);else if(a=="--timing-only")quality=false;else if(a=="--cached")cached=true;else if(a=="--shards"&&i+1<argc)shards=std::stoi(argv[++i]);else throw std::runtime_error("unknown argument");}
 req((shards==1||shards==4||shards==8)&&count>=1&&count<=300&&passes>=1&&passes<=4,"frame/pass bounds");
 auto start=Clock::now();auto m=model(data/"cps_export.npz");auto c=camera(data/"cameras.json");auto g=hash(m.G),h=hash(m.C),o=hash(m.O);
 req(g=="b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643"&&h=="03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf"&&o=="68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501","normalized hash mismatch");
 VkRender r(m,c.first,shaders,cached,shards);std::cout<<r.props.deviceName<<" API "<<VK_VERSION_MAJOR(r.props.apiVersion)<<"."<<VK_VERSION_MINOR(r.props.apiVersion)<<"."<<VK_VERSION_PATCH(r.props.apiVersion)<<" timestamp bits "<<r.tsbits<<" memory local=";for(auto& b:r.buf)std::cout<<b.local;std::cout<<" setup "<<ms(start,Clock::now())<<"ms\n"<<std::flush;
 double psnr=0,quant=0;std::array<std::string,3> hashes{};
 if(quality){req(file_sha256(data/"cam00_rgb_1352x1014.npy")=="1e46dea84611e169ea4a1eabc02c1bb3d4188e628eb624366ea8fffedc03fd27","GT SHA mismatch");Ground gt(data/"cam00_rgb_1352x1014.npy");Bytes tgt;for(int i=0;i<count;i++){int frame=count==1?0:i*299/(count-1);r.run(double(frame)/299,false,true);gt.get(frame,tgt);double se=0,sq=0;const float* a=(const float*)r.buf[8].map;for(size_t k=0;k<PIX;k++){req(std::isfinite(a[k]),"nonfinite pixel");float p=std::clamp(a[k],0.f,1.f),y=float(tgt[k])/255.f,d=p-y,dq=std::nearbyint(p*255.f)/255.f-y;se+=double(d*d);sq+=double(dq*dq);}double f=-10*std::log10(std::max(se/PIX,1e-12));psnr+=f;quant+=-10*std::log10(std::max(sq/PIX,1e-12));if(frame==0||frame==150||frame==299)hashes[frame==0?0:frame==150?1:2]=sha256(a,PIX*sizeof(float));if(i%50==0)std::cout<<"quality frame "<<frame<<" "<<f<<" dB\n"<<std::flush;}psnr/=count;quant/=count;}
 std::vector<double> wall,gpu,pj,sort,blend,plain;for(bool event:{false,true})for(int rep=0;rep<passes;rep++){
 auto warm=Clock::now();int j=0;while(ms(warm,Clock::now())<1000){r.run(double(j++%300)/299,event);}
 std::vector<double> w;for(int i=0;i<count;i++){int frame=count==1?0:i*299/(count-1);auto q=r.run(double(frame)/299,event);if(i>=std::min(11,count/2)){w.push_back(q[0]);if(event){wall.push_back(q[0]);pj.push_back(q[1]);sort.push_back(q[2]);blend.push_back(q[3]);gpu.push_back(q[1]+q[2]+q[3]);}else plain.push_back(q[0]);}}
 std::cout<<(event?"event":"plain")<<" pass "<<rep<<" wall "<<1000/mean(w)<<" fps\n"<<std::flush;}
 std::ofstream f(out);req(bool(f),"report write");f<<std::setprecision(15)<<"{\n\"renderer\":\"Vulkan per-tile bitonic compute\",\"fixed_camera_cache\":"<<(cached?"true":"false")<<",\"shards\":"<<shards<<",\"tile_capacity\":"<<r.tilecap<<",\"device\":\""<<r.props.deviceName<<"\",\"api_version\":"<<r.props.apiVersion<<",\"driver_version\":"<<r.props.driverVersion<<",\"model_sha256\":\""<<m.npz_sha<<"\",\"G_sha256\":\""<<g<<"\",\"C_sha256\":\""<<h<<"\",\"O_sha256\":\""<<o<<"\",\"camera_sha256\":\""<<c.second<<"\",\n\"width\":"<<W<<",\"height\":"<<H<<",\"frames\":"<<count<<",\"passes\":"<<passes<<",\"capacity_overflows\":"<<r.capacity_overflows<<",\"max_tile_count\":"<<r.count_peak<<",\"plain_sync_fps\":"<<1000/mean(plain)<<",\"event_wall_fps\":"<<1000/mean(wall)<<",\"gpu_fps\":"<<1000/mean(gpu)<<",\"gpu_p95_ms\":"<<pct(gpu,.95)<<",\"project_ms\":"<<mean(pj)<<",\"sort_ms\":"<<mean(sort)<<",\"compose_ms\":"<<mean(blend)<<",\"mean_psnr_db\":"<<psnr<<",\"mean_rgb8_psnr_db\":"<<quant<<",\"quality_frames\":"<<(quality?count:0)<<",\"sample_rgb_sha256\":[\""<<hashes[0]<<"\",\""<<hashes[1]<<"\",\""<<hashes[2]<<"\"]}\n";
 std::cout<<"FINAL GPU "<<1000/mean(gpu)<<" FPS, plain "<<1000/mean(plain)<<" FPS, PSNR "<<psnr<<" dB, overflow "<<r.capacity_overflows<<"\n";return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}}
