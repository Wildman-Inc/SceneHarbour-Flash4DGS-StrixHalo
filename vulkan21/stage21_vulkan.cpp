#include "../stage19_cps_io.hpp"
#include <vulkan/vulkan.h>
#include "temporal.hpp"
#include "camera21.hpp"
#include "stage21_identity.hpp"
#include "resident_budget.hpp"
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
struct Storage {VkBuffer b{};VkDeviceMemory mem{};void* map{};VkDeviceSize bytes{};bool local{};uint32_t heap{};VkDeviceSize allocated{};};
struct Options {
 uint32_t shards=32,timeCache=0,geoCache=0;uint64_t timeCacheLimit=UINT64_MAX,geoCacheLimit=UINT64_MAX;bool moving=false,waveProject=true,waveCompose=false,isa=false,profileCpu=false;bool big()const{return project.find("big")==0;}
 std::string gpuName="8060S",project="big32fma",sort="wave",compose="base";bool fused()const{return sort=="fused"||sort=="fused64";}bool payload()const{return sort.find("payload")==0;}bool smallSort()const{return sort=="small"||sort=="small64";}uint32_t projectWG()const{return project.find("wg64")!=std::string::npos?64u:project.find("wg256")!=std::string::npos?256u:128u;}bool preDC()const{return project.find("predc")!=std::string::npos;}bool grouped()const{return project.find("group")!=std::string::npos;}bool adaptive()const{return sort=="isaadaptive";}bool compact()const{return sort.find("isacompact")==0;}bool fusedCompact()const{return sort.find("isacompactfused")==0;}bool halfList()const{return sort.find("halflist")==0;}bool nearest()const{return project.find("nearest")!=std::string::npos;}bool cache()const{return project.find("cache")!=std::string::npos;}bool direct()const{return compose.find("direct")==0;}bool rowBlend()const{return compose.find("row")==0||compose.find("packed")==0;}bool halfRow()const{return compose.find("rowhalf")==0||compose.find("packed")==0;}
};
struct FrameTimes {std::array<double,4> time{},compact_time{};double update=0,submit=0,wait=0,query=0;};
struct GeoBlock {Storage storage;VkDescriptorSet set{};std::array<VkCommandBuffer,3> commands{};uint32_t start{},end{};};
struct VkRender {
 VkInstance instance{};VkPhysicalDevice pd{};VkDevice device{};VkQueue queue{};
 VkPhysicalDeviceProperties props{};VkPhysicalDeviceMemoryProperties memprops{};
 VkDescriptorSetLayout dsl{};VkDescriptorPool pool{};VkDescriptorSet set{};
 VkPipelineLayout layout{};VkPipeline pipes[13]{},graphics{};VkImage colorImage{};VkDeviceMemory colorMem{};VkImageView colorView{};VkCommandPool cp{};VkCommandBuffer cmd{},commands[3]{};
 VkQueryPool qp{};VkFence fence{};uint32_t family{},tsbits{};
 Storage buf[21];Frame frame{};
 std::vector<GeoBlock> geoBlocks;VkDescriptorSet mainSet{};bool geoEnabled=false,geoRecording=false;uint32_t geoResidentBins=0;uint64_t geoAllocated=0,geoMaxBlock=0,geoHits=0,geoMisses=0,geoCalls=0,maxMemoryAllocation=0;double geoSetupMs=0;resident28::Budget geoBudget{};std::string geoReason="disabled";
 bool memoryBudget=false,timeCacheReady=false;uint32_t timeStride=0,cacheFrames=0;uint64_t cacheRequested=0,cacheAllocated=0,cacheHits=0,cacheMisses=0,cacheCalls=0;double cacheBuildMs=0;resident28::Budget cacheBudget{};std::string cacheReason="disabled";
uint32_t shards=8,tilecap=2048;Camera baseCamera{};Options opt;temporal21::Profile cpu;
 std::array<uint32_t,128> offsets{},lengths{};
 uint32_t count_peak{},capacity_overflows{},big_peak{},compactPairPeak{};uint64_t compactPairTotal{},compactCheckedFrames{},compactCheckedKeys{};std::array<uint64_t,7> tileHistogram{};
 VkRender(const Model& m,const Camera& camera,const std::filesystem::path& shaders,const Options& o):shards(o.shards),tilecap(2048),baseCamera(camera),opt(o){
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.pApplicationName="SceneHarbour Vulkan Stage21";ai.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ii.pApplicationInfo=&ai;ck(vkCreateInstance(&ii,nullptr,&instance),"instance");
  uint32_t n=0;ck(vkEnumeratePhysicalDevices(instance,&n,nullptr),"devices");std::vector<VkPhysicalDevice> p(n);ck(vkEnumeratePhysicalDevices(instance,&n,p.data()),"devices");
  for(auto x:p){VkPhysicalDeviceProperties a;vkGetPhysicalDeviceProperties(x,&a);if(a.vendorID==0x1002&&std::string(a.deviceName).find(opt.gpuName)!=std::string::npos){pd=x;props=a;break;}}
  req(pd!=VK_NULL_HANDLE,"Requested AMD graphics adapter not found");vkGetPhysicalDeviceMemoryProperties(pd,&memprops);
  req(props.limits.maxComputeSharedMemorySize>=tilecap*8,"required shared memory");
  uint32_t qn=0;vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,nullptr);std::vector<VkQueueFamilyProperties> qs(qn);vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,qs.data());
  bool found=false;for(uint32_t i=0;i<qn;i++)if((qs[i].queueFlags&VK_QUEUE_COMPUTE_BIT)&&qs[i].timestampValidBits&&(opt.compose!="raster"||(qs[i].queueFlags&VK_QUEUE_GRAPHICS_BIT))){family=i;tsbits=qs[i].timestampValidBits;found=true;break;}req(found,"compute queue timestamp support");
  VkPhysicalDeviceVulkan13Features available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceFeatures2 av{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};av.pNext=&available;vkGetPhysicalDeviceFeatures2(pd,&av);
  VkPhysicalDeviceSubgroupSizeControlProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VkPhysicalDeviceProperties2 prop2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};VkPhysicalDeviceMaintenance3Properties maintenance{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};subgroup.pNext=&maintenance;prop2.pNext=&subgroup;vkGetPhysicalDeviceProperties2(pd,&prop2);maxMemoryAllocation=maintenance.maxMemoryAllocationSize;
  req(available.subgroupSizeControl&&available.computeFullSubgroups&&subgroup.minSubgroupSize<=32&&subgroup.maxSubgroupSize>=32,"wave32 unsupported");
  VkPhysicalDeviceVulkan13Features enabled{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};enabled.subgroupSizeControl=VK_TRUE;enabled.computeFullSubgroups=VK_TRUE;if(opt.compose=="raster"){req(available.dynamicRendering,"dynamic rendering unsupported");enabled.dynamicRendering=VK_TRUE;req(available.shaderDemoteToHelperInvocation,"shader demote unsupported");enabled.shaderDemoteToHelperInvocation=VK_TRUE;}
  VkPhysicalDeviceShaderFloat16Int8Features half{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};if(opt.compose=="nativehalf"||opt.halfRow()){VkPhysicalDeviceShaderFloat16Int8Features hf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};VkPhysicalDeviceFeatures2 hf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};hf2.pNext=&hf;vkGetPhysicalDeviceFeatures2(pd,&hf2);req(hf.shaderFloat16,"native FP16 unsupported");half.shaderFloat16=VK_TRUE;enabled.pNext=&half;}
  float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;di.pNext=&enabled;
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};const char* execExt=VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
  std::vector<const char*> extensions;
  if(opt.isa){pe.pipelineExecutableInfo=VK_TRUE;pe.pNext=enabled.pNext;enabled.pNext=&pe;extensions.push_back(execExt);}
  if(opt.timeCache||opt.geoCache){uint32_t ne=0;ck(vkEnumerateDeviceExtensionProperties(pd,nullptr,&ne,nullptr),"extensions");std::vector<VkExtensionProperties> ext(ne);ck(vkEnumerateDeviceExtensionProperties(pd,nullptr,&ne,ext.data()),"extensions");for(auto& e:ext)if(std::strcmp(e.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)==0)memoryBudget=true;if(memoryBudget)extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);}
  di.enabledExtensionCount=uint32_t(extensions.size());di.ppEnabledExtensionNames=extensions.data();
  ck(vkCreateDevice(pd,&di,nullptr,&device),"device");vkGetDeviceQueue(device,family,0,&queue);
  auto bins=opt.profileCpu?temporal21::select(m,cpu):temporal21::fast(m,cpu);offsets=bins.ofs;lengths=bins.len;auto& idx=bins.idx;
  for(uint32_t n:lengths)req(n>0&&n<=1048576,"temporal bin");
  if(opt.project=="soa"||opt.project=="soafma"||opt.big()){std::vector<float> soa(m.G.size());for(size_t k=0;k<18;k++)for(size_t i=0;i<m.n;i++)soa[k*m.n+i]=m.G[i*18+k];make(0,soa.size()*sizeof(float),soa.data());}else make(0,m.G.size()*sizeof(float),m.G.data());if(opt.preDC()){std::vector<float> colors(m.C);colors.resize(m.C.size()+3*m.n);for(size_t i=0;i<m.n;i++)for(int k=0;k<3;k++)colors[m.C.size()+3*i+k]=std::fma(.282094791773878f,m.C[3*m.O[i]+k],.5f);make(1,colors.size()*sizeof(float),colors.data());}else make(1,m.C.size()*sizeof(float),m.C.data());make(2,m.O.size()*sizeof(int),m.O.data());if(opt.grouped()){
   std::vector<int> grouped(idx);grouped.resize(idx.size()*2);
   const int levels[]={1,4,9,16,32,48};
   for(size_t bin=0;bin<offsets.size();bin++){
    const uint32_t start=offsets[bin],len=lengths[bin];uint32_t count[6]={},position[6]={};
    for(uint32_t j=0;j<len;j++){auto id=idx[start+j];int k=m.O[id+1]-m.O[id];auto at=std::find(std::begin(levels),std::end(levels),k);req(at!=std::end(levels),"SH level");++count[at-levels];}
    for(int k=1;k<6;k++)position[k]=position[k-1]+count[k-1];
    for(uint32_t j=0;j<len;j++){auto id=idx[start+j];int k=m.O[id+1]-m.O[id];auto at=std::find(std::begin(levels),std::end(levels),k);grouped[idx.size()+start+position[at-levels]++]=int(j);}
   }
   make(3,grouped.size()*sizeof(int),grouped.data());
  }else make(3,idx.size()*sizeof(int),idx.data());make(4,m.n*48);make(5,(NT*shards+1)*sizeof(uint32_t));make(6,size_t(NT)*tilecap*sizeof(uint32_t));make(7,PIX*sizeof(float));make(8,(opt.compose=="raster"?4ull*W*H:PIX)*sizeof(float),nullptr,true);make(9,sizeof(Frame)+sizeof(VkDispatchIndirectCommand));if(opt.timeCache)make_time_buffer();else make(10,opt.adaptive()?size_t(NT)*2*sizeof(uint32_t):opt.compact()?(2*NT+2*((NT+7)/8)+1)*sizeof(uint32_t):opt.halfList()?NT*2*sizeof(uint32_t):opt.compose=="raster"?(NT+(NT+127)/128)*sizeof(uint32_t):opt.sort=="micro"||opt.sort=="microellipse"?NT*4*sizeof(uint32_t):4);make(11,opt.compact()?std::max<uint64_t>(2097152ull*8,m.n*sizeof(uint32_t)):opt.halfList()?size_t(NT)*2*tilecap*sizeof(uint32_t):opt.compose=="raster"?size_t(NT)*tilecap*8:opt.sort=="micro"||opt.sort=="microellipse"?size_t(NT)*4*1024*sizeof(uint32_t):opt.big()?m.n*sizeof(uint32_t):8);uint32_t args[5]={0,1,1,0,0};make(12,opt.adaptive()?32:sizeof(VkDrawIndexedIndirectCommand),opt.adaptive()?nullptr:args);if(opt.adaptive())std::memcpy(buf[12].map,args,sizeof(args));uint16_t indices[]={0,1,2,2,1,3};make(13,sizeof(indices),indices);make(14,opt.payload()?size_t(NT)*1024*48:opt.cache()?m.n*20:4);if(opt.compact()){make(15,buf[6].bytes,nullptr,true);make(16,buf[11].bytes,nullptr,true);make(17,buf[14].bytes,nullptr,true);make(18,buf[10].bytes,nullptr,true);make(19,buf[5].bytes,nullptr,true);}
  if(opt.geoCache){
   if(!memoryBudget)geoReason="VK_EXT_memory_budget unsupported";
   else if(props.limits.maxPerStageDescriptorStorageBuffers<13||props.limits.maxDescriptorSetStorageBuffers<13||props.limits.maxPerStageResources<14||!maxMemoryAllocation)geoReason="descriptor or allocation limits insufficient";
   else {geoEnabled=true;make(20,4);make_geo_blocks(m,idx);}
  }
  for(int k=0;k<3;k++){frame.cam[k]=camera.pos[k];frame.r0[k]=camera.R[k];frame.r1[k]=camera.R[3+k];frame.r2[k]=camera.R[6+k];}frame.focal=camera.focal;
  const int bindings=geoEnabled?14:13;VkDescriptorSetLayoutBinding bs[14]{};for(int k=0;k<bindings;k++){bs[k].binding=k;bs[k].descriptorType=k==8?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bs[k].descriptorCount=1;bs[k].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT|(opt.compose=="raster"?(VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT):0);}
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=bindings;li.pBindings=bs;ck(vkCreateDescriptorSetLayout(device,&li,nullptr,&dsl),"descriptor layout");
  const uint32_t setCount=1+uint32_t(geoBlocks.size());VkDescriptorPoolSize ps[2]={{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,uint32_t(bindings-1)*setCount},{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,setCount}};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=setCount;pi.poolSizeCount=2;pi.pPoolSizes=ps;ck(vkCreateDescriptorPool(device,&pi,nullptr,&pool),"descriptor pool");
  VkDescriptorSetAllocateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};si.descriptorPool=pool;si.descriptorSetCount=1;si.pSetLayouts=&dsl;ck(vkAllocateDescriptorSets(device,&si,&set),"descriptors");mainSet=set;write_descriptors(set,geoEnabled?&buf[20]:nullptr);
  for(auto& g:geoBlocks){ck(vkAllocateDescriptorSets(device,&si,&g.set),"geometry descriptors");write_descriptors(g.set,&g.storage);}
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Frame)};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&dsl;pl.pushConstantRangeCount=0;pl.pPushConstantRanges=nullptr;ck(vkCreatePipelineLayout(device,&pl,nullptr,&layout),"pipeline layout");
  std::string suffix=std::to_string(shards);
  std::string names[]={"project_"+opt.project+(opt.timeCache?std::string("time")+std::to_string(opt.timeCache):std::string())+suffix+".spv","sort_"+(opt.smallSort()?(opt.sort=="small64"?std::string("large64"):std::string("large")):opt.sort)+suffix+".spv","compose_"+opt.compose+suffix+".spv"};
  for(int k=0;k<(opt.compose=="raster"||opt.fused()?2:3);k++){
   auto bytes=read(shaders/names[k]);req(bytes.size()%4==0,"SPIRV bytes");VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=bytes.size();sm.pCode=(const uint32_t*)bytes.data();VkShaderModule mod;ck(vkCreateShaderModule(device,&sm,nullptr,&mod),"shader module");
   VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;
   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=(k==1&&opt.sort=="fused64")?64:32;
   bool force=(k==0&&opt.waveProject)||(k==1&&opt.sort!="base")||(k==2&&((opt.compose!="base"&&!opt.payload()&&!opt.direct())||opt.waveCompose));
   if(force){ci.stage.pNext=&sg;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;}
   if(opt.isa)ci.flags=VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR|VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
   ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[k]),"compute pipeline");vkDestroyShaderModule(device,mod,nullptr);
   if(opt.isa)dump_isa(pipes[k],shaders/names[k]);
  }
  if(geoEnabled&&!geoBlocks.empty()){
   auto file=shaders/("project_"+opt.project+"geo"+suffix+".spv");auto mod=shader(file);VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;
   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=32;ci.stage.pNext=&sg;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
   if(opt.isa)ci.flags=VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR|VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
   ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[6]),"geometry projection pipeline");vkDestroyShaderModule(device,mod,nullptr);if(opt.isa)dump_isa(pipes[6],file);
  }
  if(opt.adaptive()){for(int s=0;s<2;s++){auto mod=shader(shaders/(std::string(s==0?"adaptive_classify":"adaptive_small")+suffix+".spv"));VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=32;ci.stage.pNext=&sg;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[8+s]),"adaptive pipeline");vkDestroyShaderModule(device,mod,nullptr);}}
  if(opt.compact()){for(int s=0;s<(opt.fusedCompact()?2:3);s++){std::string name=std::string("compact_")+(s==0?"prefix":s==1?"scan":"scatter")+suffix+".spv";auto mod=shader(shaders/name);VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=32;ci.stage.pNext=&sg;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[10+s]),"compact pipeline");vkDestroyShaderModule(device,mod,nullptr);}}
  if(opt.smallSort()){auto mod=shader(shaders/(opt.sort=="small64"?"sort_small6432.spv":"sort_small32.spv"));VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=32;ci.stage.pNext=&sg;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[4]),"small tile pipeline");vkDestroyShaderModule(device,mod,nullptr);}if(opt.compose=="raster")make_raster(shaders,suffix);if(opt.big()){auto mod=shader(shaders/((opt.nearest()?"project_big_nearest":"project_big_")+suffix+".spv"));VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=32;ci.stage.pNext=&sg;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[3]),"large splat pipeline");vkDestroyShaderModule(device,mod,nullptr);}
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;cpi.queueFamilyIndex=family;ck(vkCreateCommandPool(device,&cpi,nullptr,&cp),"command pool");VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};cb.commandPool=cp;cb.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cb.commandBufferCount=3;ck(vkAllocateCommandBuffers(device,&cb,commands),"command buffers");VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};ck(vkCreateFence(device,&fi,nullptr,&fence),"fence");VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qpi.queryType=VK_QUERY_TYPE_TIMESTAMP;qpi.queryCount=opt.compact()?7:4;ck(vkCreateQueryPool(device,&qpi,nullptr,&qp),"query pool");
 for(int k=0;k<3;k++){cmd=commands[k];record(k==1,k==2);}
  geoRecording=true;for(auto& g:geoBlocks){VkCommandBufferAllocateInfo extra{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};extra.commandPool=cp;extra.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;extra.commandBufferCount=3;ck(vkAllocateCommandBuffers(device,&extra,g.commands.data()),"geometry commands");set=g.set;for(int k=0;k<3;k++){cmd=g.commands[k];record(k==1,k==2);}}geoRecording=false;set=mainSet;
  if(timeCacheReady)build_time_cache(shaders,suffix);
 }
 void write_descriptors(VkDescriptorSet target,const Storage* geom){
  const int bindings=geom?14:13;VkDescriptorBufferInfo bi[14];VkWriteDescriptorSet wr[14]{};
  for(int k=0;k<bindings;k++){const auto& b=k==13?*geom:buf[k==12?14:k>=8?k+1:k];bi[k]={b.b,0,k==8?sizeof(Frame):b.bytes};wr[k].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;wr[k].dstSet=target;wr[k].dstBinding=k;wr[k].descriptorCount=1;wr[k].descriptorType=k==8?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[k].pBufferInfo=&bi[k];}vkUpdateDescriptorSets(device,bindings,wr,0,nullptr);
 }
 void release_geo(Storage& s){
  if(s.map)vkUnmapMemory(device,s.mem);if(s.b)vkDestroyBuffer(device,s.b,nullptr);if(s.mem)vkFreeMemory(device,s.mem,nullptr);s={};
 }
 bool allocate_geo(Storage& s,uint64_t bytes,uint64_t allowance){
  constexpr uint64_t blockLimit=128ull*1024*1024;
  if(!bytes||bytes>blockLimit||bytes>maxMemoryAllocation||bytes>props.limits.maxStorageBufferRange||bytes>allowance)return false;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};ci.size=bytes;ci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  auto res=vkCreateBuffer(device,&ci,nullptr,&s.b);if(res==VK_ERROR_OUT_OF_DEVICE_MEMORY||res==VK_ERROR_OUT_OF_HOST_MEMORY)return false;ck(res,"geometry buffer");VkMemoryRequirements mr;vkGetBufferMemoryRequirements(device,s.b,&mr);
  int type=-1;const auto want=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  for(uint32_t t=0;t<memprops.memoryTypeCount;t++)if((mr.memoryTypeBits&(1u<<t))&&(memprops.memoryTypes[t].propertyFlags&want)==want){type=t;break;}
  if(type<0){release_geo(s);return false;}
  s.heap=memprops.memoryTypes[type].heapIndex;auto now=budget_for(s.heap);
  if(mr.size>blockLimit||mr.size>maxMemoryAllocation||mr.size>allowance||mr.size>resident28::allowance(now)){release_geo(s);return false;}
  VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.allocationSize=mr.size;mi.memoryTypeIndex=type;res=vkAllocateMemory(device,&mi,nullptr,&s.mem);if(res==VK_ERROR_OUT_OF_DEVICE_MEMORY||res==VK_ERROR_OUT_OF_HOST_MEMORY){release_geo(s);return false;}ck(res,"geometry allocation");
  ck(vkBindBufferMemory(device,s.b,s.mem,0),"geometry bind");res=vkMapMemory(device,s.mem,0,bytes,0,&s.map);if(res==VK_ERROR_MEMORY_MAP_FAILED){release_geo(s);return false;}ck(res,"geometry map");s.bytes=bytes;s.allocated=mr.size;s.local=true;return true;
 }
 void make_geo_blocks(const Model& m,const std::vector<int>& idx){
  auto start=Clock::now();geoBudget=budget_for(buf[0].heap);
  const uint64_t limit=std::min(opt.geoCacheLimit,resident28::allowance(geoBudget));geoReason="budget insufficient";
  // Four bins per block, around 34-42 MiB. Explicitly cap each resource
  // and the total, and never allocate from an unreported budget.
  for(uint32_t b=0;b<128;b+=opt.geoCache){
   uint32_t end=std::min(128u,b+opt.geoCache);uint64_t total=0;for(uint32_t k=b;k<end;k++)total+=lengths[k];
   req(total<=uint64_t(128)*1048576&&total<=UINT64_MAX/(18*4),"geometry byte arithmetic");
   uint64_t bytes=total*18*4;GeoBlock g{};g.start=b;g.end=end;
   if(geoBlocks.size()+32>=props.limits.maxMemoryAllocationCount||!allocate_geo(g.storage,bytes,resident28::positive(limit,geoAllocated)))break;
   auto* out=(float*)g.storage.map;
   for(uint32_t k=b;k<end;k++){uint64_t rel=uint64_t(offsets[k]-offsets[b])*18;req(rel+uint64_t(lengths[k])*18<=total*18,"geometry range");
    req(uint64_t(offsets[k])+lengths[k]<=idx.size()&&resident28::pack_geometry(out+rel,size_t(total*18-rel),m.G.data(),m.n,idx.data()+offsets[k],lengths[k]),"geometry packing");}
   geoAllocated+=g.storage.allocated;geoMaxBlock=std::max(geoMaxBlock,uint64_t(g.storage.allocated));geoResidentBins=end;geoBlocks.push_back(g);
  }
  geoReason=geoResidentBins==128?"ready":geoResidentBins?"partial bin residency":"budget insufficient";geoSetupMs=ms(start,Clock::now());
 }
 void maybe_evict_geometry(){
  if(!geoResidentBins||(++geoCalls%300)!=0)return;auto now=budget_for(geoBlocks.front().storage.heap);
  if(now.reported&&now.availablePhysical>=std::max(8*resident28::GiB,now.totalPhysical/10)&&now.availableCommit>=std::max(8*resident28::GiB,now.totalPhysical/10)&&now.heapUsage<=now.heapBudget)return;
  ck(vkDeviceWaitIdle(device),"geometry eviction");for(auto& g:geoBlocks)release_geo(g.storage);geoResidentBins=0;geoReason="evicted due to runtime pressure";
 }
 void make(int k,VkDeviceSize bytes,const void* data=nullptr,bool cached=false){
  req(bytes<=props.limits.maxStorageBufferRange,"storage buffer range");auto& s=buf[k];s.bytes=bytes;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=bytes;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT;if(k==9)bi.usage|=VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT|VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;if(k==12)bi.usage|=VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;if(k==13)bi.usage|=VK_BUFFER_USAGE_INDEX_BUFFER_BIT;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;ck(vkCreateBuffer(device,&bi,nullptr,&s.b),"buffer");VkMemoryRequirements mr;vkGetBufferMemoryRequirements(device,s.b,&mr);
  int type=-1;const auto want=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|(cached?VK_MEMORY_PROPERTY_HOST_CACHED_BIT:0);
  // Prefer genuinely device-local UMA data while retaining direct host readout.
  for(uint32_t i=0;i<memprops.memoryTypeCount;i++)if((mr.memoryTypeBits&(1u<<i))&&(memprops.memoryTypes[i].propertyFlags&want)==want){type=int(i);if(memprops.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT){s.local=true;break;}}
  req(type>=0,"host visible coherent memory unavailable");s.heap=memprops.memoryTypes[type].heapIndex;s.allocated=mr.size;
  if(k==10&&opt.timeCache&&bytes>4){cacheBudget=budget_for(s.heap);if(mr.size>maxMemoryAllocation||!resident28::fits(cacheBudget,mr.size,props.limits.maxStorageBufferRange)){cacheReason="budget insufficient";vkDestroyBuffer(device,s.b,nullptr);s={};make(k,4);return;}}
  VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.allocationSize=mr.size;mi.memoryTypeIndex=uint32_t(type);auto result=vkAllocateMemory(device,&mi,nullptr,&s.mem);if(k==10&&opt.timeCache&&bytes>4&&result!=VK_SUCCESS){cacheReason="allocation failed";vkDestroyBuffer(device,s.b,nullptr);s={};make(k,4);return;}ck(result,"memory");ck(vkBindBufferMemory(device,s.b,s.mem,0),"bind");ck(vkMapMemory(device,s.mem,0,bytes,0,&s.map),"map");if(data)std::memcpy(s.map,data,size_t(bytes));
 }
 resident28::Budget budget_for(uint32_t heap)const{
  MEMORYSTATUSEX os{};os.dwLength=sizeof(os);resident28::Budget b{};if(!GlobalMemoryStatusEx(&os))return b;
  b.availablePhysical=os.ullAvailPhys;b.totalPhysical=os.ullTotalPhys;b.availableCommit=os.ullAvailPageFile;
  if(!memoryBudget||heap>=memprops.memoryHeapCount)return b;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};mp.pNext=&mb;vkGetPhysicalDeviceMemoryProperties2(pd,&mp);
  b.heapBudget=mb.heapBudget[heap];b.heapUsage=mb.heapUsage[heap];b.reported=true;return b;
 }
 void make_time_buffer(){
  timeStride=(*std::max_element(lengths.begin(),lengths.end())+127)/128*128;
  const uint64_t frameBytes=uint64_t(timeStride)*opt.timeCache*4;
  cacheRequested=(901ull+300ull*timeStride*opt.timeCache)*4;
  if(!memoryBudget){cacheReason="VK_EXT_memory_budget unsupported";make(10,4);return;}
  cacheBudget=budget_for(buf[0].heap);
  const uint64_t available=std::min({uint64_t(resident28::allowance(cacheBudget)),uint64_t(props.limits.maxStorageBufferRange),opt.timeCacheLimit});
  // Leave allocation alignment slack, then scale resident timestamps to available memory.
  cacheFrames=uint32_t(std::min<uint64_t>(300,resident28::positive(available,901*4+65536)/frameBytes));
  if(!cacheFrames){cacheReason="budget insufficient";make(10,4);return;}
  const uint64_t bytes=901*4+uint64_t(cacheFrames)*frameBytes;
  make(10,bytes);
  if(buf[10].bytes!=bytes){cacheFrames=0;return;}
  cacheAllocated=buf[10].allocated;timeCacheReady=true;cacheReason=cacheFrames==300?"ready":"partial timestamp residency";
  std::array<uint32_t,601> header{};header[0]=timeStride;std::array<float,300> times{};
  for(uint32_t fr=0;fr<300;fr++){double t=double(fr)/299;uint32_t bin=std::min(127u,uint32_t(t*128));header[1+2*fr]=lengths[bin];header[2+2*fr]=offsets[bin];times[fr]=float(t);}
  std::memcpy(buf[10].map,header.data(),sizeof(header));std::memcpy((char*)buf[10].map+sizeof(header),times.data(),sizeof(times));
 }
 void build_time_cache(const std::filesystem::path& shaders,const std::string& suffix){
  auto start=Clock::now();auto mod=shader(shaders/("time_cache"+std::to_string(opt.timeCache)+suffix+".spv"));
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=32;ci.stage.pNext=&sg;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[5]),"time cache pipeline");vkDestroyShaderModule(device,mod,nullptr);
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=cp;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer build;ck(vkAllocateCommandBuffers(device,&ai,&build),"time cache command");
  cmd=build;VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};ck(vkBeginCommandBuffer(cmd,&begin),"time cache begin");
  barrier(VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_HOST_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
  dispatch(5,timeStride/128,cacheFrames);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);ck(vkEndCommandBuffer(cmd),"time cache end");
  VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&build;ck(vkQueueSubmit(queue,1,&sub,fence),"time cache submit");ck(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX),"time cache wait");vkFreeCommandBuffers(device,cp,1,&build);
  cacheBuildMs=ms(start,Clock::now());
 }
 void maybe_evict_time_cache(){
  if(!timeCacheReady||(++cacheCalls%300)!=0)return;auto now=budget_for(buf[10].heap);
  if(now.reported&&now.availablePhysical>=std::max(8*resident28::GiB,now.totalPhysical/10)&&now.availableCommit>=std::max(8*resident28::GiB,now.totalPhysical/10)&&now.heapUsage<=now.heapBudget)return;
  // All render submissions have completed at entry. Existing command buffers
  // reference the descriptor set; re-record after changing its binding.
  ck(vkDeviceWaitIdle(device),"time cache eviction");auto& x=buf[10];if(x.map)vkUnmapMemory(device,x.mem);vkDestroyBuffer(device,x.b,nullptr);vkFreeMemory(device,x.mem,nullptr);x={};make(10,4);
  VkDescriptorBufferInfo info{x.b,0,x.bytes};VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w.dstSet=set;w.dstBinding=9;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&info;vkUpdateDescriptorSets(device,1,&w,0,nullptr);
  for(int k=0;k<3;k++){cmd=commands[k];ck(vkResetCommandBuffer(cmd,0),"reset after cache eviction");record(k==1,k==2);}timeCacheReady=false;cacheFrames=0;cacheReason="evicted due to runtime pressure";
 }
 void barrier(VkPipelineStageFlags from,VkPipelineStageFlags to,VkAccessFlags src,VkAccessFlags dst){VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=src;b.dstAccessMask=dst;vkCmdPipelineBarrier(cmd,from,to,0,1,&b,0,nullptr,0,nullptr);}
 void dispatch(int p,uint32_t x,uint32_t y=1){vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[p]);vkCmdDispatch(cmd,x,y,1);}
 VkShaderModule shader(const std::filesystem::path& file){
  auto bytes=read(file);req(bytes.size()%4==0,"SPIRV byte count");VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=bytes.size();sm.pCode=(const uint32_t*)bytes.data();VkShaderModule mod;ck(vkCreateShaderModule(device,&sm,nullptr,&mod),"raster shader");return mod;
 }
 void make_raster(const std::filesystem::path& shaders,const std::string& suffix){
  VkFormat fmt=VK_FORMAT_R32G32B32A32_SFLOAT;VkFormatProperties fp;vkGetPhysicalDeviceFormatProperties(pd,fmt,&fp);
  req((fp.optimalTilingFeatures&(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT|VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT))==(VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT|VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT),"RGBA32F blend unsupported");
  VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};ii.imageType=VK_IMAGE_TYPE_2D;ii.format=fmt;ii.extent={W,H,1};ii.mipLevels=1;ii.arrayLayers=1;ii.samples=VK_SAMPLE_COUNT_1_BIT;ii.tiling=VK_IMAGE_TILING_OPTIMAL;ii.usage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT;ii.sharingMode=VK_SHARING_MODE_EXCLUSIVE;ii.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;ck(vkCreateImage(device,&ii,nullptr,&colorImage),"color image");
  VkMemoryRequirements mr;vkGetImageMemoryRequirements(device,colorImage,&mr);int mt=-1;for(uint32_t i=0;i<memprops.memoryTypeCount;i++)if((mr.memoryTypeBits&(1u<<i))&&(memprops.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)){mt=int(i);break;}req(mt>=0,"image memory type");VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.allocationSize=mr.size;mi.memoryTypeIndex=(uint32_t)mt;ck(vkAllocateMemory(device,&mi,nullptr,&colorMem),"image memory");ck(vkBindImageMemory(device,colorImage,colorMem,0),"image bind");
  VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};view.image=colorImage;view.viewType=VK_IMAGE_VIEW_TYPE_2D;view.format=fmt;view.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};ck(vkCreateImageView(device,&view,nullptr,&colorView),"image view");
  const char* names[]={"raster_prefix_comp","raster_groups_comp","raster_flat_comp"};
  for(int k=0;k<3;k++){
   auto mod=shader(shaders/(std::string(names[k])+suffix+".spv"));VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};sg.requiredSubgroupSize=32;
   VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;ci.stage.pNext=&sg;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=layout;
   ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipes[3+k]),"raster compute pipeline");vkDestroyShaderModule(device,mod,nullptr);
  }
  VkShaderModule vs=shader(shaders/("raster_vert"+suffix+".spv")),fs=shader(shaders/("raster_frag"+suffix+".spv"));VkPipelineShaderStageCreateInfo stages[2]{};for(auto& st:stages){st.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;st.pName="main";}stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=vs;stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=fs;
  VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkViewport viewport{0,0,float(W),float(H),0,1};VkRect2D scissor{{0,0},{W,H}};VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};vp.viewportCount=1;vp.pViewports=&viewport;vp.scissorCount=1;vp.pScissors=&scissor;
  VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};rs.polygonMode=VK_POLYGON_MODE_FILL;rs.cullMode=VK_CULL_MODE_NONE;rs.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;rs.lineWidth=1;
  VkPipelineMultisampleStateCreateInfo msaa{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};msaa.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState attach{};attach.blendEnable=VK_TRUE;attach.srcColorBlendFactor=VK_BLEND_FACTOR_DST_ALPHA;attach.dstColorBlendFactor=VK_BLEND_FACTOR_ONE;attach.colorBlendOp=VK_BLEND_OP_ADD;attach.srcAlphaBlendFactor=VK_BLEND_FACTOR_ZERO;attach.dstAlphaBlendFactor=VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;attach.alphaBlendOp=VK_BLEND_OP_ADD;attach.colorWriteMask=15;
  VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};cb.attachmentCount=1;cb.pAttachments=&attach;
  VkPipelineRenderingCreateInfo render{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};render.colorAttachmentCount=1;render.pColorAttachmentFormats=&fmt;
  VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};gp.pNext=&render;gp.stageCount=2;gp.pStages=stages;gp.pVertexInputState=&vi;gp.pInputAssemblyState=&ia;gp.pViewportState=&vp;gp.pRasterizationState=&rs;gp.pMultisampleState=&msaa;gp.pColorBlendState=&cb;gp.layout=layout;
  ck(vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&gp,nullptr,&graphics),"graphics pipeline");vkDestroyShaderModule(device,vs,nullptr);vkDestroyShaderModule(device,fs,nullptr);
 }
 void image_barrier(VkImageLayout old,VkImageLayout next,VkPipelineStageFlags from,VkPipelineStageFlags to,VkAccessFlags src,VkAccessFlags dst){
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};b.oldLayout=old;b.newLayout=next;b.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.image=colorImage;b.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};b.srcAccessMask=src;b.dstAccessMask=dst;vkCmdPipelineBarrier(cmd,from,to,0,0,nullptr,0,nullptr,1,&b);
 }
 void raster(bool validate){
  const auto comp=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;const auto rw=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
  dispatch(3,(NT+127)/128);barrier(comp,comp,VK_ACCESS_SHADER_WRITE_BIT,rw);dispatch(4,1);barrier(comp,comp,VK_ACCESS_SHADER_WRITE_BIT,rw);dispatch(5,NT);
  barrier(comp,VK_PIPELINE_STAGE_VERTEX_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
  image_barrier(VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,0,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
  VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};attachment.imageView=colorView;attachment.imageLayout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;attachment.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;attachment.storeOp=VK_ATTACHMENT_STORE_OP_STORE;attachment.clearValue.color={{0,0,0,1}};
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};ri.renderArea={{0,0},{W,H}};ri.layerCount=1;ri.colorAttachmentCount=1;ri.pColorAttachments=&attachment;
  vkCmdBeginRendering(cmd,&ri);vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,graphics);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,0,1,&set,0,nullptr);vkCmdBindIndexBuffer(cmd,buf[13].b,0,VK_INDEX_TYPE_UINT16);vkCmdDrawIndexedIndirect(cmd,buf[12].b,0,1,sizeof(VkDrawIndexedIndirectCommand));vkCmdEndRendering(cmd);
  if(validate){image_barrier(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);VkBufferImageCopy c{};c.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};c.imageExtent={W,H,1};vkCmdCopyImageToBuffer(cmd,colorImage,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,buf[8].b,1,&c);barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);}
 }
 void dump_isa(VkPipeline p,const std::filesystem::path& name){
  auto propsFn=(PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(device,"vkGetPipelineExecutablePropertiesKHR");
  auto reprFn=(PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(device,"vkGetPipelineExecutableInternalRepresentationsKHR");
  auto statsFn=(PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(device,"vkGetPipelineExecutableStatisticsKHR");
  req(propsFn&&reprFn&&statsFn,"pipeline executable query functions");
  VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};info.pipeline=p;uint32_t n=0;ck(propsFn(device,&info,&n,nullptr),"pipeline properties");
  std::vector<VkPipelineExecutablePropertiesKHR> ex(n,{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});ck(propsFn(device,&info,&n,ex.data()),"pipeline properties");
  std::ofstream log(name.string()+".isa.txt");for(uint32_t i=0;i<n;i++){
   log<<"Executable "<<ex[i].name<<" subgroupSize="<<ex[i].subgroupSize<<"\n";
   VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};ei.pipeline=p;ei.executableIndex=i;
   uint32_t m=0;if(statsFn(device,&ei,&m,nullptr)==VK_SUCCESS){
    std::vector<VkPipelineExecutableStatisticKHR> st(m,{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
    if(statsFn(device,&ei,&m,st.data())==VK_SUCCESS)for(auto& v:st){log<<v.name<<"=";if(v.format==VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)log<<v.value.u64;else if(v.format==VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR)log<<v.value.i64;else if(v.format==VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR)log<<v.value.f64;else log<<v.value.b32;log<<"\n";}
   }
   m=0;if(reprFn(device,&ei,&m,nullptr)!=VK_SUCCESS)continue;std::vector<VkPipelineExecutableInternalRepresentationKHR> rr(m,{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
   if(reprFn(device,&ei,&m,rr.data())!=VK_SUCCESS)continue;std::vector<std::vector<char>> bytes(m);
   for(uint32_t j=0;j<m;j++){if(rr[j].dataSize>100000000)throw std::runtime_error("ISA size guard");bytes[j].resize(rr[j].dataSize);rr[j].pData=bytes[j].data();}
   if(reprFn(device,&ei,&m,rr.data())==VK_SUCCESS)for(uint32_t j=0;j<m;j++){log<<"Representation "<<rr[j].name<<" text="<<rr[j].isText<<" bytes="<<rr[j].dataSize<<"\n";if(rr[j].isText)log.write(bytes[j].data(),rr[j].dataSize);}
  }
 }
 void record(bool timing,bool validate){
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};ck(vkBeginCommandBuffer(cmd,&begin),"begin");
  barrier(VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|(opt.compose=="raster"?(VK_PIPELINE_STAGE_VERTEX_SHADER_BIT|VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_VERTEX_INPUT_BIT):0),VK_ACCESS_HOST_WRITE_BIT,VK_ACCESS_INDIRECT_COMMAND_READ_BIT|VK_ACCESS_UNIFORM_READ_BIT|(geoEnabled?VK_ACCESS_SHADER_READ_BIT:0)|(opt.compose=="raster"?VK_ACCESS_INDEX_READ_BIT:0));
  if(timing){vkCmdResetQueryPool(cmd,qp,0,opt.compact()?7:4);vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,qp,0);}
  vkCmdFillBuffer(cmd,buf[5].b,0,VK_WHOLE_SIZE,0);if(opt.big())vkCmdFillBuffer(cmd,buf[12].b,0,4,0);barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
  vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[geoRecording?6:0]);
  vkCmdDispatchIndirect(cmd,buf[9].b,sizeof(Frame));barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|(opt.big()?VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT:0),VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|(opt.big()?VK_ACCESS_INDIRECT_COMMAND_READ_BIT:0));
  if(opt.big()){vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[3]);vkCmdDispatchIndirect(cmd,buf[12].b,0);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);}
  if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,1);
  if(opt.compact()){dispatch(10,(NT+7)/8);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,4);dispatch(11,1);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,5);if(!opt.fusedCompact()){dispatch(12,NT);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);}if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,6);}
  if(opt.adaptive()){
   barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
   const uint32_t init[8]={0,1,1,0,1,1,0,0};vkCmdUpdateBuffer(cmd,buf[12].b,0,sizeof(init),init);
   barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
   dispatch(8,(NT+7)/8);
   barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
   vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[9]);vkCmdDispatchIndirect(cmd,buf[12].b,0);
   // Disjoint tiles but barrier avoids cross-dispatch visibility ambiguity.
   barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
   vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[1]);vkCmdDispatchIndirect(cmd,buf[12].b,12);
  }else {if(opt.smallSort()){dispatch(4,(NT+3)/4);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);}dispatch(1,NT);}barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,qp,2);
  if(opt.compose=="raster")raster(validate);else{bool X2=(opt.compose=="microtiles"||opt.compose=="microtilesfma"||opt.compose=="t88"||opt.compose=="t816"),Y2=(opt.compose=="early"||opt.rowBlend()||opt.payload()||opt.direct()||opt.compose=="base"||opt.compose=="soa"||opt.compose=="soacompact"||opt.compose=="soafma"||opt.compose=="microtiles"||opt.compose=="microtilesfma"||opt.compose=="t8"||opt.compose=="t88");if(!opt.fused())dispatch(2,X2?TX*2:TX,Y2?TY*2:TY);
  if(validate){barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);VkBufferCopy c{0,0,buf[7].bytes};vkCmdCopyBuffer(cmd,buf[7].b,buf[8].b,1,&c);if(opt.compact()){const int src[]={6,11,14,10,5};for(int i=0;i<5;i++){VkBufferCopy copy{0,0,buf[src[i]].bytes};vkCmdCopyBuffer(cmd,buf[src[i]].b,buf[15+i].b,1,&copy);}}barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);}}
  barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);if(timing)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,qp,3);
  ck(vkEndCommandBuffer(cmd),"end");
 }
 FrameTimes run(double t,bool timing=true,bool validate=false){
  auto start=Clock::now();maybe_evict_geometry();maybe_evict_time_cache();uint32_t bin=std::min(127u,uint32_t(t*128));frame.t=float(t);frame.n=lengths[bin];frame.ofs=offsets[bin];
  auto c=stage21_camera(baseCamera,t,opt.moving);
  for(int k=0;k<3;k++){frame.cam[k]=c.pos[k];frame.r0[k]=c.R[k];frame.r1[k]=c.R[3+k];frame.r2[k]=c.R[6+k];}frame.focal=c.focal;frame.cam[3]=0;frame.r0[3]=0;frame.r1[3]=0;
  GeoBlock* block=nullptr;if(opt.geoCache){if(bin<geoResidentBins){block=&geoBlocks[bin/opt.geoCache];const uint64_t relative=uint64_t(offsets[bin]-offsets[block->start])*18;req(relative<16777216&&relative+uint64_t(frame.n)*18<=block->storage.bytes/4,"geometry exact float offset");frame.r0[3]=float(relative);frame.r1[3]=1;geoHits++;}else geoMisses++;}

  if(opt.timeCache){uint32_t fr=uint32_t(std::llround(t*299));if(timeCacheReady&&fr<cacheFrames&&t==double(fr)/299){frame.cam[3]=float(fr+1);cacheHits++;}else cacheMisses++;}
  std::memcpy(buf[9].map,&frame,sizeof(frame));uint32_t wg=opt.projectWG();VkDispatchIndirectCommand indirect{(frame.n+wg-1)/wg,1,1};std::memcpy((char*)buf[9].map+sizeof(Frame),&indirect,sizeof(indirect));
  FrameTimes out;auto prepared=Clock::now();out.update=ms(start,prepared);ck(vkResetFences(device,1,&fence),"fence reset");VkCommandBuffer use=block?block->commands[validate?2:timing?1:0]:commands[validate?2:timing?1:0];
  VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};sub.commandBufferCount=1;sub.pCommandBuffers=&use;ck(vkQueueSubmit(queue,1,&sub,fence),"submit");auto queued=Clock::now();out.submit=ms(prepared,queued);
  ck(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX),"fence wait");auto end=Clock::now();out.wait=ms(queued,end);double wall=ms(start,end);
  auto counts=(const uint32_t*)buf[5].map;capacity_overflows+=counts[NT*shards];req(counts[NT*shards]==0,"per tile capacity overflow: output rejected");if(validate)for(size_t i=0;i<NT;i++){uint32_t c=counts[i*shards];count_peak=std::max(count_peak,c);tileHistogram[c==0?0:c<=32?1:c<=64?2:c<=128?3:c<=256?4:c<=512?5:6]++;}if(opt.big()&&!opt.adaptive())big_peak=std::max(big_peak,*(const uint32_t*)buf[12].map);
  if(validate&&opt.compact()){
   const auto* meta=(const uint32_t*)buf[18].map;const auto* pairs=(const uint32_t*)buf[16].map;const auto* original=(const uint32_t*)buf[15].map;const auto* depth=(const uint32_t*)buf[17].map;const auto* checkedCounts=(const uint32_t*)buf[19].map;const size_t pointCount=buf[14].bytes/20;
   const uint32_t ng=(NT+7)/8,total=meta[2*NT+2*ng];req(total<=2097152,"compact capacity");
   uint32_t previousEnd=0;std::vector<std::pair<uint32_t,uint32_t>> expected;expected.reserve(tilecap);
   for(uint32_t tile=0;tile<NT;tile++){
    uint32_t n=meta[2*tile],off=meta[2*NT+ng+tile/8]+meta[2*tile+1];req(off==previousEnd&&n<=tilecap&&off+n<=total&&checkedCounts[tile*shards]==n,"compact prefix/count");
    uint32_t tailCount=0;for(uint32_t sh=1;sh<shards;sh++)tailCount+=checkedCounts[tile*shards+sh];req(tailCount<=n,"compact shard count");
    expected.clear();for(uint32_t sh=0;sh<shards;sh++){uint32_t c=sh?checkedCounts[tile*shards+sh]:n-tailCount;req(c<=tilecap/shards,"compact shard cap");for(uint32_t j=0;j<c;j++){uint32_t id=original[tile*tilecap+sh*(tilecap/shards)+j];req(id<pointCount,"compact slot");expected.emplace_back(depth[4*pointCount+id],id);}}
    std::sort(expected.begin(),expected.end());req(expected.size()==n,"compact membership count");
    for(uint32_t j=0;j<n;j++)req(pairs[2*(off+j)]==expected[j].first&&pairs[2*(off+j)+1]==expected[j].second,"compact exact key/order mismatch");
    previousEnd=off+n;
   }
   req(previousEnd==total,"compact total");compactPairPeak=std::max(compactPairPeak,total);compactPairTotal+=total;compactCheckedFrames++;compactCheckedKeys+=total;
  }
  out.time={wall,0,0,0};if(!timing)return out;
  uint64_t times[7];auto queryStart=Clock::now();ck(vkGetQueryPoolResults(device,qp,0,opt.compact()?7:4,sizeof(times),times,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp");out.query=ms(queryStart,Clock::now());
  uint64_t mask=tsbits==64?UINT64_MAX:((1ull<<tsbits)-1);double scale=props.limits.timestampPeriod/1e6;out.time={wall,double((times[1]-times[0])&mask)*scale,double((times[2]-times[1])&mask)*scale,double((times[3]-times[2])&mask)*scale};if(opt.compact())out.compact_time={double((times[4]-times[1])&mask)*scale,double((times[5]-times[4])&mask)*scale,double((times[6]-times[5])&mask)*scale,double((times[2]-times[6])&mask)*scale};return out;
 }
 ~VkRender(){if(device){vkDeviceWaitIdle(device);vkDestroyFence(device,fence,nullptr);vkDestroyQueryPool(device,qp,nullptr);vkDestroyCommandPool(device,cp,nullptr);for(auto p:pipes)if(p)vkDestroyPipeline(device,p,nullptr);if(graphics)vkDestroyPipeline(device,graphics,nullptr);if(colorView)vkDestroyImageView(device,colorView,nullptr);if(colorImage)vkDestroyImage(device,colorImage,nullptr);if(colorMem)vkFreeMemory(device,colorMem,nullptr);vkDestroyPipelineLayout(device,layout,nullptr);vkDestroyDescriptorPool(device,pool,nullptr);vkDestroyDescriptorSetLayout(device,dsl,nullptr);for(auto& g:geoBlocks)release_geo(g.storage);for(auto& s:buf){if(s.map)vkUnmapMemory(device,s.mem);vkDestroyBuffer(device,s.b,nullptr);vkFreeMemory(device,s.mem,nullptr);}vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
};
static double mean(const std::vector<double>& v){return std::accumulate(v.begin(),v.end(),0.)/v.size();}
static double pct(std::vector<double> v,double p){std::sort(v.begin(),v.end());return v[size_t(p*(v.size()-1))];}
static void exact_read(HANDLE h,void* dst,size_t size){
 char* p=(char*)dst;while(size){DWORD got=0,k=(DWORD)std::min<size_t>(size,1u<<20);req(ReadFile(h,p,k,&got,nullptr)!=0&&got>0,"HIP reference pipe read");p+=got;size-=got;}
}
static HANDLE connect_pipe(const std::string& name){
 for(int i=0;i<300;i++){HANDLE h=CreateFileA(name.c_str(),GENERIC_READ,0,nullptr,OPEN_EXISTING,0,nullptr);if(h!=INVALID_HANDLE_VALUE)return h;Sleep(100);}throw std::runtime_error("HIP reference pipe unavailable");
}
static void vector_json(std::ostream& f,const std::vector<double>& v){f<<"[";for(size_t i=0;i<v.size();i++)f<<(i?",":"")<<v[i];f<<"]";}
int main(int argc,char** argv){try{
 req(argc>=4,"usage stage21_vulkan data shaders report [--moving] [--project base|fma] [--wave-project] [--sort base|wave] [--compose base|micro|microfma|half|nativehalf] [--shards 8|16|32] [--quality-only|--timing-only] [--pipe name] [--isa]");
 std::filesystem::path data=argv[1],shaders=argv[2],out=argv[3];int count=300,passes=4;bool quality=true,measure=true;Options opt;std::string pipe;
 for(int i=4;i<argc;i++){std::string a=argv[i];if(a=="--frames"&&i+1<argc)count=std::stoi(argv[++i]);else if(a=="--passes"&&i+1<argc)passes=std::stoi(argv[++i]);else if(a=="--timing-only")quality=false;else if(a=="--quality-only")measure=false;else if(a=="--moving")opt.moving=true;else if(a=="--wave-project")opt.waveProject=true;else if(a=="--no-wave-project")opt.waveProject=false;else if(a=="--wave-compose")opt.waveCompose=true;else if(a=="--isa")opt.isa=true;else if(a=="--profile-cpu")opt.profileCpu=true;else if(a=="--device"&&i+1<argc){opt.gpuName=argv[++i];req(opt.gpuName=="8060S"||opt.gpuName=="6900 XT","unsupported adapter selection");}else if(a=="--geometry-cache"&&i+1<argc)opt.geoCache=std::stoi(argv[++i]);else if(a=="--geo-limit-mib"&&i+1<argc)opt.geoCacheLimit=uint64_t(std::stoul(argv[++i]))*1024*1024;else if(a=="--time-cache"&&i+1<argc)opt.timeCache=std::stoi(argv[++i]);else if(a=="--cache-limit-mib"&&i+1<argc)opt.timeCacheLimit=uint64_t(std::stoul(argv[++i]))*1024*1024;else if(a=="--project"&&i+1<argc)opt.project=argv[++i];else if(a=="--sort"&&i+1<argc)opt.sort=argv[++i];else if(a=="--compose"&&i+1<argc)opt.compose=argv[++i];else if(a=="--shards"&&i+1<argc)opt.shards=std::stoi(argv[++i]);else if(a=="--pipe"&&i+1<argc)pipe=argv[++i];else throw std::runtime_error("unknown argument");}
 req((opt.shards==1||opt.shards==2||opt.shards==4||opt.shards==8||opt.shards==16||opt.shards==32)&&count>=1&&count<=300&&passes>=1&&passes<=5,"bounds");req(!opt.moving||!quality||!pipe.empty(),"moving quality requires HIP reference pipe");
 req(!opt.geoCache||((opt.geoCache==1||opt.geoCache==2||opt.geoCache==4)&&!opt.timeCache&&opt.project=="big32unrollcached"&&((opt.sort=="depth256wg"&&(opt.compose=="packedpipebranch32"||opt.compose=="packedpipebranch32done"))||(opt.fusedCompact()&&(opt.compose=="packedcompact"||opt.compose=="packedcompactdone")))&&opt.shards==32),"geometry cache requires accepted Stage25 or Stage30 fused compact pipeline, no time cache");
 req(!opt.timeCache||((opt.timeCache==3||opt.timeCache==5)&&opt.project=="big32unrollcached"&&opt.sort=="depth256wg"&&opt.compose=="packedpipebranch32"&&opt.shards==32),"time cache requires accepted Stage25 pipeline");
 req(!opt.adaptive()||(opt.project=="big32unrollcached"&&opt.shards==32&&opt.compose=="packedpipebranch32"),"adaptive mode combination");req(opt.compact()==(opt.compose=="packedcompact"||opt.compose=="packedcompactdone"),"compact writer/reader mismatch");req(!opt.compact()||(opt.project=="big32unrollcached"&&opt.shards==32),"compact requires depth cache and 32 shards");req(opt.halfList()==(opt.compose=="packedhalflist"),"half-list writer/reader mismatch");req(!opt.halfList()||(opt.project=="big32unrollcached"&&opt.shards==32),"half-list requires matching depth cache and 32 shards");req(!(opt.rowBlend()||opt.compose=="early")||opt.shards==32||opt.compose=="packedpipebranch32","Stage23 diagnostic blend modes require 32 shards except tested compact path");req(!opt.cache()||(!opt.payload()&&(opt.shards==32||(opt.project=="big32unrollcached"||opt.project=="big32unrollcachednearest"||opt.project=="big32unrollcachedgroup2"||opt.project=="big32unrollcachedgroup4"))),"projection cache requires matching compact shader without tile payload");
 req((opt.compose!="packedcache"&&opt.compose.find("packeddirectrows")!=0)||opt.project=="big32cachef"||opt.project=="big32cachefd"||opt.project=="big32unrollcachefd","factor cache requires matching writer");
 req((opt.sort.find("depth")==std::string::npos&&opt.sort.find("isa")!=0)||opt.project=="big32cached"||opt.project=="big32cachefd"||opt.project=="big32groupcached"||opt.project=="big32predccached"||opt.project=="big32unrollcached"||opt.project=="big32unrollcachednearest"||opt.project=="big32unrollcachedgroup2"||opt.project=="big32unrollcachedgroup4"||opt.project=="big32unrollcachefd","depth cache requires matching writer");
 req(!opt.payload()||(opt.shards==32&&opt.compose==opt.sort),"payload sort/compose must match on 32 shards");req(!(opt.fused()||opt.smallSort())||(opt.shards==32&&(opt.compose=="base"||opt.direct())),"Stage22 fused/small requires 32 shards and base compose");req(!opt.big()||(opt.compose!="raster"&&opt.sort!="micro"&&opt.sort!="microellipse"),"large splat path uses dedicated list buffers");req(((opt.sort=="micro"||opt.sort=="microellipse")== (opt.compose=="microtiles"||opt.compose=="microtilesfma")),"micro list pipeline mismatch");req(opt.project=="base"||opt.project=="fma"||opt.project=="soa"||opt.project=="soafma"||opt.project=="dc"||opt.project=="big8"||opt.project=="big16"||opt.project=="big32"||opt.project=="big64"||opt.project=="big32fma"||opt.project=="big32hit"||opt.project=="big32rcp"||opt.project=="big32rcphit"||opt.project=="big32cachef"||opt.project=="big32cached"||opt.project=="big32cachefd"||opt.project=="big32group"||opt.project=="big32groupcached"||opt.project=="big32predc"||opt.project=="big32predccached"||opt.project=="big32unroll"||opt.project=="big32unrollpredc"||opt.project=="big32unrollcached"||opt.project=="big32unrollwg64"||opt.project=="big32unrollwg256"||opt.project=="big32unrollcachednearest"||opt.project=="big32unrollcachedgroup2"||opt.project=="big32unrollcachedgroup4"||opt.project=="big32unrollcachefd","project");req(opt.sort=="base"||opt.sort=="wave"||opt.sort=="micro"||opt.sort=="microellipse"||opt.sort=="fused"||opt.sort=="fused64"||opt.sort=="small"||opt.sort=="small64"||opt.sort=="payload0"||opt.sort=="payload64"||opt.sort=="payload128"||opt.sort=="scatter"||opt.sort=="depth"||opt.sort=="scatterdepth"||opt.sort=="merge"||opt.sort=="wave32wg"||opt.sort=="wave64wg"||opt.sort=="wave256wg"||opt.sort=="depth64wg"||opt.sort=="depth256wg"||opt.sort=="wave512wg"||opt.sort=="halflisty"||opt.sort=="halflistellipse"||opt.sort.find("isa")==0,"sort");req(opt.compose=="base"||opt.compose=="micro"||opt.compose=="microfma"||opt.compose=="half"||opt.compose=="nativehalf"||opt.compose=="soa"||opt.compose=="soacompact"||opt.compose=="soafma"||opt.compose=="raster"||opt.compose=="microtiles"||opt.compose=="microtilesfma"||opt.compose=="t8"||opt.compose=="t16"||opt.compose=="t16fma"||opt.compose=="t88"||opt.compose=="t816"||opt.compose=="payload0"||opt.compose=="payload64"||opt.compose=="payload128"||opt.compose=="direct32"||opt.compose=="direct64"||opt.compose=="direct128"||opt.compose=="direct256"||opt.compose=="rowfp32"||opt.compose=="rowhalf"||opt.compose=="rowhalft"||opt.compose=="rowfp3264"||opt.compose=="rowfp32128"||opt.compose=="rowhalf64"||opt.compose=="rowhalf128"||opt.compose=="rowhalft64"||opt.compose=="rowhalft128"||opt.compose=="rowhalfte64"||opt.compose=="early"||opt.compose=="rowhalftfast"||opt.compose=="rowhalftfast16"||opt.compose=="rowhalfearly64"||opt.compose.find("packed")==0,"compose");
 auto start=Clock::now();auto m=model(data/"cps_export.npz",true);auto c=camera(data/"cameras.json",0,true);auto g=hash(m.G),h=hash(m.C),o=hash(m.O);
 auto gtSha=verify_stage21_identity(m,c.second,g,h,o);auto prepared=Clock::now();
 VkRender r(m,c.first,shaders,opt);double setup=ms(start,Clock::now()),modelSetup=ms(start,prepared),renderSetup=setup-modelSetup,firstDraw=0;std::cout<<r.props.deviceName<<" setup "<<setup<<"ms CPU temporal="<<r.cpu.selected<<"\n"<<std::flush;
 std::vector<float> rasterRGB(opt.compose=="raster"?PIX:0);double psnr=0,quant=0,refPsnr=0,rmse=0,maxRmse=0,maxDelta=0;int refFrames=0;std::array<std::string,3> hashes{};
 if(quality){
  std::unique_ptr<Ground> gt;if(!opt.moving){req(file_sha256(data/"cam00_rgb_1352x1014.npy")==gtSha,"GT SHA mismatch");gt.reset(new Ground(data/"cam00_rgb_1352x1014.npy"));}
  HANDLE pipeHandle=pipe.empty()?INVALID_HANDLE_VALUE:connect_pipe(pipe);std::vector<float> ref(pipe.empty()?0:PIX);Bytes tgt;
  for(int i=0;i<count;i++){int fr=count==1?0:i*299/(count-1);if(pipeHandle!=INVALID_HANDLE_VALUE){uint32_t index=0;exact_read(pipeHandle,&index,sizeof(index));req(index==(uint32_t)fr,"HIP frame mismatch");exact_read(pipeHandle,ref.data(),ref.size()*sizeof(float));}
   r.run(double(fr)/299,false,true);if(gt)gt->get(fr,tgt);double se=0,sq=0,re=0,hipse=0;const float* a=(const float*)r.buf[8].map;if(!rasterRGB.empty()){for(size_t k=0;k<W*H;k++){rasterRGB[3*k]=a[4*k];rasterRGB[3*k+1]=a[4*k+1];rasterRGB[3*k+2]=a[4*k+2];}a=rasterRGB.data();}
   for(size_t k=0;k<PIX;k++){req(std::isfinite(a[k]),"nonfinite pixel");float p=std::clamp(a[k],0.f,1.f);
    if(gt){float y=float(tgt[k])/255.f,d=p-y,dq=std::nearbyint(p*255.f)/255.f-y;se+=double(d*d);sq+=double(dq*dq);if(!ref.empty()){float dd=std::clamp(ref[k],0.f,1.f)-y;hipse+=double(dd*dd);}}
    if(!ref.empty()){double d=double(a[k])-ref[k];re+=d*d;maxDelta=std::max(maxDelta,std::abs(d));}
   }
   if(gt){psnr+=-10*std::log10(std::max(se/PIX,1e-12));quant+=-10*std::log10(std::max(sq/PIX,1e-12));if(!ref.empty())refPsnr+=-10*std::log10(std::max(hipse/PIX,1e-12));}
   if(!ref.empty()){double e=std::sqrt(re/PIX);rmse+=e;maxRmse=std::max(maxRmse,e);refFrames++;}
   if(fr==0||fr==150||fr==299)hashes[fr==0?0:fr==150?1:2]=sha256(a,PIX*sizeof(float));if(i%50==0)std::cout<<"quality "<<fr<<" "<<(gt?-10*std::log10(std::max(se/PIX,1e-12)):0)<<" dB refRMSE "<<(ref.empty()?0:std::sqrt(re/PIX))<<"\n"<<std::flush;
  }
  if(pipeHandle!=INVALID_HANDLE_VALUE)CloseHandle(pipeHandle);psnr/=count;quant/=count;refPsnr/=count;rmse/=count;
 }
 if(measure&&!quality){firstDraw=r.run(0,false).time[0];}
 std::vector<double> compactCount,compactScan,compactScatter,compactSort,wall,gpu,pj,sort,blend,plain,update,submit,wait,query,ppass,gpass,epass;
 if(measure)for(bool event:{false,true})for(int rep=0;rep<passes;rep++){
  auto warm=Clock::now();int j=0;while(ms(warm,Clock::now())<1000)r.run(double(j++%300)/299,event);
  std::vector<double> w,gp;
  for(int i=0;i<count;i++){int fr=count==1?0:i*299/(count-1);auto a=r.run(double(fr)/299,event);auto q=a.time;if(i>=std::min(11,count/2)){w.push_back(q[0]);if(event){wall.push_back(q[0]);pj.push_back(q[1]);sort.push_back(q[2]);blend.push_back(q[3]);double v=q[1]+q[2]+q[3];gpu.push_back(v);gp.push_back(v);update.push_back(a.update);submit.push_back(a.submit);wait.push_back(a.wait);query.push_back(a.query);if(opt.compact()){compactCount.push_back(a.compact_time[0]);compactScan.push_back(a.compact_time[1]);compactScatter.push_back(a.compact_time[2]);compactSort.push_back(a.compact_time[3]);}}else plain.push_back(q[0]);}}
  if(event){epass.push_back(1000/mean(w));gpass.push_back(1000/mean(gp));}else ppass.push_back(1000/mean(w));
  std::cout<<(event?"event":"plain")<<" pass "<<rep<<" wall "<<1000/mean(w)<<" gpu "<<(event?1000/mean(gp):0)<<" fps\n"<<std::flush;
 }
 std::ofstream f(out);req(bool(f),"report write");f<<std::setprecision(15)<<"{\n\"renderer\":\"Vulkan Stage21\",\"project\":\""<<opt.project<<"\",\"sort\":\""<<opt.sort<<"\",\"compose\":\""<<opt.compose<<"\",\"shards\":"<<opt.shards<<",\"moving\":"<<(opt.moving?"true":"false")<<",\"wave_project\":"<<(opt.waveProject?"true":"false")<<",\"wave_compose\":"<<(opt.waveCompose?"true":"false")<<",\"device\":\""<<r.props.deviceName<<"\",\"setup_ms\":"<<setup<<",\"model_normalize_ms\":"<<modelSetup<<",\"renderer_setup_ms\":"<<renderSetup<<",\"first_sync_draw_ms\":"<<firstDraw<<",\"time_to_first_frame_ms\":"<<(firstDraw>0?setup+firstDraw:0)<<",\"model_sha256\":\""<<m.npz_sha<<"\",\"G_sha256\":\""<<g<<"\",\"C_sha256\":\""<<h<<"\",\"O_sha256\":\""<<o<<"\",\"camera_sha256\":\""<<c.second<<"\",\"camera_path_sha256\":\""<<stage21_camera_path_sha(c.first,opt.moving)<<"\",\"frames\":"<<count<<",\"passes\":"<<(measure?passes:0)<<",\"max_tile_count\":"<<r.count_peak<<",\"max_large_count\":"<<r.big_peak<<",\"capacity_overflows\":"<<r.capacity_overflows<<",\"tile_count_histogram_0_32_64_128_256_512_over\":[";for(size_t i=0;i<r.tileHistogram.size();i++)f<<(i?",":"")<<r.tileHistogram[i];f<<"]";
 f<<",\"geometry_cache\":{\"bins_per_block\":"<<opt.geoCache<<",\"reason\":\""<<r.geoReason<<"\",\"resident_bins\":"<<r.geoResidentBins<<",\"allocated_bytes\":"<<r.geoAllocated<<",\"max_block_bytes\":"<<r.geoMaxBlock<<",\"setup_ms\":"<<r.geoSetupMs<<",\"hits\":"<<r.geoHits<<",\"misses\":"<<r.geoMisses<<",\"max_storage_range\":"<<r.props.limits.maxStorageBufferRange<<",\"max_allocation\":"<<r.maxMemoryAllocation<<",\"max_stage_storage_descriptors\":"<<r.props.limits.maxPerStageDescriptorStorageBuffers<<",\"max_set_storage_descriptors\":"<<r.props.limits.maxDescriptorSetStorageBuffers<<",\"os_available_physical\":"<<r.geoBudget.availablePhysical<<",\"os_available_commit\":"<<r.geoBudget.availableCommit<<",\"heap_budget\":"<<r.geoBudget.heapBudget<<",\"heap_usage\":"<<r.geoBudget.heapUsage<<",\"allowed_bytes\":"<<resident28::allowance(r.geoBudget)<<"}";
 f<<",\"memory_cache\":{\"components\":"<<opt.timeCache<<",\"reason\":\""<<r.cacheReason<<"\",\"ready\":"<<(r.timeCacheReady?"true":"false")<<",\"requested_bytes\":"<<r.cacheRequested<<",\"allocated_bytes\":"<<r.cacheAllocated<<",\"resident_timestamps\":"<<r.cacheFrames<<",\"build_ms\":"<<r.cacheBuildMs<<",\"hits\":"<<r.cacheHits<<",\"misses\":"<<r.cacheMisses<<",\"os_available_physical\":"<<r.cacheBudget.availablePhysical<<",\"os_total_physical\":"<<r.cacheBudget.totalPhysical<<",\"os_available_commit\":"<<r.cacheBudget.availableCommit<<",\"heap_budget\":"<<r.cacheBudget.heapBudget<<",\"heap_usage\":"<<r.cacheBudget.heapUsage<<",\"policy_limit_bytes\":"<<opt.timeCacheLimit<<",\"allowed_bytes\":"<<resident28::allowance(r.cacheBudget)<<"}";
 f<<",\"quality\":{\"frames\":"<<(quality?count:0)<<",\"hip_reference_frames\":"<<refFrames;
 if(opt.compact())f<<",\"compact_checked_frames\":"<<r.compactCheckedFrames<<",\"compact_checked_keys\":"<<r.compactCheckedKeys<<",\"compact_pair_peak\":"<<r.compactPairPeak<<",\"compact_pair_total\":"<<r.compactPairTotal;
 if(quality&&!opt.moving)f<<",\"mean_psnr_db\":"<<psnr<<",\"mean_rgb8_psnr_db\":"<<quant;
 if(refFrames){f<<",\"mean_pixel_rmse_vs_hip\":"<<rmse<<",\"max_frame_rmse_vs_hip\":"<<maxRmse<<",\"max_rgb_delta_vs_hip\":"<<maxDelta;if(!opt.moving)f<<",\"hip_mean_psnr_db\":"<<refPsnr;}
 f<<",\"sample_rgb_sha256\":[\""<<hashes[0]<<"\",\""<<hashes[1]<<"\",\""<<hashes[2]<<"\"]}";
 if(measure){f<<",\"timing\":{\"plain_sync_fps\":"<<1000/mean(plain)<<",\"event_wall_fps\":"<<1000/mean(wall)<<",\"gpu_fps\":"<<1000/mean(gpu)<<",\"gpu_p95_ms\":"<<pct(gpu,.95)<<",\"project_ms\":"<<mean(pj)<<",\"sort_ms\":"<<mean(sort)<<",\"compose_ms\":"<<mean(blend)<<",\"cpu_update_ms\":"<<mean(update)<<",\"cpu_submit_ms\":"<<mean(submit)<<",\"cpu_fence_wait_ms\":"<<mean(wait)<<",\"cpu_query_read_ms\":"<<mean(query)<<",\"plain_pass_fps\":";vector_json(f,ppass);f<<",\"gpu_pass_fps\":";vector_json(f,gpass);f<<",\"event_pass_fps\":";vector_json(f,epass);if(opt.compact())f<<",\"compact_count_ms\":"<<mean(compactCount)<<",\"compact_prefix_ms\":"<<mean(compactScan)<<",\"compact_scatter_ms\":"<<mean(compactScatter)<<",\"compact_sort_ms\":"<<mean(compactSort);f<<"}";}
 f<<",\"cpu_temporal\":{\"sse2\":"<<(r.cpu.cpu.sse2?"true":"false")<<",\"avx2\":"<<(r.cpu.cpu.avx2?"true":"false")<<",\"avx512\":"<<(r.cpu.cpu.avx512?"true":"false")<<",\"fma\":"<<(r.cpu.cpu.fma?"true":"false")<<",\"selected\":\""<<r.cpu.selected<<"\",\"indices_sha256\":\""<<r.cpu.sha<<"\",\"variants\":[";
 for(size_t i=0;i<r.cpu.rows.size();i++){auto a=r.cpu.rows[i];f<<(i?",":"")<<"{\"name\":\""<<a.name<<"\",\"setup_ms\":"<<a.ms<<",\"exact\":"<<(a.equal?"true":"false")<<"}";}f<<"]}}\n";
 std::cout<<"FINAL "<<(measure?1000/mean(gpu):0)<<" GPU FPS, PSNR "<<psnr<<" refRMSE "<<rmse<<"\n";return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}}
