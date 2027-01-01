param([string]$SdkPath='', [string]$Generator='Visual Studio 17 2022')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
if(!$SdkPath){$SdkPath=(Get-ChildItem 'C:\VulkanSDK' -Directory | Where-Object {Test-Path (Join-Path $_.FullName 'Bin\glslangValidator.exe')} | Sort-Object {[version]$_.Name} -Descending | Select-Object -First 1).FullName}
if(!$SdkPath){throw 'Install Vulkan SDK 1.4.370.0 or newer, or specify -SdkPath'}
$g=Join-Path $SdkPath 'Bin\glslangValidator.exe';$val=Join-Path $SdkPath 'Bin\spirv-val.exe';$out=(New-Item -ItemType Directory -Force outputs/stage21_shaders).FullName
$spec=@(
 @('project_base','project.comp',''),@('project_fma','project.comp','-DUSE_FMA'),@('project_dc','project.comp','-DFAST_DC'),@('project_soa','project.comp','-DUSE_SOA -DFAST_DC'),@('project_soafma','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA'),
 @('project_big8','project.comp','-DUSE_SOA -DFAST_DC -DBIG_SPLAT -DBIG_THRESHOLD=8'),@('project_big16','project.comp','-DUSE_SOA -DFAST_DC -DBIG_SPLAT -DBIG_THRESHOLD=16'),@('project_big32','project.comp','-DUSE_SOA -DFAST_DC -DBIG_SPLAT -DBIG_THRESHOLD=32'),@('project_big64','project.comp','-DUSE_SOA -DFAST_DC -DBIG_SPLAT -DBIG_THRESHOLD=64'),@('project_big32fma','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32'),@('project_big_','project_big.comp',''),
 @('sort_base','sort.comp',''),@('sort_wave','sort_wave32.comp',''),@('sort_micro','sort_wave32.comp','-DMICRO_LIST'),@('sort_microellipse','sort_wave32.comp','-DMICRO_LIST -DELLIPSE_MICRO'),
 @('compose_base','compose.comp',''),@('compose_micro','compose_wave32.comp',''),@('compose_microfma','compose_wave32.comp','-DUSE_FMA'),@('compose_half','compose_wave32.comp','-DPACK_RGB16'),@('compose_nativehalf','compose_wave32.comp','-DPACK_RGB16 -DNATIVE_HALF'),@('compose_soa','compose_soa.comp',''),@('compose_soacompact','compose_soa.comp','-DCOMPACT'),@('compose_soafma','compose_soa.comp','-DCOMPACT -DUSE_FMA'),@('compose_microtiles','compose_microtiles.comp',''),@('compose_microtilesfma','compose_microtiles.comp','-DUSE_FMA'),
 @('compose_t8','compose_tuned.comp','-DBX=16 -DBY=8 -DBATCH=128 -DGROUP_CULL'),@('compose_t16','compose_tuned.comp','-DBX=16 -DBY=16 -DBATCH=256'),@('compose_t16fma','compose_tuned.comp','-DBX=16 -DBY=16 -DBATCH=128 -DUSE_FMA'),@('compose_t88','compose_tuned.comp','-DBX=8 -DBY=8 -DBATCH=64 -DGROUP_CULL'),@('compose_t816','compose_tuned.comp','-DBX=8 -DBY=16 -DBATCH=128 -DGROUP_CULL'),
 @('raster_prefix_comp','raster_prefix.comp',''),@('raster_groups_comp','raster_groups.comp',''),@('raster_flat_comp','raster_flat.comp',''),@('raster_vert','raster.vert',''),@('raster_frag','raster.frag','')
)
foreach($shards in @(8,16,32)){foreach($s in $spec){
 $dst=Join-Path $out ($s[0]+$shards+'.spv');$a=@('-V','--target-env','vulkan1.3','-Os',"-DSHARDS=$shards",'-DTILE_CAP=2048');if($s[2]){$a+=($s[2]-split ' ')}
 & $g @a -o $dst "vulkan21/$($s[1])";if($LASTEXITCODE){throw "Compile failed $dst"}
 & $val --target-env vulkan1.3 $dst;if($LASTEXITCODE){throw "Validate failed $dst"}
}}
& cmake -S vulkan21 -B outputs/stage21_vkbuild -G $Generator -A x64 "-DVulkan_INCLUDE_DIR=$SdkPath/Include" "-DVulkan_LIBRARY=$SdkPath/Lib/vulkan-1.lib"
if($LASTEXITCODE){throw 'CMake failed'};& cmake --build outputs/stage21_vkbuild --config Release;if($LASTEXITCODE){throw 'Build failed'}
