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
# Diagnostic Stage22 candidates: shaders are restricted to 32 shards.
$stage22=@(
 @('sort_fused','sort_fused.comp',''),
 @('sort_fused64','sort_fused64.comp',''),
 @('sort_small','sort_small.comp',''),
 @('sort_large','sort_wave32.comp','-DLARGE_ONLY'),
 @('sort_small64','sort_small64.comp',''),
 @('sort_large64','sort_wave32.comp','-DLARGE_ONLY -DSMALL_THRESHOLD=64'),
 @('sort_payload0','sort_wave32.comp','-DTILE_PAYLOAD -DPAYLOAD_THRESHOLD=0'),
 @('compose_payload0','compose.comp','-DTILE_PAYLOAD -DPAYLOAD_THRESHOLD=0'),
 @('sort_payload64','sort_wave32.comp','-DTILE_PAYLOAD -DPAYLOAD_THRESHOLD=64'),
 @('compose_payload64','compose.comp','-DTILE_PAYLOAD -DPAYLOAD_THRESHOLD=64'),
 @('sort_payload128','sort_wave32.comp','-DTILE_PAYLOAD -DPAYLOAD_THRESHOLD=128'),
 @('compose_payload128','compose.comp','-DTILE_PAYLOAD -DPAYLOAD_THRESHOLD=128'),
 @('compose_direct32','compose.comp','-DDIRECT_THRESHOLD=32'),
 @('compose_direct64','compose.comp','-DDIRECT_THRESHOLD=64'),
 @('compose_direct128','compose.comp','-DDIRECT_THRESHOLD=128'),
 @('compose_direct256','compose.comp','-DDIRECT_THRESHOLD=256'),
 @('compose_rowfp32','compose_row.comp',''),@('compose_rowhalf','compose_row.comp','-DNATIVE_HALF'),@('compose_rowhalft','compose_row.comp','-DNATIVE_HALF -DHALF_TRANSMITTANCE'),
 @('compose_rowfp3264','compose_row.comp','-DROW_BATCH=64'),@('compose_rowhalf64','compose_row.comp','-DROW_BATCH=64 -DNATIVE_HALF'),@('compose_rowhalft64','compose_row.comp','-DROW_BATCH=64 -DNATIVE_HALF -DHALF_TRANSMITTANCE'),@('compose_rowfp32128','compose_row.comp','-DROW_BATCH=128'),@('compose_rowhalf128','compose_row.comp','-DROW_BATCH=128 -DNATIVE_HALF'),@('compose_rowhalft128','compose_row.comp','-DROW_BATCH=128 -DNATIVE_HALF -DHALF_TRANSMITTANCE'),@('compose_rowhalfte64','compose_row.comp','-DROW_BATCH=64 -DNATIVE_HALF -DHALF_TRANSMITTANCE -DHALF_EXP'),
 @('compose_early','compose.comp','-DEARLY_BREAK'),@('compose_rowhalftfast','compose_row.comp','-DROW_BATCH=64 -DNATIVE_HALF -DHALF_TRANSMITTANCE -DHALF_EXP -DEARLY_BREAK -DIMPLICIT_BOUNDS'),@('compose_rowhalftfast16','compose_row.comp','-DROW_BATCH=16 -DNATIVE_HALF -DHALF_TRANSMITTANCE -DHALF_EXP -DEARLY_BREAK -DIMPLICIT_BOUNDS'),@('compose_rowhalfearly64','compose_row.comp','-DROW_BATCH=64 -DNATIVE_HALF -DEARLY_BREAK')
)
$stage24=@(
 @('compose_packedsoa','compose_packed.comp',''),
 @('compose_packednopad','compose_packed.comp','-DPAD=0'),
 @('compose_packedaos','compose_packed.comp','-DAOS_ROWS'),
 @('compose_packedpipe','compose_packed.comp','-DPIPE4'),
 @('compose_packedcolor','compose_packed.comp','-DPACK_COLOR'),
 @('compose_packedbranch','compose_packed.comp','-DBRANCHLESS'),
 @('compose_packedall','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR'),
 @('compose_packedpipe32','compose_packed.comp','-DPIPE4 -DROW_BATCH=32'),
 @('compose_packedpipe128','compose_packed.comp','-DPIPE4 -DROW_BATCH=128'),
 @('compose_packedall32','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR -DROW_BATCH=32'),
 @('compose_packedall48','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR -DROW_BATCH=48'),
 @('compose_packedall96','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR -DROW_BATCH=96'),
 @('compose_packedallnopad','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR -DPAD=0'),
 @('compose_packedallpad2','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR -DPAD=2'),
 @('compose_packedallskip','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR -DSKIP_ZERO'),
 @('compose_packedpipebranch32','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32'),@('compose_packedpipecolor32','compose_packed.comp','-DPIPE4 -DPACK_COLOR -DROW_BATCH=32'),@('compose_packedpipebranch64','compose_packed.comp','-DPIPE4 -DBRANCHLESS'),
 @('compose_packedprecise32','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DPACK_COLOR -DROW_BATCH=32 -DPRECISE_T'),@('compose_packedprecisef32','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DPRECISE_T'),
 @('project_big32hit','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DFAST_HIT'),
 @('project_big32rcp','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DRCP_PROJ'),
 @('project_big32rcphit','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DFAST_HIT -DRCP_PROJ')
)
$stage25=@(
 @('project_big32cachef','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DCACHE_FACTOR'),
 @('project_big32cached','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DCACHE_DEPTH'),
 @('project_big32cachefd','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DCACHE_FACTOR -DCACHE_DEPTH'),
 @('project_big32group','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DGROUP_SH'),
 @('project_big32groupcached','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DGROUP_SH -DCACHE_DEPTH'),
 @('project_big32predc','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DPRECOMPUTED_DC'),
 @('project_big32predccached','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DPRECOMPUTED_DC -DCACHE_DEPTH'),
 @('project_big32unroll','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH'),
 @('project_big32unrollpredc','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DPRECOMPUTED_DC'),
 @('project_big32unrollcached','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH'),
 @('project_big32unrollwg64','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DPROJ_WG=64'),
 @('project_big32unrollwg256','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DPROJ_WG=256'),
 @('sort_scatter','sort_wave32.comp','-DFLATTEN_SCATTER'),
 @('sort_depth','sort_wave32.comp','-DCACHE_DEPTH'),
 @('sort_scatterdepth','sort_wave32.comp','-DFLATTEN_SCATTER -DCACHE_DEPTH'),
 @('sort_wave32wg','sort_wave32.comp','-DSORT_WG=32'),
 @('sort_wave64wg','sort_wave32.comp','-DSORT_WG=64'),
 @('sort_wave256wg','sort_wave32.comp','-DSORT_WG=256'),
 @('sort_depth64wg','sort_wave32.comp','-DSORT_WG=64 -DCACHE_DEPTH'),
 @('sort_depth256wg','sort_wave32.comp','-DSORT_WG=256 -DCACHE_DEPTH'),
 @('sort_wave512wg','sort_wave32.comp','-DSORT_WG=512'),
 @('sort_merge','sort_merge.comp',''),
 @('compose_packedcache','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DCACHE_FACTOR')
)
foreach($s in ($stage22+$stage24+$stage25)){
 $dst=Join-Path $out ($s[0]+'32.spv');$a=@('-V','--target-env','vulkan1.3','-Os','-DSHARDS=32','-DTILE_CAP=2048');if($s[2]){$a+=($s[2]-split ' ')}
 & $g @a -o $dst "vulkan21/$($s[1])";if($LASTEXITCODE){throw "Compile failed $dst"}
 & $val --target-env vulkan1.3 $dst;if($LASTEXITCODE){throw "Validate failed $dst"}
}
# Stage26 structural diagnostics. The certified Stage25 combination remains unchanged.
$stage26=@(
 @('project_big32unrollcached','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH'),
 @('project_big_','project_big.comp',''),
 @('sort_depth256wg','sort_wave32.comp','-DSORT_WG=256 -DCACHE_DEPTH'),
 @('compose_packedpipebranch32','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32'),
 @('project_big32unrollcachednearest','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH -DNEAREST_HIT'),
 @('project_big_nearest','project_big.comp','-DNEAREST_HIT'),
 @('project_big32unrollcachedgroup2','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH -DGROUP_RESERVE -DGROUP_RESERVE_MIN=2'),
 @('project_big32unrollcachedgroup4','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH -DGROUP_RESERVE -DGROUP_RESERVE_MIN=4')
)
$stage26extra=@(
 @('sort_halflisty','sort_wave32.comp','-DSORT_WG=256 -DCACHE_DEPTH -DHALF_LIST'),
 @('sort_halflistellipse','sort_wave32.comp','-DSORT_WG=256 -DCACHE_DEPTH -DHALF_LIST -DHALF_ELLIPSE'),
 @('compose_packedhalflist','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DHALF_LIST'),
 @('compose_packedlocaly','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DLOCAL_CULL'),
 @('compose_packedlocalellipse','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DLOCAL_CULL -DLOCAL_ELLIPSE'),
 @('project_big32unrollcachefd','project.comp','-DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH -DCACHE_FACTOR'),
 @('compose_packeddirectrows32','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DCACHE_FACTOR -DDIRECT_ROWS'),
 @('compose_packeddirectrows64','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=64 -DCACHE_FACTOR -DDIRECT_ROWS')
)
foreach($shards in @(1,2,4,8,16,32)){
 $variants=if($shards -eq 32){$stage26+$stage26extra}else{$stage26}
 foreach($s in $variants){
  $dst=Join-Path $out ($s[0]+$shards+'.spv');$a=@('-V','--target-env','vulkan1.3','-Os',"-DSHARDS=$shards",'-DTILE_CAP=2048');if($s[2]){$a+=($s[2]-split ' ')}
  & $g @a -o $dst "vulkan21/$($s[1])";if($LASTEXITCODE){throw "Compile failed $dst"}
  & $val --target-env vulkan1.3 $dst;if($LASTEXITCODE){throw "Validate failed $dst"}
 }
}
# Stage27 RDNA ISA, compact stream, and adaptive tile sort diagnostics.
$stage27=@(
 @('sort_isaunroll','sort_isa.comp',''),
 @('sort_isasoakey','sort_isa.comp','-DSOA_KEYS'),
 @('sort_isaquad','sort_isa.comp','-DQUAD_DPP'),
 @('sort_isaquadsoa','sort_isa.comp','-DQUAD_DPP -DSOA_KEYS'),
 @('sort_isaquadsoa128','sort_isa.comp','-DQUAD_DPP -DSOA_KEYS -DWG=128'),
 @('sort_isaquadsoa64','sort_isa.comp','-DQUAD_DPP -DSOA_KEYS -DWG=64'),
 @('sort_isacompact','sort_isa.comp','-DCOMPACT_STREAM'),
 @('sort_isacompactsoa','sort_isa.comp','-DCOMPACT_STREAM -DSOA_KEYS -DQUAD_DPP'),
 @('sort_isaradix8','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DRADIX_LOCAL -DRADIX_BITS=8'),
 @('sort_isaradix4','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DRADIX_LOCAL -DRADIX_BITS=4'),
 @('sort_isacompactradix8','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DRADIX_LOCAL -DRADIX_BITS=8 -DCOMPACT_STREAM'),
 @('sort_isacompactradix4','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DRADIX_LOCAL -DRADIX_BITS=4 -DCOMPACT_STREAM'),
 @('sort_isadepthonly','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DDEPTH_ONLY'),
 @('sort_isacompactdepthonly','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DDEPTH_ONLY -DCOMPACT_STREAM'),
 @('sort_isacompactfused','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DCOMPACT_STREAM -DFUSED_COMPACT_LOAD'),
 @('sort_isacompactfuseddepth','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DDEPTH_ONLY -DCOMPACT_STREAM -DFUSED_COMPACT_LOAD'),
 @('sort_isacompactfusedshard','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DCOMPACT_STREAM -DFUSED_COMPACT_LOAD -DFUSED_SHARD_LOAD'),
 @('sort_isacompactfusedkey','sort_packed_key.comp',''),
 @('sort_isaradixdepth8','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DRADIX_LOCAL -DRADIX_DEPTH_ONLY -DRADIX_BITS=8'),
 @('sort_isaradixdepth4','sort_isa.comp','-DSOA_KEYS -DQUAD_DPP -DRADIX_LOCAL -DRADIX_DEPTH_ONLY -DRADIX_BITS=4'),
 @('sort_isaadaptive','sort_isa.comp','-DADAPTIVE_LARGE -DSOA_KEYS -DQUAD_DPP'),
 @('compact_prefix','compact_prefix.comp',''),
 @('compact_scan','compact_scan.comp',''),
 @('compact_scatter','compact_scatter.comp',''),
 @('adaptive_classify','adaptive_classify.comp',''),
 @('adaptive_small','adaptive_small.comp',''),
 @('compose_packedcompact','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DCOMPACT_STREAM'),
 @('compose_packedcompactdone','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DCOMPACT_STREAM -DGROUP_DONE'),
 @('compose_packedpipebranch32done','compose_packed.comp','-DPIPE4 -DBRANCHLESS -DROW_BATCH=32 -DGROUP_DONE')
)
foreach($s in $stage27){
 $dst=Join-Path $out ($s[0]+'32.spv');$a=@('-V','--target-env','vulkan1.3','-Os','-DSHARDS=32','-DTILE_CAP=2048');if($s[2]){$a+=($s[2]-split ' ')}
 & $g @a -o $dst "vulkan21/$($s[1])";if($LASTEXITCODE){throw "Compile failed $dst"}
 & $val --target-env vulkan1.3 $dst;if($LASTEXITCODE){throw "Validate failed $dst"}
}
# Stage28 opt-in, exact-time camera-independent cache.
foreach($n in 3,5){
 $common=@('-V','--target-env','vulkan1.3','-Os','-DSHARDS=32','-DTILE_CAP=2048')
 $pre=Join-Path $out ("time_cache${n}32.spv")
 & $g @common "-DCACHE_COMPONENTS=$n" -o $pre vulkan21/time_cache.comp
 if($LASTEXITCODE){throw "Compile failed $pre"};& $val --target-env vulkan1.3 $pre;if($LASTEXITCODE){throw "Validate failed $pre"}
 $dst=Join-Path $out ("project_big32unrollcachedtime${n}32.spv")
 & $g @common -DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH "-DTIME_CACHE=$n" -o $dst vulkan21/project.comp
 if($LASTEXITCODE){throw "Compile failed $dst"};& $val --target-env vulkan1.3 $dst;if($LASTEXITCODE){throw "Validate failed $dst"}
}

$dst=Join-Path $out 'project_big32unrollcachedgeo32.spv'
& $g -V --target-env vulkan1.3 -Os -DSHARDS=32 -DTILE_CAP=2048 -DUSE_SOA -DFAST_DC -DUSE_FMA -DBIG_SPLAT -DBIG_THRESHOLD=32 -DUNROLL_SH -DCACHE_DEPTH -DGEOMETRY_CACHE -o $dst vulkan21/project.comp
if($LASTEXITCODE){throw "Compile failed $dst"};& $val --target-env vulkan1.3 $dst;if($LASTEXITCODE){throw "Validate failed $dst"}
& cmake -S vulkan21 -B outputs/stage21_vkbuild -G $Generator -A x64 "-DVulkan_INCLUDE_DIR=$SdkPath/Include" "-DVulkan_LIBRARY=$SdkPath/Lib/vulkan-1.lib"
if($LASTEXITCODE){throw 'CMake failed'};& cmake --build outputs/stage21_vkbuild --config Release;if($LASTEXITCODE){throw 'Build failed'}
