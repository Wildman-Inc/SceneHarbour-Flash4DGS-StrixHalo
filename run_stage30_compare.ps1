param([Parameter(Mandatory=$true)][string]$Data,[Parameter(Mandatory=$true)][string]$Hip,[ValidateSet('pilot','full')][string]$Phase='pilot',[string[]]$Modes=@('base','compactfused','compactfuseddepth','compactfusedshard','compactfusedkey','done','compactdone'),[string]$OutputDirectory='outputs/stage30_results',[ValidateSet('8060S','6900 XT')][string]$Device='8060S',[ValidateSet(0,4)][int]$GeometryCache=4,[ValidateSet('both','fixed','moving')][string]$Trajectory='both')
$ErrorActionPreference='Stop'
if($env:SCENEHARBOUR_GPU_EXCLUSIVE -ne 'YES'){throw 'Explicit operator GPU exclusivity required'}
Set-Location $PSScriptRoot
function Assert-GpuHealthy {
 $boot=(Get-CimInstance Win32_OperatingSystem).LastBootUpTime
 $events=@(Get-WinEvent -FilterHashtable @{LogName='Application';StartTime=$boot;Id=1001} -ErrorAction SilentlyContinue|Where-Object Message -match 'LiveKernelEvent|amdkmdag')
 if($events.Count){throw 'Post-boot WER GPU event; STOP all GPU testing'}
 $gpu=Get-CimInstance Win32_VideoController|Where-Object Name -match 'AMD Radeon';if(!$gpu -or ($gpu|Where-Object ConfigManagerErrorCode -ne 0)){throw 'GPU PnP error; STOP'}
}
Assert-GpuHealthy
$data=(Resolve-Path -LiteralPath $Data).Path
$hip=(Resolve-Path -LiteralPath $Hip).Path
$vk=(Resolve-Path -LiteralPath 'outputs/stage21_vkbuild/Release/stage21_vulkan.exe').Path
$shaders=(Resolve-Path -LiteralPath 'outputs/stage21_shaders').Path
$dir=(New-Item -ItemType Directory -Force (Join-Path $OutputDirectory (Split-Path -Leaf $data))).FullName
$settings=@{
 base=@('depth256wg','packedpipebranch32')
 fp32=@('depth256wg','base')
 fp32legacy=@('wave','base')
 compactfused=@('isacompactfused','packedcompact')
 compactfuseddepth=@('isacompactfuseddepth','packedcompact')
 compactfusedshard=@('isacompactfusedshard','packedcompact')
 compactfusedkey=@('isacompactfusedkey','packedcompact')
 done=@('depth256wg','packedpipebranch32done')
 compactdone=@('isacompactfusedkey','packedcompactdone')
}
foreach($mode in $Modes){
 Assert-GpuHealthy
 if(!$settings.ContainsKey($mode)){throw "Unknown Stage30 mode $mode"}
 $sort,$compose=$settings[$mode]
 if($mode.StartsWith('fp32') -and $GeometryCache -ne 0){throw 'FP32 conservative path requires GeometryCache=0'}
 $project=if($mode -eq 'fp32legacy'){'base'}else{'big32unrollcached'}
 $params=@('--project',$project,'--sort',$sort,'--compose',$compose,'--geometry-cache',[string]$GeometryCache,'--device',$Device)
 if($Phase -eq 'pilot'){
  & $vk $data $shaders "$dir\$($mode)_pilot_quality.json" @params --frames 10 --quality-only
  if($LASTEXITCODE){throw "Pilot validation failed: $mode; stop GPU and inspect"};Assert-GpuHealthy
  $q=Get-Content -Raw "$dir\$($mode)_pilot_quality.json"|ConvertFrom-Json
  if($q.capacity_overflows -or ($GeometryCache -eq 4 -and $q.geometry_cache.hits -ne 10) -or ($sort.StartsWith('isacompact') -and $q.quality.compact_checked_frames -ne 10)){throw "Pilot quality telemetry failed: $mode"}
  & $vk $data $shaders "$dir\$($mode)_pilot_timing.json" @params --frames 100 --passes 1 --timing-only
  if($LASTEXITCODE){throw "Pilot timing failed: $mode; stop GPU and inspect"};Assert-GpuHealthy
  continue
 }
 $paths=switch($Trajectory){'fixed'{@($false)};'moving'{@($true)};default{@($false,$true)}}
 foreach($moving in $paths){
  Assert-GpuHealthy
  $tag=if($moving){'moving'}else{'fixed'}
  $prefix="$dir\$($mode)_$tag"
  $pipe="\\.\pipe\sceneharbour-stage30-$([guid]::NewGuid().ToString('N'))"
  $ha=@(('"{0}"' -f $data),('"{0}"' -f "$($prefix)_hip.json"),'--pipe',$pipe)
  if($moving){$ha+='--moving'}
  $p=Start-Process -FilePath $hip -ArgumentList $ha -WindowStyle Hidden -RedirectStandardOutput "$($prefix)_hip.log" -RedirectStandardError "$($prefix)_hip.err" -PassThru
  try{
   $mod=$null
   for($i=0;$i -lt 50 -and !$mod;$i++){
    Start-Sleep -Milliseconds 100;if($p.HasExited){break}
    $mod=(Get-Process -Id $p.Id).Modules|Where-Object ModuleName -eq 'amdhip64_7.dll'|Select-Object -First 1
   }
   if(!$mod -or $mod.FileName -ne (Join-Path (Split-Path $hip) 'amdhip64_7.dll')){throw 'Wrong HIP runtime'}
   $va=@($data,$shaders,"$($prefix)_quality.json")+$params+@('--quality-only','--pipe',$pipe)
   if($moving){$va+='--moving'}
   & $vk @va;if($LASTEXITCODE){throw "$mode $tag quality render failed"}
   $p.WaitForExit();if($p.ExitCode){throw 'HIP quality render failed'};Assert-GpuHealthy
   $q=Get-Content -Raw "$($prefix)_quality.json"|ConvertFrom-Json
   $ref=Get-Content -Raw "$($prefix)_hip.json"|ConvertFrom-Json
   if($q.camera_path_sha256 -ne $ref.camera_path_sha256 -or $q.model_sha256 -ne $ref.model_sha256 -or $q.quality.hip_reference_frames -ne 300 -or $q.capacity_overflows){throw 'Identity/frame/overflow gate'}
   $passed=$q.quality.mean_pixel_rmse_vs_hip -le .0015 -and $q.quality.max_frame_rmse_vs_hip -le .003 -and $q.quality.max_rgb_delta_vs_hip -le .1 -and ($GeometryCache -eq 0 -or ($q.geometry_cache.resident_bins -eq 128 -and $q.geometry_cache.hits -eq 300))
   if($sort.StartsWith('isacompact')){$passed=$passed -and $q.quality.compact_checked_frames -eq 300 -and $q.quality.compact_checked_keys -gt 0}
   if(!$moving){$passed=$passed -and [math]::Abs($q.quality.mean_psnr_db-$q.quality.hip_mean_psnr_db) -le .01}
   @{passed=$passed;mean_limit=.0015;frame_limit=.003;max_abs_delta_limit=.1;psnr_delta_limit_dB=.01}|ConvertTo-Json|Set-Content "$($prefix)_gate.json"
   if(!$passed){throw "Quality rejected: $mode $tag"}
  }catch{if(!$p.HasExited){Stop-Process -Id $p.Id};throw "$mode $tag failed; stop GPU and inspect: $_"}
  $v=@($data,$shaders,"$($prefix)_timing.json")+$params+@('--passes','5','--timing-only')
  if($moving){$v+='--moving'}
  & $vk @v;if($LASTEXITCODE){throw "$mode $tag timing failed; stop GPU and inspect"};Assert-GpuHealthy
 }
}
