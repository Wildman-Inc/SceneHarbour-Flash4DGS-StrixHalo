param([Parameter(Mandatory=$true)][string]$Data,[int[]]$Modes=@(0,4),[string]$OutputDirectory="outputs/stage29_geo_results")
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$data=(Resolve-Path -LiteralPath $Data).Path
$vk=(Resolve-Path 'outputs/stage21_vkbuild/Release/stage21_vulkan.exe').Path
$hip=(Resolve-Path 'outputs/stage21_hip104/stage21_hip_compare.exe').Path
$dir=(New-Item -ItemType Directory -Force $OutputDirectory).FullName
$shaders=(Resolve-Path outputs/stage21_shaders).Path
foreach($variant in $Modes){
 $compose="packedpipebranch32";$project="big32unrollcached";$sort="depth256wg";$mode="geo$variant"
 foreach($moving in @($false,$true)){
  $tag=if($moving){'moving'}else{'fixed'}
  $pipe="\\.\pipe\sceneharbour-stage29-$([guid]::NewGuid().ToString('N'))"
  $prefix="$dir\${mode}_$tag"
  $ha=@(('"{0}"' -f $data),('"{0}"' -f "${prefix}_hip.json"),'--pipe',$pipe)
  if($moving){$ha+='--moving'}
  $p=Start-Process -FilePath $hip -ArgumentList $ha -WindowStyle Hidden -RedirectStandardOutput "${prefix}_hip.log" -RedirectStandardError "${prefix}_hip.err" -PassThru
  try{
   $mod=$null
   for($i=0;$i -lt 50 -and !$mod;$i++){
    Start-Sleep -Milliseconds 100;if($p.HasExited){break}
    $mod=(Get-Process -Id $p.Id).Modules|Where-Object ModuleName -eq 'amdhip64_7.dll'|Select-Object -First 1
   }
   if(!$mod -or $mod.FileName -ne (Join-Path (Split-Path $hip) 'amdhip64_7.dll')){throw 'Wrong HIP runtime'}
   $va=@($data,$shaders,"${prefix}_quality.json",'--compose',$compose,'--project',$project,'--sort',$sort,'--quality-only','--pipe',$pipe)
   if($variant){$va+=@("--geometry-cache","$variant")};if($moving){$va+='--moving'}
   & $vk @va
   if($LASTEXITCODE){throw "$mode $tag quality render failed"}
   $p.WaitForExit();if($p.ExitCode -ne 0){throw 'HIP quality render failed'}
   $q=Get-Content -Raw "${prefix}_quality.json"|ConvertFrom-Json
   $ref=Get-Content -Raw "${prefix}_hip.json"|ConvertFrom-Json
   if($q.camera_path_sha256 -ne $ref.camera_path_sha256 -or $q.quality.hip_reference_frames -ne 300 -or $q.capacity_overflows){throw 'Identity/frame/overflow gate'}
   # Strict baseline gate and separate approximate precision gate.
   $half=$compose.StartsWith('rowhalf') -or $compose.StartsWith('packed')
   $meanLimit=if($half){0.0015}else{0.00002}
   $frameLimit=if($half){0.003}else{0.0001}
   $passed=($q.quality.mean_pixel_rmse_vs_hip -le $meanLimit -and $q.quality.max_frame_rmse_vs_hip -le $frameLimit -and $q.quality.max_rgb_delta_vs_hip -le 0.1)
   if($sort.StartsWith('isacompact')){$passed=$passed -and ($q.quality.compact_checked_frames -eq 300) -and ($q.quality.compact_checked_keys -gt 0)}
   if($variant){$passed=$passed -and ($q.geometry_cache.hits -eq 300) -and ($q.geometry_cache.resident_bins -eq 128)}
   if(!$moving){$passed=$passed -and ([math]::Abs($q.quality.mean_psnr_db-$q.quality.hip_mean_psnr_db) -le 0.01)}
   @{passed=$passed;mean_limit=$meanLimit;frame_limit=$frameLimit;max_abs_delta_limit=0.1;psnr_delta_limit_dB=0.01}|ConvertTo-Json|Set-Content "${prefix}_gate.json"
   Write-Host "GATE $mode $tag passed=$passed"
  }catch{if(!$p.HasExited){Stop-Process -Id $p.Id};throw "$mode $tag failed; abort further GPU tests: $_"}
 }
 # Timing apart from quality pipe, both fixed and moving.
 foreach($moving in @($false,$true)){
  $tag=if($moving){'moving'}else{'fixed'}
  $va=@($data,$shaders,"$dir\${mode}_${tag}_timing.json",'--compose',$compose,'--project',$project,'--sort',$sort,'--passes','5','--timing-only')
  if($variant){$va+=@("--geometry-cache","$variant")};if($moving){$va+='--moving'}
  & $vk @va;if($LASTEXITCODE){throw "$mode $tag timing failed; abort further GPU tests"}
 }
}

# Select only after all quality and timing evidence exists. A >3% gain in
# both fixed GPU and plain sync is the minimum material improvement.
$base=Join-Path $dir 'geo0_fixed_timing.json'
if(Test-Path -LiteralPath $base){
 $bt=(Get-Content -Raw $base|ConvertFrom-Json).timing
 $selection=@()
 foreach($variant in $Modes){
 $compose="packedpipebranch32";$project="big32unrollcached";$sort="depth256wg";$mode="geo$variant"
  $required=@('fixed_gate','moving_gate','fixed_timing','moving_timing')|ForEach-Object{Join-Path $dir "${mode}_$_.json"}
  if(@($required|Where-Object{!(Test-Path -LiteralPath $_)}).Count){$selection+=@{mode=$mode;accepted=$false;reason='missing evidence'};continue}
  $fg=Get-Content -Raw $required[0]|ConvertFrom-Json;$mg=Get-Content -Raw $required[1]|ConvertFrom-Json
  $fd=Get-Content -Raw $required[2]|ConvertFrom-Json;$md=Get-Content -Raw $required[3]|ConvertFrom-Json;$ft=$fd.timing;$mt=$md.timing
  $gain=$ft.gpu_fps/$bt.gpu_fps;$wallGain=$ft.plain_sync_fps/$bt.plain_sync_fps
  $accepted=$variant -ne 0 -and $fg.passed -and $mg.passed -and $gain -gt 1.03 -and $wallGain -gt 1.03 -and $fd.geometry_cache.misses -eq 0 -and $md.geometry_cache.misses -eq 0
  $selection+=@{mode=$mode;accepted=$accepted;fixed_gpu_fps=$ft.gpu_fps;fixed_sync_fps=$ft.plain_sync_fps;moving_gpu_fps=$mt.gpu_fps;moving_sync_fps=$mt.plain_sync_fps;fixed_gpu_ratio=$gain;fixed_sync_ratio=$wallGain}
 }
 $selection|ConvertTo-Json -Depth 5|Set-Content "$dir\comparison_gate.json"
}
