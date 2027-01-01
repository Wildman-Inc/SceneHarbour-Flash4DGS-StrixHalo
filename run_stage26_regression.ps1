param([Parameter(Mandatory=$true)][string]$Data,[string[]]$Modes=@('packedpipebranch32:big32unrollcached:depth256wg'))
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$data=(Resolve-Path -LiteralPath $Data).Path
$vk=(Resolve-Path 'outputs/stage21_vkbuild/Release/stage21_vulkan.exe').Path
$hip=(Resolve-Path 'outputs/stage21_hip104/stage21_hip_compare.exe').Path
$dir=(New-Item -ItemType Directory -Force outputs/stage26_results).FullName
$shaders=(Resolve-Path outputs/stage21_shaders).Path
foreach($variant in $Modes){
 $parts=$variant.Split(':');$compose=$parts[0];$project=$parts[1];$sort=$parts[2];$mode="$compose-$project-$sort"
 foreach($moving in @($false,$true)){
  $tag=if($moving){'moving'}else{'fixed'}
  $pipe="\\.\pipe\sceneharbour-stage26-$([guid]::NewGuid().ToString('N'))"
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
   if($moving){$va+='--moving'}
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
   if(!$moving){$passed=$passed -and ([math]::Abs($q.quality.mean_psnr_db-$q.quality.hip_mean_psnr_db) -le 0.01)}
   @{passed=$passed;mean_limit=$meanLimit;frame_limit=$frameLimit;max_abs_delta_limit=0.1;psnr_delta_limit_dB=0.01}|ConvertTo-Json|Set-Content "${prefix}_gate.json"
   Write-Host "GATE $mode $tag passed=$passed"
  }catch{if(!$p.HasExited){Stop-Process -Id $p.Id};Write-Warning "$mode $tag failed $_"}
 }
 # Timing apart from quality pipe, both fixed and moving.
 foreach($moving in @($false,$true)){
  $tag=if($moving){'moving'}else{'fixed'}
  $va=@($data,$shaders,"$dir\${mode}_${tag}_timing.json",'--compose',$compose,'--project',$project,'--sort',$sort,'--passes','4','--timing-only')
  if($moving){$va+='--moving'}
  & $vk @va;if($LASTEXITCODE){Write-Warning "$mode $tag timing failed"}
 }
}
