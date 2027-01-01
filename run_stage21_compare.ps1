param([Parameter(Mandatory=$true)][string]$Data)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$data=(Resolve-Path -LiteralPath $Data).Path;$vk=(Resolve-Path 'outputs/stage21_vkbuild/Release/stage21_vulkan.exe').Path;$hip=(Resolve-Path 'outputs/stage21_hip104/stage21_hip_compare.exe').Path
$dir=(New-Item -ItemType Directory -Force outputs/stage21_results).FullName;$shaders=(Resolve-Path outputs/stage21_shaders).Path
$opt=@('--project','big32fma','--wave-project','--sort','wave','--compose','base','--shards','32')
# Quality: local named pipe keeps all RGB floating point data in RAM, not disk.
foreach($moving in @($false,$true)){
 $tag=if($moving){'moving'}else{'fixed'};$pipe="\\.\pipe\sceneharbour-stage21-$([guid]::NewGuid().ToString('N'))"
 $ha=@((('"{0}"' -f $data)),(('"{0}"' -f "$dir\hip_pipe_$tag.json")),'--pipe',$pipe)
 if($moving){$ha+='--moving'}
 $p=Start-Process -FilePath $hip -ArgumentList $ha -WindowStyle Hidden -RedirectStandardOutput "$dir\hip_pipe_$tag.log" -RedirectStandardError "$dir\hip_pipe_$tag.err" -PassThru
 try{
  $mod=$null;for($i=0;$i -lt 50 -and !$mod;$i++){Start-Sleep -Milliseconds 100;if($p.HasExited){break};$mod=(Get-Process -Id $p.Id).Modules|Where-Object ModuleName -eq 'amdhip64_7.dll'|Select-Object -First 1}
  if(!$mod -or $mod.FileName -ne (Join-Path (Split-Path $hip) 'amdhip64_7.dll')){throw 'Wrong HIP runtime module loaded'}
  $va=@($data,$shaders,"$dir\quality_$tag.json")+ $opt + @('--quality-only','--pipe',$pipe)
  if($moving){$va+='--moving'}
  & $vk @va;if($LASTEXITCODE){throw "Vulkan quality failed: $tag"}
  $p.WaitForExit();if($p.ExitCode -ne 0){throw "HIP pipe failed: $tag"}
  $q=Get-Content -Raw "$dir\quality_$tag.json"|ConvertFrom-Json;$ref=Get-Content -Raw "$dir\hip_pipe_$tag.json"|ConvertFrom-Json
  if($q.camera_path_sha256 -ne $ref.camera_path_sha256 -or $q.quality.hip_reference_frames -ne 300 -or $q.capacity_overflows){throw "Identity/overflow/frame gate failed: $tag"}
  if($q.quality.mean_pixel_rmse_vs_hip -gt 0.00002 -or $q.quality.max_frame_rmse_vs_hip -gt 0.0001){throw "Pixel tolerance gate failed: $tag"}
  if(!$moving -and [math]::Abs($q.quality.mean_psnr_db-$q.quality.hip_mean_psnr_db) -gt 0.01){throw 'Heldout PSNR gate failed'}
 }catch{if(!$p.HasExited){Stop-Process -Id $p.Id};throw}
}
# Separate timing sessions. No simultaneous rendering, no image readback.
& $hip $data "$dir\hip104_fixed_full.json" --passes 4;if($LASTEXITCODE){throw 'HIP fixed'}
& $vk $data $shaders "$dir\vulkan_fixed_full.json" @opt --passes 4 --timing-only --profile-cpu;if($LASTEXITCODE){throw 'Vulkan fixed'}
& $vk $data $shaders "$dir\vulkan_moving_full.json" @opt --passes 4 --timing-only --moving;if($LASTEXITCODE){throw 'Vulkan moving'}
& $hip $data "$dir\hip104_moving_full.json" --passes 4 --moving;if($LASTEXITCODE){throw 'HIP moving'}
