param([Parameter(Mandatory=$true)][string]$Data)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$data=(Resolve-Path -LiteralPath $Data).Path
$vk=(Resolve-Path 'outputs/stage21_vkbuild/Release/stage21_vulkan.exe').Path
$shaders=(Resolve-Path outputs/stage21_shaders).Path
$dir=(New-Item -ItemType Directory -Force outputs/stage28_results).FullName
# Test real GPU fallback without stressing OS or other applications.
$rows=@()
foreach($limit in @(-1,1,64)){
 $name=if($limit -eq -1){'base'}else{"limit${limit}MiB"}
 $file=Join-Path $dir "pressure_${name}.json"
 $a=@($data,$shaders,$file,'--compose','packedpipebranch32','--project','big32unrollcached','--sort','depth256wg','--quality-only','--frames','30')
 if($limit -ge 0){$a+=@('--time-cache','3','--cache-limit-mib',"$limit")}
 & $vk @a
 if($LASTEXITCODE){throw "GPU pressure-policy test failed: $name; stopping"}
 $j=Get-Content -Raw $file|ConvertFrom-Json
 if($limit -eq -1){$base=$j}else{
  if($j.memory_cache.hits+$j.memory_cache.misses -ne 30){throw 'Cache coverage mismatch'}
  if($limit -eq 1 -and ($j.memory_cache.hits -ne 0 -or $j.memory_cache.misses -ne 30 -or $j.memory_cache.allocated_bytes -ne 0)){throw 'Zero allocation fallback mismatch'}
  if($limit -eq 64 -and ($j.memory_cache.hits -le 0 -or $j.memory_cache.misses -le 0 -or $j.memory_cache.resident_timestamps -ge 300 -or $j.memory_cache.allocated_bytes -gt 64MB)){throw 'Partial cache fallback mismatch'}
  if($j.capacity_overflows -or [math]::Abs($j.quality.mean_psnr_db-$base.quality.mean_psnr_db) -gt 0.0000001 -or (($j.quality.sample_rgb_sha256 -join ',') -ne ($base.quality.sample_rgb_sha256 -join ','))){throw 'Fallback quality mismatch'}
 }
 $rows+=$j
}
$rows | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $dir 'pressure_gate.json')
Write-Host 'Budget limit and fallback gate passed'
