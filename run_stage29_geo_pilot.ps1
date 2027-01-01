param([Parameter(Mandatory=$true)][string]$Data)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$data=(Resolve-Path -LiteralPath $Data).Path
$vk=(Resolve-Path 'outputs/stage21_vkbuild/Release/stage21_vulkan.exe').Path
$shaders=(Resolve-Path outputs/stage21_shaders).Path
$dir=(New-Item -ItemType Directory -Force outputs/stage29_geo_results).FullName
$basefile=Join-Path $dir 'pilot_base_quality.json'
& $vk $data $shaders $basefile --project big32unrollcached --sort depth256wg --compose packedpipebranch32 --frames 30 --quality-only
if($LASTEXITCODE){throw 'Baseline health failed; no further test'}
$base=Get-Content -Raw $basefile|ConvertFrom-Json
foreach($limit in 16,64,256,512,1024,2048){
 $file=Join-Path $dir "limit${limit}_quality.json"
 & $vk $data $shaders $file --project big32unrollcached --sort depth256wg --compose packedpipebranch32 --geometry-cache 4 --geo-limit-mib $limit --frames 30 --quality-only
 if($LASTEXITCODE){throw "Geometry limit $limit GPU test failed, abort"}
 $j=Get-Content -Raw $file|ConvertFrom-Json
 if([math]::Abs($j.quality.mean_psnr_db-$base.quality.mean_psnr_db)-gt 0.0000001 -or ($j.quality.sample_rgb_sha256 -join ',') -ne ($base.quality.sample_rgb_sha256 -join ',') -or $j.capacity_overflows){throw "Geometry limit $limit quality failed, abort"}
 if($j.geometry_cache.allocated_bytes -gt ($limit*1MB) -or $j.geometry_cache.max_block_bytes -gt 128MB){throw 'Geometry policy exceeded'}
}
foreach($n in 1,2,4){
 $file=Join-Path $dir "geo${n}_pilot_timing.json"
 & $vk $data $shaders $file --project big32unrollcached --sort depth256wg --compose packedpipebranch32 --geometry-cache $n --frames 100 --passes 1 --timing-only
 if($LASTEXITCODE){throw "Geometry $n pilot GPU test failed, abort"}
}
