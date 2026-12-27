$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
Get-Command hipcc -ErrorAction Stop | Out-Null
New-Item -ItemType Directory -Path 'outputs' -Force | Out-Null
function Build-Hip($Source, $Target, [string[]]$Extra = @()) {
    & hipcc '-std=c++17' '-O3' '--offload-arch=gfx1151' '-shared' @Extra $Source '-o' $Target
    if ($LASTEXITCODE -ne 0) { throw "hipcc failed for $Source" }
}
Build-Hip 'rdna_inference.hip' 'rdna_inference_v2.dll'
Build-Hip 'rdna_inference_opt.hip' 'rdna_inference_v3.dll'
Build-Hip 'rdna_inference_radix.hip' 'rdna_inference_v4.dll'
Build-Hip 'rdna_inference_multitile.hip' 'rdna_inference_v5.dll'
Build-Hip 'rdna_inference_wave_fullsort.hip' 'rdna_inference_v6a.dll'
Build-Hip 'rdna_inference_micro.hip' 'rdna_inference_v7.dll'
Build-Hip 'rdna_inference_onesweep.hip' 'rdna_inference_v8.dll'
foreach ($variant in @(@('1em6','0.000001f'),@('1em5','0.00001f'),@('5em5','0.00005f'),@('1em4','0.0001f'),@('3em4','0.0003f'))) {
    Build-Hip 'rdna_inference_alpha.hip' "rdna_alpha_$($variant[0]).dll" @("-DALPHACUT=$($variant[1])")
}

# Rectangular CPS-compatible independent kernels (local DLLs, not upstream code).
Build-Hip 'rdna_official_cps.hip' 'rdna_official_cps_ref.dll'
Build-Hip 'rdna_official_cps_v2.hip' 'rdna_official_cps_v2.dll'
Build-Hip 'rdna_official_cps_opt.hip' 'rdna_official_cps_opt.dll'
Build-Hip 'rdna_official_cps_sentinel.hip' 'rdna_official_cps_sentinel.dll'
Build-Hip 'rdna_official_cps_indexed.hip' 'rdna_official_cps_indexed.dll'

# Optional fixed-position angular SH cache, separately validated.
Build-Hip 'rdna_official_cps_cached.hip' 'rdna_official_cps_cached.dll'

# Stage 13 differentiable native full-image raster.
Build-Hip 'rdna_train_raster.hip' 'rdna_train_raster.dll'
