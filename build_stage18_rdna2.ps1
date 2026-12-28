# Builds local AMD gfx1030 DLLs without changing the machine ROCm/Python/MSVC setup.
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$compat=Join-Path $PSScriptRoot 'outputs/rdna2-msvc-compat'
New-Item -ItemType Directory -Force -Path $compat | Out-Null
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$toolset=Get-ChildItem (Join-Path $vs 'VC/Tools/MSVC') -Directory | Sort-Object Name -Descending | Select-Object -First 1
$cmath=Join-Path $toolset.FullName 'include/cmath'
# MSVC 14.52 clang-only comparison overloads collide with
# LLVM23 HIP's math declarations. Overlay only the installed header, never edit it.
$header=Get-Content -LiteralPath $cmath -Raw
$before='#ifdef __clang__'
$after='#if defined(__clang__) && !defined(__HIP__)'
$pattern='(?m)^#ifdef __clang__(?=\r?\n// Clang provides efficient builtins)'
$patched=[regex]::Replace($header,$pattern,$after)
if($patched -ne $header){
    Set-Content -LiteralPath (Join-Path $compat 'cmath') -Value $patched -Encoding UTF8
    $extra=@("-I$compat")
} else { $extra=@() }
foreach($src in @('rdna_official_cps_indexed','rdna_official_cps_sentinel','stage18_inference_dispatch')){
    & hipcc '-std=c++17' '-O3' '--offload-arch=gfx1030' @extra '-shared' "$src.hip" '-o' "$src.dll"
    if($LASTEXITCODE -ne 0){throw "HIP build failed: $src"}
}

