# Local gfx1030 native C++ HIP build. ROCm/MSVC installation is never modified.
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$compat=Join-Path $PSScriptRoot 'outputs/rdna2-msvc-compat'
New-Item -ItemType Directory -Force $compat,outputs/stage19_native_rdna2 | Out-Null
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$toolset=Get-ChildItem (Join-Path $vs 'VC/Tools/MSVC') -Directory | Sort-Object Name -Descending | Select-Object -First 1
$header=Get-Content -LiteralPath (Join-Path $toolset.FullName 'include/cmath') -Raw
# Existing LLVM/HIP workaround for MSVC14.52; private local overlay only.
$pattern='(?m)^#ifdef __clang__(?=\r?\n// Clang provides efficient builtins)'
$patched=[regex]::Replace($header,$pattern,'#if defined(__clang__) && !defined(__HIP__)')
$extra=@()
if($patched -ne $header){
    Set-Content -LiteralPath (Join-Path $compat 'cmath') -Value $patched -Encoding UTF8
    $extra=@("-I$compat")
}
& hipcc '-std=c++17' '-O3' '--offload-arch=gfx1030' '-DSTAGE19_NO_WMMA=1' @extra stage19_native.hip '-o' outputs/stage19_native_rdna2/stage19_native_rdna2.exe
if($LASTEXITCODE -ne 0){throw 'gfx1030 native build failed'}
