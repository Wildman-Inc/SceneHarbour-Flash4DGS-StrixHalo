param([Parameter(Mandatory=$true)][string]$PythonRoot)
$ErrorActionPreference='Stop'; Set-Location $PSScriptRoot
$py=(Resolve-Path -LiteralPath $PythonRoot).Path;$sp=Join-Path $py 'Lib\site-packages';$core=Join-Path $sp '_rocm_sdk_core\bin';$devel=Join-Path $sp '_rocm_sdk_devel'
$ver=& "$py\python.exe" -c "import importlib.metadata as m; print(m.version('rocm'))";if($LASTEXITCODE -or $ver -notlike '10.*'){throw "ROCm10 required: $ver"}
$env:PATH="$py\Scripts;$py;$core;$devel\bin;$devel\lib\llvm\bin;"+$env:PATH
$dir=(New-Item -ItemType Directory -Force outputs/stage32_hip).FullName
$compat=(New-Item -ItemType Directory -Force outputs/rdna2-msvc-compat).FullName
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$toolset=Get-ChildItem (Join-Path $vs 'VC/Tools/MSVC') -Directory | Sort-Object Name -Descending | Select-Object -First 1
$header=Get-Content -LiteralPath (Join-Path $toolset.FullName 'include/cmath') -Raw
$pattern='(?m)^#ifdef __clang__(?=\r?\n// Clang provides efficient builtins)'
$patched=[regex]::Replace($header,$pattern,'#if defined(__clang__) && !defined(__HIP__)');$extra=@()
if($patched -ne $header){Set-Content -LiteralPath (Join-Path $compat 'cmath') -Value $patched -Encoding UTF8;$extra=@("-I$compat")}
& "$py\Scripts\hipcc.exe" '-std=c++17' '-O3' '--offload-arch=gfx1030' '-DSTAGE19_NO_WMMA=1' @extra vulkan21/stage21_hip_compare.hip '-o' "$dir\stage32_hip_compare.exe"
if($LASTEXITCODE){throw 'gfx1030 native compare compile failed'}
# Explicit app-local runtime isolation; cross-volume hard-link is impossible.
$src=Join-Path $core 'amdhip64_7.dll';$dst=Join-Path $dir 'amdhip64_7.dll'
if(!(Test-Path -LiteralPath $dst)){Copy-Item -LiteralPath $src -Destination $dst}
if((Get-FileHash -LiteralPath $src).Hash -ne (Get-FileHash -LiteralPath $dst).Hash){throw 'Runtime DLL identity mismatch'}
Get-FileHash -LiteralPath "$dir\stage32_hip_compare.exe",$dst -Algorithm SHA256
