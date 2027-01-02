param([Parameter(Mandatory=$true)][string]$Venv,[string]$ExpectedVersion='10.4.0a20270101')
$ErrorActionPreference='Stop';Set-Location $PSScriptRoot
$py=(Resolve-Path -LiteralPath $Venv).Path;$sp=Join-Path $py 'Lib\site-packages';$core=Join-Path $sp '_rocm_sdk_core\bin';$devel=Join-Path $sp '_rocm_sdk_devel'
$env:VIRTUAL_ENV=$py;$env:PATH="$py\Scripts;$core;$devel\bin;$devel\lib\llvm\bin;"+$env:PATH;$env:ROCM_SDK_TARGET_FAMILY='gfx1030'
foreach($pkg in @('rocm','rocm-sdk-core','rocm-sdk-devel','rocm-sdk-device-gfx1030','rocm-sdk-libraries')){$ver=& "$py\Scripts\python.exe" -c "import importlib.metadata as m; print(m.version('$pkg'))";if($LASTEXITCODE -or $ver -ne $ExpectedVersion){throw "SDK skew $pkg $ver"}}
$dir=(New-Item -ItemType Directory -Force outputs/stage33_hip104).FullName
$compat=(New-Item -ItemType Directory -Force outputs/rdna2-msvc-compat104).FullName
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe';$vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath;$toolset=Get-ChildItem (Join-Path $vs 'VC/Tools/MSVC') -Directory|Sort-Object Name -Descending|Select-Object -First 1;$header=Get-Content -LiteralPath (Join-Path $toolset.FullName 'include/cmath') -Raw;$patched=[regex]::Replace($header,'(?m)^#ifdef __clang__(?=\r?\n// Clang provides efficient builtins)','#if defined(__clang__) && !defined(__HIP__)');$extra=@();if($header -ne $patched){Set-Content -LiteralPath (Join-Path $compat 'cmath') -Value $patched -Encoding UTF8;$extra=@("-I$compat")}
& "$py\Scripts\hipcc.exe" '--version'; if($LASTEXITCODE){throw 'hipcc version failed'}
& "$py\Scripts\hipcc.exe" '-std=c++17' '-O3' '--offload-arch=gfx1030' '-DSTAGE19_NO_WMMA=1' '-DSTAGE33_REQUIRE_APP_LOCAL=1' @extra vulkan21/stage21_hip_compare.hip '-o' "$dir\stage33_hip_compare.exe";if($LASTEXITCODE){throw 'gfx1030 10.4 compile failed'}
$src=Join-Path $core 'amdhip64_7.dll';$dst=Join-Path $dir 'amdhip64_7.dll';if(!(Test-Path -LiteralPath $dst)){New-Item -ItemType HardLink -Path $dst -Target $src|Out-Null};if((Get-FileHash -LiteralPath $src).Hash -ne (Get-FileHash -LiteralPath $dst).Hash){throw 'Runtime mismatch'}
Get-FileHash -LiteralPath "$dir\stage33_hip_compare.exe",$dst -Algorithm SHA256
