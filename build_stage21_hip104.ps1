param([Parameter(Mandatory=$true)][string]$Python313)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$py=(Resolve-Path -LiteralPath $Python313).Path;$sp=Join-Path $py 'Lib\site-packages'
$ver=& "$py\python.exe" -c "import importlib.metadata as m; print(m.version('rocm'))"
if($LASTEXITCODE -or $ver -notlike '10.4.*'){throw "ROCm 10.4 required, got $ver"}
$dir=(New-Item -ItemType Directory -Force outputs/stage21_hip104).FullName
$core=Join-Path $sp '_rocm_sdk_core\bin';$devel=Join-Path $sp '_rocm_sdk_devel'
$env:PATH="$py\Scripts;$py;$core;$devel\bin;$devel\lib\llvm\bin;"+$env:PATH
& "$py\Scripts\hipcc.exe" --version
& "$py\Scripts\hipcc.exe" '-std=c++17' '-O3' '--offload-arch=gfx1151' vulkan21/stage21_hip_compare.hip '-o' "$dir\stage21_hip_compare.exe"
if($LASTEXITCODE){throw 'ROCm 10.4 comparison build failed'}
Get-ChildItem $core -Filter '*.dll' | ForEach-Object {$dst=Join-Path $dir $_.Name;if(Test-Path -LiteralPath $dst){if((Get-FileHash -LiteralPath $dst).Hash -ne (Get-FileHash -LiteralPath $_.FullName).Hash){throw "Wrong DLL $dst"}}else{New-Item -ItemType HardLink -Path $dst -Target $_.FullName|Out-Null}}
