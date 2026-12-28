# Standalone Windows gfx1151 executable (existing ROCm SDK, no Python runtime).
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force outputs/stage19_native | Out-Null
& hipcc '-std=c++17' '-O3' '--offload-arch=gfx1151' stage19_native.hip '-o' outputs/stage19_native/stage19_native.exe
if($LASTEXITCODE -ne 0){throw 'native build failed'}
& hipcc '-std=c++17' '-O3' '--offload-arch=gfx1151' '--offload-device-only' '-S' stage19_native.hip '-o' outputs/stage19_native/native_wmma.s
if($LASTEXITCODE -ne 0){throw 'ISA build failed'}
Select-String -Path outputs/stage19_native/native_wmma.s -Pattern 'v_wmma_f32_16x16x16_f16'
