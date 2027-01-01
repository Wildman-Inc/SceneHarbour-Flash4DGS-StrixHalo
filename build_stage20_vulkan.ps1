param([string]$SdkPath = '', [string]$Generator = 'Visual Studio 17 2022')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not $SdkPath) {
    $SdkPath = (Get-ChildItem 'C:\VulkanSDK' -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName 'Bin\glslangValidator.exe') } |
        Sort-Object { [version]$_.Name } -Descending |
        Select-Object -First 1).FullName
}
if (-not $SdkPath) { throw 'Install the LunarG Vulkan SDK or specify -SdkPath.' }
$glslang = Join-Path $SdkPath 'Bin\glslangValidator.exe'
$val = Join-Path $SdkPath 'Bin\spirv-val.exe'
$shaderDir = (New-Item -ItemType Directory -Force outputs/stage20_shaders).FullName
foreach ($shards in @(1,4,8)) {
    $suffix = if ($shards -eq 1) { '' } else { "_s$shards" }
    $cap = if ($shards -eq 1) { 4096 } else { 2048 }
    foreach ($shader in @('project','project_cached','sort','compose')) {
        $dst = Join-Path $shaderDir "$shader$suffix.spv"
        & $glslang -V --target-env vulkan1.2 -Os "-DSHARDS=$shards" "-DTILE_CAP=$cap" -o $dst "vulkan/$shader.comp"
        if ($LASTEXITCODE) { throw "Shader compile failed: $shader$suffix" }
        & $val --target-env vulkan1.2 $dst
        if ($LASTEXITCODE) { throw "SPIR-V validation failed: $shader$suffix" }
    }
}
& cmake -S vulkan -B outputs/stage20_vkbuild -G $Generator -A x64 "-DVulkan_INCLUDE_DIR=$SdkPath/Include" "-DVulkan_LIBRARY=$SdkPath/Lib/vulkan-1.lib"
if ($LASTEXITCODE) { throw 'CMake configure failed' }
& cmake --build outputs/stage20_vkbuild --config Release
if ($LASTEXITCODE) { throw 'C++ Vulkan build failed' }
