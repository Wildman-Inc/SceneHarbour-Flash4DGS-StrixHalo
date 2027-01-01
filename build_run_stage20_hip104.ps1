param(
    [Parameter(Mandatory=$true)][string]$Data,
    [Parameter(Mandatory=$true)][string]$Python313,
    [int]$Passes=4
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$py=(Resolve-Path -LiteralPath $Python313).Path
$sp=Join-Path $py 'Lib\site-packages'
$ver=& "$py\python.exe" -c "import importlib.metadata as m; print(m.version('rocm'))"
if ($LASTEXITCODE -or $ver -notlike '10.4.*') { throw "Expected isolated ROCm 10.4, got $ver" }
$dir=(New-Item -ItemType Directory -Force outputs/stage20_hip104).FullName
$compiler=Join-Path $py 'Scripts\hipcc.exe'
$core=Join-Path $sp '_rocm_sdk_core\bin'
$devel=Join-Path $sp '_rocm_sdk_devel'
$env:PATH="$py\Scripts;$py;$core;$devel\bin;$devel\lib\llvm\bin;"+$env:PATH
& $compiler --version
& $compiler '-std=c++17' '-O3' '--offload-arch=gfx1151' stage19_native.hip '-o' "$dir\stage19_native104.exe"
if ($LASTEXITCODE) { throw 'HIP compiler failed' }
# Windows resolves System32 before PATH. Use app-local hardlinks to exactly the
# selected distribution; same-volume link avoids duplicating large DLLs.
Get-ChildItem $core -Filter '*.dll' | ForEach-Object {
    $dst=Join-Path $dir $_.Name
    if (Test-Path -LiteralPath $dst) {
        if ((Get-FileHash -LiteralPath $dst).Hash -ne (Get-FileHash -LiteralPath $_.FullName).Hash) { throw "Unexpected existing DLL: $dst" }
    } else {
        New-Item -ItemType HardLink -Path $dst -Target $_.FullName | Out-Null
    }
}
$exe=Join-Path $dir 'stage19_native104.exe'
$report=Join-Path $dir 'hip104_full.json'
$log=Join-Path $dir 'hip104_stdout.log'
$err=Join-Path $dir 'hip104_stderr.log'
$Data=(Resolve-Path -LiteralPath $Data).Path
$p=Start-Process -FilePath $exe -ArgumentList @((('"{0}"' -f $Data)),(('"{0}"' -f $report)),'--passes',$Passes) -RedirectStandardOutput $log -RedirectStandardError $err -WindowStyle Hidden -PassThru
try {
    $mod=$null
    for ($i=0;$i -lt 50 -and -not $mod;$i++) {
        Start-Sleep -Milliseconds 100
        if ($p.HasExited) { break }
        $mod=(Get-Process -Id $p.Id -ErrorAction Stop).Modules | Where-Object ModuleName -eq 'amdhip64_7.dll' | Select-Object -First 1
    }
    if (-not $mod -or $mod.FileName -ne (Join-Path $dir 'amdhip64_7.dll')) { throw 'Incorrect loaded HIP runtime' }
    @{ package=$ver; loaded_runtime=$mod.FileVersionInfo.FileVersion; local_app_runtime=$true } | ConvertTo-Json | Set-Content -Encoding ascii "$dir\runtime.json"
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw "HIP benchmark failed: $($p.ExitCode)" }
} catch {
    # Terminate only the benchmark just started by this script.
    if (-not $p.HasExited) { Stop-Process -Id $p.Id }
    throw
}
Get-Content $report
