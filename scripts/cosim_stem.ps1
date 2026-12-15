param(
    [ValidatePattern('^[A-Za-z][A-Za-z0-9_]+$')][string]$BuildId='release_v22',
    [string]$VivadoRoot='D:/Xilinx/Vivado/2018.3',
    [string]$Python='python',
    [string]$Package='runs/vectors'
)
$ErrorActionPreference='Stop'
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    $build="fpga/build/$BuildId"
    $project="$($BuildId)_stem"
    & $Python -B tools/package_release.py check-ip $BuildId
    if ($LASTEXITCODE) { throw 'HLS provenance validation failed' }
    New-Item -ItemType Directory -Force -Path $build | Out-Null
    if ((Test-Path -LiteralPath "fpga/build/$project") -or (Test-Path -LiteralPath "$build/stem_cosim.log")) {
        throw "Existing stem test: $BuildId"
    }
    $sim="fpga/build/$project/solution/sim"
    & $Python -B scripts/stem_vectors.py $Package "$sim/vectors"
    if ($LASTEXITCODE) { throw 'Vector preparation failed' }
    Copy-Item -Recurse "fpga/build/hls_fastconv_$($BuildId)_rtap/solution/impl/ip/hdl/verilog" "$sim/verilog"
    Copy-Item fpga/sim/check.sv "$sim/verilog/"
    $log=(Resolve-Path $build).Path + '/stem_cosim.log'
    Push-Location "$sim/verilog"
    try {
        $files=(Get-ChildItem -File -Filter '*.v').Name
        & "$VivadoRoot/bin/xvlog.bat" @files "$VivadoRoot/data/verilog/src/glbl.v" *> ../compile.log
        if ($LASTEXITCODE) { throw 'Verilog compile failed' }
        & "$VivadoRoot/bin/xvlog.bat" -sv client.sv check.sv *> ../sv.log
        if ($LASTEXITCODE) { throw 'SystemVerilog compile failed' }
        & "$VivadoRoot/bin/xelab.bat" -L unisims_ver tb glbl -timescale 1ns/1ps -s mapped *> ../elab.log
        if ($LASTEXITCODE) { throw 'Elaboration failed' }
        & "$VivadoRoot/bin/xsim.bat" mapped -runall *> $log
        if ($LASTEXITCODE) { throw "Stem RTL failed. See $log" }
    } finally { Pop-Location }
    & $Python -B tools/package_release.py record-cosim $BuildId
    if ($LASTEXITCODE) { throw 'Stem C/RTL provenance validation failed' }
} finally { Pop-Location }
