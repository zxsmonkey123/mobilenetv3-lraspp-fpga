param(
    [ValidatePattern('^v18_[A-Za-z0-9_]+$')][string]$BuildId='v18_pipelined_stem',
    [string]$VivadoRoot='D:/Xilinx/Vivado/2018.3',
    [string]$Python='python'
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
    $package=(Resolve-Path -LiteralPath 'release/mobilenetv3-ax7021b-v1.8').Path
    $env:MOBILENET_FROZEN_WEIGHTS=Join-Path $package 'model/weights.bin'
    $env:MOBILENET_FROZEN_TRACE=Join-Path $package 'smoke_test/fixed_trace.bin'
    $env:MOBILENET_VECTOR_PACKAGE=Join-Path $package 'model'
    $env:MOBILENET_VECTOR_REFERENCE=Join-Path $package 'smoke_test'
    $env:MOBILENET_VECTOR_RGB=Join-Path $package 'smoke_test/sample_rgb.bin'
    $env:MOBILENET_HLS_ACTION='cosim_stem_retimed'
    $env:MOBILENET_HLS_PROJECT=$project
    $env:PYTHON=$Python
    & (Join-Path $VivadoRoot 'bin/vivado_hls.bat') -f fpga/hls/build_dense.tcl *> "$build/stem_cosim.log"
    if ($LASTEXITCODE) { throw "Stem C/RTL failed. See $build/stem_cosim.log" }
    & $Python -B tools/package_release.py record-cosim $BuildId
    if ($LASTEXITCODE) { throw 'Stem C/RTL provenance validation failed' }
} finally { Pop-Location }
