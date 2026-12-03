param([ValidatePattern('^v18_[A-Za-z0-9_]+$')][string]$BuildId='v18_pipelined_stem',[string]$VivadoRoot='D:/Xilinx/Vivado/2018.3',[string]$Python='python')
$ErrorActionPreference='Stop'
$env:FPGA_VARIANT='post_fusedrom'
$previousBuild=$env:MOBILENET_RELEASE_BUILD
$env:MOBILENET_RELEASE_BUILD=$BuildId
$vivado=Join-Path $VivadoRoot 'bin/vivado.bat'
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    & $Python -B tools/package_release.py check-ip $BuildId
    if ($LASTEXITCODE) { throw 'HLS inputs differ from the selected v1.8 build' }
    & $vivado -mode batch -nolog -nojournal -source scripts/build_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Vivado failed to produce the optimized v1.8 checkpoint' }
    & $vivado -mode batch -nolog -nojournal -source scripts/route_v18.tcl
    if ($LASTEXITCODE) { throw 'v1.8 implementation failed' }
    & $vivado -mode batch -nolog -nojournal -source scripts/revalidate_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Independent timing signoff failed' }
    & $Python -B tools/package_release.py record-build $BuildId
    if ($LASTEXITCODE) { throw 'Failed to record v1.8 build provenance' }
} finally {
    $env:MOBILENET_RELEASE_BUILD=$previousBuild
    Pop-Location
}
