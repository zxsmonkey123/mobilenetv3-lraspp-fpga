param([ValidatePattern('^[A-Za-z][A-Za-z0-9_]+$')][string]$BuildId='pipelined_stem',[string]$VivadoRoot='D:/Xilinx/Vivado/2018.3',[string]$Python='python')
$ErrorActionPreference='Stop'
$env:FPGA_VARIANT='post_fusedrom'
$previousBuild=$env:MOBILENET_RELEASE_BUILD
$env:MOBILENET_RELEASE_BUILD=$BuildId
$vivado=Join-Path $VivadoRoot 'bin/vivado.bat'
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    & $Python -B tools/package_release.py check-ip $BuildId
    if ($LASTEXITCODE) { throw 'HLS inputs differ from the selected release build' }
    & $vivado -mode batch -nolog -nojournal -source scripts/build_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Vivado failed to produce the optimized release checkpoint' }
    & $vivado -mode batch -nolog -nojournal -source scripts/route_release.tcl
    if ($LASTEXITCODE) { throw 'Release implementation failed' }
    & $vivado -mode batch -nolog -nojournal -source scripts/revalidate_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Independent timing signoff failed' }
    & $Python -B tools/package_release.py record-build $BuildId
    if ($LASTEXITCODE) { throw 'Failed to record release build provenance' }
} finally {
    $env:MOBILENET_RELEASE_BUILD=$previousBuild
    Pop-Location
}
