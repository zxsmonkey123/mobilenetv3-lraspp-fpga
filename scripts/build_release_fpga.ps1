param([Parameter(Mandatory)][ValidatePattern('^opt22_ab_[A-Za-z0-9]+$')][string]$BuildId,[string]$VivadoRoot='D:/Xilinx/Vivado/2018.3',[string]$Python='python')
$ErrorActionPreference='Stop'
$env:FPGA_VARIANT='post_fusedrom'
$env:MOBILENET_GATE32='1'
$previousBuild=$env:OPT22_BUILD
$env:OPT22_BUILD=$BuildId
$env:MOBILENET_CONV_PHASES='0'
$env:MOBILENET_CONV_DIAG='0'
$env:MOBILENET_CONV_EXPERIMENT='a3dense_packed'
$vivado=Join-Path $VivadoRoot 'bin/vivado.bat'
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    & $Python -B tools/opt22_release.py check-ip $BuildId
    if ($LASTEXITCODE) { throw 'HLS inputs differ from the selected opt22 build' }
    & $vivado -mode batch -nolog -nojournal -source scripts/build_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Vivado failed to produce the optimized opt22 checkpoint' }
    & $vivado -mode batch -nolog -nojournal -source scripts/route_opt21.tcl
    if ($LASTEXITCODE) { throw 'Opt22 implementation failed' }
    & $vivado -mode batch -nolog -nojournal -source scripts/revalidate_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Independent timing signoff failed' }
    & $Python -B tools/opt22_release.py record-build $BuildId
    if ($LASTEXITCODE) { throw 'Failed to record opt22 build provenance' }
} finally {
    $env:OPT22_BUILD=$previousBuild
    Pop-Location
}
