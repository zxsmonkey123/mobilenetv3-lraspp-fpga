param([string]$VivadoRoot='D:/Xilinx/Vivado/2018.3')
$ErrorActionPreference='Stop'
$env:FPGA_VARIANT='post_fusedrom'
$env:MOBILENET_GATE64_BURST='1'
$env:MOBILENET_CONV_PHASES='0'
$env:MOBILENET_CONV_DIAG='0'
$env:MOBILENET_CONV_EXPERIMENT='a3dense_packed'
$vivado=Join-Path $VivadoRoot 'bin/vivado.bat'
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    & $vivado -mode batch -nolog -nojournal -source scripts/build_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Vivado did not produce a timing-clean build' }
    & $vivado -mode batch -nolog -nojournal -source scripts/revalidate_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Independent timing signoff failed' }
} finally { Pop-Location }
