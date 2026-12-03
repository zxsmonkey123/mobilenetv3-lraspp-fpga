param([string]$VivadoRoot='D:/Xilinx/Vivado/2018.3')
$ErrorActionPreference='Stop'
$env:FPGA_VARIANT='post_fusedrom'
$env:MOBILENET_EXTRA_LINE_FUSION='1'
$env:MOBILENET_CONV_PHASES='0'
$env:MOBILENET_CONV_DIAG='0'
$env:MOBILENET_CONV_EXPERIMENT='a3dense_packed'
$vivado=Join-Path $VivadoRoot 'bin/vivado.bat'
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    & $vivado -mode batch -nolog -nojournal -source scripts/build_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Vivado failed to produce the optimized v1.7 checkpoint' }
    & $vivado -mode batch -nolog -nojournal -source scripts/route_fused.tcl
    if ($LASTEXITCODE) { throw 'v1.7 implementation failed' }
    & $vivado -mode batch -nolog -nojournal -source scripts/revalidate_fpga.tcl -tclargs 125
    if ($LASTEXITCODE) { throw 'Independent timing signoff failed' }
} finally { Pop-Location }
