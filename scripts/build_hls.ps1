param([ValidatePattern('^[A-Za-z][A-Za-z0-9_]+$')][string]$BuildId='release_v22',[string]$VivadoRoot='D:/Xilinx/Vivado/2018.3',[string]$Python='python',[string]$Package,[switch]$GateOnly,[switch]$FastconvOnly)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
if (!$Package) { $Package=Join-Path $root 'release/mobilenetv3-ax7021b' }
$packageRoot=(Resolve-Path -LiteralPath $Package).Path
$env:FPGA_VARIANT='post_fusedrom'
$env:MOBILENET_HLS_ACTION='synth'
$denseProject = "hls_fastconv_$BuildId"
$wrappedProject = $denseProject + '_rtap'
$env:MOBILENET_HLS_PROJECT=$denseProject
$env:MOBILENET_GATE_LANES='8'
$env:MOBILENET_GATE_POOL_SERIAL='1'
$env:MOBILENET_GATE_BURST='1'
$env:PYTHON=$Python
$env:MOBILENET_FROZEN_WEIGHTS=Join-Path $packageRoot 'model/weights.bin'
$env:MOBILENET_FROZEN_TRACE=Join-Path $packageRoot 'smoke_test/fixed_trace.bin'
foreach ($inputFile in @($env:MOBILENET_FROZEN_WEIGHTS, $env:MOBILENET_FROZEN_TRACE)) {
    if (!(Test-Path -LiteralPath $inputFile -PathType Leaf)) { throw "Missing HLS vector: $inputFile" }
}
$hls=Join-Path $VivadoRoot 'bin/vivado_hls.bat'
$vivado=Join-Path $VivadoRoot 'bin/vivado.bat'
Push-Location -LiteralPath $root
try {
    New-Item -ItemType Directory -Force 'fpga/build','runs/hls' | Out-Null
    if ($GateOnly -and $FastconvOnly) { throw 'Choose at most one of -GateOnly and -FastconvOnly' }
    if ($GateOnly) {
        $projects=[ordered]@{build_gate='hls_gate64_8qb_05'}
    } elseif ($FastconvOnly) {
        $projects=[ordered]@{build_dense=$denseProject}
    } else {
        $projects=[ordered]@{build_post='hls_post'; build_gate='hls_gate64_8qb_05'; build_spatial='hls_spatial64'; build_dense=$denseProject}
    }
    if ($projects.Contains('build_dense') -and (Test-Path -LiteralPath "fpga/build/$wrappedProject")) {
        throw "Existing fastconv IP: fpga/build/$wrappedProject"
    }
    foreach ($entry in $projects.GetEnumerator()) {
        $project=$entry.Value
        if (Test-Path -LiteralPath "fpga/build/$project") { throw "Existing HLS project: $project" }
        $log="$root/runs/hls/$project.log"
        & $hls -f "fpga/hls/$($entry.Key).tcl" *> $log
        $status=$LASTEXITCODE
        $ip="$root/fpga/build/$project/solution/impl/ip"
        $pack=Join-Path $ip 'run_ippack.tcl'
        if ($status -and (!(Test-Path -LiteralPath $pack) -or !(Select-String -Quiet -SimpleMatch 'bad lexical cast' -LiteralPath $log))) { throw "HLS failed. See $log" }
        if (!(Test-Path -LiteralPath $pack)) { throw "HLS did not export an IP. See $log" }
        if ($entry.Key -eq 'build_dense') {
            $wrapped="$root/fpga/build/$wrappedProject/solution/impl"
            New-Item -ItemType Directory -Force $wrapped | Out-Null
            Copy-Item -Recurse -LiteralPath $ip -Destination $wrapped
            $ip=Join-Path $wrapped 'ip'
            if (!(Test-Path "$ip/hdl/verilog/twin_mul.v")) {throw "Missing paired multiplier"}
            foreach ($unit in "twin_mul","dw_pair_mul") {
                if (!(Test-Path "$ip/hdl/verilog/$unit.v")) {throw "Missing $unit"}
                Copy-Item "fpga/rtl/$unit.v" "$ip/hdl/verilog/$unit.v" -Force
            }
            & $Python -B scripts/add_dw_read_counter.py $ip
            if ($LASTEXITCODE) { throw 'AXI counter installation failed' }
            & $Python -B scripts/install_pool_tap.py $ip
            if ($LASTEXITCODE) { throw 'Pool tap installation failed' }
            & $Python -B scripts/add_layer_counters.py $ip
            if ($LASTEXITCODE) { throw 'Layer counter installation failed' }
            $pattern='^\s*#define\s+XFASTCONV_CONTROL_'
            $header="$ip/drivers/fastconv_v1_0/src/xfastconv_hw.h"
            $expected=(Select-String -LiteralPath 'board/xfastconv_hw.h' -Pattern $pattern).Line -join [Environment]::NewLine
            $actual=(Select-String -LiteralPath $header -Pattern $pattern).Line -join [Environment]::NewLine
            if (!$expected -or $actual -cne $expected) { throw 'fastconv register interface differs from firmware' }
        }
        if ($entry.Key -eq 'build_gate') {
            $pattern='^\s*#define\s+XCHANNELGATE_CONTROL_'
            $header="$ip/drivers/channelgate_v1_0/src/xchannelgate_hw.h"
            $expected=(Select-String -LiteralPath 'board/xchannelgate_hw.h' -Pattern $pattern).Line -join [Environment]::NewLine
            $actual=(Select-String -LiteralPath $header -Pattern $pattern).Line -join [Environment]::NewLine
            if (!$expected -or $actual -cne $expected) { throw 'channelgate register interface differs from firmware' }
            if (!(Select-String -Quiet -LiteralPath "$ip/hdl/verilog/channelgate.v" -Pattern 'C_M_AXI_GMEM_DATA_WIDTH\s*=\s*64;')) {
                throw 'channelgate AXI master is not 64 bits wide'
            }
        }
        & $Python -B scripts/apply_rtl.py $entry.Key $ip
        if ($LASTEXITCODE) { throw "RTL update failed for $project" }
        if (Test-Path -LiteralPath "$ip/run_ippack.tcl") {
            Push-Location -LiteralPath $ip
            try {
                $tcl=Get-Content -Raw -LiteralPath run_ippack.tcl
                $revision=[regex]::Match($tcl,'(?m)^set Revision\s+"(\d+)"')
                if ($revision.Success -and [int64]$revision.Groups[1].Value -gt [int]::MaxValue) {
                    $tcl -replace '(?m)^set Revision\s+"\d+"','set Revision "1"' | Set-Content -LiteralPath run_ippack.tcl -Encoding ascii
                }
                & $vivado -notrace -mode batch -source run_ippack.tcl *> "$root/runs/hls/$($project)_pack.log"
                if ($LASTEXITCODE -or !(Test-Path -LiteralPath component.xml)) { throw "IP pack failed for $project" }
            } finally { Pop-Location }
        }
    }
    if ($projects.Contains('build_dense')) {
        & $Python -B tools/package_release.py record-ip $BuildId
        if ($LASTEXITCODE) { throw 'Failed to record HLS provenance' }
    }
} finally { Pop-Location }
