param([string]$VivadoRoot='D:/Xilinx/Vivado/2018.3',[string]$Python='python',[string]$Package)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
if (!$Package) { $Package=Join-Path $root 'release/mobilenetv3-ax7021b-v1.0' }
$env:MOBILENET_ROM_PACKAGE=(Resolve-Path -LiteralPath (Join-Path $Package 'model')).Path.Replace('\','/')
$env:FASTSCNN_VARIANT='post_fusedrom'
$env:OPT13_DENSE_PACKED='1'
$env:OPT13_HLS_ACTION='synth'
$env:MOBILENET_SPATIAL_MIXED_DSP='0'
$env:MOBILENET_SPATIAL_SPLIT_DSP='0'
$packageRoot=Split-Path $env:MOBILENET_ROM_PACKAGE -Parent
$env:STEM_RGB=Join-Path $packageRoot 'smoke_test/sample_rgb.bin'
$env:CONV_WEIGHTS=Join-Path $packageRoot 'model/weights.bin'
$env:CONV_TRACE=Join-Path $packageRoot 'smoke_test/fixed_trace.bin'
$hls=Join-Path $VivadoRoot 'bin/vivado_hls.bat'
$vivado=Join-Path $VivadoRoot 'bin/vivado.bat'
Push-Location -LiteralPath $root
try {
    New-Item -ItemType Directory -Force 'fpga/build','runs/hls' | Out-Null
    $projects=[ordered]@{build_post='hls_post'; build_gate32='hls_gate32'; build_spatial='hls_spatial64'; build_dense='hls_fusedrom_dense_packed'}
    if (Test-Path 'fpga/build/hls_fusedrom_dense_packed_rtap') { throw 'Use a fresh fpga/build directory' }
    foreach ($entry in $projects.GetEnumerator()) {
        $project=$entry.Value
        $log="$root/runs/hls/$project.log"
        & $hls -f "fpga/hls/$($entry.Key).tcl" *> $log
        $status=$LASTEXITCODE
        $ip="$root/fpga/build/$project/solution/impl/ip"
        $pack=Join-Path $ip 'run_ippack.tcl'
        if ($status -and (!(Test-Path -LiteralPath $pack) -or !(Select-String -Quiet -SimpleMatch 'bad lexical cast' -LiteralPath $log))) { throw "HLS failed. See $log" }
        if (!(Test-Path -LiteralPath $pack)) { throw "HLS did not export an IP. See $log" }
        if ($entry.Key -eq 'build_dense') {
            $wrapped="$root/fpga/build/hls_fusedrom_dense_packed_rtap/solution/impl"
            New-Item -ItemType Directory -Force $wrapped | Out-Null
            Copy-Item -Recurse -LiteralPath $ip -Destination $wrapped
            $ip=Join-Path $wrapped 'ip'
            & $Python -B scripts/retime_point_mul.py "$ip/hdl/verilog/point_mul.v"
            if ($LASTEXITCODE) { throw 'Point multiplier retiming failed' }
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
        if ($entry.Key -eq 'build_dense' -or !(Test-Path -LiteralPath "$ip/component.xml")) {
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
} finally { Pop-Location }


