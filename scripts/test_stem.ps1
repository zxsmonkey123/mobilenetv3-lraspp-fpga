param(
    [ValidatePattern('^[A-Za-z][A-Za-z0-9_]+$')][string]$BuildId='pipelined_stem',
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Run,
    [Parameter(Mandatory)][string]$Inputs,
    [Parameter(Mandatory)][string]$Reference,
    [string]$Port='COM5',
    [string]$Python='python',
    [string]$ModelPython=$Python,
    [Parameter(Mandatory)][string]$Firmware,
    [Parameter(Mandatory)][string]$CandidatePackage,
    [string]$Xsct='D:/Xilinx/SDK/2018.3/bin/xsct.bat'
)
$ErrorActionPreference='Stop'
$Inputs=(Resolve-Path -LiteralPath $Inputs).Path
$Reference=(Resolve-Path -LiteralPath $Reference).Path
$CandidatePackage=(Resolve-Path -LiteralPath $CandidatePackage).Path
$Firmware=(Resolve-Path -LiteralPath $Firmware).Path
$Xsct=(Resolve-Path -LiteralPath $Xsct).Path
. "$PSScriptRoot/native_log.ps1"
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    & $Python -B tools/package_release.py check-build $BuildId
    if ($LASTEXITCODE) { throw 'Build and stem C/RTL provenance validation failed' }
    $evidence="runs/$Run"
    if (Test-Path -LiteralPath $evidence) { throw "Existing run: $evidence" }
    New-Item -ItemType Directory -Path $evidence | Out-Null
    $build="fpga/build/$BuildId"
    $package="$evidence/candidate"
    & $Python -B tools/run_board.py --package $CandidatePackage --verify-package
    if ($LASTEXITCODE) { throw "Package validation failed: $CandidatePackage" }
    $rgbHash=(Get-FileHash -LiteralPath "$Inputs/sample_rgb.bin" -Algorithm SHA256).Hash.ToLowerInvariant()
    $model=Get-Content -LiteralPath "$CandidatePackage/model/graph.json" -Raw | ConvertFrom-Json
    $receipt=Get-Content -LiteralPath "$Reference/int8_metrics.json" -Raw | ConvertFrom-Json
    if ($receipt.rgb_sha256 -cne $rgbHash -or $receipt.weights_sha256 -cne $model.weights_sha256 -or
        $receipt.program_sha256 -cne $model.program_sha256) {
        throw "Reference $Reference does not match $CandidatePackage and $Inputs"
    }
    Copy-Item -Recurse -LiteralPath $CandidatePackage -Destination $package
    foreach ($name in @('system.bit','system.hdf','ps7_init.tcl','acceptance.txt','signoff_pass.txt')) {
        Copy-Item -LiteralPath "$build/$name" -Destination "$package/$name"
    }
    Copy-Item -LiteralPath $Firmware -Destination "$package/mobilenet.elf"
    $manifest=Get-Content -LiteralPath "$package/manifest.json" -Raw | ConvertFrom-Json
    $checksums=foreach ($entry in ($manifest.sha256.PSObject.Properties | Sort-Object Name -CaseSensitive)) {
        $entry.Value=(Get-FileHash -LiteralPath "$package/$($entry.Name)" -Algorithm SHA256).Hash.ToLowerInvariant()
        "$($entry.Value)  $($entry.Name)"
    }
    $manifest | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath "$package/manifest.json" -Encoding ascii
    $checksums += "$((Get-FileHash -LiteralPath "$package/manifest.json" -Algorithm SHA256).Hash.ToLowerInvariant())  manifest.json"
    $checksums | Set-Content -LiteralPath "$package/SHA256SUMS.txt" -Encoding ascii

    function Invoke-BoardRun($Tag,$PackagePath,$Mode,[string[]]$Flags=@()) {
        $argsForRun=@('-B','tools/run_board.py','--package',$PackagePath,'--port',$Port,
                      '--xsct',$Xsct,'--mode',$Mode,'--out',"$evidence/$Tag") + $Flags
        Invoke-LoggedNative $Python $argsForRun "$evidence/$Tag.log"
    }

    $fixed=@('--baseline',$Inputs,'--reference',$Reference)
    Invoke-BoardRun 'candidate_smoke' $package 'smoke'
    Invoke-BoardRun 'fixed100_01' $package 'batch' $fixed
    Invoke-BoardRun 'fixed100_02' $package 'batch' $fixed
    Invoke-BoardRun 'candidate_long' $package 'long' $fixed
    Invoke-LoggedNative $ModelPython @('-B','tools/make_reload_test.py','--package',$package,
        '--baseline',"$package/smoke_test",'--out',"$evidence/perturbed") "$evidence/perturbed.log"
    Invoke-BoardRun 'resident_smoke' $package 'smoke'
    Invoke-BoardRun 'reload_perturbed' "$evidence/perturbed/package" 'smoke' @('--reload-model','--baseline',"$package/smoke_test",'--reference',"$evidence/perturbed/reference")
    Invoke-BoardRun 'reload_frozen' $package 'smoke' @('--reload-model')
    & $Python -B tools/package_release.py check-board $package $evidence $evidence
    if ($LASTEXITCODE) { throw 'Pipelined stem release gate failed' }
    Copy-Item -LiteralPath "$build/build_provenance.json","$build/cosim_inputs.json" -Destination $evidence
    'RELEASE PASS' | Set-Content -LiteralPath "$evidence/release_pass.txt" -Encoding ascii
} finally { Pop-Location }
