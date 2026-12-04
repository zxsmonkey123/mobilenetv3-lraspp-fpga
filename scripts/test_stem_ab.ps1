param(
    [ValidatePattern('^[A-Za-z][A-Za-z0-9_]+$')][string]$BuildId='pipelined_stem',
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Run,
    [Parameter(Mandatory)][string]$Baseline,
    [Parameter(Mandatory)][string]$Reference,
    [string]$Port='COM5',
    [string]$Python='python',
    [string]$ModelPython=$Python,
    [string]$Firmware='',
    [string]$CandidatePackage='',
    [string]$BaselineReference=''
)
$ErrorActionPreference='Stop'
$Baseline=(Resolve-Path -LiteralPath $Baseline).Path
$Reference=(Resolve-Path -LiteralPath $Reference).Path
if (!$BaselineReference) { $BaselineReference=$Reference }
$BaselineReference=(Resolve-Path -LiteralPath $BaselineReference).Path
if ($CandidatePackage) { $CandidatePackage=(Resolve-Path -LiteralPath $CandidatePackage).Path }
if ($Firmware) { $Firmware=(Resolve-Path -LiteralPath $Firmware).Path }
Push-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
try {
    & $Python -B tools/package_release.py check-build $BuildId
    if ($LASTEXITCODE) { throw 'Build and stem C/RTL provenance validation failed' }
    $evidence="runs/$Run"
    if (Test-Path -LiteralPath $evidence) { throw "Existing run: $evidence" }
    New-Item -ItemType Directory -Path $evidence | Out-Null
    $build="fpga/build/$BuildId"
    $rollback='release/mobilenetv3-ax7021b-baseline'
    $template='release/mobilenetv3-ax7021b'
    if ($CandidatePackage) { $template=$CandidatePackage }
    $package="$evidence/candidate"
    foreach ($path in @($rollback,$template)) {
        & $Python -B tools/run_board.py --package $path --verify-package
        if ($LASTEXITCODE) { throw "Package validation failed: $path" }
    }
    $rgbHash=(Get-FileHash -LiteralPath "$Baseline/sample_rgb.bin" -Algorithm SHA256).Hash.ToLowerInvariant()
    function Test-Reference($PackagePath,$ReferencePath) {
        $model=Get-Content -LiteralPath "$PackagePath/model/graph.json" -Raw | ConvertFrom-Json
        $receipt=Get-Content -LiteralPath "$ReferencePath/int8_metrics.json" -Raw | ConvertFrom-Json
        if ($receipt.rgb_sha256 -cne $rgbHash -or $receipt.weights_sha256 -cne $model.weights_sha256 -or
            ($receipt.program_sha256 -and $receipt.program_sha256 -cne $model.program_sha256)) {
            throw "Reference $ReferencePath does not match $PackagePath and $Baseline"
        }
    }
    Test-Reference $rollback $BaselineReference
    Test-Reference $template $Reference
    Copy-Item -Recurse -LiteralPath $template -Destination $package
    foreach ($name in @('system.bit','system.hdf','ps7_init.tcl','acceptance.txt','signoff_pass.txt')) {
        Copy-Item -LiteralPath "$build/$name" -Destination "$package/$name"
    }
    if ($Firmware) {
        Copy-Item -LiteralPath $Firmware -Destination "$package/mobilenet.elf"
        Write-Host "Using custom ARM firmware ELF: $Firmware"
    } else {
        Write-Host "Using signed template ARM firmware ELF from $template (pass -Firmware to test a newly built ELF)"
    }
    $manifest=Get-Content -LiteralPath "$package/manifest.json" -Raw | ConvertFrom-Json
    $checksums=foreach ($entry in ($manifest.sha256.PSObject.Properties | Sort-Object Name -CaseSensitive)) {
        $entry.Value=(Get-FileHash -LiteralPath "$package/$($entry.Name)" -Algorithm SHA256).Hash.ToLowerInvariant()
        "$($entry.Value)  $($entry.Name)"
    }
    $manifest | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath "$package/manifest.json" -Encoding ascii
    $checksums += "$((Get-FileHash -LiteralPath "$package/manifest.json" -Algorithm SHA256).Hash.ToLowerInvariant())  manifest.json"
    $checksums | Set-Content -LiteralPath "$package/SHA256SUMS.txt" -Encoding ascii

    function Invoke-BoardRun($Tag,$PackagePath,$Mode,[string[]]$Flags=@()) {
        & $Python -B tools/run_board.py --package $PackagePath --port $Port --mode $Mode --out "$evidence/$Tag" @Flags *> "$evidence/$Tag.log"
        if ($LASTEXITCODE) { throw "Board run $Tag failed. See $evidence/$Tag.log" }
    }
    $fixed=@('--baseline',$Baseline,'--reference',$Reference)
    $control=@('--baseline',$Baseline,'--reference',$BaselineReference)
    Invoke-BoardRun 'baseline_before' $rollback 'long' $control
    try {
        Invoke-BoardRun 'candidate_smoke' $package 'smoke'
        Invoke-BoardRun 'fixed100_01' $package 'batch' $fixed
        Invoke-BoardRun 'fixed100_02' $package 'batch' $fixed
        Invoke-BoardRun 'candidate_long' $package 'long' $fixed
        & $ModelPython -B tools/make_reload_test.py --package $package --baseline "$package/smoke_test" --out "$evidence/perturbed" *> "$evidence/perturbed.log"
        if ($LASTEXITCODE) { throw 'Failed to generate the perturbed model and C reference' }
        Invoke-BoardRun 'resident_smoke' $package 'smoke'
        Invoke-BoardRun 'reload_perturbed' "$evidence/perturbed/package" 'smoke' @('--reload-model','--baseline',"$package/smoke_test",'--reference',"$evidence/perturbed/reference")
        Invoke-BoardRun 'reload_frozen' $package 'smoke' @('--reload-model')
    } finally {
        Invoke-BoardRun 'baseline_after' $rollback 'long' $control
    }
    function Get-FrameWallMs($Tag) {
        $row=Get-Content -LiteralPath "$evidence/$Tag/performance.json" -Raw | ConvertFrom-Json
        return $row.wall_us / $row.completed_frames / 1000
    }
    $before=Get-FrameWallMs 'baseline_before'
    $after=Get-FrameWallMs 'baseline_after'
    $candidate=Get-FrameWallMs 'candidate_long'
    [ordered]@{
        baseline_before_ms=$before
        baseline_after_ms=$after
        candidate_ms=$candidate
        saving_ms_vs_before=$before-$candidate
        saving_ms_vs_after=$after-$candidate
    } | ConvertTo-Json | Set-Content -LiteralPath "$evidence/comparison.json" -Encoding ascii
    & $Python -B tools/package_release.py check-board $package $evidence $evidence
    if ($LASTEXITCODE) { throw 'Pipelined stem release gate failed' }
    Copy-Item -LiteralPath "$build/build_provenance.json","$build/cosim_inputs.json" -Destination $evidence
    'RELEASE PASS' | Set-Content -LiteralPath "$evidence/release_pass.txt" -Encoding ascii
} finally { Pop-Location }
