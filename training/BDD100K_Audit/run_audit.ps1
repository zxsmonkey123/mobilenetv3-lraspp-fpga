#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$AutoDLHost,
    [ValidateRange(1,65535)][int]$SSHPort = 22,
    [string]$SSHUser = 'root',
    [string]$RemoteProject = '/root/autodl-tmp',
    [string]$RemoteWorkDir,
    [string]$RemotePython = '/root/miniconda3/envs/vltseg/bin/python',
    [string]$Images10K,
    [string]$Images100K,
    [string]$SegMaps,
    [string]$LocalOutput,
    [ValidateRange(1,128)][int]$Workers,
    [ValidateRange(0,63)][int]$PHashThreshold,
    [ValidateRange(1,1000)][int]$SmokeSamples,
    [switch]$V2,
    [switch]$NoCache
)
$ErrorActionPreference = 'Stop'
if (!$LocalOutput) { $LocalOutput = Join-Path -Path $PSScriptRoot -ChildPath 'results' }
$ssh = (Get-Command ssh.exe -CommandType Application).Source
$scp = (Get-Command scp.exe -CommandType Application).Source
if (!$AutoDLHost) { $AutoDLHost = Read-Host 'AutoDL SSH host' }
if ($AutoDLHost -notmatch '^[a-zA-Z0-9][a-zA-Z0-9.-]*$' -or
    $SSHUser -notmatch '^[a-zA-Z_][a-zA-Z0-9_.-]*$') { throw 'Invalid SSH host or user.' }
if (!$RemoteWorkDir) { $RemoteWorkDir = $RemoteProject.TrimEnd('/') + '/bdd100k_audit' }
if ($RemoteWorkDir -notmatch '^/[a-zA-Z0-9_./-]+$' -or $RemoteWorkDir -match '(^|/)\.\.(/|$)') {
    throw 'RemoteWorkDir must be an absolute Linux path with letters, numbers, slash, dot, underscore or dash.'
}
$destination = "$SSHUser@$AutoDLHost"
$id = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,8)
$remoteRun = $RemoteWorkDir.TrimEnd('/') + '/' + $id
$localRun = Join-Path $LocalOutput $id
$logRoot = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Force -Path $logRoot,$localRun | Out-Null
$localRun = (Resolve-Path -LiteralPath $localRun).Path
$log = Join-Path $logRoot "$id.log"
$cfg = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'audit_config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($Images10K) { $cfg.images10k = $Images10K }
if ($Images100K) { $cfg.images100k = $Images100K }
if ($SegMaps) { $cfg.seg_maps = $SegMaps }
if ($PSBoundParameters.ContainsKey('Workers')) { $cfg.workers = $Workers }
if ($PSBoundParameters.ContainsKey('PHashThreshold')) { $cfg.phash_threshold = $PHashThreshold }
if ($SmokeSamples) { $cfg | Add-Member -NotePropertyName smoke_samples -NotePropertyValue $SmokeSamples -Force }
if ($NoCache) { $cfg.cache = $false }
if ($cfg.output -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]*$') { throw 'Config output must be a simple directory name.' }
$cfg | Add-Member -NotePropertyName cache_file -NotePropertyValue ($RemoteWorkDir.TrimEnd('/') + '/phash-cache-v1.json') -Force
$program = 'audit_bdd100k_100k.py'
$sourceFiles = @(Join-Path $PSScriptRoot $program)
if ($V2) {
    if ($SmokeSamples) { throw 'V2 requires a full audit.' }
    $program = 'audit_bdd100k_full.py'
    $sourceFiles += Join-Path $PSScriptRoot $program
    $cfg.output = 'data_audit_v2'
}
$stagedConfig = Join-Path $localRun 'audit_config.json'
$cfg | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $stagedConfig -Encoding UTF8

function Quote-Linux([string]$Value) {
    return "'" + $Value.Replace("'", ("'" + [char]34 + "'" + [char]34 + "'")) + "'"
}
function Run-Step([string]$Name, [string]$Program, [string[]]$Arguments) {
    Write-Host "[$Name]"
    Add-Content -LiteralPath $log -Value "[$Name]" -Encoding UTF8
    $ErrorActionPreference = 'Continue'
    & $Program @Arguments 2>&1 | ForEach-Object {
        $line = $_.ToString()
        Write-Host $line
        Add-Content -LiteralPath $log -Value $line -Encoding UTF8
    }
    $status = $LASTEXITCODE
    if ($status -ne 0) { throw "$Name failed (exit $status). Log: $log" }
}
function Run-Remote([string]$Name, [string]$Command) {
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Command))
    Run-Step $Name $ssh @('-p',"$SSHPort",$destination,"echo $encoded | base64 -d | bash")
}
$py = Quote-Linux $RemotePython
$run = Quote-Linux $remoteRun
Run-Remote 'Check remote Python and create run directory' (
    'set -e; ' + $py + ' -c ' + (Quote-Linux 'import sys, PIL, numpy as np; assert sys.version_info >= (3, 10) and hasattr(np, "bitwise_count"); print(sys.version, PIL.__version__, np.__version__)') +
    '; mkdir -p -- ' + (Quote-Linux $RemoteWorkDir) + '; mkdir -- ' + $run
)
Run-Step 'Upload program and configuration' $scp (@('-P',"$SSHPort") + $sourceFiles +
    @($stagedConfig,"${destination}:${remoteRun}/"))
Run-Remote 'Execute audit' ('set -e; cd -- ' + $run + '; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ' +
    $py + ' -B -u ' + $program + ' audit_config.json')
Run-Step 'Download audit reports' $scp @('-P',"$SSHPort",'-r',"${destination}:${remoteRun}/$($cfg.output)",$localRun)
$report = Join-Path $localRun $cfg.output
if ($V2) {
    Get-Content -LiteralPath (Join-Path $report 'audit_summary_v2.json') -Encoding UTF8
    Write-Host "Reports: $report"
    Write-Host "Log: $log"
    return
}
$summary = Get-Content -LiteralPath (Join-Path $report 'summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$summary.images100k.PSObject.Properties | ForEach-Object {
    [pscustomobject]@{ Split=$_.Name; Images=$_.Value.images; WithMask=$_.Value.with_mask; WithoutMask=$_.Value.without_mask }
} | Format-Table -AutoSize
Write-Host "Reports: $report"
Write-Host "Log: $log"



