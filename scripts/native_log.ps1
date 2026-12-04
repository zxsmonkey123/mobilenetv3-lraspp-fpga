function Invoke-LoggedNative([string]$Executable,[string[]]$Arguments,[string]$Log) {
    $command=Get-Command -Name $Executable -CommandType Application -TotalCount 1 -ErrorAction Stop
    # Windows PowerShell 5.1 treats redirected native stderr as error records.
    $ErrorActionPreference='Continue'
    $PSNativeCommandUseErrorActionPreference=$false
    & $command.Source @Arguments 2>&1 | ForEach-Object { "$_" } | Out-File -LiteralPath $Log -Encoding utf8 -Width 4096 -ErrorAction Stop
    $exitCode=$LASTEXITCODE
    if ($exitCode -ne 0) { throw "$Executable exited with code $exitCode. See $Log" }
}
