param(
    [Parameter(Mandatory = $true)]
    [string]$ExePath,

    [Parameter(Mandatory = $true)]
    [string]$GameExe,

    [Parameter(Mandatory = $true)]
    [string]$LogFile,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Continue'

$logDir = Split-Path -Parent $LogFile
if ($logDir -and -not (Test-Path -LiteralPath $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$writer = New-Object System.IO.StreamWriter($LogFile, $false, $utf8NoBom)
$writer.AutoFlush = $true

$header = "=== ButterCreme (a performance fork of larp) | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') ==="
[Console]::Out.WriteLine($header)
$writer.WriteLine($header)

$exitCode = 0
try {
    $runArgs = @('run', $GameExe, '--execute')
    if ($ExtraArgs) {
        $runArgs += $ExtraArgs
    }

    & $ExePath @runArgs 2>&1 | ForEach-Object {
        $line = if ($null -eq $_) { '' } else { $_.ToString() }
        [Console]::Out.WriteLine($line)
        $writer.WriteLine($line)
    }
    $exitCode = $LASTEXITCODE
} finally {
    $writer.Flush()
    $writer.Dispose()
}

exit $exitCode
