#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RepoRoot  = (Resolve-Path (Join-Path $ScriptDir '..')).Path
$ReportsDir = Join-Path $RepoRoot 'reports'
$DocsDir    = Join-Path $RepoRoot 'docs'
$LogsDir    = Join-Path $RepoRoot 'logs'
$LogFile    = Join-Path $LogsDir 'publish_report.log'
$LockFile   = Join-Path $LogsDir 'publish_report.lock'

if (-not (Test-Path -LiteralPath $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}

function Get-JstNow {
    $tz = [System.TimeZoneInfo]::FindSystemTimeZoneById('Tokyo Standard Time')
    return [System.TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $tz)
}

function Write-Log {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [string]$Level = 'INFO'
    )
    $ts = (Get-JstNow).ToString('yyyy-MM-dd HH:mm:ss')
    $line = "[$ts JST] [$Level] [PID:$PID] $Message"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::AppendAllText($LogFile, "$line`n", $utf8NoBom)
    Write-Output $line
}

function Invoke-Git {
    param(
        [Parameter(Mandatory = $true)][string[]]$GitArgs
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & git @GitArgs 2>&1 | ForEach-Object { "$_" }
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) {
        $joined = ($output -join ' ').Trim()
        throw "git $($GitArgs -join ' ') failed with exit code ${exitCode}: $joined"
    }
    return ,$output
}

# Ensure git is available on PATH when invoked from Task Scheduler
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    $gitCmdDir = 'C:\Program Files\Git\cmd'
    if (Test-Path -LiteralPath $gitCmdDir) {
        $env:PATH = "$gitCmdDir;$env:PATH"
    }
}

$lockStream = $null
$pushedLocation = $false
$exitCodeToReturn = 0

try {
    try {
        $lockStream = [System.IO.File]::Open(
            $LockFile,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None
        )
    } catch [System.IO.IOException] {
        Write-Log "Another publish_report instance is already running (lock: $LockFile). Skipping." 'WARN'
        exit 0
    }

    $lockInfo = [System.Text.Encoding]::ASCII.GetBytes("PID=$PID START=$((Get-JstNow).ToString('o'))`n")
    $lockStream.SetLength(0)
    $lockStream.Write($lockInfo, 0, $lockInfo.Length)
    $lockStream.Flush()

    Write-Log 'Starting report publish check.'

    Push-Location -LiteralPath $RepoRoot
    $pushedLocation = $true

    if (-not (Test-Path -LiteralPath $ReportsDir)) {
        throw "Reports directory does not exist: $ReportsDir"
    }

    if (-not (Test-Path -LiteralPath $DocsDir)) {
        New-Item -ItemType Directory -Path $DocsDir -Force | Out-Null
    }

    $noJekyllPath = Join-Path $DocsDir '.nojekyll'
    if (-not (Test-Path -LiteralPath $noJekyllPath)) {
        [System.IO.File]::WriteAllBytes($noJekyllPath, [byte[]]@())
    }

    # 1. Copy latest HTML report -> docs/index.html
    $latestHtmlPath = Join-Path $ReportsDir 'latest.html'
    $htmlSource = $null
    if (Test-Path -LiteralPath $latestHtmlPath) {
        $htmlSource = $latestHtmlPath
    } else {
        $newestHtml = Get-ChildItem -LiteralPath $ReportsDir -Filter '*.html' -File -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime, Name -Descending |
            Select-Object -First 1
        if ($null -ne $newestHtml) {
            $htmlSource = $newestHtml.FullName
        }
    }

    if ($null -eq $htmlSource) {
        throw "No HTML report found in $ReportsDir"
    }

    $indexDest = Join-Path $DocsDir 'index.html'
    Copy-Item -LiteralPath $htmlSource -Destination $indexDest -Force
    Write-Log "Copied HTML report: $(Split-Path -Leaf $htmlSource) -> docs/index.html"

    # 2. Copy latest CSV report (if any) -> docs/latest.csv
    $csvSource = $null
    $candidateCsvNames = @('latest.csv', 'latest_trades.csv')
    foreach ($name in $candidateCsvNames) {
        $candidatePath = Join-Path $ReportsDir $name
        if (Test-Path -LiteralPath $candidatePath) {
            $csvSource = $candidatePath
            break
        }
    }
    if ($null -eq $csvSource) {
        $newestCsv = Get-ChildItem -LiteralPath $ReportsDir -Filter '*.csv' -File -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime, Name -Descending |
            Select-Object -First 1
        if ($null -ne $newestCsv) {
            $csvSource = $newestCsv.FullName
        }
    }

    if ($null -ne $csvSource) {
        $csvDest = Join-Path $DocsDir 'latest.csv'
        Copy-Item -LiteralPath $csvSource -Destination $csvDest -Force
        Write-Log "Copied CSV report: $(Split-Path -Leaf $csvSource) -> docs/latest.csv"
    } else {
        Write-Log 'No CSV report found in reports/; skipping docs/latest.csv copy.'
    }

    # 3. Check git diff in docs/
    $statusLines = @(Invoke-Git -GitArgs @('status', '--porcelain', '--', 'docs/') | Where-Object { $_.Trim() -ne '' })
    if ($statusLines.Count -eq 0) {
        Write-Log 'No changes in docs/. Nothing to commit or push.'
    } else {
        Write-Log ("Detected changes in docs/: " + ($statusLines -join '; '))

        Invoke-Git -GitArgs @('add', '--', 'docs/') | Out-Null

        $stagedLines = @(Invoke-Git -GitArgs @('diff', '--cached', '--name-only', '--', 'docs/') | Where-Object { $_.Trim() -ne '' })
        if ($stagedLines.Count -eq 0) {
            Write-Log 'No staged changes in docs/ after git add. Skipping commit.'
        } else {
            $commitTs  = (Get-JstNow).ToString('yyyy-MM-dd HH:mm')
            $commitMsg = "chore: update trading report ($commitTs JST)"
            $commitOut = Invoke-Git -GitArgs @('commit', '-m', $commitMsg, '--', 'docs/')
            Write-Log ("Committed changes: $commitMsg | " + ($commitOut -join ' '))

            $pushOut = Invoke-Git -GitArgs @('push', 'origin', 'main')
            Write-Log ("Pushed to origin/main | " + ($pushOut -join ' '))
        }
    }

    Write-Log 'Finished report publish check successfully.'
} catch {
    $errMsg = $_.Exception.Message
    Write-Log "Publish failed: $errMsg" 'ERROR'
    $exitCodeToReturn = 1
} finally {
    if ($pushedLocation) {
        Pop-Location
    }
    if ($null -ne $lockStream) {
        try {
            $lockStream.Close()
            $lockStream.Dispose()
        } catch {}
        Remove-Item -LiteralPath $LockFile -Force -ErrorAction SilentlyContinue
    }
}

exit $exitCodeToReturn
