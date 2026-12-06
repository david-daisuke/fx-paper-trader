#Requires -Version 5.1
<#
.SYNOPSIS
    生成済みの取引報告書（HTML / CSV）を GitHub Pages 公開用フォルダ（docs/）へコピーし、
    前回から変更があるときだけ自動で git commit & git push するスクリプト。

.DESCRIPTION
    Windows タスクスケジューラ（FXPaperTraderPublishReport）から1時間ごとにバックグラウンド実行されます。
    主な処理の流れ:
    1. ロックファイル（logs/publish_report.lock）を排他オープンし、多重起動を防止する
    2. reports/latest.html（無ければ最新の .html）を docs/index.html へコピーする
    3. reports/ 内の最新 CSV を docs/latest.csv へコピーする
    4. `git status --porcelain -- docs/` で差分を調べ、変更が無ければ何もせず終了する
    5. 変更があれば `docs/` のみをステージング・コミットして `origin/main` へ Push する
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# スクリプト自身の場所からリポジトリのルートフォルダや各種パスを特定する
$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RepoRoot   = (Resolve-Path (Join-Path $ScriptDir '..')).Path
$ReportsDir = Join-Path $RepoRoot 'reports'
$DocsDir    = Join-Path $RepoRoot 'docs'
$LogsDir    = Join-Path $RepoRoot 'logs'
$LogFile    = Join-Path $LogsDir 'publish_report.log'
$LockFile   = Join-Path $LogsDir 'publish_report.lock'

# ログ保存用フォルダがまだ無ければ自動作成する
if (-not (Test-Path -LiteralPath $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}

function Get-JstNow {
    <# PCのタイムゾーン設定に依存せず、常に正確な日本時間（JST）を取得する関数 #>
    $tz = [System.TimeZoneInfo]::FindSystemTimeZoneById('Tokyo Standard Time')
    return [System.TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $tz)
}

function Write-Log {
    <# コンソール表示と同時に logs/publish_report.log へ UTF-8（BOMなし）で1行追記する関数 #>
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
    <#
      PowerShell 5.1 で git コマンドを安全に呼び出すラッパー関数。
      git push 等は正常時でも進行メッセージを標準エラー出力(stderr)に書き出すため、
      $ErrorActionPreference = 'Stop' のままだと誤って例外扱いになる問題を防ぎ、終了コード($LASTEXITCODE)で成否を判定します。
    #>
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

# タスクスケジューラ経由で起動した際に git.exe が PATH に含まれていない場合に備えて補完する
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
    # --- 1. 排他ロックの取得（別プロセスが実行中なら IOException になるため安全にスキップ終了） ---
    # OSのファイルハンドル排他（FileShare.None）を使うため、万一プロセスが強制終了してもロックが残り続けません。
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

    # docs/ フォルダと Jekyll 無効化用の空ファイル（.nojekyll）が無ければ作成する
    if (-not (Test-Path -LiteralPath $DocsDir)) {
        New-Item -ItemType Directory -Path $DocsDir -Force | Out-Null
    }

    $noJekyllPath = Join-Path $DocsDir '.nojekyll'
    if (-not (Test-Path -LiteralPath $noJekyllPath)) {
        [System.IO.File]::WriteAllBytes($noJekyllPath, [byte[]]@())
    }

    # --- 2. 最新 HTML レポートを docs/index.html へコピー ---
    $latestHtmlPath = Join-Path $ReportsDir 'latest.html'
    $htmlSource = $null
    if (Test-Path -LiteralPath $latestHtmlPath) {
        $htmlSource = $latestHtmlPath
    } else {
        # latest.html が無い場合は reports/ 内で更新日時が一番新しい .html を選ぶ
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

    # --- 3. 最新 CSV レポート（存在する場合）を docs/latest.csv へコピー ---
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

    # --- 4. docs/ 配下に前回からの差分があるかチェックし、変更があるときだけ Commit & Push ---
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
            # `-- docs/` を指定することで、万一作業ツリーに他の変更があっても docs/ 以外は絶対にコミットしない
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
    # エラー発生時も含め、元のディレクトリへ戻し、ロックファイルを確実に解放・削除する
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
