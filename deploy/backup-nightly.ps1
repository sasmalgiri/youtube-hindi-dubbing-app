# Nightly: (1) backup of the state databases, keeps the newest 14; (2) encrypted 8-year
# financial records into VOICEDUB_RECORDS_DIR (e.g. G:\My Drive\VideoDub Records), which
# Google Drive for desktop uploads off this machine.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$state = if ($env:VOICEDUB_STATE_DIR) { $env:VOICEDUB_STATE_DIR } else { Join-Path $root 'backend' }
$dest  = if ($env:VOICEDUB_BACKUP_DIR) { $env:VOICEDUB_BACKUP_DIR } else { Join-Path $state 'backups' }
$log   = Join-Path $root 'backend\logs\backup.log'
function Write-Log($m) { Add-Content -Path $log -Value ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) -Encoding utf8 }
Push-Location (Join-Path $root 'backend')
try {
    # A run cut off half-way (PC shut down, task killed) leaves a folder without backup.json: drop those first.
    Get-ChildItem $dest -Directory -Filter 'backup_*' -ErrorAction SilentlyContinue |
        Where-Object { -not (Test-Path (Join-Path $_.FullName 'backup.json')) } |
        ForEach-Object { Remove-Item $_.FullName -Recurse -Force -Confirm:$false; Write-Log "removed incomplete $($_.Name)" }
    python -m ops.backup create --state $state --dest $dest
    if ($LASTEXITCODE -ne 0) { throw "backup failed ($LASTEXITCODE)" }
    Write-Log 'backup ok'
    Get-ChildItem $dest -Directory -Filter 'backup_*' | Sort-Object Name -Descending | Select-Object -Skip 14 |
        ForEach-Object { Remove-Item $_.FullName -Recurse -Force -Confirm:$false }

    $recDir = $env:VOICEDUB_RECORDS_DIR
    if (-not $recDir) {
        $line = Select-String -Path '.env' -Pattern '^VOICEDUB_RECORDS_DIR=(.+)$' -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($line) { $recDir = $line.Matches[0].Groups[1].Value.Trim() }
    }
    if ($recDir) {
        python -m ops.records export --state $state --dest $recDir
        if ($LASTEXITCODE -ne 0) { throw "records export failed ($LASTEXITCODE)" }
        Write-Log "records ok -> $recDir"
    } else { Write-Log 'records skipped: VOICEDUB_RECORDS_DIR not set' }
} catch { Write-Log "FAILED: $_"; throw }
finally { Pop-Location }
