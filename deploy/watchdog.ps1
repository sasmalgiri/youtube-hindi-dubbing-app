# Every 5 minutes (task "VoiceDub Watchdog"): if the site is not answering locally, (re)start the
# "VoiceDub" task. Logs each action to backend\logs\watchdog.log. Never touches data.
$root = Split-Path -Parent $PSScriptRoot
$log = Join-Path $root 'backend\logs\watchdog.log'
function Test-Up {
    foreach ($u in 'http://127.0.0.1:8000/api/health', 'http://127.0.0.1:3000/') {
        try { $r = Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 20; if ($r.StatusCode -ge 400) { return $false } }
        catch { return $false }
    }
    return $true
}
if (Test-Up) { exit 0 }
Start-Sleep -Seconds 45                     # a restart may be in progress; check again
if (Test-Up) { exit 0 }
$state = (Get-ScheduledTask -TaskName VoiceDub).State
if ($state -eq 'Running') {
    "[$(Get-Date -Format s)] site down while VoiceDub task running; restarting it" | Add-Content $log
    Stop-ScheduledTask -TaskName VoiceDub
    foreach ($port in 8000, 3000) {
        Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
            ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    }
    Start-Sleep -Seconds 5
} else {
    "[$(Get-Date -Format s)] site down, VoiceDub task $state; starting it" | Add-Content $log
}
Start-ScheduledTask -TaskName VoiceDub
