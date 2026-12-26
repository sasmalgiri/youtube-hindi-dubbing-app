# Registers two scheduled tasks for the current user (run once, in an elevated PowerShell):
#   VoiceDub         - starts deploy\start-hosted.ps1 at log-on and keeps it running
#   VoiceDub Backup  - deploy\backup-nightly.ps1 every day at 03:30
#   VoiceDub Watchdog - deploy\watchdog.ps1 every 5 min: restarts VoiceDub if the site stops answering
# Remove with: Unregister-ScheduledTask -TaskName 'VoiceDub','VoiceDub Backup','VoiceDub Watchdog' -Confirm:$false
$here = $PSScriptRoot
$ps = (Get-Command powershell).Source
$svc = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$here\start-hosted.ps1`""
$set = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'VoiceDub' -Action $svc -Trigger (New-ScheduledTaskTrigger -AtLogOn) -Settings $set -Force | Out-Null
$bk = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$here\backup-nightly.ps1`""
Register-ScheduledTask -TaskName 'VoiceDub Backup' -Action $bk -Trigger (New-ScheduledTaskTrigger -Daily -At 3:30am) -Settings (New-ScheduledTaskSettingsSet -StartWhenAvailable) -Force | Out-Null
$wd = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSScriptRoot\watchdog.ps1`""
$wt = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$ws = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 4)
Register-ScheduledTask -TaskName 'VoiceDub Watchdog' -Action $wd -Trigger $wt -Settings $ws -Force | Out-Null
Write-Output 'Registered: VoiceDub, VoiceDub Backup, VoiceDub Watchdog'
