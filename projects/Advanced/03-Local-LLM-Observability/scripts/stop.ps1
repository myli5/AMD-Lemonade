<#
.SYNOPSIS
  Stop the processes started by start.ps1 (Lemonade itself is left running).
#>
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root ".run\pids.json"
if (-not (Test-Path $pidFile)) { Write-Host "Nothing to stop (no .run\pids.json)."; return }
(Get-Content $pidFile | ConvertFrom-Json).PSObject.Properties | ForEach-Object {
    $p = Get-Process -Id $_.Value -ErrorAction SilentlyContinue
    if ($p) {
        # /T kills the whole tree: Grafana runs datasource plugins as child processes,
        # and an orphaned plugin keeps its .exe locked so the next Grafana can't load it.
        taskkill.exe /PID $_.Value /T /F | Out-Null
        Write-Host "stopped $($_.Name) (pid $($_.Value))"
    } else {
        Write-Host "$($_.Name) was not running"
    }
}
Remove-Item $pidFile
# Clean up plugin processes orphaned by an earlier stop.
$pluginDir = $root   # plugins live in data\grafana\plugins and .tools\grafana\data\plugins-bundled
Get-CimInstance Win32_Process -Filter "Name LIKE 'gpx_%'" |
    Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($pluginDir, [StringComparison]::OrdinalIgnoreCase) } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false; Write-Host "stopped orphaned Grafana plugin (pid $($_.ProcessId))" }
