<#
  Stops the web front end and Neo4j (Lemonade is left running; quit it from its tray icon if wanted).
  Usage: powershell -ExecutionPolicy Bypass -File scripts\stop_all.ps1 [-KeepNeo4j] [-WebPort 8080]
#>
param([switch]$KeepNeo4j, [int]$WebPort = 8080)

function Stop-PortOwner([int]$port, [string]$name, [string]$mustMatch) {
  $pids = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
          Select-Object -ExpandProperty OwningProcess -Unique
  if (-not $pids) { Write-Host "$name is not running."; return }
  foreach ($p in $pids) {
    $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
    $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$p").CommandLine
    if ($mustMatch -and $cmd -notmatch $mustMatch) {
      Write-Host "Port $port is used by another program ($($proc.Name), pid $p); left running."
      continue
    }
    Stop-Process -Id $p -Force -Confirm:$false
    Write-Host "Stopped $name ($($proc.Name), pid $p)."
  }
}

Stop-PortOwner $WebPort "web front end" "cli\.py.*serve"
if (-not $KeepNeo4j) { Stop-PortOwner 7687 "Neo4j" "neo4j" }   # the graph is on disk; nothing is lost
