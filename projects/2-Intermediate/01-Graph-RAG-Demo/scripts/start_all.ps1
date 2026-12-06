<#
  Starts everything after a reboot/login, in order, skipping whatever is already running:
    1. Lemonade Server   (http://localhost:13305)
    2. Neo4j             (bolt://localhost:7687), in its own minimized window
    3. Web front end     (http://127.0.0.1:8080), in its own minimized window
  then opens the browser.
  Usage: double-click Start-GraphRAG.cmd, or
         powershell -ExecutionPolicy Bypass -File scripts\start_all.ps1 [-NoBrowser]
#>
param([switch]$NoBrowser, [int]$WebPort = 8080)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

function Test-Port([int]$port) {
  $c = New-Object Net.Sockets.TcpClient
  try { return $c.ConnectAsync("127.0.0.1", $port).Wait(500) -and $c.Connected } catch { return $false } finally { $c.Dispose() }
}

function Wait-Port([int]$port, [string]$name, [int]$seconds) {
  $deadline = (Get-Date).AddSeconds($seconds)
  while (-not (Test-Port $port)) {
    if ((Get-Date) -gt $deadline) { throw "$name did not come up on port $port within $seconds s." }
    Start-Sleep -Seconds 2
    Write-Host "." -NoNewline
  }
  Write-Host " $name is up."
}

# ---- 1. Lemonade ----
if (Test-Port 13305) {
  Write-Host "[1/3] Lemonade already running."
} else {
  $exe = Join-Path $env:LOCALAPPDATA "lemonade_server\bin\LemonadeServer.exe"
  if (-not (Test-Path $exe)) { throw "Lemonade Server not found at $exe - start it from the Start menu." }
  Write-Host "[1/3] Starting Lemonade Server" -NoNewline
  Start-Process $exe
  Wait-Port 13305 "Lemonade" 90
}

# ---- 2. Neo4j ----
if (Test-Port 7687) {
  Write-Host "[2/3] Neo4j already running."
} else {
  Write-Host "[2/3] Starting Neo4j (minimized window 'Neo4j')" -NoNewline
  Start-Process powershell -WindowStyle Minimized -ArgumentList @(
    "-NoExit", "-ExecutionPolicy", "Bypass", "-Command",
    "`$Host.UI.RawUI.WindowTitle = 'Neo4j'; & '$PSScriptRoot\start_neo4j.ps1'")
  Wait-Port 7687 "Neo4j" 120
}

# ---- 3. Web front end ----
$url = "http://127.0.0.1:$WebPort"
if (Test-Port $WebPort) {
  Write-Host "[3/3] Web front end already running."
} else {
  $py = Join-Path $root ".venv\Scripts\python.exe"
  if (-not (Test-Path $py)) { throw "Python venv missing - see README quick start (python -m venv .venv ...)." }
  Write-Host "[3/3] Starting web front end (minimized window 'GraphRAG web')" -NoNewline
  Start-Process powershell -WindowStyle Minimized -WorkingDirectory $root -ArgumentList @(
    "-NoExit", "-ExecutionPolicy", "Bypass", "-Command",
    "`$Host.UI.RawUI.WindowTitle = 'GraphRAG web'; & '$py' cli.py serve --port $WebPort")
  Wait-Port $WebPort "Web front end" 60
}

# ---- health ----
try {
  $h = Invoke-RestMethod "$url/api/health" -TimeoutSec 20
  Write-Host ("Lemonade ok={0} ({1})  Neo4j ok={2}" -f $h.lemonade.ok, $h.lemonade.chat_model, $h.neo4j.ok)
} catch { Write-Host "Health check failed: $_" }

Write-Host "Ready: $url"
if (-not $NoBrowser) { Start-Process $url }
