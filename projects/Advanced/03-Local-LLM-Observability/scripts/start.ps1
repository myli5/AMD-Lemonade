<#
.SYNOPSIS
  Start the llmobs exporter, Prometheus and Grafana in the background (Lemonade runs separately).
.EXAMPLE
  .\scripts\start.ps1
  .\scripts\start.ps1 -ProbeInterval 0          # no synthetic probe traffic
  .\scripts\start.ps1 -LemonadeUrl http://127.0.0.1:8000
#>
param(
    [string]$LemonadeUrl = "http://127.0.0.1:13305",
    [int]$ProbeInterval = 60,
    [string]$ProbeModel = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:LLMOBS_HOME = $root -replace '\\', '/'
$run = Join-Path $root ".run"; $logs = Join-Path $root "logs"
New-Item -ItemType Directory -Force $run, $logs, (Join-Path $root "data\prometheus"), (Join-Path $root "data\grafana") | Out-Null
$pidFile = Join-Path $run "pids.json"

if (Test-Path $pidFile) {
    $alive = (Get-Content $pidFile | ConvertFrom-Json).PSObject.Properties |
        Where-Object { Get-Process -Id $_.Value -ErrorAction SilentlyContinue }
    if ($alive) { throw "Already running ($($alive.Name -join ', ')). Run .\scripts\stop.ps1 first." }
}
foreach ($exe in ".venv\Scripts\python.exe", ".tools\prometheus\prometheus.exe", ".tools\grafana\bin\grafana.exe") {
    if (-not (Test-Path (Join-Path $root $exe))) { throw "Missing $exe - run .\scripts\setup.ps1 first." }
}

try { Invoke-WebRequest -UseBasicParsing "$LemonadeUrl/api/v1/health" -TimeoutSec 3 | Out-Null }
catch { Write-Warning "Lemonade not reachable at $LemonadeUrl - start it with 'lemonade-server serve' (metrics will show it as DOWN until then)." }

function Start-Bg([string]$name, [string]$exe, [string[]]$argv) {
    $p = Start-Process -PassThru -WindowStyle Hidden -WorkingDirectory $root -FilePath $exe -ArgumentList $argv `
        -RedirectStandardOutput (Join-Path $logs "$name.out.log") -RedirectStandardError (Join-Path $logs "$name.err.log")
    Write-Host ("started {0,-11} pid {1}" -f $name, $p.Id)
    return $p.Id
}

$pids = [ordered]@{}
$env:LEMONADE_URL = $LemonadeUrl
$env:LLMOBS_PROBE_INTERVAL = "$ProbeInterval"
$env:LLMOBS_PROBE_MODEL = $ProbeModel
$pids.llmobs = Start-Bg "llmobs" (Join-Path $root ".venv\Scripts\python.exe") @("exporter\llmobs.py")

$pids.prometheus = Start-Bg "prometheus" (Join-Path $root ".tools\prometheus\prometheus.exe") @(
    "--config.file=prometheus\prometheus.yml",
    "--storage.tsdb.path=data\prometheus",
    "--storage.tsdb.retention.time=15d",
    "--web.listen-address=127.0.0.1:9090",
    "--web.enable-lifecycle")

$gh = Join-Path $root ".tools\grafana"
$pids.grafana = Start-Bg "grafana" (Join-Path $gh "bin\grafana.exe") @(
    "server", "--homepath", "`"$gh`"", "--config", "`"$(Join-Path $root 'grafana\grafana.ini')`"")

$pids | ConvertTo-Json | Set-Content $pidFile

# Wait for everything to answer.
$checks = [ordered]@{ "llmobs" = "http://127.0.0.1:9877/healthz"; "prometheus" = "http://127.0.0.1:9090/-/ready"; "grafana" = "http://127.0.0.1:3000/api/health" }
foreach ($k in $checks.Keys) {
    $ok = $false
    for ($i = 0; $i -lt 90 -and -not $ok; $i++) {
        if (-not (Get-Process -Id $pids[$k] -ErrorAction SilentlyContinue)) { break }   # exited: see logs
        try { Invoke-WebRequest -UseBasicParsing $checks[$k] -TimeoutSec 2 | Out-Null; $ok = $true } catch { Start-Sleep 1 }
    }
    if ($ok) { Write-Host "  $k ready" } else { Write-Warning "$k did not become ready - see logs\$k.err.log" }
}

Write-Host @"

Grafana dashboard : http://127.0.0.1:3000/d/local-llm-observability   (admin / admin to edit)
Prometheus        : http://127.0.0.1:9090   (alerts: /alerts, targets: /targets)
llmobs metrics    : http://127.0.0.1:9877/metrics
Measuring proxy   : http://127.0.0.1:13306/api/v1  <- point OpenAI clients here for latency histograms
"@
