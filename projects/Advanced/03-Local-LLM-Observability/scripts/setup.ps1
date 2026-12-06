<#
.SYNOPSIS
  One-time setup: Python venv for the exporter + native Prometheus and Grafana binaries in .tools\.
#>
param(
    [string]$PrometheusVersion = "3.16.0",
    [string]$GrafanaVersion = "13.3.2"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
$root = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $root ".tools"
New-Item -ItemType Directory -Force $tools | Out-Null

# --- Python exporter -----------------------------------------------------------
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Creating .venv ..."
    python -m venv (Join-Path $root ".venv")
}
& $py -m pip install --disable-pip-version-check -q -r (Join-Path $root "requirements.txt")
Write-Host "Python deps installed."

function Install-Zip([string]$name, [string]$url, [string]$dest) {
    if (Test-Path (Join-Path $dest ".version-ok")) { Write-Host "$name already installed."; return }
    $zip = Join-Path $tools "$name.zip"
    Write-Host "Downloading $name from $url ..."
    Invoke-WebRequest -UseBasicParsing $url -OutFile $zip
    $tmp = Join-Path $tools "$name-extract"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    Expand-Archive $zip -DestinationPath $tmp
    $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    Move-Item $inner.FullName $dest
    Remove-Item -Recurse -Force $tmp, $zip
    Set-Content -Path (Join-Path $dest ".version-ok") -Value $url
    Write-Host "$name installed to $dest"
}

Install-Zip "prometheus" `
    "https://github.com/prometheus/prometheus/releases/download/v$PrometheusVersion/prometheus-$PrometheusVersion.windows-amd64.zip" `
    (Join-Path $tools "prometheus")
Install-Zip "grafana" `
    "https://dl.grafana.com/oss/release/grafana-$GrafanaVersion.windows-amd64.zip" `
    (Join-Path $tools "grafana")

& (Join-Path $tools "prometheus\promtool.exe") check config (Join-Path $root "prometheus\prometheus.yml")
Write-Host "`nSetup complete. Next: .\scripts\start.ps1"
