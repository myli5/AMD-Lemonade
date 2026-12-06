<#
Run the stack natively on Windows (no Docker): ROCm worker, FastAPI backend, Streamlit UI.
Lemonade must already be running (lemonade-server serve). Qdrant runs embedded unless QDRANT_URL is set.

  .\scripts\run_local.ps1 -Install   # first time: create .venv and install deps
  .\scripts\run_local.ps1            # start all three services in separate windows
#>
param([switch]$Install)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"

# Load .env into this process (child windows inherit it)
$envFile = Join-Path $root ".env"
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            Set-Item -Path "env:$($Matches[1])" -Value $Matches[2].Trim()
        }
    }
}
$env:DATA_DIR = Join-Path $root "data"

if ($Install) {
    if (-not (Test-Path $py)) { python -m venv (Join-Path $root ".venv") }
    & $py -m pip install --upgrade pip
    $hasTorch = $true
    try { & $py -c "import torch" 2>$null; if ($LASTEXITCODE -ne 0) { $hasTorch = $false } } catch { $hasTorch = $false }
    if (-not $hasTorch) {
        Write-Warning "PyTorch is not installed in .venv. Install AMD's ROCm PyTorch wheels for Windows first (see README), then re-run with -Install. The worker runs on CPU with a regular torch build."
        exit 1
    }
    & $py -m pip install -r "$root\rocm_worker\requirements.txt" -r "$root\backend\requirements.txt" -r "$root\frontend\requirements.txt"
    & $py "$root\scripts\check_gpu.py"
    exit 0
}

if (-not (Test-Path $py)) { throw "Run '.\scripts\run_local.ps1 -Install' first." }

function Start-AppWindow($title, $dir, $cmd) {
    Start-Process powershell -WorkingDirectory $dir -ArgumentList "-NoExit", "-Command", "`$host.UI.RawUI.WindowTitle='$title'; & '$py' $cmd"
}
Start-AppWindow "ROCm worker :8765" "$root\rocm_worker" "-m uvicorn worker.main:app --host 127.0.0.1 --port 8765"
Start-AppWindow "Backend :8080" "$root\backend" "-m uvicorn app.main:app --host 127.0.0.1 --port 8080"
Start-AppWindow "Streamlit :8501" "$root\frontend" "-m streamlit run app.py --server.port 8501 --server.maxUploadSize 1024"
Write-Host "Started. Open http://localhost:8501"
