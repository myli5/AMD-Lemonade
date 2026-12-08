# Starts the backend (demo mode) and the Streamlit UI on Windows.
#   powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
# Use -Real to run the engines configured in your environment / .env instead.
param([switch]$Real)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path .venv)) { python -m venv .venv }
& .\.venv\Scripts\python -m pip install -q -r requirements-dev.txt
if (-not $Real) { $env:DEMO_MODE = "true" }
$backend = Start-Process -PassThru -NoNewWindow .\.venv\Scripts\python `
  -ArgumentList "-m","uvicorn","app.main:app","--app-dir","backend","--host","127.0.0.1","--port","8080"
Write-Host "Backend:  http://localhost:8080/docs"
Write-Host "Frontend: http://localhost:8501"
try { & .\.venv\Scripts\streamlit run frontend\streamlit_app.py --server.headless=true --browser.gatherUsageStats=false }
finally { Stop-Process -Id $backend.Id -ErrorAction SilentlyContinue }
