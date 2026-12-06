# Verify the NPU with AMD's quicktest, using the Python venv the installer created.
$env:RYZEN_AI_INSTALLATION_PATH = 'C:\Program Files\RyzenAI\1.9.0'
[Environment]::SetEnvironmentVariable('RYZEN_AI_INSTALLATION_PATH', $env:RYZEN_AI_INSTALLATION_PATH, 'User')
$py = 'C:\Program Files\RyzenAI\ryzen-ai-1.9.0\Scripts\python.exe'
& $py --version
Push-Location "$env:RYZEN_AI_INSTALLATION_PATH\quicktest"
& $py quicktest.py 2>&1 | ForEach-Object { "$_" } | Select-String -Pattern 'Vitis|NPU|Test|Session|onnxruntime|error'
Pop-Location
