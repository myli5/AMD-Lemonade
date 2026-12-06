# Starts ComfyUI on CPU (Lemonade Server does the GPU image generation).
param([int]$Port = 8188, [switch]$Listen)
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$argsList = @((Join-Path $Root "ComfyUI\main.py"), "--cpu", "--port", $Port)
if ($Listen) { $argsList += "--listen" }
& $Py @argsList
