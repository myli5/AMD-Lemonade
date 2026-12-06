# Installs ComfyUI next to this repo and links the Lemonade custom nodes into it.
# Lemonade Server does all of the image generation on the GPU, so ComfyUI only
# needs CPU PyTorch (small download, no ROCm/CUDA build required).
param(
    [string]$Python = "python",
    [string]$Ref = "master"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ComfyDir = Join-Path $Root "ComfyUI"
$Venv = Join-Path $Root ".venv"

if (-not (Test-Path (Join-Path $ComfyDir "main.py"))) {
    $zip = Join-Path $env:TEMP "comfyui-$Ref.zip"
    $extract = Join-Path $env:TEMP "comfyui-extract-$([guid]::NewGuid().ToString('N'))"
    Write-Host "Downloading ComfyUI ($Ref)..."
    Invoke-WebRequest -UseBasicParsing "https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/$Ref.zip" -OutFile $zip
    Expand-Archive $zip -DestinationPath $extract
    Move-Item (Get-ChildItem $extract -Directory | Select-Object -First 1).FullName $ComfyDir
    Remove-Item $zip, $extract -Recurse -Force
}

if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
    Write-Host "Creating virtual environment..."
    & $Python -m venv $Venv
}
$Py = Join-Path $Venv "Scripts\python.exe"
& $Py -m pip install --upgrade pip
& $Py -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
& $Py -m pip install -r (Join-Path $ComfyDir "requirements.txt")

# Link (junction) the custom node package so edits in this repo take effect directly.
$Link = Join-Path $ComfyDir "custom_nodes\comfyui-lemonade"
if (-not (Test-Path $Link)) {
    New-Item -ItemType Junction -Path $Link -Target (Join-Path $Root "custom_nodes\comfyui-lemonade") | Out-Null
}
Write-Host "Done. Start ComfyUI with: .\scripts\run_comfyui.ps1"
