# Prerequisites: Python (with venv) and CMake >= 3.26 on PATH.
# If CMake is missing:  winget install --id Kitware.CMake --scope user
python --version
cmake --version | Select-Object -First 1
Get-Command python, cmake | Select-Object Name, Source | Format-Table -AutoSize | Out-String -Width 200
