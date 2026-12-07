@echo off
rem Runs every built lab in order. Build first with build.bat.
cd /d "%~dp0"
rem the HIP runtime DLL (amdhip64_7.dll) ships with the pip ROCm SDK
if exist ".rocm-venv\Lib\site-packages\_rocm_sdk_core\bin" set "PATH=%CD%\.rocm-venv\Lib\site-packages\_rocm_sdk_core\bin;%PATH%"
for %%f in (bin\*.exe) do (
  echo.
  echo ================================================================
  echo  %%~nf
  echo ================================================================
  "%%f"
)
