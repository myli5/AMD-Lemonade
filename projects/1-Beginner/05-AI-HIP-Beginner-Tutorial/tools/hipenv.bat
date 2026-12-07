@echo off
rem Sets up the HIP toolchain in the calling shell: HIPCC, HIP_PATH, PATH and MSVC.
rem Usage:  call tools\hipenv.bat   (errorlevel 1 if something is missing)
rem Order: an installed HIP SDK (HIP_PATH), then the pip ROCm SDK in .rocm-venv,
rem then hipcc on PATH. No ( ) blocks around paths: "(x86)" would close them.
set "HIPCC="
for %%i in ("%~dp0..") do set "HIPROOT=%%~fi"
if not defined HIP_PATH goto :try_venv
set "HP=%HIP_PATH%"
if not "%HP:~-1%"=="\" set "HP=%HP%\"
if exist "%HP%bin\hipcc.exe" set "HIPCC=%HP%bin\hipcc.exe"
if not defined HIPCC if exist "%HP%bin\hipcc.bat" set "HIPCC=%HP%bin\hipcc.bat"
if defined HIPCC goto :msvc

:try_venv
set "RV=%HIPROOT%\.rocm-venv\Lib\site-packages\_rocm_sdk_core"
if not exist "%RV%\bin\hipcc.exe" goto :try_path
set "HIPCC=%RV%\bin\hipcc.exe"
set "HIP_PATH=%RV%"
set "PATH=%RV%\bin;%PATH%"
goto :msvc

:try_path
for %%x in (hipcc.exe) do if not "%%~$PATH:x"=="" set "HIPCC=%%~$PATH:x"
if defined HIPCC goto :msvc
echo [x] hipcc not found. Install the ROCm pip SDK into .rocm-venv or the AMD HIP SDK.
echo     See README.md, "Toolchain".
exit /b 1

:msvc
rem hipcc on Windows needs the MSVC headers, libraries and Windows SDK
where cl >nul 2>nul && exit /b 0
set "VSINST=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
set "VSDIR="
if exist "%VSINST%\vswhere.exe" for /f "usebackq delims=" %%i in (`call "%VSINST%\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto :no_msvc
set "PATH=%VSINST%;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
exit /b 0

:no_msvc
echo [x] Visual Studio C++ Build Tools not found. Install "Desktop development with C++".
exit /b 1
