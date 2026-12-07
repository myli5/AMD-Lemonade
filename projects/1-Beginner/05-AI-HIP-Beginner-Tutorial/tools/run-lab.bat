@echo off
rem Builds ONE lab source file into bin\<name>.exe and runs it.
rem Usage:  tools\run-lab.bat labs\07_vector_add\vector_add.hip         build + run
rem         tools\run-lab.bat labs\07_vector_add\vector_add.hip debug   debug build only (-O0 -g)
rem Used by the VS Code tasks "HIP: Build & run current lab" and "HIP: Build current lab (debug)".
setlocal
if "%~1"=="" (
  echo usage: tools\run-lab.bat path\to\lab.hip [debug]
  exit /b 1
)
set "SRC=%~f1"
set "NAME=%~n1"
if /i not "%~x1"==".hip" if /i not "%~x1"==".cpp" (
  echo [x] Open a .hip or .cpp lab file first. Got: %~nx1
  exit /b 1
)
cd /d "%~dp0.."
call tools\hipenv.bat || exit /b 1
if not exist bin mkdir bin

set "ARCH=%HIP_ARCH%"
if "%ARCH%"=="" set "ARCH=gfx1151"
set "OPT=-O2"
if /i "%~2"=="debug" set "OPT=-O0 -g"

echo hipcc %OPT% --offload-arch=%ARCH%  %NAME%%~x1  -^>  bin\%NAME%.exe
"%HIPCC%" %OPT% -std=c++17 --offload-arch=%ARCH% -I labs\common "%SRC%" -o "bin\%NAME%.exe"
if errorlevel 1 exit /b 1

rem the HIP runtime next to the program, so it also runs outside this script
for %%d in (amdhip64_7.dll amd_comgr0713.dll rocm_kpack.dll) do if exist "%HIP_PATH%\bin\%%d" if not exist "bin\%%d" copy /y "%HIP_PATH%\bin\%%d" bin\ >nul

if /i "%~2"=="debug" exit /b 0
echo.
"bin\%NAME%.exe"
