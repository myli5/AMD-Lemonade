@echo off
rem Builds every lab into .\bin with hipcc (pip ROCm SDK in .rocm-venv, or the AMD HIP SDK).
rem Usage:  build.bat            (targets gfx1151 = Radeon 8060S)
rem         build.bat gfx1100    (another GPU architecture)
setlocal
cd /d "%~dp0"

set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=gfx1151"

call tools\hipenv.bat || exit /b 1

if not exist bin mkdir bin
set "FLAGS=-O2 -std=c++17 --offload-arch=%ARCH% -I labs\common"
echo Using "%HIPCC%"  arch=%ARCH%
echo.

set FAILED=0
call :build 01_cpu_baseline    labs\01_cpu_vs_gpu\cpu_baseline.cpp
call :build 02_arch_peek       labs\02_hip_architecture\arch_peek.hip
call :build 03_check_env       labs\03_environment\check_env.hip
call :build 04_hello_gpu       labs\04_hello_gpu\hello_gpu.hip
call :build 05_thread_ids      labs\05_execution_model\thread_ids.hip
call :build 06_memory_basics   labs\06_memory\memory_basics.hip
call :build 07_vector_add      labs\07_vector_add\vector_add.hip
call :build 08_sync_demo       labs\08_synchronization\sync_demo.hip
call :build 09_errors          labs\09_error_handling\errors.hip
call :build 10_matmul          labs\10_matmul\matmul.hip
call :build 11_benchmark       labs\11_benchmark\benchmark.hip

rem copy the HIP runtime next to the programs so they run from anywhere
for %%d in (amdhip64_7.dll amd_comgr0713.dll rocm_kpack.dll) do if exist "%HIP_PATH%\bin\%%d" copy /y "%HIP_PATH%\bin\%%d" bin\ >nul

echo.
if %FAILED%==0 (echo All labs built into .\bin) else (echo %FAILED% lab^(s^) failed to build)
exit /b %FAILED%

:build
echo   building %1
"%HIPCC%" %FLAGS% %2 -o bin\%1.exe
if errorlevel 1 set /a FAILED+=1
exit /b 0
