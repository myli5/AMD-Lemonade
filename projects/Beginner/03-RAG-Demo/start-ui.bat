@echo off
rem Start the Technical PDF Assistant web UI (Lemonade must be running; it auto-starts at login).
cd /d "%~dp0"

echo Waiting for Lemonade Server...
set /a tries=0
:wait
"%LOCALAPPDATA%\lemonade_server\bin\lemonade.exe" status >nul 2>&1
if not errorlevel 1 goto ready
set /a tries+=1
if %tries% geq 30 (
  echo Lemonade is not running. Start the "Lemonade Server" app from the Start menu, then run this again.
  pause
  exit /b 1
)
timeout /t 2 /nobreak >nul
goto wait

:ready
echo Lemonade is up. Opening http://localhost:8501 ...
start "" "http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501 --server.address localhost
