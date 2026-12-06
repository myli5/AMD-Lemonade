@echo off
rem Wrapper used by the OpenClaw skill: kb.cmd ask "question" --json
setlocal
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
".venv\Scripts\python.exe" -m kgrag.cli %*
