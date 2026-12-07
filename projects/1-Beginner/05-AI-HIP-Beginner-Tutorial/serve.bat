@echo off
rem Serves the tutorial at http://localhost:8080 so the page can talk to
rem Lemonade Server (it only accepts requests from localhost pages).
cd /d "%~dp0site"
start "" http://localhost:8080/
python -m http.server 8080 --bind 127.0.0.1
