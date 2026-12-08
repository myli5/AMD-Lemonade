#!/usr/bin/env bash
# Starts the backend (demo mode) and the Streamlit UI.  Usage: scripts/run_demo.sh [--real]
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements-dev.txt
[ "${1:-}" = "--real" ] || export DEMO_MODE=true
.venv/bin/uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8080 &
BACKEND=$!
trap 'kill $BACKEND' EXIT
echo "Backend:  http://localhost:8080/docs"
echo "Frontend: http://localhost:8501"
.venv/bin/streamlit run frontend/streamlit_app.py --server.headless=true --browser.gatherUsageStats=false
