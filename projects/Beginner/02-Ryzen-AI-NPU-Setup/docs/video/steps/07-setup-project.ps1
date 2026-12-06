# Project venv (orchestrator + iGPU stage). The NPU stage runs in the Ryzen AI venv automatically (npu.python = "auto").
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install -q -e ".[directml,dev]" 2>$null
.\.venv\Scripts\hybrid-ai models
.\.venv\Scripts\hybrid-ai devices
