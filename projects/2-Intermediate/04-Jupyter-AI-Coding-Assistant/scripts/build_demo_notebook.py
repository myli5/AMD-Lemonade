"""Generate notebooks/demo.ipynb. Run with --execute to also run it (mock backend if Lemonade is offline)."""

import os
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "demo.ipynb"

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Jupyter AI Coding Assistant — demo

A local coding assistant for JupyterLab: **Lemonade Server** runs a Qwen Coder model on the
AMD Ryzen AI Max+ 395, a **FastAPI** service builds the prompts, and **PyTorch ROCm** runs the
approved code on the Radeon 8060S GPU.

**Request flow**
1. You pick a notebook cell → 2. ask to *explain / debug / optimize / generate* →
3. the extension collects the cell plus notebook context (earlier cells, variables, last error, GPU) →
4. FastAPI sends a structured prompt to Lemonade → 5. the model answers →
6. the proposed code appears here → 7. **you review and approve it** → 8. it runs in this kernel (on the GPU when available).

> Without Lemonade running, the API falls back to a clearly labelled **mock backend** so this notebook still runs end to end."""),
    md("## 1 · Load the extension and start the assistant API"),
    code("%load_ext jupyter_ai_assistant"),
    code("""# Starts the FastAPI service inside this kernel. In production run it separately
# (`jupyter-ai-assistant-server` or Docker Compose) and set ASSISTANT_API_URL instead.
%ai_start"""),
    code("%ai_status"),
    md("## 2 · Explain — select a cell and ask what it does\nA deliberately slow pairwise-distance computation:"),
    code("""import numpy as np

rng = np.random.default_rng(0)
points = rng.random((300, 3))

def slow_pairwise(points):
    n = len(points)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist[i, j] = np.sqrt(((points[i] - points[j]) ** 2).sum())
    return dist"""),
    code("%ai explain"),
    md("""## 3 · Optimize — the model proposes code, nothing runs yet
`%ai` without `--cell` works on the previous cell; `--cell N` picks `In [N]`."""),
    code("%ai optimize use the GPU if available"),
    md("""## 4 · Review and approve
Click **Approve & Run** above (or **Edit** first), or approve from code with `%ai_run <id>`.
`%ai_run` with no id approves the most recent pending proposal."""),
    code("%ai_run"),
    code("""import time

t0 = time.perf_counter(); d_slow = slow_pairwise(points); t_slow = time.perf_counter() - t0
t0 = time.perf_counter(); d_fast = pairwise_distances(points); t_fast = time.perf_counter() - t0
print(f"loops: {t_slow*1000:8.1f} ms")
print(f"fast : {t_fast*1000:8.1f} ms  ({t_slow/t_fast:,.0f}x)")
print("same result:", np.allclose(d_slow, d_fast, atol=1e-4))
# Note: with a real model the function name may differ - adjust to whatever it proposed."""),
    md("## 5 · Debug — the assistant sees the traceback of the failing cell"),
    code("""values = [4, 8, 15, 16, 23, 42]
total = sum(valeus)
total""", metadata={"tags": ["raises-exception"]}),
    code("%ai debug"),
    code("%ai_run\ntotal"),
    md("## 6 · Generate — describe what you want in the cell body"),
    code("""%%ai generate
Benchmark a large matrix multiply with PyTorch on the GPU (ROCm) and on the CPU, and print TFLOP/s for each."""),
    code("%ai_run"),
    md("""## 7 · The assistant panel
`%ai_panel` opens the interactive assistant in JupyterLab's right sidebar (needs `sidecar`;
otherwise it shows inline). Pick a cell from the dropdown, choose an action, review, approve."""),
    code("%ai_panel"),
    md("## 8 · Monitoring\nThe API exports Prometheus metrics; Docker Compose wires them into Grafana."),
    code("""import httpx
from jupyter_ai_assistant import get_session

metrics = httpx.get(get_session().client.base_url + "/metrics").text
for line in metrics.splitlines():
    if line.startswith(("assistant_requests_total", "assistant_tokens_total")):
        print(line)"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"},
    "language_info": {"name": "python"},
})

if "--execute" in sys.argv:
    from nbclient import NotebookClient

    os.environ.setdefault("ASSISTANT_API_PORT", "8799")
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()

nbf.write(nb, OUT)
print(f"wrote {OUT}")
