"""Generate notebooks/configure_assistant.ipynb: how to set up and configure the AI assistant.

    python scripts/build_config_notebook.py [--execute]

--execute runs it with the venv kernel (mock backend when Lemonade is offline) and saves the outputs.
"""

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "configure_assistant.ipynb"
KERNEL = "jupyter-ai-assistant"

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Configure the Jupyter AI Coding Assistant

This notebook goes through setting up the assistant and changing its configuration:

1. Check the environment (kernel, package, GPU)
2. See every setting and where it comes from
3. Configure the model backend (Lemonade Server, Qwen Coder)
4. Start the assistant API and check it
5. Run a test request
6. Change a setting and restart on a new port
7. Make the configuration permanent

> **One-time setup in a terminal** (already done for this kernel):
> ```bash
> python -m venv .venv && .venv\\Scripts\\activate
> pip install -e ".[jupyter,dev]"
> python -m ipykernel install --sys-prefix --name jupyter-ai-assistant --display-name "Python (AI assistant)"
> jupyter lab notebooks/configure_assistant.ipynb
> ```
> Then pick the **Python (AI assistant)** kernel."""),

    md("## 1 · Check the environment\nThis kernel must be the one that has the package installed."),
    code("""import sys
from pathlib import Path
import jupyter_ai_assistant
from jupyter_ai_assistant.gpu import describe

print("kernel python :", sys.executable.replace(str(Path.home()), "~"))   # ~ = your home folder
print("package       :", jupyter_ai_assistant.__version__)
print(describe())"""),

    md("""## 2 · Every setting and where it comes from
All settings are environment variables with defaults for a single machine.
`get_settings()` reads them again on each call, so you can change them from the notebook."""),
    code("""import os
from jupyter_ai_assistant.config import get_settings

ENV = {
    "lemonade_base_url": "LEMONADE_BASE_URL",   "lemonade_api_key": "LEMONADE_API_KEY",
    "model": "ASSISTANT_MODEL",                 "backend": "ASSISTANT_BACKEND",
    "temperature": "ASSISTANT_TEMPERATURE",     "max_tokens": "ASSISTANT_MAX_TOKENS",
    "request_timeout": "ASSISTANT_LLM_TIMEOUT", "api_host": "ASSISTANT_API_HOST",
    "api_port": "ASSISTANT_API_PORT",           "api_url": "ASSISTANT_API_URL",
    "max_context_chars": "ASSISTANT_MAX_CONTEXT_CHARS", "max_history_cells": "ASSISTANT_MAX_HISTORY_CELLS",
}

def show_settings():
    s = get_settings()
    print(f"{'variable':30} {'value':38} source")
    for attr, var in ENV.items():
        value = getattr(s, attr)
        source = "env" if os.environ.get(var) else "default"
        print(f"{var:30} {str(value)!s:38} {source}")

show_settings()"""),

    md("""## 3 · Configure the model backend
The assistant talks to **Lemonade Server** through its OpenAI-compatible API.
`ASSISTANT_BACKEND` picks the backend:

| value | behaviour |
|---|---|
| `auto` | use Lemonade when it answers, otherwise the offline **mock** backend (re-checked every 30 s) |
| `lemonade` | always Lemonade, never fall back |
| `mock` | always the canned offline answers |

Set these **before** starting the API: the API reads them when it starts."""),
    code("""import socket

def free_port():   # any port that nothing else is using
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]

os.environ.update({
    "LEMONADE_BASE_URL": "http://localhost:8000/api/v1",     # Lemonade on this machine (Docker: host.docker.internal)
    "ASSISTANT_MODEL": "Qwen3-Coder-30B-A3B-Instruct-GGUF",   # any model loaded in Lemonade
    "ASSISTANT_BACKEND": "auto",
    "ASSISTANT_TEMPERATURE": "0.2",                           # low = predictable code
    "ASSISTANT_MAX_TOKENS": "2048",
    "ASSISTANT_MAX_HISTORY_CELLS": "6",                        # earlier cells sent as context
    "ASSISTANT_API_PORT": str(free_port()),
})
show_settings()"""),
    code("""from jupyter_ai_assistant.llm import probe_lemonade

up, models = probe_lemonade(get_settings())
print("Lemonade reachable:", up)
print("Models loaded     :", models or "-")
if not up:
    print("\\nNot running, so 'auto' will use the mock backend. To use the real model:")
    print("  lemonade-server pull Qwen3-Coder-30B-A3B-Instruct-GGUF")
    print("  lemonade-server serve")"""),

    md("## 4 · Start the assistant API and check it"),
    code("%load_ext jupyter_ai_assistant"),
    code("%ai_start"),
    code("%ai_status"),
    code("""import httpx

health = httpx.get(get_settings().resolved_api_url + "/health").json()
health"""),

    md("## 5 · Run a test request\n`%ai explain` asks about the previous cell."),
    code("""def mean(values):
    total = 0
    for v in values:
        total += v
    return total / len(values)"""),
    code("%ai explain"),

    md("""## 6 · Change a setting
The running API keeps the settings it started with. To change one, update the variable and start
another API on a new port: `%ai_start` points this notebook at it. `--mock` forces the mock backend."""),
    code("""os.environ["ASSISTANT_TEMPERATURE"] = "0.0"
os.environ["ASSISTANT_MAX_HISTORY_CELLS"] = "3"
%ai_start --mock --port {free_port()}
%ai_status"""),
    code("""from jupyter_ai_assistant import get_session

# Or use an API that already runs elsewhere (jupyter-ai-assistant-server, Docker Compose):
# get_session().reset_client("http://localhost:8765")
print("This notebook now talks to:", get_session().client.base_url)"""),

    md("""## 7 · Make it permanent
Setting `os.environ` in a notebook only affects this kernel. To keep a configuration:

* **Shell / WSL**: `export ASSISTANT_MODEL=...` before `jupyter lab`, or before `jupyter-ai-assistant-server`
* **Windows**: `setx ASSISTANT_MODEL Qwen3-Coder-30B-A3B-Instruct-GGUF` (new terminals pick it up)
* **Docker Compose**: `cp .env.example .env`, edit it, `docker compose up --build`
* **Separate API**: run `jupyter-ai-assistant-server --port 8765` and set `ASSISTANT_API_URL` in the notebook

Next: open `demo.ipynb` to explain, optimize, debug and generate code with the assistant."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": KERNEL, "display_name": "Python (AI assistant)", "language": "python"},
    "language_info": {"name": "python"},
})

if "--execute" in sys.argv:
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=300, kernel_name=KERNEL, resources={"metadata": {"path": str(OUT.parent)}}).execute()

nbf.write(nb, OUT)
print(f"wrote {OUT}")
