"""LLM backends: Lemonade Server (OpenAI-compatible) and an offline mock.

The mock exists so the demo notebook and the test suite run on any machine.
Its replies are rule-based, deterministic and always labelled as mock output.
"""

from __future__ import annotations

import ast
import logging
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from .config import Settings
from .schemas import Action, AssistRequest, Usage

log = logging.getLogger(__name__)


@dataclass
class Completion:
    text: str
    model: str
    backend: str
    usage: Usage
    latency_ms: float


class LLMBackend(Protocol):
    name: str

    def complete(self, messages: list[dict[str, str]], request: AssistRequest) -> Completion: ...


# --------------------------------------------------------------------------- Lemonade


class LemonadeBackend:
    """Talks to Lemonade Server through the OpenAI Python SDK."""

    name = "lemonade"

    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=settings.lemonade_base_url,
                api_key=settings.lemonade_api_key,
                timeout=settings.request_timeout,
                max_retries=1,
            )
        self.client = client

    def complete(self, messages: list[dict[str, str]], request: AssistRequest) -> Completion:
        start = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.settings.model,
            messages=messages,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        usage = Usage(
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
            total_tokens=getattr(u, "total_tokens", 0) or 0,
        )
        return Completion(text=text, model=resp.model or self.settings.model, backend=self.name,
                          usage=usage, latency_ms=latency_ms)


def probe_lemonade(settings: Settings, timeout: float = 2.0) -> tuple[bool, list[str]]:
    """Return (reachable, model ids) for the configured Lemonade Server."""
    url = settings.lemonade_base_url.rstrip("/") + "/models"
    try:
        r = httpx.get(url, timeout=timeout, headers={"Authorization": f"Bearer {settings.lemonade_api_key}"})
        r.raise_for_status()
        data = r.json().get("data", [])
        return True, [m.get("id", "") for m in data if isinstance(m, dict)]
    except Exception as exc:  # noqa: BLE001 - any failure means "not reachable"
        log.debug("Lemonade probe failed: %s", exc)
        return False, []


# --------------------------------------------------------------------------- Mock


class MockBackend:
    """Deterministic, offline stand-in for a real model. Used for demos and tests."""

    name = "mock"
    model = "mock-coder"

    def complete(self, messages: list[dict[str, str]], request: AssistRequest) -> Completion:
        start = time.perf_counter()
        handler = {
            Action.explain: self._explain,
            Action.debug: self._debug,
            Action.optimize: self._optimize,
            Action.generate: self._generate,
        }[request.action]
        text = "_[mock backend — start Lemonade Server for real model output]_\n\n" + handler(request)
        prompt_chars = sum(len(m["content"]) for m in messages)
        usage = Usage(prompt_tokens=prompt_chars // 4, completion_tokens=len(text) // 4)
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        return Completion(text=text, model=self.model, backend=self.name, usage=usage,
                          latency_ms=(time.perf_counter() - start) * 1000)

    # -- explain -----------------------------------------------------------
    def _explain(self, req: AssistRequest) -> str:
        try:
            tree = ast.parse(req.code or "")
        except SyntaxError as exc:
            return f"The cell does not parse: **SyntaxError** on line {exc.lineno}: `{exc.msg}`."
        imports, funcs, loops, assigns = set(), [], 0, []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.append(node.name)
            elif isinstance(node, (ast.For, ast.While, ast.comprehension)):
                loops += 1
        for node in tree.body:
            if isinstance(node, ast.Assign):
                assigns += [t.id for t in node.targets if isinstance(t, ast.Name)]
        lines = ["**What this cell does**", ""]
        if imports:
            lines.append(f"- Imports: {', '.join(f'`{i}`' for i in sorted(imports))}.")
        if funcs:
            lines.append(f"- Defines function(s): {', '.join(f'`{f}()`' for f in funcs)}.")
        if assigns:
            lines.append(f"- Creates top-level variable(s): {', '.join(f'`{a}`' for a in assigns)}.")
        if loops:
            lines.append(f"- Contains {loops} loop(s)/comprehension(s); with large inputs these are the hot path.")
        if len(lines) == 2:
            lines.append("- A short expression or statement with no definitions.")
        lines += ["", "Ask for **optimize** to vectorize the loops, or **debug** if it raises."]
        return "\n".join(lines)

    # -- debug -------------------------------------------------------------
    def _debug(self, req: AssistRequest) -> str:
        err = req.context.last_error or ""
        code = req.code or ""
        m = re.search(r"NameError: name '(\w+)' is not defined", err)
        if m:
            name = m.group(1)
            fixed = code
            close = _closest_name(name, req)
            if close:
                fixed = re.sub(rf"\b{re.escape(name)}\b", close, code)
                diag = f"`{name}` is a typo for `{close}`, which exists in the kernel."
            else:
                diag = f"`{name}` is used before it is defined."
            return f"**Diagnosis:** {diag}\n\nPython raised `NameError` because the name was never assigned.\n\n```python\n{fixed.strip()}\n```"
        if "ZeroDivisionError" in err:
            fixed = re.sub(r"/\s*len\((\w+)\)", r"/ max(len(\1), 1)", code)
            return ("**Diagnosis:** a division by zero, most likely from averaging an empty collection.\n\n"
                    "Guard the denominator so an empty input returns 0 instead of crashing.\n\n"
                    f"```python\n{fixed.strip()}\n```")
        m = re.search(r"IndexError: (list|index) .*out of (range|bounds)", err)
        if m or "IndexError" in err:
            fixed = re.sub(r"range\(len\((\w+)\)\s*\+\s*1\)", r"range(len(\1))", code)
            fixed = re.sub(r"range\(1,\s*len\((\w+)\)\s*\+\s*1\)", r"range(1, len(\1))", fixed)
            return ("**Diagnosis:** an off-by-one index — the loop reads one element past the end.\n\n"
                    "Python sequences are indexed `0 .. len-1`.\n\n"
                    f"```python\n{fixed.strip()}\n```")
        if err:
            last = err.strip().splitlines()[-1]
            return f"**Diagnosis:** the cell raised `{last}`.\n\nThe mock backend only recognises common errors; run Lemonade for a full analysis."
        return "No error was recorded for this cell. Run it first, then ask **debug** again."

    # -- optimize ----------------------------------------------------------
    def _optimize(self, req: AssistRequest) -> str:
        code = req.code or ""
        if re.search(r"for .* in range", code) and ("**" in code or "sqrt" in code or "dist" in code.lower()):
            return (
                "The nested Python loops compute pairwise distances one element at a time "
                "(O(n²) interpreter steps). Broadcasting does the same arithmetic in one tensor "
                "operation, and on a ROCm build PyTorch runs it on the Radeon GPU.\n\n"
                "Changes:\n- Replace the loops with `torch.cdist` (identical Euclidean result).\n"
                "- Select the GPU when available, fall back to CPU otherwise.\n\n"
                "```python\nimport numpy as np\nimport torch\n\n"
                "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n\n"
                "def pairwise_distances(points):\n"
                "    pts = torch.as_tensor(np.asarray(points), dtype=torch.float32, device=device)\n"
                "    # exact mode: the default matmul shortcut loses float32 precision near zero\n"
                "    d = torch.cdist(pts, pts, compute_mode=\"donot_use_mm_for_euclid_dist\")\n"
                "    return d.cpu().numpy()\n\n"
                "dist = pairwise_distances(points)\n"
                "print(dist.shape, f\"on {device}\")\n```"
            )
        if re.search(r"for .* in", code) and ".append(" in code:
            return ("The loop builds a list with `.append`. A list comprehension avoids the repeated "
                    "attribute lookup and is typically 1.5–2× faster; for numeric data, NumPy is faster still.\n\n"
                    "The mock backend cannot rewrite arbitrary code — connect Lemonade for a full rewrite.")
        return "No obvious hot loop found. Profile with `%timeit` or `%prun` first to find the bottleneck."

    # -- generate ----------------------------------------------------------
    def _generate(self, req: AssistRequest) -> str:
        ask = (req.instruction + " " + req.code).lower()
        if any(k in ask for k in ("matmul", "matrix", "gpu", "benchmark", "tensor")):
            return (
                "This benchmarks a large matrix multiply on the GPU (ROCm/HIP via `torch.cuda`) "
                "and on the CPU, synchronising before reading the clock so the timing is honest.\n\n"
                "```python\nimport time\nimport torch\n\n"
                "def bench(device, n=4096, repeats=5):\n"
                "    a = torch.randn(n, n, device=device)\n"
                "    b = torch.randn(n, n, device=device)\n"
                "    (a @ b)  # warm-up\n"
                "    if device.type == \"cuda\":\n"
                "        torch.cuda.synchronize()\n"
                "    start = time.perf_counter()\n"
                "    for _ in range(repeats):\n"
                "        a @ b\n"
                "    if device.type == \"cuda\":\n"
                "        torch.cuda.synchronize()\n"
                "    secs = (time.perf_counter() - start) / repeats\n"
                "    return 2 * n**3 / secs / 1e12  # TFLOP/s\n\n"
                "devices = [torch.device(\"cpu\")]\n"
                "if torch.cuda.is_available():\n"
                "    devices.append(torch.device(\"cuda\"))\n"
                "for d in devices:\n"
                "    name = torch.cuda.get_device_name(0) if d.type == \"cuda\" else \"CPU\"\n"
                "    print(f\"{name:>30}: {bench(d):6.2f} TFLOP/s\")\n```"
            )
        if any(k in ask for k in ("plot", "chart", "histogram", "visual")):
            return ("A histogram of a NumPy array with matplotlib.\n\n"
                    "```python\nimport numpy as np\nimport matplotlib.pyplot as plt\n\n"
                    "data = np.random.default_rng(0).normal(size=10_000)\n"
                    "plt.hist(data, bins=50)\nplt.title(\"Distribution\")\nplt.show()\n```")
        return ("Here is a starting skeleton; connect Lemonade for code tailored to your request.\n\n"
                "```python\ndef solve(data):\n    \"\"\"TODO: implement.\"\"\"\n    return data\n\n"
                "result = solve([1, 2, 3])\nresult\n```")


def _closest_name(name: str, req: AssistRequest) -> str | None:
    import difflib

    candidates = [v.name for v in req.context.variables]
    candidates += re.findall(r"\b([A-Za-z_]\w*)\s*=", req.code or "")
    matches = difflib.get_close_matches(name, candidates, n=1, cutoff=0.6)
    return matches[0] if matches else None


# --------------------------------------------------------------------------- selection


def select_backend(settings: Settings) -> LLMBackend:
    if settings.backend == "mock":
        return MockBackend()
    if settings.backend == "lemonade":
        return LemonadeBackend(settings)
    reachable, _ = probe_lemonade(settings)
    if reachable:
        return LemonadeBackend(settings)
    log.warning("Lemonade not reachable at %s; using mock backend", settings.lemonade_base_url)
    return MockBackend()
