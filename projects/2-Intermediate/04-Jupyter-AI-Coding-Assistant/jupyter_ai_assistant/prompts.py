"""Prompt builder: turns an AssistRequest into chat messages, and parses replies."""

from __future__ import annotations

import re

from .schemas import Action, AssistRequest, NotebookContext

SYSTEM_PROMPT = """\
You are a coding assistant embedded in a JupyterLab notebook. You help a data \
scientist explain, debug, optimize and generate Python code.

Rules:
- Be concise and concrete. Refer to the user's actual variable names.
- When you propose code, give exactly ONE fenced ```python block containing \
complete, runnable cell code. Put all explanation outside the block.
- The user reviews your code before it runs. Never claim you executed anything.
- Do not delete files, install packages, or make network calls unless the user asked.
- For PyTorch, write device-agnostic code: \
`device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`. \
On AMD ROCm builds, torch.cuda maps to HIP, so this selects the Radeon GPU.
"""

ACTION_INSTRUCTIONS: dict[Action, str] = {
    Action.explain: (
        "Explain what the selected cell does, step by step, in plain language. "
        "Point out anything surprising or risky. Only include a code block if a small "
        "illustrative change helps."
    ),
    Action.debug: (
        "Find the bug in the selected cell. Use the error traceback if one is given. "
        "Start with a one-sentence diagnosis, then explain the cause, then give the "
        "corrected cell as a python code block."
    ),
    Action.optimize: (
        "Make the selected cell faster or more memory-efficient while keeping its "
        "results identical. Prefer vectorization (NumPy/pandas/PyTorch) over Python "
        "loops and use the GPU when it is available and worthwhile. Explain each change "
        "and give the full optimized cell as a python code block."
    ),
    Action.generate: (
        "Write new notebook code that fulfils the user's request. Reuse variables that "
        "already exist in the notebook when relevant. Give a short explanation and the "
        "code as one python code block."
    ),
}

_CODE_BLOCK_RE = re.compile(r"```[ \t]*(?:python|py|python3|ipython)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n... [truncated {len(text) - limit} chars] ...\n{text[-tail:]}"


def render_context(ctx: NotebookContext, budget: int) -> str:
    """Render notebook context as markdown sections, staying within a character budget.

    Priority order when trimming: error > environment > variables > history.
    """
    sections: list[str] = []

    env = ctx.environment
    env_lines = [f"- Python {env.python}" if env.python else None]
    if env.torch:
        accel = env.accelerator + (f" ({env.device_name})" if env.device_name else "")
        rocm = f", ROCm/HIP {env.rocm}" if env.rocm else ""
        env_lines.append(f"- PyTorch {env.torch}{rocm}; accelerator: {accel}")
    if env.packages:
        env_lines.append("- Packages: " + ", ".join(f"{k} {v}" for k, v in sorted(env.packages.items())))
    env_lines = [line for line in env_lines if line]
    if env_lines:
        sections.append("### Environment\n" + "\n".join(env_lines))

    if ctx.last_error:
        sections.append("### Most recent error\n```\n" + _truncate(ctx.last_error, budget // 3) + "\n```")

    if ctx.variables:
        var_lines = [f"- `{v.name}`: {v.type}" + (f" — {v.summary}" if v.summary else "") for v in ctx.variables]
        sections.append("### Variables in the kernel\n" + _truncate("\n".join(var_lines), budget // 4))

    used = sum(len(s) for s in sections)
    remaining = max(budget - used, 0)
    if ctx.previous_cells and remaining > 200:
        # Newest cells are most relevant: add from the end until the budget runs out.
        chosen: list[str] = []
        for cell in reversed(ctx.previous_cells):
            label = f"In [{cell.index}]" if cell.index is not None else "Cell"
            block = f"{label}:\n```python\n{cell.source.strip()}\n```"
            if len(block) > remaining:
                break
            chosen.append(block)
            remaining -= len(block)
        if chosen:
            sections.append("### Earlier notebook cells (oldest first)\n" + "\n\n".join(reversed(chosen)))

    return "\n\n".join(sections)


def build_messages(req: AssistRequest, max_context_chars: int = 12000) -> list[dict[str, str]]:
    parts = [f"## Task: {req.action.value}", ACTION_INSTRUCTIONS[req.action]]
    if req.instruction.strip():
        parts.append(f"## User request\n{req.instruction.strip()}")
    if req.code.strip():
        parts.append("## Selected cell\n```python\n" + _truncate(req.code.strip(), max_context_chars // 2) + "\n```")
    elif req.action is not Action.generate:
        parts.append("## Selected cell\n(empty)")

    context = render_context(req.context, max_context_chars // 2)
    if context:
        parts.append("## Notebook context\n" + context)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def extract_code(text: str) -> str | None:
    """Return the largest fenced Python block in a model reply, if any."""
    blocks = [b.strip("\n") for b in _CODE_BLOCK_RE.findall(text)]
    blocks = [b for b in blocks if b.strip()]
    if not blocks:
        return None
    return max(blocks, key=len)


def strip_code(text: str, code: str | None) -> str:
    """Remove the proposed code block from the reply (it is shown separately).

    Other, smaller blocks (e.g. illustrative snippets) stay in the explanation.
    """
    if not code:
        return text.strip()

    def _drop(match: re.Match[str]) -> str:
        return "" if match.group(1).strip("\n") == code else match.group(0)

    cleaned = _CODE_BLOCK_RE.sub(_drop, text, count=0)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()
