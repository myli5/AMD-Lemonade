"""Context manager: collects the selected cell and relevant notebook state from the kernel."""

from __future__ import annotations

import platform
import sys
import traceback
import types
from typing import Any, Optional

from .gpu import detect_gpu
from .schemas import CellInfo, EnvironmentInfo, NotebookContext, VariableInfo

# Names IPython puts in the user namespace that are never interesting to the model.
_IPYTHON_NAMES = {"In", "Out", "get_ipython", "exit", "quit", "open"}
_TRACKED_PACKAGES = ("numpy", "pandas", "torch", "sklearn", "matplotlib", "scipy", "polars")
_MAX_VARIABLES = 30


def summarize_value(value: Any) -> str:
    """One-line description of a value: shape/dtype/device for arrays and tensors, etc."""
    mod = type(value).__module__.split(".")[0]
    try:
        if mod == "torch" and hasattr(value, "shape"):
            return f"shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device}"
        if mod == "numpy" and hasattr(value, "shape"):
            return f"shape={value.shape}, dtype={value.dtype}"
        if mod in ("pandas", "polars") and hasattr(value, "columns"):
            cols = list(value.columns)[:12]
            more = "" if len(value.columns) <= 12 else f" (+{len(value.columns) - 12} more)"
            return f"shape={value.shape}, columns={cols}{more}"
        if mod == "pandas" and hasattr(value, "dtype"):
            return f"len={len(value)}, dtype={value.dtype}"
        if isinstance(value, (list, tuple, set, dict)):
            sample = repr(value)
            sample = sample if len(sample) <= 60 else sample[:57] + "..."
            return f"len={len(value)}, {sample}"
        if isinstance(value, (int, float, bool, complex)):
            return repr(value)
        if isinstance(value, str):
            return repr(value if len(value) <= 60 else value[:57] + "...")
    except Exception:  # noqa: BLE001 - never let a weird object break context collection
        return ""
    return ""


def collect_variables(namespace: dict[str, Any], limit: int = _MAX_VARIABLES) -> list[VariableInfo]:
    out: list[VariableInfo] = []
    for name, value in namespace.items():
        if name.startswith("_") or name in _IPYTHON_NAMES:
            continue
        if isinstance(value, (types.ModuleType, type)):
            continue
        if callable(value) and not hasattr(value, "shape"):
            kind = "function" if isinstance(value, types.FunctionType) else type(value).__name__
            out.append(VariableInfo(name=name, type=kind))
        else:
            t = type(value)
            out.append(VariableInfo(name=name, type=f"{t.__module__}.{t.__qualname__}".replace("builtins.", ""),
                                    summary=summarize_value(value)))
        if len(out) >= limit:
            break
    return out


def format_exception(exc: BaseException) -> str:
    """Plain-text traceback with IPython's own frames removed to keep prompts short."""
    te = traceback.TracebackException.from_exception(exc)
    frames = [f for f in te.stack if "IPython" not in f.filename.replace("\\", "/").split("/")]
    te.stack = traceback.StackSummary.from_list(frames)
    return "".join(te.format()).strip()


def environment_info() -> EnvironmentInfo:
    g = detect_gpu()
    pkgs = {}
    for name in _TRACKED_PACKAGES:
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "__version__"):
            pkgs[name] = str(mod.__version__)
    return EnvironmentInfo(
        python=platform.python_version(), torch=g.torch_version, rocm=g.rocm_version,
        accelerator=g.accelerator, device_name=g.device_name, packages=pkgs,
    )


def cell_history(shell) -> list[CellInfo]:
    """All executed cells as CellInfo(index=execution count). Skips empty cells."""
    history = shell.user_ns.get("In", [])
    return [CellInfo(index=i, source=src) for i, src in enumerate(history) if i > 0 and src.strip()]


def is_assistant_cell(source: str) -> bool:
    s = source.lstrip()
    return s.startswith(("%ai", "%%ai", "get_ipython().run_line_magic('ai", "get_ipython().run_cell_magic('ai"))


def collect_context(shell, selected_index: Optional[int] = None, max_cells: int = 6,
                    error: Optional[str] = None) -> NotebookContext:
    """Collect notebook context relevant to the selected cell.

    Previous cells are those executed before the selected one (or the most recent
    ones if nothing is selected). Cells that only invoke the assistant are skipped.
    """
    cells = [c for c in cell_history(shell) if not is_assistant_cell(c.source)]
    if selected_index is not None:
        cells = [c for c in cells if c.index is not None and c.index < selected_index]
    return NotebookContext(
        previous_cells=cells[-max_cells:],
        variables=collect_variables(shell.user_ns),
        last_error=error,
        environment=environment_info(),
    )
