"""Jupyter AI coding assistant — local LLM (Lemonade Server) + AMD ROCm.

Load in a notebook with:  %load_ext jupyter_ai_assistant
"""

from __future__ import annotations

__version__ = "0.1.0"

_session = None


def load_ipython_extension(ipython) -> None:
    global _session
    from .magics import AssistantMagics, AssistantSession

    if _session is not None:
        _unregister(ipython)
    _session = AssistantSession(ipython)
    ipython.events.register("post_run_cell", _session.post_run_cell)
    ipython.register_magics(AssistantMagics(ipython, _session))
    print("AI assistant loaded: %ai explain|debug|optimize|generate · %ai_panel · %ai_status · %ai_help")


def unload_ipython_extension(ipython) -> None:
    global _session
    _unregister(ipython)
    _session = None


def _unregister(ipython) -> None:
    if _session is not None:
        try:
            ipython.events.unregister("post_run_cell", _session.post_run_cell)
        except ValueError:
            pass


def get_session():
    """The active AssistantSession (after %load_ext)."""
    return _session
