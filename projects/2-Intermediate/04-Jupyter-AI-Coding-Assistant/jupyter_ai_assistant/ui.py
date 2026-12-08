"""ipywidgets front end: response rendering, the approval bar and the assistant panel."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Optional

import ipywidgets as w
from IPython.display import Markdown, display

from .schemas import Action, AssistResponse

if TYPE_CHECKING:
    from .magics import AssistantSession

_ICONS = {"explain": "📖", "debug": "🐞", "optimize": "⚡", "generate": "✨"}


def response_markdown(resp: AssistResponse, include_code: bool = True) -> str:
    meta = (f"{_ICONS.get(resp.action.value, '')} **{resp.action.value.title()}** · `{resp.model}` "
            f"via {resp.backend} · {resp.latency_ms / 1000:.1f}s · {resp.usage.total_tokens} tokens")
    parts = [meta, "", resp.explanation or "_(no explanation)_"]
    if include_code and resp.code:
        parts += ["", f"**Proposed code** (proposal `{resp.id}` — not executed yet):", "",
                  f"```python\n{resp.code}\n```"]
    return "\n".join(parts)


def _warnings_html(warnings: list[str]) -> str:
    if not warnings:
        return ""
    items = "".join(f"<li>{html.escape(x)}</li>" for x in warnings)
    return ("<div style='border-left:4px solid #d9a400;background:rgba(217,164,0,.12);padding:4px 10px;"
            f"margin:4px 0'><b>Review before running:</b><ul style='margin:2px 0'>{items}</ul></div>")


class ApprovalBar(w.VBox):
    """Approve / edit / reject controls for one proposal. Nothing runs until Approve is clicked."""

    def __init__(self, session: "AssistantSession", proposal_id: str):
        self.session = session
        self.pid = proposal_id
        p = session.store.get(proposal_id)
        session.bars[proposal_id] = self

        self.warn = w.HTML(_warnings_html(p.warnings))
        self.editor = w.Textarea(value=p.code, layout=w.Layout(width="100%", height="220px", display="none"))
        self.editor.add_class("jaa-code")
        self.run_btn = w.Button(description="Approve & Run", button_style="success", icon="play",
                                tooltip="Execute this code in the kernel")
        self.edit_btn = w.ToggleButton(description="Edit", icon="pencil", tooltip="Edit before running")
        self.reject_btn = w.Button(description="Reject", button_style="danger", icon="times")
        self.status = w.HTML(f"<span style='opacity:.7'>Proposal <code>{p.id}</code> pending review"
                             f" — or run <code>%ai_run {p.id}</code></span>")
        self.out = w.Output()

        self.run_btn.on_click(self._run)
        self.reject_btn.on_click(self._reject)
        self.edit_btn.observe(self._toggle_edit, "value")
        buttons = w.HBox([self.run_btn, self.edit_btn, self.reject_btn, self.status],
                         layout=w.Layout(align_items="center"))
        super().__init__([self.warn, self.editor, buttons, self.out])

    def _toggle_edit(self, change) -> None:
        self.editor.layout.display = "block" if change["new"] else "none"

    def _lock(self, message: str) -> None:
        for b in (self.run_btn, self.edit_btn, self.reject_btn):
            b.disabled = True
        self.editor.disabled = True
        self.status.value = message

    def _run(self, _btn) -> None:
        edited = self.editor.value if self.edit_btn.value else None
        self._lock(f"Running <code>{self.pid}</code>…")
        with self.out:
            try:
                p = self.session.store.approve_and_run(self.pid, self.session.shell, code=edited)
            except Exception as exc:  # noqa: BLE001
                self.status.value = f"<span style='color:#c0392b'>{html.escape(str(exc))}</span>"
                return
        if p.status == "executed":
            self.status.value = f"✅ Executed <code>{p.id}</code> on {self.session.device_label()}"
        else:
            self.status.value = f"<span style='color:#c0392b'>❌ {html.escape(p.error or 'failed')}</span>"

    def _reject(self, _btn) -> None:
        self.session.store.reject(self.pid)
        self._lock(f"Rejected <code>{self.pid}</code>")


class AssistantPanel(w.VBox):
    """Interactive assistant: pick a cell, choose an action, review the answer, approve the code."""

    def __init__(self, session: "AssistantSession"):
        self.session = session
        self.header = w.HTML()
        self.cell_picker = w.Dropdown(description="Cell", layout=w.Layout(width="100%"))
        self.refresh_btn = w.Button(icon="refresh", tooltip="Reload notebook cells", layout=w.Layout(width="40px"))
        self.code = w.Textarea(placeholder="Selected cell code (editable)",
                               layout=w.Layout(width="100%", height="160px"))
        self.action = w.ToggleButtons(options=[(a.value.title(), a.value) for a in Action], value="explain")
        self.instruction = w.Text(placeholder="Optional instruction, e.g. 'use pandas' or 'plot the result'",
                                  layout=w.Layout(width="100%"))
        self.ask_btn = w.Button(description="Ask assistant", button_style="primary", icon="paper-plane")
        self.busy = w.HTML()
        self.result = w.Output(layout=w.Layout(width="100%"))

        self.refresh_btn.on_click(lambda _: self.refresh())
        self.cell_picker.observe(self._on_pick, "value")
        self.ask_btn.on_click(self._ask)

        super().__init__([
            self.header,
            w.HBox([self.cell_picker, self.refresh_btn], layout=w.Layout(width="100%")),
            self.code, self.action, self.instruction,
            w.HBox([self.ask_btn, self.busy], layout=w.Layout(align_items="center")),
            self.result,
        ], layout=w.Layout(width="100%", padding="4px"))
        self.refresh()

    # -- state -------------------------------------------------------------
    def refresh(self) -> None:
        cells = self.session.selectable_cells()
        options = [("(new code / free-form request)", None)]
        for c in reversed(cells):
            first = c.source.strip().splitlines()[0] if c.source.strip() else ""
            options.append((f"In [{c.index}]: {first[:60]}", c.index))
        self.cell_picker.options = options
        self.cell_picker.value = cells[-1].index if cells else None
        self._on_pick({"new": self.cell_picker.value})
        self.header.value = self.session.status_html()

    def _on_pick(self, change) -> None:
        idx = change["new"]
        src = self.session.cell_source(idx) if idx is not None else ""
        self.code.value = src
        fail = self.session.last_failure
        if fail and idx == fail.index:
            self.action.value = "debug"
        elif idx is None:
            self.action.value = "generate"

    # -- request -----------------------------------------------------------
    def _ask(self, _btn) -> None:
        self.ask_btn.disabled = True
        self.busy.value = "<i>Thinking… (local model)</i>"
        self.result.clear_output()
        try:
            resp = self.session.ask(self.action.value, code=self.code.value,
                                    instruction=self.instruction.value, selected_index=self.cell_picker.value)
            with self.result:
                display(Markdown(response_markdown(resp, include_code=True)))
                if resp.code:
                    display(ApprovalBar(self.session, resp.id))
            self.busy.value = ""
        except Exception as exc:  # noqa: BLE001
            self.busy.value = f"<span style='color:#c0392b'>{html.escape(str(exc))}</span>"
        finally:
            self.ask_btn.disabled = False


def show_panel(session: "AssistantSession", sidebar: bool = True) -> Optional[AssistantPanel]:
    """Display the panel in JupyterLab's right sidebar (needs `sidecar`), else inline."""
    panel = AssistantPanel(session)
    if sidebar:
        try:
            from sidecar import Sidecar

            sc = Sidecar(title="AI Assistant", anchor="right")
            with sc:
                display(panel)
            return panel
        except ImportError:
            pass
    display(panel)
    return panel
