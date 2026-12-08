"""IPython magics — the notebook integration layer.

    %ai explain|debug|optimize|generate [--cell N] [--insert] [--no-context] [instruction ...]
    %%ai <action> [...]          cell body is the code (or, for generate, the request)
    %ai_run [id]                 approve and execute a proposal (latest if no id)
    %ai_reject [id]              discard a proposal
    %ai_panel [--inline]         open the interactive assistant (right sidebar if `sidecar` is installed)
    %ai_status                   API, model and GPU status
    %ai_start                    start the assistant API inside this kernel (background thread)
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional

from IPython.core.magic import Magics, line_cell_magic, line_magic, magics_class
from IPython.display import Markdown, display

from .client import AssistantClient, AssistantAPIError
from .config import get_settings
from .context import cell_history, collect_context, format_exception, is_assistant_cell
from .executor import ProposalStore
from .gpu import describe as describe_gpu, detect_gpu
from .schemas import Action, AssistResponse, CellInfo

USAGE = __doc__


@dataclass
class FailedCell:
    index: int
    source: str
    error: str


class AssistantSession:
    """Per-kernel state: proposals, the API client and the most recent failing cell."""

    def __init__(self, shell, client: Optional[AssistantClient] = None):
        self.shell = shell
        self.store = ProposalStore()
        self._client = client
        self.last_failure: Optional[FailedCell] = None
        self.last_response: Optional[AssistResponse] = None
        self.bars: dict = {}  # proposal id -> ApprovalBar, so %ai_run/%ai_reject can update the buttons

    def lock_bar(self, pid: str, message: str) -> None:
        bar = self.bars.get(pid)
        if bar is not None:
            bar._lock(message)

    @property
    def client(self) -> AssistantClient:
        if self._client is None:
            self._client = AssistantClient()
        return self._client

    def reset_client(self, base_url: Optional[str] = None) -> None:
        self._client = AssistantClient(base_url) if base_url else None

    # -- kernel hooks ------------------------------------------------------
    def post_run_cell(self, result) -> None:
        err = result.error_in_exec
        if err is None:
            return
        src = getattr(result.info, "raw_cell", "") or ""
        if is_assistant_cell(src):
            return
        self.last_failure = FailedCell(index=result.execution_count, source=src, error=format_exception(err))

    # -- cells -------------------------------------------------------------
    def selectable_cells(self) -> list[CellInfo]:
        return [c for c in cell_history(self.shell) if not is_assistant_cell(c.source)]

    def cell_source(self, index: int) -> str:
        history = self.shell.user_ns.get("In", [])
        if not 0 < index < len(history):
            raise ValueError(f"No executed cell In [{index}]")
        return history[index]

    def previous_cell(self) -> Optional[CellInfo]:
        current = self.shell.execution_count
        cells = [c for c in self.selectable_cells() if c.index is not None and c.index < current]
        return cells[-1] if cells else None

    # -- requests ----------------------------------------------------------
    def ask(self, action: str, code: str = "", instruction: str = "",
            selected_index: Optional[int] = None, use_context: bool = True) -> AssistResponse:
        s = get_settings()
        fail = self.last_failure
        error = None
        if fail and ((selected_index is not None and selected_index == fail.index)
                     or (code.strip() and code.strip() == fail.source.strip())):
            error = fail.error
        if use_context:
            ctx = collect_context(self.shell, selected_index, s.max_history_cells, error=error)
        else:
            ctx = None
            if error:
                from .schemas import NotebookContext
                ctx = NotebookContext(last_error=error)
        resp = self.client.assist(action, code=code, instruction=instruction, context=ctx)
        self.last_response = resp
        if resp.code:
            self.store.add(resp.id, resp.action.value, resp.code, resp.warnings)
        return resp

    # -- status ------------------------------------------------------------
    def device_label(self) -> str:
        g = detect_gpu()
        return f"{g.device_name} ({g.accelerator.upper()})" if g.available else "CPU"

    def status_html(self) -> str:
        try:
            h = self.client.health()
            api = (f"<b>{html.escape(h.model)}</b> via {h.backend}"
                   + ("" if h.lemonade_reachable else " <span style='color:#d9a400'>(Lemonade offline)</span>"))
        except Exception as exc:  # noqa: BLE001
            api = f"<span style='color:#c0392b'>API offline: {html.escape(str(exc))[:120]}</span>"
        return f"<div style='font-size:12px'>🤖 {api} &nbsp;·&nbsp; 🖥️ {html.escape(self.device_label())}</div>"


def _parse_args(line: str) -> tuple[str, dict, str]:
    tokens = line.split()
    if not tokens:
        raise ValueError("Missing action. " + USAGE)
    action = tokens[0].lower()
    if action not in {a.value for a in Action}:
        raise ValueError(f"Unknown action {action!r}; choose from explain, debug, optimize, generate.")
    opts = {"cell": None, "insert": False, "context": True}
    rest: list[str] = []
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t == "--cell" and i + 1 < len(tokens):
            opts["cell"] = int(tokens[i + 1].strip("[]"))
            i += 2
            continue
        if t == "--insert":
            opts["insert"] = True
        elif t == "--no-context":
            opts["context"] = False
        else:
            rest.append(t)
        i += 1
    return action, opts, " ".join(rest)


@magics_class
class AssistantMagics(Magics):
    def __init__(self, shell, session: AssistantSession):
        super().__init__(shell)
        self.session = session

    @line_cell_magic
    def ai(self, line: str, cell: Optional[str] = None):
        """Ask the assistant. See %ai_help for syntax."""
        try:
            action, opts, instruction = _parse_args(line)
        except ValueError as exc:
            print(exc)
            return

        s = self.session
        selected = opts["cell"]
        if cell is not None:
            if action == "generate":
                instruction = (instruction + "\n" + cell).strip()
                code = ""
            else:
                code = cell
        elif selected is not None:
            code = s.cell_source(selected)
        elif action == "generate":
            code = ""
        elif action == "debug" and s.last_failure is not None:
            selected, code = s.last_failure.index, s.last_failure.source
        else:
            prev = s.previous_cell()
            if prev is None:
                print("No previous cell to work on. Use `%%ai " + action + "` with code in the cell body.")
                return
            selected, code = prev.index, prev.source

        if selected is not None:
            display(Markdown(f"_Working on **In [{selected}]**…_"))
        try:
            resp = s.ask(action, code=code, instruction=instruction, selected_index=selected,
                         use_context=opts["context"])
        except AssistantAPIError as exc:
            print(f"⚠️  {exc}")
            return

        display(Markdown(response_markdown(resp)))
        if resp.code:
            if opts["insert"]:
                # Puts the code in a new cell below. The user still has to run it explicitly.
                self.shell.set_next_input(resp.code, replace=False)
                s.store.reject(resp.id)
                display(Markdown("_Code inserted into a new cell below — review it, then run it._"))
            else:
                display(ApprovalBar(s, resp.id))

    @line_magic
    def ai_run(self, line: str):
        """Approve and execute a proposal: %ai_run [id]  (defaults to the latest pending one)."""
        pid = line.strip()
        store = self.session.store
        if not pid:
            latest = store.latest_pending()
            if latest is None:
                print("No pending proposals.")
                return
            pid = latest.id
        try:
            p = store.get(pid)
            print(f"▶ Running approved proposal {pid} on {self.session.device_label()}")
            for warn in p.warnings:
                print(f"  ⚠ {warn}")
            self.session.lock_bar(pid, f"Approved via <code>%ai_run</code>")
            p = store.approve_and_run(pid, self.shell)
        except (KeyError, RuntimeError) as exc:
            print(exc)
            return
        self.session.lock_bar(pid, f"{'✅ Executed' if p.status == 'executed' else '❌ Failed'} via <code>%ai_run</code>")
        print(f"✔ {p.id}: {p.status}" + (f" — {p.error}" if p.error else ""))

    @line_magic
    def ai_reject(self, line: str):
        """Discard a proposal: %ai_reject [id]"""
        pid = line.strip() or (self.session.store.latest_pending().id if self.session.store.latest_pending() else "")
        if not pid:
            print("No pending proposals.")
            return
        try:
            self.session.store.reject(pid)
            self.session.lock_bar(pid, f"Rejected via <code>%ai_reject</code>")
            print(f"Rejected {pid}")
        except KeyError as exc:
            print(exc)

    @line_magic
    def ai_panel(self, line: str):
        """Open the interactive assistant panel (%ai_panel --inline to keep it in the notebook)."""
        show_panel(self.session, sidebar="--inline" not in line)

    @line_magic
    def ai_status(self, line: str):
        """Show API, model and GPU status."""
        try:
            h = self.session.client.health()
            print(f"Assistant API : {self.session.client.base_url}  (ok)")
            print(f"Backend       : {h.backend}  model={h.model}")
            print(f"Lemonade      : {h.lemonade_url}  reachable={h.lemonade_reachable}")
            if h.available_models:
                print(f"Models        : {', '.join(h.available_models[:8])}")
        except AssistantAPIError as exc:
            print(f"Assistant API : offline — {exc}")
        print(describe_gpu())

    @line_magic
    def ai_start(self, line: str):
        """Start the assistant API in this kernel (background thread). Options: --mock, --port N."""
        import os

        from .server import start_in_background

        parts = line.split()
        if "--mock" in parts:
            os.environ["ASSISTANT_BACKEND"] = "mock"
        port = int(parts[parts.index("--port") + 1]) if "--port" in parts else None
        url = start_in_background(port=port)
        self.session.reset_client(url)
        print(f"Assistant API running at {url}")

    @line_magic
    def ai_help(self, line: str):
        print(USAGE)


# imported late to avoid a cycle (ui type-hints AssistantSession)
from .ui import ApprovalBar, response_markdown, show_panel  # noqa: E402
