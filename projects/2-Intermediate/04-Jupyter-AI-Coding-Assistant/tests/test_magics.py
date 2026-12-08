import jupyter_ai_assistant


def session():
    return jupyter_ai_assistant.get_session()


def test_debug_magic_uses_last_failed_cell_and_waits_for_approval(shell, capsys):
    shell.run_cell("values = [1, 2, 3]")
    shell.run_cell("total = sum(valuse)")          # NameError, recorded by the hook
    assert session().last_failure is not None
    shell.run_cell("%ai debug")
    pending = session().store.latest_pending()
    assert pending is not None and pending.code == "total = sum(values)"
    assert "total" not in shell.user_ns            # not executed yet

    shell.run_cell("%ai_run")
    assert shell.user_ns["total"] == 6
    assert session().store.get(pending.id).status == "executed"


def test_cell_magic_generate_and_reject(shell):
    shell.run_cell("%%ai generate\nplot a histogram")
    p = session().store.latest_pending()
    assert p is not None and "plt.hist" in p.code
    shell.run_cell(f"%ai_reject {p.id}")
    assert session().store.get(p.id).status == "rejected"


def test_explain_defaults_to_previous_cell(shell, capsys):
    shell.run_cell("def area(r):\n    return 3.14159 * r * r")
    shell.run_cell("%ai explain")
    resp = session().last_response
    assert resp.action.value == "explain" and "area()" in resp.explanation


def test_explicit_cell_and_context_excludes_assistant_cells(shell):
    shell.run_cell("a = 1")
    shell.run_cell("%ai explain")
    from jupyter_ai_assistant.context import collect_context

    ctx = collect_context(shell)
    assert all("run_line_magic('ai'" not in c.source for c in ctx.previous_cells)
    assert any(v.name == "a" for v in ctx.variables)


def test_bad_action_prints_usage(shell, capsys):
    shell.run_cell("%ai refactor")
    assert "Unknown action" in capsys.readouterr().out


def test_approval_bar_widget_runs_code(shell):
    from jupyter_ai_assistant.ui import ApprovalBar

    s = session()
    s.store.add("w1", "generate", "widget_ran = 'yes'")
    bar = ApprovalBar(s, "w1")
    bar.run_btn.click()
    assert shell.user_ns["widget_ran"] == "yes"
    assert bar.run_btn.disabled and "Executed" in bar.status.value


def test_panel_builds_and_asks(shell):
    from jupyter_ai_assistant.ui import AssistantPanel

    shell.run_cell("nums = [3, 1, 2]")
    panel = AssistantPanel(session())
    assert "nums = [3, 1, 2]" in panel.code.value
    panel.action.value = "explain"
    panel.ask_btn.click()
    assert panel.busy.value == ""
