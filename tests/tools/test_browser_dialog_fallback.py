"""browser_dialog falls back to agent-browser's dialog command (hermes-mods): dialogs in any tab."""
from __future__ import annotations

import json

import tools.browser_dialog_tool as bd
import tools.browser_tool as bt
from tools import browser_tool_session as bt_session


class _Reg:
    def __init__(self, sup=None):
        self.sup = sup

    def get(self, key):
        return self.sup


class _Sup:
    def respond_to_dialog(self, **kw):
        return {"ok": False, "error": "no dialog is currently open"}


def _record(monkeypatch, result):
    calls = []
    monkeypatch.setattr(bt, "_last_session_key", lambda task_id: f"session::{task_id}")
    monkeypatch.setattr(bt_session, "_run_browser_command",
                        lambda task_id, command, args=None, timeout=None: calls.append((task_id, command, args)) or result)
    return calls


def test_no_supervisor_answers_through_agent_browser(monkeypatch):
    monkeypatch.setattr(bd, "SUPERVISOR_REGISTRY", _Reg())
    calls = _record(monkeypatch, {"success": True, "data": {"accepted": True, "lifecycle": {}}})
    out = json.loads(bd.browser_dialog(action="accept", prompt_text="Hermes", task_id="t"))
    assert out["success"] is True and out["via"] == "agent-browser"
    assert "lifecycle" not in out["dialog"]
    assert calls == [("session::t", "dialog", ["accept", "Hermes"])]


def test_supervisor_without_dialog_falls_back(monkeypatch):
    monkeypatch.setattr(bd, "SUPERVISOR_REGISTRY", _Reg(_Sup()))
    calls = _record(monkeypatch, {"success": True, "data": {}})
    out = json.loads(bd.browser_dialog(action="dismiss", task_id="t"))
    assert out["success"] is True and calls[0][2] == ["dismiss"]


def test_both_paths_fail_reports_agent_browser_error(monkeypatch):
    monkeypatch.setattr(bd, "SUPERVISOR_REGISTRY", _Reg(_Sup()))
    _record(monkeypatch, {"success": False, "error": "no dialog"})
    out = json.loads(bd.browser_dialog(action="accept", task_id="t"))
    assert out == {"success": False, "error": "no dialog"}
