"""tools/browser_managed.py: persistent profile + detached managed browser (no browser, no daemon)."""
from __future__ import annotations

import json

import pytest

import tools.browser_managed as managed
import tools.browser_tool as bt
from tools import browser_tool_cdp as bt_cdp
from tools import browser_tool_cloud as bt_cloud
from tools import browser_tool_session as bt_session

PROFILE = "/tmp/hermes-test-profile"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setattr(managed, "MANAGED_CDP_URL", None)
    managed.PENDING_RESUME_HINT.clear()
    managed.RELAUNCH_NOTICES.clear()
    managed.reset_settings_cache()
    yield
    managed.reset_settings_cache()


def _settings(monkeypatch, **over):
    s = {"profile_dir": PROFILE, "headed": True, "session_name": "hermes", "viewport": (1920, 1080), **over}
    monkeypatch.setattr(managed, "local_browser_settings", lambda: s)
    return s


# ── the managed loopback browser counts as local (2026-09-29) ─────────────────

def test_managed_loopback_cdp_is_local(monkeypatch):
    monkeypatch.setattr(bt_cdp, "_get_cdp_override_raw", lambda: "http://127.0.0.1:45861")
    monkeypatch.setattr(managed, "MANAGED_CDP_URL", "http://127.0.0.1:45861")
    monkeypatch.setattr(bt, "_is_camofox_mode", lambda: False)
    monkeypatch.setattr(bt_cloud, "_get_cloud_provider", lambda: None)
    assert managed.override_is_managed_loopback("http://127.0.0.1:45861") is True
    assert bt_cloud._is_local_backend() is True


@pytest.mark.parametrize("override,managed_url", [
    ("http://127.0.0.1:45861", None),                  # someone else's endpoint (/browser connect)
    ("http://127.0.0.1:9222", "http://127.0.0.1:45861"),
    ("http://10.0.0.5:9222", "http://10.0.0.5:9222"),   # managed but not loopback
])
def test_other_cdp_overrides_stay_remote(monkeypatch, override, managed_url):
    monkeypatch.setattr(bt_cdp, "_get_cdp_override_raw", lambda: override)
    monkeypatch.setattr(managed, "MANAGED_CDP_URL", managed_url)
    assert bt_cloud._is_local_backend() is False


# ── session creation hooks ────────────────────────────────────────────────────

def test_managed_endpoint_gets_the_fixed_session_name(monkeypatch):
    monkeypatch.setattr(managed, "MANAGED_CDP_URL", "http://127.0.0.1:45861")
    info = bt_session._create_cdp_session("t", "ws://127.0.0.1:45861/devtools/browser/x")
    assert info["session_name"] == managed.MANAGED_CDP_SESSION_NAME
    other = bt_session._create_cdp_session("t", "ws://127.0.0.1:9222/devtools/browser/y")
    assert other["session_name"].startswith("cdp_")


def test_persistent_profile_local_session(monkeypatch, tmp_path):
    _settings(monkeypatch, profile_dir=str(tmp_path / "profile"))
    info = bt_session._create_local_session("t")
    assert info["session_name"] == "hermes"
    assert info["features"] == {"local": True, "persistent_profile": True}
    assert (tmp_path / "profile").is_dir()


def test_no_profile_keeps_upstream_local_session(monkeypatch):
    _settings(monkeypatch, profile_dir=None)
    monkeypatch.setattr(bt_session._real_profile, "_real_profile_cdp", lambda: (None, None))
    info = bt_session._create_local_session("t", allow_real_profile=False)
    assert info["session_name"].startswith("h_")


def test_session_creation_launches_the_managed_browser_first(monkeypatch):
    order = []
    monkeypatch.setattr(managed, "ensure", lambda task_id: order.append(("ensure", task_id)))
    monkeypatch.setattr(bt_cdp, "_get_cdp_override", lambda: order.append(("override",)) or "")
    monkeypatch.setattr(bt_cloud, "_get_cloud_provider", lambda: None)
    monkeypatch.setattr(bt_session, "_create_local_session", lambda task_id, allow_real_profile=True: {"session_name": "h"})
    bt_session._create_session_for_key("t", force_local=False)
    assert order == [("ensure", "t"), ("override",)]
    order.clear()
    bt_session._create_session_for_key("t::local", force_local=True)
    assert ("ensure", "t::local") not in order


def test_ensure_publishes_the_endpoint_and_flags_attach(monkeypatch):
    import tools.browser_launcher as launcher
    monkeypatch.setattr(managed, "applies", lambda: True)
    monkeypatch.setattr(launcher, "ensure_running", lambda: ("http://127.0.0.1:45861", True))
    monkeypatch.setattr(launcher, "tab_fingerprint", lambda base: ("https://x/",))
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    assert managed.ensure("t") is True
    assert managed.MANAGED_CDP_URL == "http://127.0.0.1:45861"
    import os
    assert os.environ["BROWSER_CDP_URL"] == "http://127.0.0.1:45861"
    assert "t" in managed.PENDING_RESUME_HINT
    managed.forget()
    assert "BROWSER_CDP_URL" not in os.environ and managed.MANAGED_CDP_URL is None


def test_ensure_launch_failure_is_not_fatal(monkeypatch):
    import tools.browser_launcher as launcher
    monkeypatch.setattr(managed, "applies", lambda: True)
    monkeypatch.setattr(launcher, "ensure_running", lambda: (_ for _ in ()).throw(RuntimeError("no display")))
    assert managed.ensure("t") is None


# ── command runner hooks ──────────────────────────────────────────────────────

def _fake_dispatch(monkeypatch, results):
    calls = []

    def dispatch(task_id, session_info, browser_cmd, command, args, timeout, engine):
        calls.append((command, list(args)))
        r = results.get(command, {"success": True, "data": {}})
        return "auto", (r.pop(0) if isinstance(r, list) else r)

    monkeypatch.setattr(bt_session, "_browser_command_preflight", lambda: {"browser_cmd": "agent-browser"})
    monkeypatch.setattr(bt_session, "_dispatch_browser_command", dispatch)
    monkeypatch.setattr(bt_session, "run_fenced_pair", lambda info, fn: fn())
    return calls


def test_viewport_reapplied_after_open_on_persistent_profile(monkeypatch):
    _settings(monkeypatch)
    monkeypatch.setattr(bt_session, "_get_session_info",
                        lambda task_id: {"session_name": "hermes", "features": {"persistent_profile": True}})
    calls = _fake_dispatch(monkeypatch, {})
    bt_session._run_browser_command("t", "open", ["https://x/"])
    assert calls == [("open", ["https://x/"]), ("set", ["viewport", "1920", "1080"])]


def test_refused_managed_endpoint_relaunches_and_retries_once(monkeypatch):
    monkeypatch.setattr(bt_session, "_get_session_info", lambda task_id: {"session_name": "hermes_cdp", "features": {}})
    refused = {"success": False, "error": "connect ECONNREFUSED: Connection refused"}
    calls = _fake_dispatch(monkeypatch, {"click": [refused, {"success": True, "data": {}}]})
    monkeypatch.setattr(managed, "applies", lambda: True)
    ensured = []
    monkeypatch.setattr(managed, "ensure", lambda task_id: ensured.append(task_id))
    monkeypatch.setattr(bt_cdp, "_get_cdp_override", lambda: "ws://127.0.0.1:1/devtools/browser/z")
    monkeypatch.setattr(bt_cdp, "_stop_cdp_supervisor", lambda task_id: None)
    out = bt_session._run_browser_command("t", "click", ["@e1"])
    assert out["success"] is True
    assert calls == [("click", ["@e1"]), ("click", ["@e1"])]
    assert ensured == ["t"] and "t" in managed.RELAUNCH_NOTICES


def test_refused_without_managed_browser_is_returned(monkeypatch):
    monkeypatch.setattr(bt_session, "_get_session_info", lambda task_id: {"session_name": "cdp_x", "features": {}})
    refused = {"success": False, "error": "Connection refused"}
    calls = _fake_dispatch(monkeypatch, {"click": refused})
    monkeypatch.setattr(managed, "applies", lambda: False)
    assert bt_session._run_browser_command("t", "click", ["@e1"])["success"] is False
    assert len(calls) == 1


def test_profile_flags_on_every_invocation(monkeypatch):
    _settings(monkeypatch, headed=True)
    monkeypatch.setattr(bt_session, "_bot_desktop_attach_port", lambda info: None)
    monkeypatch.setattr(bt_cloud, "_is_headed_mode", lambda: False)
    seen = {}

    def spawn(task_id, session_info, cmd_parts, command, engine, timeout, stdin_payload=None):
        seen["argv"] = cmd_parts
        return {"success": True, "data": {}}

    monkeypatch.setattr(bt_session, "_spawn_and_collect", spawn)
    info = {"session_name": "hermes", "features": {"local": True, "persistent_profile": True}}
    bt_session._dispatch_browser_command("t", info, "agent-browser", "snapshot", ["-c"], 10, None)
    argv = seen["argv"]
    assert argv[argv.index("--profile") + 1] == PROFILE and "--headed" in argv


# ── persistent session survives turn end ──────────────────────────────────────

def test_persistent_browser_session_detection(monkeypatch):
    monkeypatch.setattr(bt, "_active_sessions", {"t": {"features": {"persistent_profile": True}},
                                                "c": {"features": {"cdp_override": True}}})
    monkeypatch.setattr(bt, "_last_active_session_key", {})
    assert managed.is_persistent_browser_session("t") is True
    assert managed.is_persistent_browser_session("c") is False


# ── resume hint ───────────────────────────────────────────────────────────────

def test_resume_hint_lands_on_first_result_only(monkeypatch):
    monkeypatch.setattr(bt_session, "_run_browser_command", lambda *a, **k: {
        "success": True, "data": {"tabs": [{"title": "Mail", "url": "https://m/", "active": True, "tabId": "t1"}]}})
    managed.PENDING_RESUME_HINT.add("t")
    handler = managed.with_resume_hint(lambda args, **kw: json.dumps({"success": True}))
    first = json.loads(handler({}, task_id="t"))
    assert first["browser_resume"]["tabs"][0]["protected"] is True
    assert "browser_resume" not in json.loads(handler({}, task_id="t"))


def test_browser_start_without_managed_path(monkeypatch):
    monkeypatch.setattr(managed, "ensure", lambda task_id: None)
    assert json.loads(managed.browser_start("t"))["success"] is False


# ── fork binary override ──────────────────────────────────────────────────────

def test_fork_binary_override_wins(monkeypatch, tmp_path):
    from tools import browser_tool_install as bt_install
    fork = tmp_path / "agent-browser-hermes"
    fork.write_text("#!/bin/sh\n")
    fork.chmod(0o755)
    monkeypatch.setenv("HERMES_AGENT_BROWSER_BIN", str(fork))
    assert bt_install._find_agent_browser() == str(fork)


def test_fork_binary_override_ignored_when_missing(monkeypatch, tmp_path):
    from tools import browser_tool_install as bt_install
    monkeypatch.setenv("HERMES_AGENT_BROWSER_BIN", str(tmp_path / "missing"))
    try:
        found = bt_install._find_agent_browser(validate=False)
    except FileNotFoundError:
        found = None
    assert found != str(tmp_path / "missing")
