"""Unit tests for tools/browser_tool_hermes.py (no browser, no daemon)."""
from __future__ import annotations

import json

import pytest

import tools.browser_tool as bt
import tools.browser_tool_hermes as bh
from tools import browser_tool_session as bt_session
from tools import browser_tool_snapshot as bt_snapshot


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setattr(bh, "_front_preflight", lambda name, args, task_id: None)
    monkeypatch.setattr(bt, "_is_camofox_mode", lambda: False)
    monkeypatch.setattr(bt, "_last_session_key", lambda task_id: f"session::{task_id}")
    bh._PROGRESS.clear()
    bh._FRAME_SELECTED.clear()
    bh._FRONTED.clear()
    bh._LAST_URL.clear()
    yield


def _recorder(monkeypatch, responses=None):
    calls = []

    def fake_run(task_id, command, args=None, timeout=None, **kw):
        calls.append((command, list(args or [])))
        if responses and command in responses:
            r = responses[command]
            return r(args) if callable(r) else r
        return {"success": True, "data": {}}

    monkeypatch.setattr(bt_session, "_run_browser_command", fake_run)
    return calls


# ── snapshot shape ────────────────────────────────────────────────────────────

def test_normalize_snapshot_data_flattens_038_shape():
    data = {"snapshot": {"kind": "full", "revision": 3, "tree": "- button [ref=e1]", "refs": {"e1": {}}},
            "origin": "https://x/"}
    out = bh.normalize_snapshot_data(data)
    assert out["snapshot"] == "- button [ref=e1]"
    assert out["refs"] == {"e1": {}}
    assert out["snapshot_kind"] == "full"


def test_normalize_snapshot_data_keeps_old_shape():
    data = {"snapshot": "- a", "refs": {"e1": {}}}
    assert bh.normalize_snapshot_data(data) is data


def test_snapshot_flags(monkeypatch):
    monkeypatch.setattr(bh, "agent_browser_version", lambda: ((0, 38, 1), "agent-browser 0.38.1-hermes.1"))
    assert bh.snapshot_flags(baseline=True) == ["-c", "--prune", "--frame-depth", "3", "--delta", "--full"]
    monkeypatch.setattr(bh, "agent_browser_version", lambda: ((0, 35, 1), "agent-browser 0.35.1"))
    assert bh.snapshot_flags(baseline=True) == ["-c"]


# ── observation ───────────────────────────────────────────────────────────────

def test_observation_unsupported_returns_none(monkeypatch):
    monkeypatch.setattr(bh, "agent_browser_version", lambda: ((0, 35, 1), "agent-browser 0.35.1"))
    assert bh.observe_after_action("t") is None


@pytest.mark.parametrize("snap,expect", [
    ({"kind": "unchanged"}, "unchanged"),
    ({"kind": "delta", "changes": [{"op": "remove", "ref": "@e3"}],
      "treeChange": {"lines": ["- heading \"Done\"", "- button \"Next\" [ref=e9]"]}}, "changed"),
    ({"kind": "full", "tree": "- main\n  - heading \"New page\""}, "new page"),
])
def test_observation_kinds(monkeypatch, snap, expect):
    monkeypatch.setattr(bh, "agent_browser_version", lambda: ((0, 38, 1), "agent-browser 0.38.1"))
    calls = _recorder(monkeypatch, {"snapshot": {"success": True,
                                                 "data": {"snapshot": snap, "origin": "https://x/p"}}})
    obs = bh.observe_after_action("t")
    assert obs["url"] == "https://x/p"
    assert obs["page"].startswith(expect)
    assert calls == [("snapshot", ["-c", "--delta"])]
    if expect == "changed":
        assert "button \"Next\"" in obs["changed_lines"]
        assert obs["removed_refs"] == ["@e3"]


def test_observation_attached_to_click(monkeypatch):
    monkeypatch.setattr(bh, "observe_after_action", lambda task_id, settle=False: {"url": "https://x/", "page": "changed"})
    handler = bh._wrap_handler("browser_click", lambda args, **kw: json.dumps({"success": True, "clicked": "@e1"}))
    out = json.loads(handler({"ref": "@e1"}, task_id="t"))
    assert out["observation"]["page"] == "changed"


def test_no_observation_on_failure(monkeypatch):
    monkeypatch.setattr(bh, "observe_after_action", lambda task_id, settle=False: pytest.fail("must not observe after a failure"))
    handler = bh._wrap_handler("browser_click", lambda args, **kw: json.dumps({"success": False, "error": "x"}))
    assert "observation" not in json.loads(handler({"ref": "@e1"}, task_id="t"))


# ── progress guard ────────────────────────────────────────────────────────────

def test_guard_failure_streak():
    fail = json.dumps({"success": False, "error": "nope"})
    outs = [bh.progress_guidance("t", "browser_click", {"ref": f"@e{i}"}, fail) for i in range(3)]
    assert outs[0] is None and outs[1] is None
    assert "in a row have failed" in outs[2]


def test_guard_identical_repeats():
    ok = json.dumps({"success": True})
    outs = [bh.progress_guidance("t", "browser_eval", {"expression": "1"}, ok) for _ in range(3)]
    assert outs[2] and "exact same" in outs[2]
    # said once per signature
    assert bh.progress_guidance("t", "browser_eval", {"expression": "1"}, ok) is None


def test_guard_volume_threshold():
    ok = json.dumps({"success": True})
    said = [bh.progress_guidance("t", "browser_click", {"ref": f"@e{i}"}, ok) for i in range(40)]
    assert all(s is None for s in said[:39])
    assert "40 browser calls" in said[39]


def test_guard_resets_after_idle(monkeypatch):
    ok = json.dumps({"success": True})
    clock = [1000.0]
    monkeypatch.setattr(bh.time, "time", lambda: clock[0])
    for i in range(39):
        bh.progress_guidance("t", "browser_click", {"ref": f"@e{i}"}, ok)
    clock[0] += bh.EPISODE_IDLE_RESET_S + 1
    assert bh.progress_guidance("t", "browser_click", {"ref": "@e99"}, ok) is None


def test_guidance_injected_into_json_result():
    fail = json.dumps({"success": False, "error": "x"})
    handler = bh._wrap_handler("browser_type", lambda args, **kw: fail)
    for i in range(2):
        assert "guidance" not in json.loads(handler({"ref": f"@e{i}", "text": "a"}, task_id="g"))
    assert "guidance" in json.loads(handler({"ref": "@e9", "text": "a"}, task_id="g"))


# ── new tools: argv construction ──────────────────────────────────────────────

def test_read_page_and_element(monkeypatch):
    calls = _recorder(monkeypatch, {
        "read": {"success": True, "data": {"content": "# Title\nbody"}},
        "get": {"success": True, "data": {"text": "cell"}},
    })
    out = json.loads(bh.browser_read(filter="Pricing", task_id="t"))
    assert out["text"].startswith("# Title") and calls[-1] == ("read", ["--filter", "Pricing"])
    out = json.loads(bh.browser_read(ref="e12", task_id="t"))
    assert out["text"] == "cell" and calls[-1] == ("get", ["text", "@e12"])


def test_read_truncates_long_text(monkeypatch):
    long = "\n".join(f"line {i} " + "x" * 50 for i in range(2000))
    _recorder(monkeypatch, {"read": {"success": True, "data": {"content": long}}})
    monkeypatch.setattr(bt_snapshot, "_store_full_snapshot", lambda text: "/tmp/full.txt")
    out = json.loads(bh.browser_read(max_chars=2000, task_id="t"))
    assert out["chars"] == len(long)
    assert "read_file path=\"/tmp/full.txt\"" in out["text"]
    assert len(out["text"]) < 2400


def test_find_argv(monkeypatch):
    calls = _recorder(monkeypatch)
    json.loads(bh.browser_find(by="role", value="button", name="Sign in", task_id="t"))
    assert calls[-1] == ("find", ["role", "button", "click", "--name", "Sign in"])
    json.loads(bh.browser_find(by="label", value="Email", action="fill", text="a@b.c", exact=True, task_id="t"))
    assert calls[-1] == ("find", ["label", "Email", "fill", "a@b.c", "--exact"])
    out = json.loads(bh.browser_find(by="label", value="Email", action="fill", task_id="t"))
    assert out["success"] is False


def test_wait_argv(monkeypatch):
    calls = _recorder(monkeypatch)
    json.loads(bh.browser_wait(text="Hello World!", timeout=20, task_id="t"))
    assert calls[-1] == ("wait", ["--text", "Hello World!", "--timeout", "20000"])
    json.loads(bh.browser_wait(ref="e4", hidden=True, task_id="t"))
    assert calls[-1] == ("wait", ["@e4", "--state", "hidden", "--timeout", "15000"])
    json.loads(bh.browser_wait(ms=1500, task_id="t"))
    assert calls[-1] == ("wait", ["1500"])
    out = json.loads(bh.browser_wait(text="a", url="b", task_id="t"))
    assert out["success"] is False


def test_frame_tracks_selection(monkeypatch):
    calls = _recorder(monkeypatch)
    out = json.loads(bh.browser_frame(ref="e7", task_id="t"))
    assert out["frame"] == "@e7" and calls[-1] == ("frame", ["@e7"])
    assert bh.frame_selected("t") == "@e7"
    # navigating resets it through the wrapper
    nav = bh._wrap_handler("browser_navigate", lambda args, **kw: json.dumps({"success": True}))
    nav({"url": "https://x"}, task_id="t")
    assert bh.frame_selected("t") is None
    json.loads(bh.browser_frame(ref="e7", task_id="t"))
    json.loads(bh.browser_frame(main=True, task_id="t"))
    assert bh.frame_selected("t") is None and calls[-1] == ("frame", ["main"])


# ── bring-to-front preflight (real function, fakes underneath) ────────────────

def test_preflight_hidden_tab_is_brought_to_front(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bt, "_is_camofox_mode", lambda: False)
    monkeypatch.setattr(bt, "_last_session_key", lambda task_id: f"session::{task_id}")
    monkeypatch.setattr(bt, "_active_sessions", {"session::t": {}})
    fronted = []
    calls = _recorder(monkeypatch)
    monkeypatch.setattr(bh, "active_tab_hidden", lambda task_id: True)
    monkeypatch.setattr(bh, "bring_active_tab_to_front", lambda task_id: fronted.append(task_id) or True)
    bh._front_preflight("browser_click", {"ref": "@e3"}, "t")
    assert fronted == ["t"] and calls == []   # refs are kept by the fork: no re-snapshot


def test_preflight_without_session_does_nothing(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bt, "_last_session_key", lambda task_id: f"session::{task_id}")
    monkeypatch.setattr(bt, "_active_sessions", {})
    monkeypatch.setattr(bh, "active_tab_hidden", lambda task_id: pytest.fail("no session: no probe"))
    bh._front_preflight("browser_navigate", {"url": "https://x"}, "t")


def test_preflight_visible_tab_does_nothing(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bt, "_is_camofox_mode", lambda: False)
    monkeypatch.setattr(bt, "_last_session_key", lambda task_id: f"session::{task_id}")
    monkeypatch.setattr(bt, "_active_sessions", {"session::t": {}})
    monkeypatch.setattr(bh, "active_tab_hidden", lambda task_id: False)
    monkeypatch.setattr(bh, "bring_active_tab_to_front", lambda task_id: pytest.fail("visible tab: no switch"))
    bh._front_preflight("browser_click", {"ref": "@e3"}, "t")


def test_unknown_ref_gets_fresh_snapshot(monkeypatch):
    monkeypatch.setattr(bh, "agent_browser_version", lambda: ((0, 38, 1), "agent-browser 0.38.1"))
    _recorder(monkeypatch, {"snapshot": {"success": True, "data": {"snapshot": {"kind": "full", "tree": "- button \"Go\" [ref=e41]", "refs": {}}}}})
    handler = bh._wrap_handler("browser_click", lambda args, **kw: json.dumps({"success": False, "error": "Unknown ref: e6"}))
    out = json.loads(handler({"ref": "@e6"}, task_id="t"))
    assert out["success"] is False
    assert "ref=e41" in out["fresh_snapshot"] and "fresh_snapshot" in out["next"]


def test_scroll_repeat_until(monkeypatch):
    evals = iter([False, 100, False, 200, True])
    monkeypatch.setattr(bt, "_browser_eval", lambda expr, task_id=None, timeout=None: json.dumps({"success": True, "result": next(evals)}))
    monkeypatch.setattr(bh.time, "sleep", lambda s: None)
    calls = _recorder(monkeypatch)
    handler = bh._wrap_handler("browser_scroll", lambda args, **kw: pytest.fail("repeat mode scrolls whole pages itself"))
    out = json.loads(handler({"direction": "down", "until": "x > 1"}, task_id="t"))
    assert out["scrolls"] == 3 and out["condition_met"] is True
    assert calls == [("scroll", ["down", "5000"])] * 3
    out = json.loads(handler({"direction": "down", "repeat": 4}, task_id="t"))
    assert out["scrolls"] == 4 and "condition_met" not in out


def test_unknown_ref_retried_on_same_page(monkeypatch):
    monkeypatch.setattr(bh, "agent_browser_version", lambda: ((0, 38, 1), "agent-browser 0.38.1"))
    _recorder(monkeypatch, {"snapshot": {"success": True, "data": {"origin": "https://x/p",
              "snapshot": {"kind": "full", "tree": "- button \"Go\" [ref=e6]", "refs": {}}}}})
    bh._LAST_URL["session::t"] = "https://x/p"
    attempts = []
    def click(args, **kw):
        attempts.append(1)
        return json.dumps({"success": False, "error": "Unknown ref: e6"} if len(attempts) == 1 else {"success": True, "clicked": "@e6"})
    monkeypatch.setattr(bh, "observe_after_action", lambda task_id, settle=False: None)
    out = json.loads(bh._wrap_handler("browser_click", click)({"ref": "@e6"}, task_id="t"))
    assert out["success"] is True and len(attempts) == 2 and "retried" in out["note"]


def test_unknown_ref_not_retried_on_other_page(monkeypatch):
    monkeypatch.setattr(bh, "agent_browser_version", lambda: ((0, 38, 1), "agent-browser 0.38.1"))
    _recorder(monkeypatch, {"snapshot": {"success": True, "data": {"origin": "https://x/other",
              "snapshot": {"kind": "full", "tree": "- button \"Go\" [ref=e6]", "refs": {}}}}})
    bh._LAST_URL["session::t"] = "https://x/p"
    attempts = []
    click = lambda args, **kw: attempts.append(1) or json.dumps({"success": False, "error": "Unknown ref: e6"})
    out = json.loads(bh._wrap_handler("browser_click", click)({"ref": "@e6"}, task_id="t"))
    assert len(attempts) == 1 and "fresh_snapshot" in out


# ── browser_tab(action='new', url=...) URL guards (LOCAL 2026-10-27) ─────────

def _policy(blocked_hosts):
    def check(url):
        host = (url.split("://", 1)[-1].split("/", 1)[0]).lower()
        if host in blocked_hosts:
            return {"url": url, "host": host, "rule": host, "source": "config",
                    "message": f"Blocked by website policy: '{host}' matched rule '{host}' from config"}
        return None
    return check


def test_tab_new_blocked_host_never_reaches_browser(monkeypatch):
    calls = _recorder(monkeypatch)
    host = "routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com"
    monkeypatch.setattr(bt, "check_website_access", _policy({host}))
    out = json.loads(bh.browser_tab("new", url=f"https://{host}/proxy_temp_file/x?Signature=abc123%3D", task_id="t"))
    assert out["success"] is False
    assert out["blocked_by_policy"]["host"] == host
    assert calls == []


def test_tab_new_metadata_endpoint_is_blocked(monkeypatch):
    calls = _recorder(monkeypatch)
    monkeypatch.setattr(bt, "check_website_access", _policy(set()))
    out = json.loads(bh.browser_tab("new", url="http://169.254.169.254/latest/meta-data/", task_id="t"))
    assert out["success"] is False
    assert "metadata" in out["error"]
    assert calls == []


def test_tab_new_allowed_url_still_opens(monkeypatch):
    calls = _recorder(monkeypatch)
    monkeypatch.setattr(bt, "check_website_access", _policy(set()))
    bh.browser_tab("new", url="https://www.linkedin.com/feed/", task_id="t")
    assert ("tab", ["new", "https://www.linkedin.com/feed/"]) in calls


def test_tab_new_without_url_skips_guards(monkeypatch):
    calls = _recorder(monkeypatch)
    monkeypatch.setattr(bt, "check_website_access", lambda url: pytest.fail("no URL, no policy check"))
    bh.browser_tab("new", task_id="t")
    assert ("tab", ["new"]) in calls
