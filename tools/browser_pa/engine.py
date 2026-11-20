"""The browser engine behind the browser_pa tools: Unsloth Studio's page agent, driven over CDP.

How it works (Koitrin, 2026-11-20: « se rapprocher d'eux, leur manière de faire »):
- page_agent.js is Unsloth Studio's in-page agent (studio/frontend/src/features/browser/agent/
  page-agent.ts, AGPL-3.0, types stripped, logic unchanged; see UNSLOTH.md). It reads the page as
  text with stable refs, finds, locates, scrolls and chooses options.
- It runs in an isolated world (Page.createIsolatedWorld): it shares the DOM with the page, but page
  scripts can neither see it nor answer in its place. No Runtime.enable, which anti-bot scripts probe.
- Clicks, typing and keys are REAL input (Input.dispatchMouseEvent / insertText / dispatchKeyEvent),
  not the agent's synthetic DOM events: DataDome-style checks read event.isTrusted.
- After every action the engine waits as Unsloth's executor does (page-wait.ts: open requests and a
  DOM quiet for 350 ms, 3 s at most; a page load up to 30 s), then returns the new visible view.
- The browser is the detached Brave of tools.browser_launcher; this engine only attaches to it.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tools.browser_pa.cdp import CDP, CDPError

logger = logging.getLogger(__name__)

PAGE_AGENT_JS = (Path(__file__).with_name("page_agent.js")).read_text(encoding="utf-8")
# Named after the script's own hash: an isolated world outlives our connection (and a gateway
# restart), so a new version of the agent gets a new world instead of meeting the old one.
WORLD = "hermes_page_agent_" + hashlib.sha1(PAGE_AGENT_JS.encode()).hexdigest()[:10]
AGENT = "window[Symbol.for('unsloth.agent')]"
# Unsloth's executor numbers each page's refs from its own block, so a ref kept from the last page
# misses instead of landing on whatever has that number here (executor.ts REF_SPAN).
REF_SPAN = 100_000

# Unsloth executor.ts / page-wait.ts timings.
LOAD_TIMEOUT_S = 30.0
SETTLE_QUIET_MS = 350
SETTLE_MAX_MS = 3_000
FILL_QUIET_MAX_MS = 1_000
FILL_IDLE_QUIET_MS = 120
POLL_S = 0.12
AGENT_TIMEOUT_S = 10.0
SCRIPT_TIMEOUT_S = 15.0
MAX_SHOT_EDGE = 1024
UNCHANGED_EXTRA_S = 1.5
DOWNLOAD_WAIT_S = 60.0
DOWNLOAD_START_S = 6.0  # no download begun by then: the click opened the file in the browser, if anything
TAB_IDLE_S = 3600.0  # tasks never say they are done: their tab goes once idle this long

# Requests the page waits on: the page's own document and its fetch/XHR, as Unsloth counts them,
# plus scripts: a click that opens a dialog often first loads its code (eBay's location dialog,
# 2026-11-20). Only requests started after the action count, so a page's background loads don't.
COUNTED_TYPES = {"Document", "XHR", "Fetch", "Script"}

_KEYS = {
    "Enter": ("Enter", "Enter", 13, "\r"),
    "Escape": ("Escape", "Escape", 27, ""),
    "Tab": ("Tab", "Tab", 9, ""),
    "Backspace": ("Backspace", "Backspace", 8, ""),
    "Delete": ("Delete", "Delete", 46, ""),
    "ArrowDown": ("ArrowDown", "ArrowDown", 40, ""),
    "ArrowUp": ("ArrowUp", "ArrowUp", 38, ""),
    "ArrowLeft": ("ArrowLeft", "ArrowLeft", 37, ""),
    "ArrowRight": ("ArrowRight", "ArrowRight", 39, ""),
    "PageDown": ("PageDown", "PageDown", 34, ""),
    "PageUp": ("PageUp", "PageUp", 33, ""),
    "Home": ("Home", "Home", 36, ""),
    "End": ("End", "End", 35, ""),
    "Space": (" ", "Space", 32, " "),
}
KEY_NAMES = tuple(_KEYS)

# Fields whose value the model must never type: Hermès fills them from the vault.
_SECRET_AUTOCOMPLETE = ("current-password", "new-password", "one-time-code", "cc-")
# Typed by the agent's own setter: real keystrokes into these depend on the locale's format.
_SETTER_TYPES = {"date", "time", "datetime-local", "month", "week", "number", "range", "color"}


# Running CSS animations and transitions with an end (a spinner loops forever and is ignored).
# Measured 2026-11-20: eBay's location dialog fades in for ~0.5 s, and a view read meanwhile showed
# the page behind it, since the agent drops what has opacity 0.
_ANIMATIONS = ("document.getAnimations().filter(a => a.playState === 'running' && "
               "Number.isFinite(a.effect && a.effect.getComputedTiming().endTime)).length")


class BrowserActionError(RuntimeError):
    """One line for the model, naming what to do next."""


class Tab:
    def __init__(self, target_id: str, session: str):
        self.target_id = target_id
        self.session = session
        self.ctx: Optional[int] = None
        self.ref_base = 1
        self.url = ""
        self.title = ""
        self.loading = False
        self.dom_ready = True
        self.nav_at = 0.0  # monotonic time the last cross-document navigation started
        self.inflight: dict[str, tuple[float, str]] = {}
        self.popups: list[str] = []
        self.notes: list[str] = []
        self.file_chooser: Optional[int] = None
        self.shot_scale = 1.0  # screenshot pixels per CSS pixel, for x/y given from the latest screenshot
        self.hung = False  # the renderer stopped answering (or crashed): replaced on the next navigate
        self.read_nav: Optional[float] = None  # nav_at of the document last read whole (full snapshot)

    def open_requests(self, since: float) -> int:
        return sum(1 for started, kind in self.inflight.values() if started >= since and kind in COUNTED_TYPES)


class Engine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cdp: Optional[CDP] = None
        self._tabs: dict[str, Tab] = {}  # target id -> attached tab
        self._by_session: dict[str, Tab] = {}
        self._current: dict[str, str] = {}  # task -> target id
        self._used: dict[str, float] = {}  # task -> when its tab was last used
        self._downloads: dict[str, dict[str, Any]] = {}  # guid -> {"name", "state"}
        self._pages = itertools.count(1)

    # ------------------------------------------------------------------ connection

    def _conn(self) -> CDP:
        if self._cdp is not None and not self._cdp.closed:
            return self._cdp
        from tools import browser_launcher

        base, _attached = browser_launcher.ensure_running()
        ws = browser_launcher.websocket_url(base)
        if not ws:
            raise BrowserActionError("the browser is not answering on its debugging port; try again in a moment.")
        self._tabs.clear()
        self._by_session.clear()
        self._cdp = CDP(ws)
        self._cdp.on(self._on_event)
        self._cdp.send("Target.setDiscoverTargets", {"discover": True})
        return self._cdp

    def _send(self, tab: Optional[Tab], method: str, params: Optional[dict[str, Any]] = None,
              timeout: float = 10.0) -> dict[str, Any]:
        try:
            return self._conn().send(method, params, session=tab.session if tab else None, timeout=timeout)
        except CDPError as exc:
            if tab is not None and "got no answer" in str(exc) and self._resume(tab):
                return self._conn().send(method, params, session=tab.session, timeout=timeout)
            if tab is not None and "got no answer" in str(exc):
                # Measured 2026-11-20: a Leboncoin tab whose renderer hung after a 2865x12773 capture
                # answered nothing (not even Page.getLayoutMetrics) until it was closed.
                tab.hung = True
                raise BrowserActionError("the tab stopped responding; browser_navigate opens the page again "
                                         "in a fresh tab.") from exc
            raise

    def _resume(self, tab: Tab) -> bool:
        """A page that stops answering is most often a new renderer left waiting for a debugger
        (measured 2026-11-20: eBay's search results, a prerendered page, answered nothing until
        Runtime.runIfWaitingForDebugger, then at once). True when the page answers after it."""
        cdp = self._conn()
        try:
            cdp.send("Runtime.runIfWaitingForDebugger", session=tab.session, timeout=5)
            cdp.send("Runtime.evaluate", {"expression": "1", "returnByValue": True}, session=tab.session, timeout=5)
            return True
        except CDPError:
            return False

    def _on_event(self, method: str, params: dict[str, Any], session: Optional[str]) -> None:
        now = time.monotonic()
        if method == "Target.targetCreated":
            info = params.get("targetInfo") or {}
            opener = self._tabs.get(info.get("openerId", ""))
            if opener is not None and info.get("type") == "page":
                opener.popups.append(info["targetId"])
            return
        if method == "Target.targetInfoChanged":
            info = params.get("targetInfo") or {}
            tab = self._tabs.get(info.get("targetId", ""))
            if tab is not None:
                tab.url, tab.title = info.get("url", tab.url), info.get("title", tab.title)
            return
        if method == "Browser.downloadWillBegin":
            self._downloads[params.get("guid", "")] = {"name": params.get("suggestedFilename") or "", "state": "inProgress"}
            return
        if method == "Browser.downloadProgress":
            entry = self._downloads.get(params.get("guid", ""))
            if entry is not None:
                entry["state"] = params.get("state", entry["state"])
            return
        if method == "Target.targetDestroyed":
            tab = self._tabs.pop(params.get("targetId", ""), None)
            if tab is not None:
                self._by_session.pop(tab.session, None)
            return
        tab = self._by_session.get(session or "")
        if tab is None:
            return
        if method == "Network.requestWillBeSent":
            # The page's own frame only: ad iframes fetch forever and would hold every wait to its cap.
            if params.get("frameId") == tab.target_id:
                tab.inflight.setdefault(params["requestId"], (now, params.get("type", "")))
        elif method in ("Network.loadingFinished", "Network.loadingFailed"):
            tab.inflight.pop(params.get("requestId", ""), None)
        elif method == "Page.frameStartedLoading" and params.get("frameId") == tab.target_id:
            tab.loading, tab.dom_ready = True, False
        elif method == "Page.frameNavigated":
            frame = params.get("frame") or {}
            if not frame.get("parentId"):
                tab.url = frame.get("url", tab.url)
                tab.ctx = None
                tab.nav_at = now
                tab.ref_base = next(self._pages) * REF_SPAN + 1
                tab.inflight = {k: v for k, v in tab.inflight.items() if v[1] == "Document"}
        elif method == "Page.domContentEventFired":
            tab.dom_ready = True
        elif method in ("Page.loadEventFired",) or method == "Page.frameStoppedLoading" and params.get("frameId") == tab.target_id:
            tab.loading, tab.dom_ready = False, True
        elif method == "Page.javascriptDialogOpening":
            kind, message = params.get("type", "alert"), " ".join(str(params.get("message", "")).split())[:300]
            accept = kind in ("alert", "beforeunload")
            tab.notes.append(f"The page showed a {kind} dialog: \"{message}\" ({'accepted' if accept else 'dismissed'}).")
            # Not from the reader thread: the answer to this command arrives on it.
            threading.Thread(target=self._answer_dialog, args=(tab, accept), daemon=True).start()
        elif method in ("Inspector.targetCrashed", "Inspector.detached"):
            tab.hung = True
        elif method == "Page.fileChooserOpened":
            tab.file_chooser = params.get("backendNodeId")

    def _answer_dialog(self, tab: Tab, accept: bool) -> None:
        try:
            self._send(tab, "Page.handleJavaScriptDialog", {"accept": accept}, timeout=5)
        except Exception:
            pass

    # ------------------------------------------------------------------ tabs

    def _attach(self, target_id: str) -> Tab:
        tab = self._tabs.get(target_id)
        if tab is not None:
            return tab
        session = self._send(None, "Target.attachToTarget", {"targetId": target_id, "flatten": True})["sessionId"]
        tab = Tab(target_id, session)
        tab.ref_base = next(self._pages) * REF_SPAN + 1
        self._tabs[target_id], self._by_session[session] = tab, tab
        self._send(tab, "Page.enable")
        self._send(tab, "Network.enable", {"maxTotalBufferSize": 0, "maxResourceBufferSize": 0})
        # A tab in the background still behaves as the focused one (timers, focus handlers).
        self._send(tab, "Emulation.setFocusEmulationEnabled", {"enabled": True})
        info = self._send(None, "Target.getTargetInfo", {"targetId": target_id}).get("targetInfo") or {}
        tab.url, tab.title = info.get("url", ""), info.get("title", "")
        return tab

    def _pages_list(self) -> list[dict[str, Any]]:
        infos = self._send(None, "Target.getTargets").get("targetInfos") or []
        return [i for i in infos if i.get("type") == "page" and not str(i.get("url", "")).startswith(
            ("devtools://", "chrome-extension://", "brave://", "chrome://"))]

    def _tab(self, task: str, create: bool = False) -> Optional[Tab]:
        self._conn()
        self._used[task] = time.monotonic()
        target = self._current.get(task)
        if target and any(p["targetId"] == target for p in self._pages_list()):
            tab = self._attach(target)
            if not (tab.hung and create):
                return tab
            self._drop(tab)  # a hung renderer never recovers: a fresh tab takes over
        if not create:
            return None
        target = self._send(None, "Target.createTarget", {"url": "about:blank"})["targetId"]
        self._current[task] = target
        tab = self._attach(target)
        self._front(tab)
        self._close_idle(task)  # after the new tab exists, so the window never loses its last one
        return tab

    def _close_idle(self, keep: str) -> None:
        """Close the tabs of other tasks left untouched for TAB_IDLE_S."""
        now = time.monotonic()
        for task, target in list(self._current.items()):
            if task == keep or now - self._used.get(task, now) < TAB_IDLE_S:
                continue
            self._current.pop(task, None)
            self._used.pop(task, None)
            tab = self._tabs.pop(target, None)
            if tab is not None:
                self._by_session.pop(tab.session, None)
            try:
                self._send(None, "Target.closeTarget", {"targetId": target}, timeout=10)
            except (CDPError, BrowserActionError):
                logger.info("browser_pa: idle tab %s was already gone", target)

    def _drop(self, tab: Tab) -> None:
        self._tabs.pop(tab.target_id, None)
        self._by_session.pop(tab.session, None)
        try:
            self._send(None, "Target.closeTarget", {"targetId": tab.target_id}, timeout=10)
        except (CDPError, BrowserActionError):
            logger.warning("browser_pa: could not close hung tab %s", tab.target_id)

    def _front(self, tab: Tab) -> None:
        try:
            self._send(tab, "Page.bringToFront", timeout=5)
        except CDPError:
            pass

    def _need_tab(self, task: str) -> Tab:
        tab = self._tab(task)
        if tab is None:
            raise BrowserActionError("No web page is open. Use browser_navigate first.")
        return tab

    # ------------------------------------------------------------------ the page agent

    def _world(self, tab: Tab) -> int:
        if tab.ctx is None:
            tab.ctx = self._send(tab, "Page.createIsolatedWorld",
                                 {"frameId": tab.target_id, "worldName": WORLD})["executionContextId"]
        return tab.ctx

    def _evaluate(self, tab: Tab, expression: str, timeout: float, await_promise: bool = False) -> Any:
        for attempt in range(3):
            ctx = self._world(tab)
            try:
                answer = self._send(tab, "Runtime.evaluate", {
                    "expression": expression, "contextId": ctx, "returnByValue": True,
                    "awaitPromise": await_promise, "timeout": int(timeout * 1000)}, timeout=timeout + 5)
            except CDPError as exc:
                text = str(exc).lower()
                if attempt < 2 and ("context" in text or "frame" in text):
                    tab.ctx = None  # the document changed under us
                    time.sleep(0.25)
                    continue
                raise
            if answer.get("exceptionDetails"):
                details = answer["exceptionDetails"]
                message = (details.get("exception") or {}).get("description") or details.get("text") or "error"
                raise BrowserActionError(f"the script threw: {' '.join(str(message).split())[:300]}")
            return (answer.get("result") or {}).get("value")
        raise BrowserActionError("the page is not answering; it may still be loading. Try browser_snapshot again.")

    def _agent(self, tab: Tab, command: dict[str, Any], timeout: float = AGENT_TIMEOUT_S) -> dict[str, Any]:
        for _ in range(3):
            payload = json.dumps({**command, "base": tab.ref_base, "span": REF_SPAN})
            answer = self._evaluate(tab, f"(() => {{ const a = {AGENT}; return a ? a.run({payload}) : {{__missing: true}}; }})()",
                                    timeout)
            if isinstance(answer, dict) and answer.get("__missing"):
                self._evaluate(tab, PAGE_AGENT_JS + "\n;0", timeout)
                continue
            if not isinstance(answer, dict):
                raise BrowserActionError("the page could not be read; take a snapshot again.")
            return answer
        raise BrowserActionError("the page agent could not start on this page; it may not be a web page.")

    def _checked(self, tab: Tab, command: dict[str, Any]) -> dict[str, Any]:
        answer = self._agent(tab, command)
        if answer.get("ok") is not True:
            raise BrowserActionError(str(answer.get("error") or "the browser could not do that."))
        return answer

    # ------------------------------------------------------------------ waiting (page-wait.ts)

    def _wait_on_page(self, tab: Tab, since: float, changing_max_ms: int, idle_quiet_ms: Optional[int] = None,
                      max_ms: int = SETTLE_MAX_MS) -> str:
        """"settled", "loading" (requests still open at max_ms) or "moved" (a new document started)."""
        started = time.monotonic()
        free: Optional[float] = None
        opened = False
        while True:
            if tab.nav_at > since or (tab.loading and not tab.dom_ready):
                return "moved"
            try:
                status = self._agent(tab, {"op": "status"})
                moving = int(self._evaluate(tab, _ANIMATIONS, AGENT_TIMEOUT_S) or 0)
            except (BrowserActionError, CDPError):
                return "moved" if tab.nav_at > since else "settled"
            requests = tab.open_requests(since)
            loading = requests > 0
            now = time.monotonic()
            if loading:
                opened = True
            free = None if loading else (free if free is not None else (now if opened else started))
            # Quiet counts from the action at the earliest (a change from before it says nothing about
            # what it does), and from the last request it started: their DOM work comes after them.
            quiet_dom = min(float(status.get("quietMs") or 0), (now - since) * 1000)
            quiet = min(quiet_dom, (now - free) * 1000) if opened and free is not None else quiet_dom
            needed = SETTLE_QUIET_MS if opened else min(SETTLE_QUIET_MS, idle_quiet_ms or SETTLE_QUIET_MS)
            # A dialog fading in is read as transparent, so hidden: wait for finite animations to end.
            if free is not None and not moving and (quiet >= needed or (now - free) * 1000 >= changing_max_ms):
                return "settled"
            if (now - started) * 1000 >= max_ms:
                return "loading" if loading else "settled"
            time.sleep(POLL_S)

    def _wait_loaded(self, tab: Tab, since: float) -> str:
        """Until the new document is parsed (DOMContentLoaded, not the load event: ad iframes can
        hold that for minutes), then until it fills itself in."""
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        nudge = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if tab.nav_at >= since and tab.dom_ready:
                break
            if time.monotonic() > nudge:  # a new renderer may be waiting for a debugger: release it once
                nudge = deadline
                try:
                    self._conn().send("Runtime.runIfWaitingForDebugger", session=tab.session, timeout=3)
                except CDPError:
                    pass
            time.sleep(POLL_S)
        else:
            return "loading"
        fill_from = time.monotonic()
        state = self._wait_on_page(tab, fill_from, FILL_QUIET_MAX_MS, FILL_IDLE_QUIET_MS)
        return "loading" if state == "loading" else "settled"

    def _settle(self, tab: Tab, since: float) -> str:
        time.sleep(0.12)
        state = self._wait_on_page(tab, since, SETTLE_MAX_MS)
        if state == "moved":
            return self._wait_loaded(tab, since)
        return state

    # ------------------------------------------------------------------ results

    def _observe(self, tab: Tab, op: Optional[dict[str, Any]] = None, note: str = "") -> dict[str, Any]:
        answer = self._checked(tab, op or {"op": "snapshot"})
        notes = tab.notes + ([note] if note else []) + ([answer["note"]] if answer.get("note") else [])
        tab.notes = []
        info = self._send(None, "Target.getTargetInfo", {"targetId": tab.target_id}).get("targetInfo") or {}
        return {"ok": True, "url": info.get("url", tab.url), "title": info.get("title", tab.title),
                "text": answer.get("text", ""), "note": " ".join(n for n in notes if n)}

    def _view(self, tab: Tab) -> Optional[str]:
        """The visible view's text, to tell whether an action changed anything yet."""
        try:
            return str(self._agent(tab, {"op": "snapshot"}).get("text", ""))
        except (BrowserActionError, CDPError):
            return None

    def _after_action(self, tab: Tab, since: float, note: str = "", before: Optional[str] = None) -> dict[str, Any]:
        state = self._settle(tab, since)
        note = " ".join(n for n in (note, self._follow_popup(tab, since)) if n)
        result = self._observe(tab, note="")
        if before is not None and result["text"] == before and tab.nav_at <= since:
            # Nothing visible changed yet: some pages answer a click after a timer with no request,
            # mutation or animation to wait on (eBay's location dialog shows ~1 s later). Watch a little longer.
            deadline = time.monotonic() + UNCHANGED_EXTRA_S
            while time.monotonic() < deadline:
                time.sleep(0.25)
                if self._view(tab) not in (None, before):
                    state = self._settle(tab, time.monotonic())
                    result = self._observe(tab, note="")
                    break
        if state == "loading":
            note = (note + " The page is still loading; snapshot again if something is missing.").strip()
        result["note"] = " ".join(n for n in (note, result["note"]) if n)
        return result

    def _follow_popup(self, tab: Tab, since: float) -> str:
        """A link or form aimed at a new tab: the task stays in its own tab (as Unsloth's inOwnTab)."""
        if not tab.popups:
            return ""
        popup = tab.popups.pop()
        tab.popups.clear()
        url = ""
        for _ in range(20):
            url = (self._send(None, "Target.getTargetInfo", {"targetId": popup}).get("targetInfo") or {}).get("url", "")
            if url and url != "about:blank":
                break
            time.sleep(0.1)
        try:
            self._send(None, "Target.closeTarget", {"targetId": popup})
        except CDPError:
            pass
        if not url or url == "about:blank":
            return "The page tried to open a new tab; it was closed."
        start = time.monotonic()
        self._send(tab, "Page.navigate", {"url": url})
        self._wait_loaded(tab, start)
        return "The link was opened in this tab."

    # ------------------------------------------------------------------ input

    def _mouse(self, tab: Tab, x: float, y: float) -> None:
        base = {"x": x, "y": y, "button": "left", "pointerType": "mouse"}
        self._send(tab, "Input.dispatchMouseEvent", {**base, "type": "mouseMoved", "button": "none"})
        self._send(tab, "Input.dispatchMouseEvent", {**base, "type": "mousePressed", "buttons": 1, "clickCount": 1})
        self._send(tab, "Input.dispatchMouseEvent", {**base, "type": "mouseReleased", "buttons": 0, "clickCount": 1})

    def _key(self, tab: Tab, name: str, modifiers: int = 0, commands: Optional[list[str]] = None) -> None:
        key, code, vk, text = _KEYS.get(name, (name, name, 0, ""))
        down: dict[str, Any] = {"type": "keyDown" if text else "rawKeyDown", "key": key, "code": code,
                                "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk, "modifiers": modifiers}
        if text:
            down["text"] = down["unmodifiedText"] = text
        if commands:
            down["commands"] = commands
        self._send(tab, "Input.dispatchKeyEvent", down)
        self._send(tab, "Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code,
                                                   "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk,
                                                   "modifiers": modifiers})

    def _point_of(self, tab: Tab, ref: str) -> Optional[tuple[float, float]]:
        """The ref's centre on screen, scrolled into view; raises when an overlay covers it."""
        answer = self._checked(tab, {"op": "locate", "ref": ref, "scroll": True})
        if "x" in answer and "y" in answer:
            return float(answer["x"]), float(answer["y"])
        return None

    def _describe(self, tab: Tab, ref: str) -> dict[str, Any]:
        return self._checked(tab, {"op": "describe", "ref": ref}).get("info") or {}

    # ------------------------------------------------------------------ tools

    def navigate(self, task: str, url: str) -> dict[str, Any]:
        with self._lock:
            tab = self._tab(task, create=True)
            target = url.strip()
            start = time.monotonic()
            if target in ("back", "forward"):
                history = self._send(tab, "Page.getNavigationHistory")
                index = history["currentIndex"] + (-1 if target == "back" else 1)
                entries = history.get("entries") or []
                if not 0 <= index < len(entries):
                    raise BrowserActionError(f"there is no page to go {target} to.")
                self._send(tab, "Page.navigateToHistoryEntry", {"entryId": entries[index]["id"]})
            elif target == "reload":
                self._send(tab, "Page.reload")
            else:
                if "://" not in target and not target.startswith(("about:", "data:")):
                    target = "https://" + target
                if not target.startswith(("http://", "https://", "about:blank")):
                    raise BrowserActionError("only http(s) addresses can be opened.")
                from tools.url_safety import is_safe_url
                if target.startswith("http") and not is_safe_url(target):
                    raise BrowserActionError("that address is private or blocked (browser.allow_private_urls is off).")
                answer = self._send(tab, "Page.navigate", {"url": target}, timeout=LOAD_TIMEOUT_S)
                if answer.get("errorText"):
                    raise BrowserActionError(f"the page could not be loaded ({answer['errorText']}).")
                if not answer.get("loaderId"):  # same-document (a #fragment): no new document to wait for
                    return self._after_action(tab, start)
            self._front(tab)
            state = self._wait_loaded(tab, start)
            note = "The page is still loading; snapshot again if something is missing." if state == "loading" else ""
            note = " ".join(n for n in (note, self._follow_popup(tab, start)) if n)
            return self._observe(tab, note=note)

    def snapshot(self, task: str, full_page: bool = False, ref: str = "") -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            op: dict[str, Any] = {"op": "snapshot", "fullPage": bool(full_page)}
            if full_page and not ref:
                tab.read_nav = tab.nav_at
            if ref:
                op["ref"] = ref
            return self._observe(tab, op)

    def find(self, task: str, query: str) -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            return self._observe(tab, {"op": "find", "query": query})

    def click(self, task: str, ref: str = "", x: Optional[float] = None, y: Optional[float] = None) -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            if ref:
                if self._describe(tab, ref).get("tag") == "option":
                    raise BrowserActionError(f"{ref} is an option of a dropdown; use browser_select on the dropdown.")
                point = self._point_of(tab, ref)
            elif x is not None and y is not None:
                point = (float(x) / tab.shot_scale, float(y) / tab.shot_scale)
            else:
                raise BrowserActionError("give a ref from the latest snapshot, or x and y.")
            before = self._view(tab)
            since = time.monotonic()
            if point is None:  # no box on screen (zero-size or off-canvas): the agent's own click
                self._checked(tab, {"op": "click", "ref": ref, "directLinks": False})
            else:
                self._mouse(tab, *point)
            return self._after_action(tab, since, before=before)

    def type(self, task: str, ref: str, text: str, submit: bool = False) -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            info = self._describe(tab, ref)
            kind = str(info.get("type") or "").lower()
            autocomplete = str(info.get("autocomplete") or "").lower()
            if kind == "password" or any(s in autocomplete for s in _SECRET_AUTOCOMPLETE):
                raise BrowserActionError(f"{ref} is a password or code field: fill it with browser_vault, never by typing.")
            since = time.monotonic()
            if kind == "range" or info.get("role") == "slider":
                self._slide(tab, ref, text)
                return self._after_action(tab, since)
            point = None if kind in _SETTER_TYPES else self._point_of(tab, ref)
            if point is None:
                self._checked(tab, {"op": "type", "ref": ref, "text": text, "submit": False})
            else:
                self._mouse(tab, *point)
                self._key(tab, "a", modifiers=2, commands=["selectAll"])
                if text:
                    self._send(tab, "Input.insertText", {"text": text})
                else:
                    self._key(tab, "Delete")
            if submit:
                self._key(tab, "Enter")
            return self._after_action(tab, since)

    def _slide(self, tab: Tab, ref: str, text: str) -> None:
        """A slider is set as a person does it: a real click gives it focus, then arrow keys move it
        one step at a time until it shows the value (its line in the snapshot has value= and range=)."""
        try:
            wanted = float(text.replace(",", "."))
        except ValueError:
            raise BrowserActionError(f"{ref} is a slider: give the number to set, within its range=.") from None
        # Focus without a click (a click would move the thumb, and a styled thumb drawn over the input
        # reads as an overlay): the agent's type op focuses the element before refusing a non-text one.
        self._agent(tab, {"op": "type", "ref": ref, "text": "", "submit": False})
        last = None
        for _ in range(60):
            line = self._checked(tab, {"op": "snapshot", "ref": ref}).get("text", "")
            match = re.search(r'value="(-?[\d.]+)"', line) if ref in line else None
            if match is None:
                line = self._checked(tab, {"op": "find", "query": ref}).get("text", "")
                match = re.search(rf"\[{ref}\][^\n]*value=\"(-?[\d.]+)\"", line)
            if match is None:
                raise BrowserActionError(f"{ref} shows no value to move from.")
            current = float(match.group(1))
            if current == wanted:
                return
            if current == last:  # the arrow moved nothing: at an end, or the value is between steps
                raise BrowserActionError(f"{ref} stopped at {match.group(1)}; that value is outside its range or steps.")
            last = current
            self._key(tab, "ArrowRight" if wanted > current else "ArrowLeft")
        raise BrowserActionError(f"{ref} did not reach {text} in 60 steps.")

    def _point(self, tab: Tab, ref: str, x: Any, y: Any, which: str) -> tuple[float, float]:
        if ref:
            point = self._point_of(tab, ref)
            if point is None:
                raise BrowserActionError(f"{ref} is not on screen; scroll to it first.")
            return point
        if x is None or y is None:
            raise BrowserActionError(f"give the {which} as a ref, or as x and y from the latest browser_screenshot.")
        return float(x) / tab.shot_scale, float(y) / tab.shot_scale

    def move_mouse(self, task: str, ref: str = "", x: Any = None, y: Any = None) -> dict[str, Any]:
        """Hover: menus that open under the pointer."""
        with self._lock:
            tab = self._need_tab(task)
            px, py = self._point(tab, ref, x, y, "point")
            before = self._view(tab)
            since = time.monotonic()
            self._send(tab, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py, "button": "none"})
            return self._after_action(tab, since, before=before)

    def drag(self, task: str, from_ref: str = "", from_x: Any = None, from_y: Any = None,
             to_ref: str = "", to_x: Any = None, to_y: Any = None) -> dict[str, Any]:
        """A real mouse drag (press, move, release), as a hand does it: a short hold, an eased path with a
        little vertical tremor, uneven steps. Sliders, drag-and-drop, and slider/puzzle CAPTCHAs (the
        legacy browser_drag solved DataDome's slider from a screenshot this way)."""
        import random

        with self._lock:
            tab = self._need_tab(task)
            fx, fy = self._point(tab, from_ref, from_x, from_y, "start")
            tx, ty = self._point(tab, to_ref, to_x, to_y, "end")
            before = self._view(tab)
            since = time.monotonic()
            move = lambda px, py, buttons: self._send(tab, "Input.dispatchMouseEvent", {
                "type": "mouseMoved", "x": px, "y": py, "button": "left" if buttons else "none", "buttons": buttons})
            move(fx - random.uniform(8, 20), fy + random.uniform(-4, 4), 0)
            move(fx, fy, 0)
            self._send(tab, "Input.dispatchMouseEvent", {"type": "mousePressed", "x": fx, "y": fy, "button": "left",
                                                          "buttons": 1, "clickCount": 1})
            try:
                time.sleep(random.uniform(0.08, 0.18))
                steps = max(12, int(abs(tx - fx) / 6))
                for i in range(1, steps + 1):
                    t = i / steps
                    ease = t * t * (3 - 2 * t)  # slow start, slow end
                    tremor = 0 if i == steps else random.uniform(-1.2, 1.2)
                    move(fx + (tx - fx) * ease, fy + (ty - fy) * ease + tremor, 1)
                    time.sleep(random.uniform(0.008, 0.025))
                time.sleep(random.uniform(0.06, 0.14))
            finally:  # a button left pressed corrupts every later click
                self._send(tab, "Input.dispatchMouseEvent", {"type": "mouseReleased", "x": tx, "y": ty,
                                                              "button": "left", "buttons": 0, "clickCount": 1})
            return self._after_action(tab, since, before=before)

    def select(self, task: str, ref: str, value: str) -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            since = time.monotonic()
            self._checked(tab, {"op": "select", "ref": ref, "value": value})
            return self._after_action(tab, since)

    def scroll(self, task: str, direction: str = "down", ref: str = "") -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            since = time.monotonic()
            op: dict[str, Any] = {"op": "scroll", "direction": "up" if direction == "up" else "down"}
            if ref:
                op["ref"] = ref
            answer = self._checked(tab, op)
            return self._after_action(tab, since, note=str(answer.get("note") or ""))

    def press_key(self, task: str, key: str) -> dict[str, Any]:
        if key not in _KEYS:
            raise BrowserActionError(f"key must be one of: {', '.join(KEY_NAMES)}.")
        with self._lock:
            tab = self._need_tab(task)
            before = self._view(tab)
            since = time.monotonic()
            self._key(tab, key)
            return self._after_action(tab, since, before=before)

    def release(self, task: str) -> None:
        """Close the task's tab, if it has one (the window keeps its other tabs)."""
        with self._lock:
            target = self._current.pop(task, None)
            self._used.pop(task, None)
            tab = self._tabs.get(target) if target else None
            if tab is not None:
                self._drop(tab)
            elif target:
                try:
                    self._send(None, "Target.closeTarget", {"targetId": target}, timeout=10)
                except (CDPError, BrowserActionError):
                    pass

    def close_window(self) -> dict[str, Any]:
        """Close the whole browser, gracefully (CDP Browser.close, then SIGTERM, never SIGKILL)."""
        from tools import browser_launcher

        with self._lock:
            if self._cdp is not None:
                self._cdp.close()
            self._cdp = None
            self._tabs.clear()
            self._by_session.clear()
            self._current.clear()
            self._used.clear()
            if not browser_launcher.is_running():
                return {"ok": True, "url": "", "title": "", "text": "No browser was open.", "note": ""}
            if not browser_launcher.close_browser():
                raise BrowserActionError("the browser ignored Browser.close and SIGTERM; it was left running.")
            return {"ok": True, "url": "", "title": "", "text": "Browser closed.", "note": ""}

    def evaluate(self, task: str, script: str) -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            # hermes-mods: a script only after the page was read whole; a model that scripts first never
            # learns what browser_snapshot full_page already shows (Unsloth asks the user). browser_find
            # does not count: a one-word find was enough to unlock scripts (eBay run, 20/11).
            if tab.read_nav != tab.nav_at:
                raise BrowserActionError(
                    "browser_evaluate comes last. Read this page first with browser_snapshot full_page: "
                    "most of what a script would pull out is already there. Once the page is read, "
                    "browser_evaluate works on it.")
            value = self._evaluate(tab, f"(async () => {{\n{script}\n}})()", SCRIPT_TIMEOUT_S, await_promise=True)
            try:
                text = json.dumps(value, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                text = str(value)
            return {"ok": True, "url": tab.url, "title": tab.title, "text": text, "note": ""}

    def screenshot(self, task: str) -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            self._front(tab)
            metrics = self._send(tab, "Page.getLayoutMetrics")
            view = metrics.get("cssVisualViewport") or metrics.get("visualViewport") or {}
            width, height = float(view.get("clientWidth", 1280)), float(view.get("clientHeight", 800))
            scale = min(1.0, MAX_SHOT_EDGE / max(width, height, 1.0))
            shot = self._send(tab, "Page.captureScreenshot", {
                "format": "jpeg", "quality": 75, "captureBeyondViewport": False,
                "clip": {"x": float(view.get("pageX", 0)), "y": float(view.get("pageY", 0)),
                         "width": width, "height": height, "scale": scale}}, timeout=20)
            tab.shot_scale = scale
            return {"ok": True, "url": tab.url, "title": tab.title, "image": shot["data"], "scale": scale,
                    "width": round(width * scale), "height": round(height * scale)}

    def tabs(self, task: str, tab_number: Optional[int] = None, close: Optional[int] = None) -> dict[str, Any]:
        with self._lock:
            self._conn()
            pages = self._pages_list()
            if close is not None:
                if not 1 <= close <= len(pages):
                    raise BrowserActionError(f"there is no tab {close}; browser_tabs lists them.")
                if len(pages) == 1:
                    raise BrowserActionError("that is the last tab; it stays open.")
                victim = pages[close - 1]["targetId"]
                self._send(None, "Target.closeTarget", {"targetId": victim})
                if self._current.get(task) == victim:
                    self._current.pop(task, None)
                pages = [p for p in pages if p["targetId"] != victim]
            elif tab_number is not None:
                if not 1 <= tab_number <= len(pages):
                    raise BrowserActionError(f"there is no tab {tab_number}; browser_tabs lists them.")
                target = pages[tab_number - 1]["targetId"]
                self._current[task] = target
                tab = self._attach(target)
                self._front(tab)
                return self._observe(tab, note=f"Switched to tab {tab_number}.")
            current = self._current.get(task)
            lines = [f"{n}. {'(this task) ' if p['targetId'] == current else ''}{' '.join(str(p.get('title', '')).split())[:80]}"
                     f" <{p.get('url', '')}>" for n, p in enumerate(pages, 1)]
            return {"ok": True, "url": "", "title": "", "text": "\n".join(lines) or "No tabs are open.", "note": ""}

    def upload(self, task: str, ref: str, paths: list[str]) -> dict[str, Any]:
        with self._lock:
            tab = self._need_tab(task)
            missing = [p for p in paths if not Path(p).expanduser().is_file()]
            if missing:
                raise BrowserActionError(f"no such file: {missing[0]}")
            files = [str(Path(p).expanduser().resolve()) for p in paths]
            tab.file_chooser = None
            self._send(tab, "Page.setInterceptFileChooserDialog", {"enabled": True})
            try:
                point = self._point_of(tab, ref)
                since = time.monotonic()
                if point is None:
                    self._checked(tab, {"op": "click", "ref": ref, "directLinks": False})
                else:
                    self._mouse(tab, *point)
                deadline = time.monotonic() + 5
                while tab.file_chooser is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                if tab.file_chooser is None:
                    raise BrowserActionError(f"clicking {ref} opened no file chooser; find the page's upload button.")
                self._send(tab, "DOM.setFileInputFiles", {"files": files, "backendNodeId": tab.file_chooser})
            finally:
                self._send(tab, "Page.setInterceptFileChooserDialog", {"enabled": False})
            return self._after_action(tab, since, note=f"Attached {len(files)} file(s).")

    def download(self, task: str, ref: str, path: str = "", wait_s: float = DOWNLOAD_WAIT_S) -> dict[str, Any]:
        """Click ref and save the file it downloads, or the PDF it opens in the browser."""
        with self._lock:
            tab = self._need_tab(task)
            incoming = _downloads_dir() / ".incoming"
            incoming.mkdir(parents=True, exist_ok=True)
            self._send(None, "Browser.setDownloadBehavior",
                       {"behavior": "allowAndName", "downloadPath": str(incoming), "eventsEnabled": True})
            known, since = set(self._downloads), time.monotonic()
            tab.popups.clear()
            try:
                point = self._point_of(tab, ref)
                if point is None:
                    self._checked(tab, {"op": "click", "ref": ref, "directLinks": False})
                else:
                    self._mouse(tab, *point)
                guid = None
                while time.monotonic() < since + max(5.0, min(wait_s, 300.0)):
                    guid = next((g for g in self._downloads if g not in known), None)
                    if guid is None and time.monotonic() > since + DOWNLOAD_START_S:
                        break
                    if guid is not None and self._downloads[guid]["state"] in ("completed", "canceled"):
                        break
                    time.sleep(0.1)
            finally:
                self._send(None, "Browser.setDownloadBehavior", {"behavior": "default"})
            if guid is not None:
                entry = self._downloads.pop(guid)
                if entry["state"] != "completed":
                    raise BrowserActionError(f"the download of {entry['name'] or 'the file'} did not finish "
                                             f"({entry['state']}).")
                for popup in tab.popups:  # a link aimed at a new tab leaves it empty once the file is saved
                    try:
                        self._send(None, "Target.closeTarget", {"targetId": popup})
                    except CDPError:
                        pass
                tab.popups.clear()
                target = _target_path(path, entry["name"])
                shutil.move(str(incoming / guid), str(target))
                return self._saved(tab, target, "downloaded")
            return self._save_opened_pdf(tab, path, since)

    def _save_opened_pdf(self, tab: Tab, path: str, since: float) -> dict[str, Any]:
        """The click showed a PDF in the viewer (in this tab or a new one): fetch it with the page's cookies."""
        source, popup = tab, None
        if tab.popups:
            popup = self._attach(tab.popups.pop())
            tab.popups.clear()
            self._wait_loaded(popup, since)
            source = popup
        try:
            got = self._evaluate(source, _FETCH_PDF_JS, SCRIPT_TIMEOUT_S, await_promise=True)
        finally:
            if popup is not None:
                self._drop(popup)
        if not isinstance(got, dict) or not got.get("data"):
            raise BrowserActionError("the click started no download and opened no PDF; check the ref with "
                                     "browser_snapshot, or use browser_pdf to save the page itself.")
        target = _target_path(path, got.get("name") or "document.pdf")
        target.write_bytes(base64.b64decode(got["data"]))
        return self._saved(tab, target, "inline_pdf")

    def pdf(self, task: str, path: str = "") -> dict[str, Any]:
        """Print the current page to a PDF file."""
        with self._lock:
            tab = self._need_tab(task)
            data = self._send(tab, "Page.printToPDF", {"printBackground": True}, timeout=60)["data"]
            target = _target_path(path, (tab.title or "page")[:80] + ".pdf", suffix=".pdf")
            target.write_bytes(base64.b64decode(data))
            return self._saved(tab, target, "page_pdf")

    def _saved(self, tab: Tab, target: Path, mode: str) -> dict[str, Any]:
        size = target.stat().st_size
        return {"ok": True, "url": tab.url, "title": tab.title, "note": "",
                "text": f"Saved {target} ({size} bytes, {mode}).", "path": str(target), "size_bytes": size}

    def fill_secret(self, task: str, ref: str, secret: str) -> dict[str, Any]:
        """Type a vault secret into a field. The secret never comes back in the result."""
        with self._lock:
            tab = self._need_tab(task)
            point = self._point_of(tab, ref)
            if point is None:
                raise BrowserActionError(f"{ref} is not on screen; scroll to it first.")
            since = time.monotonic()
            self._mouse(tab, *point)
            self._key(tab, "a", modifiers=2, commands=["selectAll"])
            self._send(tab, "Input.insertText", {"text": secret})
            return self._after_action(tab, since)

    def eval_page(self, task: str, expression: str) -> Any:
        """A raw expression in the task's tab (isolated world), for browser_vault: its inspection and
        fill scripts. Returns the value; secrets travel over the CDP WebSocket only."""
        with self._lock:
            tab = self._need_tab(task)
            return self._evaluate(tab, expression, SCRIPT_TIMEOUT_S, await_promise=True)

    def current_origin(self, task: str) -> str:
        with self._lock:
            tab = self._need_tab(task)
            info = self._send(None, "Target.getTargetInfo", {"targetId": tab.target_id}).get("targetInfo") or {}
            return info.get("url", tab.url)


_engine: Optional[Engine] = None
_engine_lock = threading.Lock()


_FETCH_PDF_JS = """(async () => {
  const answer = await fetch(location.href, {credentials: "include"});
  if (!(answer.headers.get("content-type") || "").includes("pdf")) return null;
  const blob = await answer.blob();
  const data = await new Promise((done) => {
    const reader = new FileReader();
    reader.onload = () => done(String(reader.result).split(",")[1]);
    reader.readAsDataURL(blob);
  });
  return {data, name: decodeURIComponent(location.pathname.split("/").pop() || "")};
})()"""


def _downloads_dir() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "browser_downloads"


def _target_path(path: str, name: str, suffix: str = "") -> Path:
    """The caller's path, or the site's file name in the downloads folder (never overwriting a file)."""
    if path:
        target = Path(path).expanduser()
        target = (target if target.is_absolute() else Path.cwd() / target).resolve()
    else:
        clean = re.sub(r"[^\w.() -]+", "_", name).strip(" .") or "download"
        target = _downloads_dir() / clean
        n = 1
        while target.exists():
            target = target.with_name(f"{Path(clean).stem}-{n}{Path(clean).suffix}")
            n += 1
    if suffix and target.suffix.lower() != suffix:
        target = target.with_suffix(suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def open_url(task: str) -> str:
    """The address of the task's current tab, without connecting to the browser ("" when none)."""
    e = _engine
    if e is None:
        return ""
    target = e._current.get(task)
    tab = e._tabs.get(target) if target else None
    return tab.url if tab is not None else ""


def engine() -> Engine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


def shot_data_url(result: dict[str, Any]) -> str:
    return "data:image/jpeg;base64," + result["image"]


def decode_size(result: dict[str, Any]) -> int:
    return len(base64.b64decode(result["image"]))
