"""Managed local browser (hermes-mods): persistent profile, detached lifetime.

Two layers, both keyed off the ``browser.local`` config block:

* **Persistent-profile backend** (2026-07-17). ``browser.local.profile_dir``
  makes every local task share ONE fixed agent-browser session backed by that
  Chromium profile, so cookies and logins survive daemon and Hermes restarts.
  Chromium locks its user-data dir, so a single shared browser is a
  requirement, not a simplification.

* **Detached lifetime** (2026-08-29). The local Chromium is no longer launched
  *through* agent-browser as a child of its daemon: ``tools/browser_launcher``
  starts it double-forked (PPID 1) and every session attaches over CDP. No
  Hermes shutdown path can take the window down mid-task - not the ``atexit``
  handler, not a gateway SIGKILL, not the orphan reaper's tree-kill - because
  the browser is in nobody's process tree. ``close`` on a ``--cdp`` session
  only disconnects, so the upstream cleanup paths keep reaping daemons without
  touching the window. The browser is closed only on purpose (``browser_close``
  or the inactivity net), through CDP ``Browser.close``, which writes
  ``exit_type: "Normal"``: no "restore pages?" bubble on the next launch.

The persistent-profile session is now the fallback used when the detached
launch fails. Everything here is additive: upstream modules call in at a
handful of hook points (session creation, the command runner, the local-backend
gate, the janitor) and nothing upstream is disarmed. This module imports only
the standard library at import time; Hermes modules are imported lazily so the
hook modules can import it without a cycle.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


# ---------------------------------------------------------------------------
# browser.local settings
# ---------------------------------------------------------------------------

_settings_cache: Dict[str, Dict[str, Any]] = {}


def local_browser_settings() -> Dict[str, Any]:
    """The ``browser.local`` block, cached per profile home.

    * ``profile_dir`` - Chromium user-data directory. When set, local sessions
      stop using ephemeral ``h_<uuid>`` names and share one fixed session
      backed by this profile.
    * ``headed`` - launch with a visible window.
    * ``session_name`` - fixed agent-browser session name (default ``hermes``).
    * ``viewport`` - ``"WxH"`` re-applied after every ``open`` so pages render
      at the same aspect ratio whatever the window manager does to the window.
    """
    from hermes_constants import hermes_home_key

    home = hermes_home_key()
    cached = _settings_cache.get(home)
    if cached is not None:
        return cached
    settings: Dict[str, Any] = {"profile_dir": None, "headed": False, "session_name": "hermes", "viewport": None}
    try:
        from hermes_cli.config import read_raw_config

        block = (read_raw_config().get("browser", {}) or {}).get("local", {}) or {}
        profile_dir = str(block.get("profile_dir") or "").strip()
        if profile_dir:
            settings["profile_dir"] = os.path.expanduser(profile_dir)
        settings["headed"] = bool(block.get("headed", False))
        session_name = str(block.get("session_name") or "").strip()
        if session_name:
            settings["session_name"] = session_name
        viewport = str(block.get("viewport") or "").strip().lower()
        if viewport:
            try:
                w, h = (int(p) for p in viewport.split("x", 1))
                if w > 0 and h > 0:
                    settings["viewport"] = (w, h)
            except (ValueError, TypeError):
                logger.warning("Invalid browser.local.viewport %r (want WxH)", viewport)
    except Exception as e:
        logger.debug("Could not read browser.local config: %s", e)
    _settings_cache[home] = settings
    return settings


def reset_settings_cache() -> None:
    _settings_cache.clear()


# ---------------------------------------------------------------------------
# Persistent-profile local session (fallback backend)
# ---------------------------------------------------------------------------

def persistent_profile_session(task_id: str) -> Optional[Dict[str, Any]]:
    """Session record for the persistent-profile backend, or None when unset."""
    settings = local_browser_settings()
    if not settings["profile_dir"]:
        return None
    try:
        os.makedirs(settings["profile_dir"], mode=0o700, exist_ok=True)
    except OSError as e:
        logger.warning("Could not create browser profile dir %s: %s", settings["profile_dir"], e)
    logger.info("Using persistent local browser session %s (profile=%s) for task %s",
                settings["session_name"], settings["profile_dir"], task_id)
    return {
        "session_name": settings["session_name"],
        "bb_session_id": None,
        "cdp_url": None,
        "features": {"local": True, "persistent_profile": True},
    }


def is_persistent_profile(session_info: Dict[str, Any]) -> bool:
    return bool((session_info.get("features") or {}).get("persistent_profile"))


def launch_args(session_info: Dict[str, Any]) -> Tuple[list, bool]:
    """``(extra argv, headed)`` for a persistent-profile session.

    ``--profile`` and ``--headed`` are part of agent-browser's launch identity:
    they must be passed on EVERY invocation, or the daemon treats a later call
    as a different browser config and spawns a second instance.
    """
    if not is_persistent_profile(session_info):
        return [], False
    settings = local_browser_settings()
    return ["--profile", settings["profile_dir"]], bool(settings["headed"])


def viewport_args(session_info: Dict[str, Any]) -> Optional[list]:
    """``set viewport W H`` args to re-apply after an ``open``, or None.

    Window managers (Wayland/mutter) override the requested window size, and a
    viewport set through CDP emulation survives navigations but not browser
    relaunches - re-applying on every ``open`` covers both.
    """
    if not is_persistent_profile(session_info):
        return None
    viewport = local_browser_settings()["viewport"]
    if not viewport:
        return None
    return ["viewport", str(viewport[0]), str(viewport[1])]


def is_persistent_browser_session(task_id: Optional[str] = None) -> bool:
    """True when the task's live session uses the persistent local profile.

    The per-turn finalizer and ``Agent.close()`` must NOT reap such a session:
    its agent-browser daemon owns the browser, so killing it between turns
    tears the window down and drops in-memory page state, which breaks any
    MULTI-TURN browser task (a login that stops on a 2FA prompt, asks the user
    for the code and resumes next turn). The idle reaper and gateway shutdown
    still reap it. Checks exactly the keys ``cleanup_browser(task_id)`` would
    reap (the task key, its ``::local`` sidecar, the recorded last-active key),
    so cloud and ephemeral sessions are never spared.
    """
    from tools import browser_tool as bt

    tid = task_id or "default"
    candidate_keys = [tid, f"{tid}{bt._LOCAL_SUFFIX}"]
    recorded = bt._last_active_session_key.get(tid)
    if recorded and recorded not in candidate_keys:
        candidate_keys.append(recorded)
    with bt._cleanup_lock:
        return any(is_persistent_profile(bt._active_sessions.get(key) or {}) for key in candidate_keys)


# ---------------------------------------------------------------------------
# Detached managed browser
# ---------------------------------------------------------------------------

#: HTTP CDP base URL of the browser this process manages, or None.
MANAGED_CDP_URL: Optional[str] = None
#: Fixed agent-browser session name for the managed endpoint. Upstream mints a
#: random ``cdp_<uuid>`` per session key, which would spawn one daemon (plus
#: socket dir and owner_pid file) per task.
MANAGED_CDP_SESSION_NAME = "hermes_cdp"
_last_activity: float = 0.0
_tab_fingerprint: Optional[Tuple[str, ...]] = None
#: Session keys that attached to an already-open browser and have not yet been
#: handed the tab inventory.
PENDING_RESUME_HINT: set = set()
#: Session keys whose browser was relaunched under them; the next tool result
#: says so (the relaunched window restores its previous tabs, so the active
#: page may not be the one the model expects).
RELAUNCH_NOTICES: set = set()
_lock = threading.Lock()


def applies() -> bool:
    """Whether this install's browser is the managed local persistent-profile one.

    False when the operator pointed Hermes elsewhere (``/browser connect``, a
    ``browser.cdp_url``, a cloud provider, Camofox): an explicit human choice
    always wins over the managed path.
    """
    from tools import browser_tool as bt
    from tools import browser_tool_cdp as _cdp
    from tools import browser_tool_cloud as _cloud

    raw = _cdp._get_cdp_override_raw()
    if raw and raw != MANAGED_CDP_URL:
        return False
    try:
        if bt._is_camofox_mode():
            return False
    except Exception:
        pass
    try:
        if _cloud._get_cloud_provider() is not None:
            return False
    except Exception:
        pass
    try:
        return bool(local_browser_settings().get("profile_dir"))
    except Exception:
        return False


def is_managed_cdp_url(cdp_url: str) -> bool:
    """True when *cdp_url* addresses the browser this process manages."""
    if not MANAGED_CDP_URL or not cdp_url:
        return False
    try:
        return urlparse(cdp_url).port == urlparse(MANAGED_CDP_URL).port
    except Exception:
        return False


def override_is_managed_loopback(raw: str) -> bool:
    """True when the CDP override *raw* is the managed browser's own loopback endpoint.

    That browser runs on this host, launched by this process, so its network
    position is the terminal's: it counts as a local backend (approved by
    Koitrin 2026-09-29).
    """
    if not raw or not MANAGED_CDP_URL or raw != MANAGED_CDP_URL:
        return False
    try:
        return (urlparse(raw).hostname or "") in _LOOPBACK_HOSTS
    except Exception:
        return False


def ensure(task_id: str) -> Optional[bool]:
    """Guarantee a live browser and point ``BROWSER_CDP_URL`` at it.

    Must run BEFORE the CDP override is resolved: resolution performs
    ``/json/version`` discovery with a 10 s timeout, so pointing at a dead
    endpoint stalls every call. The URL is published through the environment
    rather than ``config.yaml`` so the config never claims an endpoint exists
    while the browser is closed, which is its normal state here.

    Returns True when an already-open browser was joined, False when one was
    launched, None when the managed path does not apply or the launch failed
    (the caller then stays on the ordinary session path).
    """
    global MANAGED_CDP_URL, _last_activity, _tab_fingerprint
    if not applies():
        return None
    try:
        from tools import browser_launcher

        base, attached = browser_launcher.ensure_running()
    except Exception as exc:
        logger.warning("Managed browser could not be started: %s", exc)
        return None
    with _lock:
        MANAGED_CDP_URL = base
        os.environ["BROWSER_CDP_URL"] = base
        _last_activity = time.time()
        try:
            _tab_fingerprint = browser_launcher.tab_fingerprint(base)
        except Exception:
            _tab_fingerprint = None
        if attached:
            PENDING_RESUME_HINT.add(task_id)
    return attached


def forget() -> None:
    """Drop every trace of the managed endpoint once the browser is closed."""
    global MANAGED_CDP_URL, _tab_fingerprint
    with _lock:
        MANAGED_CDP_URL = None
        _tab_fingerprint = None
        PENDING_RESUME_HINT.clear()
        os.environ.pop("BROWSER_CDP_URL", None)


def maybe_close_idle(timeout: Optional[float]) -> None:
    """Close the managed browser after a long idle period - unless a human is using it.

    The guard is the whole point. This is the operator's own window on his own
    profile, and he drives it himself between agent tasks: if the set of open
    page URLs moved since our last tool call, somebody is using it, so the net
    stands down and re-arms instead of closing a page being read.
    ``browser.inactivity_timeout: 0`` disables the net.
    """
    global _last_activity, _tab_fingerprint
    if not timeout or timeout <= 0:
        return
    with _lock:
        base, last, known = MANAGED_CDP_URL, _last_activity, _tab_fingerprint
    if not base or not last or (time.time() - last) < timeout:
        return
    try:
        from tools import browser_launcher

        current = browser_launcher.tab_fingerprint(base)
        if current is None:
            forget()  # browser already gone
            return
        if known is not None and current != known:
            with _lock:
                _tab_fingerprint = current
                _last_activity = time.time()
            logger.info("Managed browser idle for %ss but its tabs changed - a human is "
                        "using the window; leaving it open.", int(timeout))
            return
        logger.info("Closing managed browser after %ss of inactivity", int(timeout))
        browser_launcher.close_browser()
        forget()
    except Exception as exc:
        logger.debug("Idle managed-browser check failed: %s", exc)


def relaunch_after_refused(task_id: str, command: str, result: Dict[str, Any]) -> bool:
    """Relaunch a vanished managed browser; True when the caller should retry once.

    The window can disappear under us (closed by the user, crash, reboot):
    agent-browser then fails with "Connection refused" on the stale endpoint.
    The cached session still carries the dead endpoint and the CDP supervisor
    is bound to it: repoint the one, restart the other.
    """
    if (
        command in ("close", "tab")
        or result.get("success")
        or "connection refused" not in str(result.get("error", "")).lower()
        or not applies()
    ):
        return False
    from tools import browser_tool as bt
    from tools import browser_tool_cdp as _cdp

    logger.info("browser '%s': CDP endpoint refused - relaunching the managed browser and retrying", command)
    RELAUNCH_NOTICES.add(task_id)
    try:
        ensure(task_id)
        fresh = _cdp._get_cdp_override()
        with bt._cleanup_lock:
            sess = bt._active_sessions.get(task_id)
        if sess is not None and fresh:
            sess["cdp_url"] = fresh
        _cdp._stop_cdp_supervisor(task_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("managed browser relaunch failed: %s", exc)
        return False
    return True


# ---------------------------------------------------------------------------
# Tab inventory handed to the agent after attaching to an open browser
# ---------------------------------------------------------------------------

def resume_hint(task_id: str) -> Optional[Dict[str, Any]]:
    """Tab inventory for the agent's first call after an attach.

    Delivered in the tool RESULT rather than the system prompt: it costs nothing
    on the many turns that never touch a browser, and it lands in front of the
    model when it is actionable.
    """
    from tools import browser_tool as bt
    from tools import browser_tool_session as _session

    try:
        result = _session._run_browser_command(task_id, "tab", ["list"], timeout=8)
        if not result.get("success"):
            return None
        tabs, _active = bt._normalize_tab_payload(result.get("data", {}))
        if not tabs:
            return None
        return {
            "reason": "attached_to_existing_browser",
            "message": (
                "The browser was already open - you did not start it. Review "
                "the tabs below: close the ones irrelevant to the current task "
                "with browser_tab(action='close', index=N), and use the "
                "relevant ones instead of re-navigating. NEVER close a tab "
                "marked \"protected\": that is the page the user was on."
            ),
            "tabs": [
                {"index": t["index"], "title": t.get("title", ""), "url": t.get("url", ""),
                 "protected": bool(t.get("active"))}
                for t in tabs
            ],
        }
    except Exception as exc:  # never let the hint break a tool call
        logger.debug("Browser resume hint failed: %s", exc)
        return None


def with_resume_hint(handler: Callable) -> Callable:
    """Attach the tab inventory to the first tool result after an attach.

    Wrapping at the registry level means the hint reaches the model whichever
    browser tool it reaches for first. Strictly additive: on any failure the
    original result is returned byte for byte.
    """
    @functools.wraps(handler)
    def wrapped(args, **kw):
        result = handler(args, **kw)
        task_id = kw.get("task_id") or "default"
        with _lock:
            pending = task_id in PENDING_RESUME_HINT
            PENDING_RESUME_HINT.discard(task_id)
        if not pending or not isinstance(result, str):
            return result
        hint = resume_hint(task_id)
        if hint is None:
            return result
        try:
            payload = json.loads(result)
        except (ValueError, TypeError):
            return result
        if not isinstance(payload, dict):
            return result
        payload["browser_resume"] = hint
        return json.dumps(payload, ensure_ascii=False)

    wrapped._hermes_resume_wrapped = True  # type: ignore[attr-defined]
    return wrapped


# ---------------------------------------------------------------------------
# browser_start / browser_close
# ---------------------------------------------------------------------------

def browser_start(task_id: Optional[str] = None) -> str:
    """Open the browser window without navigating.

    Rarely needed: ``ensure`` already runs where every browser tool creates its
    session. This lets the agent deliberately put a window on screen, and keeps
    the start/close pair symmetrical for the model.
    """
    try:
        attached = ensure(task_id or "default")
    except Exception as exc:
        return json.dumps({"success": False, "error": f"Failed to start the browser: {exc}"}, ensure_ascii=False)
    if attached is None:
        return json.dumps({"success": False, "error": (
            "This install is not using the managed local browser (a cloud provider, Camofox, "
            "or an explicit CDP endpoint is configured); there is nothing to start.")}, ensure_ascii=False)
    return json.dumps({"success": True, "attached": attached,
                       "message": "Attached to the browser that was already open." if attached else "Browser started."},
                      ensure_ascii=False)


def browser_close(task_id: Optional[str] = None) -> str:
    """Close the browser window for real, gracefully.

    Nothing else closes it: a task ending, a session ending or the gateway dying
    all leave it standing. Closing goes through CDP ``Browser.close`` so the
    profile records ``exit_type: "Normal"``; a stubborn browser is escalated to
    SIGTERM and never to SIGKILL (SIGKILL is what wrote ``"Crashed"``).
    """
    from tools import browser_tool_lifecycle as _lifecycle

    # Drop the Hermes-side session first so no daemon keeps talking to an
    # endpoint that is about to disappear.
    try:
        _lifecycle.cleanup_browser(task_id or "default")
    except Exception as exc:
        logger.debug("Session cleanup before browser close failed: %s", exc)
    try:
        from tools import browser_launcher

        if not browser_launcher.is_running():
            forget()
            return json.dumps({"success": True, "closed": False, "message": "No browser was open."}, ensure_ascii=False)
        closed = browser_launcher.close_browser()
    except Exception as exc:
        return json.dumps({"success": False, "error": f"Failed to close the browser: {exc}"}, ensure_ascii=False)
    forget()
    if closed:
        return json.dumps({"success": True, "closed": True, "message": "Browser closed cleanly."}, ensure_ascii=False)
    return json.dumps({"success": False, "closed": False, "error": (
        "The browser ignored both Browser.close and SIGTERM. It was deliberately left running "
        "rather than SIGKILLed, which would mark the profile as crashed.")}, ensure_ascii=False)
