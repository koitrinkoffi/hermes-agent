"""A small synchronous CDP client: one websocket to the browser, flat sessions per tab.

The browser stays the detached Brave of ``tools.browser_launcher``; this client only attaches over
its debugging port, like agent-browser did, so closing it never closes the window.
"""

from __future__ import annotations

import itertools
import json
import logging
import threading
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class CDPError(RuntimeError):
    """The browser answered a command with an error, or never answered."""


class CDP:
    def __init__(self, ws_url: str, open_timeout: float = 10.0):
        from websockets.sync.client import connect  # deferred: ~20 ms at import

        self._ws = connect(ws_url, max_size=None, open_timeout=open_timeout, compression=None)
        self._ids = itertools.count(1)
        self._pending: dict[int, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._listeners: list[Callable[[str, dict[str, Any], Optional[str]], None]] = []
        self.closed = False
        self._reader = threading.Thread(target=self._read, name="browser-pa-cdp", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        try:
            for raw in self._ws:
                msg = json.loads(raw)
                if "id" in msg:
                    with self._lock:
                        slot = self._pending.get(msg["id"])
                    if slot is not None:
                        slot["msg"] = msg
                        slot["event"].set()
                    continue
                for listener in list(self._listeners):
                    try:
                        listener(msg.get("method", ""), msg.get("params") or {}, msg.get("sessionId"))
                    except Exception:  # a listener bug must not stop the reader
                        logger.exception("browser_pa: CDP listener failed on %s", msg.get("method"))
        except Exception as exc:  # connection dropped: every waiter fails fast
            logger.info("browser_pa: CDP connection closed: %s", type(exc).__name__)
        finally:
            self.closed = True
            with self._lock:
                for slot in self._pending.values():
                    slot["event"].set()

    def on(self, listener: Callable[[str, dict[str, Any], Optional[str]], None]) -> None:
        self._listeners.append(listener)

    def send(self, method: str, params: Optional[dict[str, Any]] = None, session: Optional[str] = None,
             timeout: float = 30.0) -> dict[str, Any]:
        if self.closed:
            raise CDPError("the browser connection is closed")
        msg_id = next(self._ids)
        msg: dict[str, Any] = {"id": msg_id, "method": method, "params": params or {}}
        if session:
            msg["sessionId"] = session
        slot: dict[str, Any] = {"event": threading.Event(), "msg": None}
        with self._lock:
            self._pending[msg_id] = slot
        try:
            with self._send_lock:
                self._ws.send(json.dumps(msg))
            if not slot["event"].wait(timeout):
                raise CDPError(f"{method} got no answer within {timeout:.0f}s")
            answer = slot["msg"]
            if answer is None:
                raise CDPError("the browser connection closed")
            if "error" in answer:
                raise CDPError(f"{method}: {answer['error'].get('message', answer['error'])}")
            return answer.get("result") or {}
        finally:
            with self._lock:
                self._pending.pop(msg_id, None)

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            pass
