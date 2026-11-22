"""Attention ledger: every Telegram message Hermes puts in front of Koitrin, one line each.

Step 0 of the Telegram attention gate (Koitrin, 22/11/2026, design in
~/Documents/projects/llm-stuff/hermes-notifications/CONCEPTION.md): OBSERVE ONLY. Nothing is
blocked, delayed or changed; the ledger answers « how many messages, from where, did they ring ».

Three paths reach Telegram, all recorded here:
- ``gateway``: the Telegram adapter's general request (conversations, crons, system notices),
  instrumented by :func:`instrument_request`;
- ``hermes_send``: the standalone sender behind ``hermes send`` and the send_message tool, same hook;
- ``script``: plugins and scripts calling the Bot API directly, through :func:`record_raw`.

One JSON line per Bot API call that shows something (send*, edit*, copy, forward), in
``~/.hermes/state/attention/ledger-YYYY-MM.jsonl`` (override: ``HERMES_ATTENTION_DIR``). Fields:
ts, path, endpoint, chat, thread, notify (False when sent with disable_notification), message_id,
chars, caller (the first frames outside the Telegram plumbing, or the script), preview (100 chars).
Never raises: a ledger failure must never cost a message.

    python hermes_attention.py report [--since YYYY-MM-DD] [--by caller|endpoint]
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

#: Bot API methods that put something in front of the user. sendChatAction (typing) is not one.
_SHOWING_PREFIXES = ("send", "edit", "copy", "forward")
_NOT_SHOWING = {"sendChatAction"}

#: Frames skipped when looking for who asked for the send: whole packages, and exact files.
_PLUMBING_DIRS = {"telegram", "asyncio", "httpx", "httpcore", "anyio", "concurrent"}
_PLUMBING_FILES = {"hermes_attention.py", "threading.py", "send_message_senders.py"}
_PLUMBING_TAILS = {("telegram", "adapter.py"), ("platforms", "base.py")}


def _is_plumbing(path: str) -> bool:
    parts = Path(path).parts
    if not parts:
        return True
    if parts[-1] in _PLUMBING_FILES or tuple(parts[-2:]) in _PLUMBING_TAILS:
        return True
    return any(part in _PLUMBING_DIRS for part in parts[:-1])


def ledger_dir() -> Path:
    return Path(os.environ.get("HERMES_ATTENTION_DIR") or Path.home() / ".hermes" / "state" / "attention")


def _ledger_file(ts: float) -> Path:
    return ledger_dir() / time.strftime("ledger-%Y-%m.jsonl", time.localtime(ts))


def _endpoint(url: str) -> str:
    return str(url or "").rstrip("/").rsplit("/", 1)[-1]


def is_showing(endpoint: str) -> bool:
    return endpoint not in _NOT_SHOWING and endpoint.startswith(_SHOWING_PREFIXES)


def _caller(depth: int = 3) -> str:
    """« file:function » of the first ``depth`` frames outside the Telegram plumbing, innermost first."""
    try:
        frame = sys._getframe(2)
    except ValueError:
        return ""
    found: list[str] = []
    while frame is not None and len(found) < depth:
        path = frame.f_code.co_filename
        if not _is_plumbing(path):
            parts = Path(path).parts
            short = "/".join(parts[-2:]) if len(parts) >= 2 else path
            found.append(f"{short}:{frame.f_code.co_name}")
        frame = frame.f_back
    return " < ".join(found)


def _process_caller() -> str:
    """For one-shot processes (``hermes send`` from a script): our argv and the parent's command line."""
    try:
        me = " ".join(Path(a).name if i == 0 else a for i, a in enumerate(sys.argv[:3]))
        raw = Path(f"/proc/{os.getppid()}/cmdline").read_bytes().split(b"\0")
        parent = " ".join(Path(p.decode(errors="replace")).name if i == 0 else p.decode(errors="replace")
                          for i, p in enumerate(raw[:3]) if p)
        return f"{me} < {parent}"[:200]
    except Exception:
        return ""


def _text_of(params: dict[str, Any]) -> str:
    for key in ("text", "caption"):
        value = params.get(key)
        if isinstance(value, str):
            return value
    return ""


def _message_id(result: Any) -> Optional[int]:
    if isinstance(result, dict):
        mid = result.get("message_id")
        if isinstance(mid, int):
            return mid
    if isinstance(result, list) and result and isinstance(result[0], dict):
        return _message_id(result[0])
    return None


def record_raw(path: str, endpoint: str, params: Optional[dict[str, Any]] = None, result: Any = None,
               caller: str = "") -> None:
    """Append one ledger line. ``params`` are the Bot API parameters as sent. Never raises."""
    try:
        if not is_showing(endpoint):
            return
        params = params or {}
        text = _text_of(params)
        ts = time.time()
        line = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)),
            "path": path,
            "endpoint": endpoint,
            "chat": str(params.get("chat_id", "")),
            "thread": params.get("message_thread_id"),
            "notify": not bool(params.get("disable_notification")),
            "message_id": _message_id(result) or params.get("message_id"),
            "chars": len(text),
            "caller": caller or _caller() or _process_caller(),
            "preview": " ".join(text.split())[:100],
        }
        target = _ledger_file(ts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _params_of(request_data: Any) -> dict[str, Any]:
    try:
        params = getattr(request_data, "parameters", None)
        return dict(params) if isinstance(params, dict) else {}
    except Exception:
        return {}


def instrument_request(request: Any, path: str) -> Any:
    """Re-tag a PTB request instance so every successful ``post`` is recorded.

    PTB request classes use ``__slots__`` (no instance ``__dict__`` on Python 3.13+), so the instance is
    re-classed to a thin ``__slots__ = ()`` subclass, the same trick as the adapter's polling request.
    Returns the same object. Never raises: on any problem the request is returned untouched.
    """
    try:
        base = type(request)
        if getattr(base, "_hermes_attention_path", None):
            return request

        class _AttentionRequest(base):  # type: ignore[misc, valid-type]
            __slots__ = ()
            _hermes_attention_path = path

            async def post(self, url, request_data=None, *args, **kwargs):
                result = await super().post(url, request_data, *args, **kwargs)
                endpoint = _endpoint(url)
                if is_showing(endpoint):
                    record_raw(path, endpoint, _params_of(request_data), result,
                               caller=_caller() or (_process_caller() if path == "hermes_send" else ""))
                return result

        _AttentionRequest.__name__ = f"Attention{base.__name__}"
        request.__class__ = _AttentionRequest
    except Exception:
        pass
    return request


# --------------------------------------------------------------------------- report


def _read(since: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for file in sorted(ledger_dir().glob("ledger-*.jsonl")):
        for raw in file.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if str(row.get("ts", "")) >= since:
                rows.append(row)
    return rows


def report(since: str = "", by: str = "caller") -> str:
    rows = _read(since)
    if not rows:
        return "(nothing recorded)"
    days: dict[str, Counter] = defaultdict(Counter)
    groups: Counter = Counter()
    ringing: Counter = Counter()
    for row in rows:
        day = str(row.get("ts", ""))[:10]
        new = not str(row.get("endpoint", "")).startswith("edit")
        days[day]["new"] += new
        days[day]["edits"] += not new
        days[day]["ring"] += bool(new and row.get("notify"))
        key = str(row.get(by) or "?").split(" < ")[0] if by == "caller" else str(row.get(by) or "?")
        key = f"{row.get('path')} | {key}"
        if new:
            groups[key] += 1
            ringing[key] += bool(row.get("notify"))
    out = ["day         new  ring  edits"]
    for day in sorted(days):
        c = days[day]
        out.append(f"{day}  {c['new']:4} {c['ring']:5} {c['edits']:6}")
    out.append("")
    out.append(f"new messages by {by} (ringing in brackets)")
    for key, count in groups.most_common():
        out.append(f"{count:5} ({ringing[key]:3})  {key}")
    return "\n".join(out)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Telegram attention ledger (observe only)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report", help="messages per day and per source")
    rep.add_argument("--since", default="")
    rep.add_argument("--by", default="caller", choices=["caller", "endpoint", "chat", "thread", "path"])
    args = parser.parse_args(argv)
    print(report(args.since, args.by))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
