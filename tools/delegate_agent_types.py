"""Named subagent types (local mod, Koitrin; first written 2026-08-09, ported to v0.22 on 2026-10-31).

``delegate_task`` tasks may carry ``agent_type``: a file ``<home>/agents/<name>.md`` whose frontmatter
sets the child up and whose body is the child's whole system prompt (no generic subagent scaffold):

    ---
    name: writer-pro
    tools: none                     # none | comma list of toolsets (restrict only, never widen)
    sync: true                      # the call runs in the foreground: the child's text is the result
    model: ollama-cloud:gemma4:31b  # "provider:model" or a bare model id; absent = the session model
    fallback: inherit               # the pinned model failing falls back to the session model
    context_files:                  # read at call time and put before the brief, WHOLE
      - path: ~/…/style-rules-{lang}.md        # {lang} = the brief's "LANGUAGE :" (default fr)
      - path: "~/atlas/…/Ma façon d'écrire.md"
        title: "GUIDE DE STYLE DE KOITRIN (ses vrais messages) :"
    context_command: ~/…/thread_context.py   # brief on stdin; its stdout goes after the files
    ---
    You are a focused writing subagent. …

Why the context is composed here (30-31/10): over 140 writer-pro calls the parent model never passed
Koitrin's 10 kB voice guide whole, it pasted its own 12-line summary; and the conversation the
writer answers depended on what the parent copied. Files and the live thread are now read by code;
anything the parent wrote before its "BRIEF :" line is dropped.

Each writer output is appended to WRITER_LEDGER: the approvals plugin refuses a send whose text
is not close to one of them (31/10: three turns drafted a reply without the writer and two said
they had used it).

In 0.21 this lived inside delegate_tool.py. v0.22 split delegation into delegate_tool_* modules and
routes every task through a delegation provider; this module keeps the whole feature in one place
and delegate_tool.py only calls it (resolve, route, build, record).
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from typing import Any, Optional

logger = logging.getLogger("tools.delegate_tool")

WRITER_LEDGER = os.path.expanduser("~/.hermes/state/writer/ledger.jsonl")
_CONTEXT_COMMAND_TIMEOUT = 60
_BRIEF_START_RE = re.compile(r"^[ \t]*BRIEF[ \t]*:", re.MULTILINE)
_BRIEF_LANG_RE = re.compile(r"^[ \t]*(?:LANGUAGE|LANGUE)[ \t]*:[ \t]*([A-Za-z]{2})\b", re.MULTILINE)
_BRIEF_FIELD_RE = r"^[ \t]*{}[ \t]*:[ \t]*(.*)$"


def _agents_dir():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "agents"


def available_types() -> list[str]:
    try:
        return sorted(p.stem for p in _agents_dir().glob("*.md"))
    except OSError:
        return []


def load_agent_type(name: str) -> dict[str, Any]:
    """The parsed type; ValueError (user-facing) for an unknown name or a bad frontmatter."""
    import yaml

    path = _agents_dir() / f"{name}.md"
    if not path.is_file():
        raise ValueError(
            f"Unknown agent_type {name!r}. Available: {', '.join(available_types()) or '(none defined)'} — define "
            f"types as {_agents_dir()}/<name>.md. Omit 'agent_type' for a generic subagent."
        )
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            try:
                meta = yaml.safe_load(raw[3:end]) or {}
            except Exception as exc:
                raise ValueError(f"agent_type {name!r}: invalid frontmatter: {exc}") from None
            body = raw[end + 4:]
    tools = meta.get("tools")
    if isinstance(tools, str):
        tools = tools.strip()
        tools = "none" if tools.lower() == "none" else [t.strip() for t in tools.split(",") if t.strip()]
    elif tools is not None and not isinstance(tools, list):
        raise ValueError(f"agent_type {name!r}: 'tools' must be 'none' or a list of toolsets")
    fallback = meta.get("fallback")
    fallback = str(fallback).strip().lower() if fallback else None
    if fallback not in (None, "inherit"):
        raise ValueError(f"agent_type {name!r}: 'fallback' must be 'inherit' or absent")
    context_files = meta.get("context_files") or []
    if not isinstance(context_files, list):
        raise ValueError(f"agent_type {name!r}: 'context_files' must be a list")
    for entry in context_files:
        if not (isinstance(entry, dict) and isinstance(entry.get("path"), str)):
            raise ValueError(f"agent_type {name!r}: each 'context_files' entry needs a 'path'")
    command = meta.get("context_command")
    if command is not None and not isinstance(command, str):
        raise ValueError(f"agent_type {name!r}: 'context_command' must be a path string")
    model = meta.get("model")
    effort = meta.get("reasoning_effort")
    if effort is not None:
        from hermes_constants import parse_reasoning_effort
        if parse_reasoning_effort(effort) is None:
            raise ValueError(f"agent_type {name!r}: unknown 'reasoning_effort' {effort!r}")
    return {
        "name": name,
        "tools": tools,  # None = inherit the parent's, "none" = no tools, list = whitelist
        "sync": bool(meta.get("sync", False)),
        "model": str(model).strip() if model else None,
        "fallback": fallback,
        "prompt": body.strip(),
        "context_files": context_files,
        "context_command": command.strip() if command else None,
        "reasoning_effort": effort,  # None = the delegation default; the writer types pin theirs (08/11)
    }


def resolve_task_types(task_list: list[dict[str, Any]], top_level: Optional[str] = None
                       ) -> tuple[list[Optional[dict[str, Any]]], Optional[str]]:
    """One type (or None) per task; per-task ``agent_type`` beats the top-level one. (types, error)."""
    cache: dict[str, dict[str, Any]] = {}
    out: list[Optional[dict[str, Any]]] = []
    for task in task_list:
        name = str(task.get("agent_type") or top_level or "").strip()
        if not name:
            # 02/11 12:00: a sweep sent 7 BRIEFs to generic subagents (no agent_type), so the drafts lacked the
            # voice guide and live thread, and the writer lock refused them only at the end. Refuse at once.
            if _BRIEF_START_RE.search(str(task.get("context") or "")):
                return [], ('A task carries a BRIEF but no agent_type: a generic subagent never gets Koitrin\'s voice '
                            'guide or the live thread, and the writer lock will refuse its text. Call again with '
                            'agent_type="writer-pro" (or "writer"), one delegate_task per message (skill draft-outbound).')
            out.append(None)
            continue
        if name not in cache:
            try:
                cache[name] = load_agent_type(name)
            except ValueError as exc:
                return [], str(exc)
        out.append(cache[name])
    return out, None


# --------------------------------------------------------------------------- context
def _strip_front_matter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip("\n")
    return text


def _run_context_command(type_def: dict[str, Any], command: str, brief: str) -> str:
    """The script gets the brief on stdin and prints the live thread + Koitrin's decisions about the person.
    Exit != 0 refuses the call with the script's reason (no THREAD line, thread unreadable)."""
    path = os.path.expanduser(command)
    argv = [sys.executable, path] if path.endswith(".py") else [path]
    try:
        proc = subprocess.run(argv, input=brief, capture_output=True, text=True, timeout=_CONTEXT_COMMAND_TIMEOUT, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"agent_type {type_def.get('name')!r}: the thread could not be read ({exc}). "
                         "Do not write the message without it; tell Koitrin.") from None
    out = (proc.stdout or "").strip()
    if proc.returncode != 0:
        raise ValueError(f"agent_type {type_def.get('name')!r}: {out or (proc.stderr or '').strip()[-500:]}")
    return out


def compose_context(type_def: dict[str, Any], context: Optional[str]) -> Optional[str]:
    """The task context with the type's files (and command output) first, then the brief.
    ValueError when a file is missing: a writer without the guide writes generic prose."""
    files = type_def.get("context_files") or []
    command = type_def.get("context_command")
    if not files and not command:
        return context
    brief = context or ""
    match = _BRIEF_START_RE.search(brief)
    if match:
        brief = brief[match.start():]
    lang_match = _BRIEF_LANG_RE.search(brief)
    lang = lang_match.group(1).lower() if lang_match else "fr"
    parts: list[str] = []
    for entry in files:
        raw_path = entry["path"]
        path = os.path.expanduser(raw_path.replace("{lang}", lang))
        if not os.path.isfile(path) and "{lang}" in raw_path:
            path = os.path.expanduser(raw_path.replace("{lang}", "en"))  # no block for that language: English
        try:
            with open(path, encoding="utf-8") as fh:
                text = _strip_front_matter(fh.read()).strip()
        except OSError as exc:
            raise ValueError(f"agent_type {type_def.get('name')!r}: cannot read {path}: {exc}. "
                             "Do not write the message without it; tell Koitrin.") from None
        title = entry.get("title")
        parts.append(f"{title}\n---\n{text}\n---" if title else text)
    if command:
        live = _run_context_command(type_def, command, brief)
        if live:
            parts.append(live)
    if brief.strip():
        parts.append(brief.strip())
    return "\n\n".join(parts)


def compose_task_contexts(task_list: list[dict[str, Any]], types: list[Optional[dict[str, Any]]]
                          ) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Tasks with their composed context, read before any child exists. (tasks, error)."""
    out = []
    for task, type_def in zip(task_list, types):
        if type_def and (type_def.get("context_files") or type_def.get("context_command")):
            try:
                task = {**task, "context": compose_context(type_def, task.get("context"))}
            except ValueError as exc:
                return [], str(exc)
        out.append(task)
    return out, None


def child_system_prompt(type_def: dict[str, Any], goal: str, context: Optional[str]) -> str:
    """A typed child's whole scaffold: the type body, its task, its context."""
    parts = [type_def["prompt"], "", f"YOUR TASK:\n{goal}"]
    if context and context.strip():
        parts.append(f"\nCONTEXT:\n{context}")
    return "\n".join(parts)


def child_toolsets(type_def: Optional[dict[str, Any]], toolsets: Optional[list[str]]) -> Optional[list[str]]:
    """The toolsets asked for a typed child before the generic resolution (which only ever narrows)."""
    tools = (type_def or {}).get("tools")
    if isinstance(tools, list) and tools and not toolsets:
        return list(tools)
    return toolsets


# --------------------------------------------------------------------------- model route
def _known_provider_slugs() -> set[str]:
    known: set[str] = set()
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY
        known |= {str(k).lower() for k in PROVIDER_REGISTRY}
    except Exception:
        pass
    try:
        from hermes_cli.config import load_config_readonly
        for entry in load_config_readonly().get("custom_providers") or []:
            if isinstance(entry, dict) and entry.get("name"):
                known.add(f"custom:{str(entry['name']).strip().lower()}")
    except Exception:
        pass
    known.add("custom")
    # openrouter is resolved apart from PROVIDER_REGISTRY (auth.py), so it was missing here: an agent file with
    # "openrouter:google/gemma-4-26b-a4b-it:free" became a bare model id on the session provider (17/11).
    known.add("openrouter")
    return known


def split_provider_model(raw: str) -> tuple[Optional[str], str]:
    """"provider:model" → (provider, model). Longest known provider prefix wins, so
    "custom:lemonade:Qwen3.5-4B" is the custom:lemonade provider and a bare "gemma4:31b" stays a model id."""
    raw = (raw or "").strip()
    if ":" not in raw:
        return None, raw
    known = _known_provider_slugs()
    parts = raw.split(":")
    for i in range(len(parts) - 1, 0, -1):
        prefix = ":".join(parts[:i])
        if prefix.strip().lower() in known:
            return prefix, ":".join(parts[i:]).strip()
    return None, raw


def route_config(type_def: dict[str, Any], parent_agent: Any) -> Optional[dict[str, Any]]:
    """The delegation config block a typed task's route is built from, or None (the task keeps its route).
    ``fallback: inherit`` puts the session model in the child's fallback chain: v0.22 switches to it inside
    the child on a provider failure (0.21 re-ran the whole task afterwards)."""
    if not type_def.get("model"):
        return None
    provider, model = split_provider_model(type_def["model"])
    cfg: dict[str, Any] = {"model": model}
    if provider:
        cfg["provider"] = provider
    if type_def.get("fallback") == "inherit":
        session = {"provider": getattr(parent_agent, "provider", None), "model": getattr(parent_agent, "model", None),
                   "base_url": getattr(parent_agent, "base_url", None)}
        cfg["fallback_providers"] = [{k: v for k, v in session.items() if v}] if session["model"] else []
    else:
        cfg["fallback_providers"] = []
    return cfg


def apply_type_reasoning(route: Any, type_def: Optional[dict[str, Any]]) -> Any:
    """The route with the type's own reasoning level. Why (08/11): writer-pro inherited the session's xhigh and spent
    1-3k tokens re-checking rules for 3 lines; blind tests on 27 real replies preferred « high » with its new prompt."""
    effort = (type_def or {}).get("reasoning_effort")
    if effort is None:
        return route
    from dataclasses import replace
    return replace(route, reasoning_effort=effort)


# --------------------------------------------------------------------------- writer ledger
def _brief_field(brief: str, *names: str) -> str:
    for name in names:
        m = re.search(_BRIEF_FIELD_RE.format(name), brief or "", re.MULTILINE)
        if m:
            return m.group(1).strip()
    return ""


def record_writer_outputs(results: list[dict[str, Any]], task_list: list[dict[str, Any]],
                          types: list[Optional[dict[str, Any]]]) -> None:
    """Append each completed output of a writer-like type (one with context_files/command) to WRITER_LEDGER."""
    lines = []
    for entry in results or []:
        idx = entry.get("task_index")
        type_def = types[idx] if isinstance(idx, int) and idx < len(types) else None
        if not type_def or not (type_def.get("context_files") or type_def.get("context_command")):
            continue
        if entry.get("status") != "completed" or not entry.get("summary"):
            continue
        brief = (task_list[idx] or {}).get("context") or ""
        lines.append(json.dumps({
            "ts": time.time(), "type": type_def.get("name"), "text": str(entry["summary"]).strip(),
            "channel": _brief_field(brief, "CHANNEL", "CANAL"),
            "recipient": _brief_field(brief, "RECIPIENT", "DESTINATAIRE"),
            "thread": _brief_field(brief, "THREAD", "FIL", "MAIL"),
        }, ensure_ascii=False))
    if not lines:
        return
    try:
        os.makedirs(os.path.dirname(WRITER_LEDGER), exist_ok=True)
        with open(WRITER_LEDGER, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except OSError:
        logger.warning("writer ledger: could not record %d output(s)", len(lines), exc_info=True)


def record_from_tool_result(result_json: str, task_list: list[dict[str, Any]],
                            types: list[Optional[dict[str, Any]]]) -> None:
    """Same, from a foreground delegate_task result (the aggregate JSON)."""
    if not any(types):
        return
    try:
        payload = json.loads(result_json)
    except (TypeError, ValueError):
        return
    if isinstance(payload, dict):
        record_writer_outputs(payload.get("results") or [], task_list, types)


def schema_property() -> dict[str, Any]:
    names = available_types()
    prop: dict[str, Any] = {
        "type": "string",
        "description": ("Named subagent type from ~/.hermes/agents/<name>.md: its own system prompt, tools and "
                        "model, and for writer types Koitrin's guide and the live thread read by code. "
                        "Omit for a generic subagent."),
    }
    if names:
        prop["enum"] = names
    return prop
