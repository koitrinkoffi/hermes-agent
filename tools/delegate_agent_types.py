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


# Backlog 154 (21/11): on 17/11 18:00 a sweep sent 14 drafting tasks to generic subagents with no « BRIEF : »
# marker (« Rédiger la réponse LinkedIn de … », « Réponse LinkedIn courte de Koitrin à … »), so the 02/11 check
# below never fired: no voice guide, no live thread, nothing in the writer ledger. In a cron the goal is read too.
_DRAFT_NOUN = (r"(?:messages?|mails?|e-?mails?|courriels?|r[ée]ponses?|repl(?:y|ies)|answers?|brouillons?|drafts?|"
               r"relances?|follow-?ups?|invitations?)")
_DRAFT_VERB = (r"(?:r[ée]dige[rz]?|r[ée]digeons|[ée]cri(?:s|re|vez|vons)|formule[rz]?|reformule[rz]?|compose[rz]?|"
               r"pr[ée]pare[rz]?|draft|write|compose|reply|r[ée]pond(?:s|re|ez)?)")
_DRAFTING_RE = re.compile(
    rf"\b{_DRAFT_VERB}\b[^.\n]{{0,80}}?\b{_DRAFT_NOUN}\b"  # « Rédiger la réponse LinkedIn de … », « Write the message … »
    rf"|^\W*{_DRAFT_NOUN}\b"                                # « Réponse LinkedIn courte de Koitrin à … »
    r"|\bbrouillons?\b",
    re.IGNORECASE | re.MULTILINE)
_SEVERAL_RE = re.compile(
    r"\b(\d{1,2}|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|plusieurs|chacun(?:e)? des|two|three|four|five|six|"
    r"seven|eight|several|multiple|each of the)\s+(?:\w+\s+){0,2}?"
    r"(messages|mails|e-?mails|courriels|r[ée]ponses|replies|answers|brouillons|drafts|relances|invitations)\b",
    re.IGNORECASE)
_THEIR_RE = re.compile(r"(?:\b(?:ses|leurs|vos|tes|aux|his|her|their|your)|\bto the|\b[àa] (?:ses|leurs))\s*$", re.IGNORECASE)
DRAFTING_REFUSAL = ("A drafting task has no agent_type: a generic subagent never gets Koitrin's voice guide or the "
                    "live thread, and the writer lock will refuse its text. Call again: one delegate_task per "
                    "message, agent_type: writer-pro, context starting with BRIEF :")


def is_drafting_request(goal: Any, context: Any = None) -> bool:
    """A task that asks for a message to be written (the goal, or the first lines of its context)."""
    return bool(_DRAFTING_RE.search(str(goal or "")) or _DRAFTING_RE.search(str(context or "")[:300]))


def _is_cron_session() -> bool:
    try:
        from gateway.session_context import get_session_env
        from utils import is_truthy_value
        return is_truthy_value(get_session_env("HERMES_CRON_SESSION", ""))
    except Exception:
        return False


def is_writer_type(type_def: Optional[dict[str, Any]]) -> bool:
    """A type whose guide or live thread is read by code: its output is a message Koitrin may send."""
    return bool(type_def and (type_def.get("context_files") or type_def.get("context_command")))


def asks_several_messages(goal: Any, context: Any = None) -> bool:
    """« Rédiger 4 réponses LinkedIn distinctes » (16/11), or a brief naming several recipients."""
    text = str(goal or "")
    for match in _SEVERAL_RE.finditer(text):
        number = match.group(1)
        if number in ("1", "un", "une") or _THEIR_RE.search(text[:match.start()]):
            continue  # « répondre à ses 3 messages » is one reply
        return True
    brief = str(context or "")
    start = _BRIEF_START_RE.search(brief)
    brief = brief[start.start():] if start else ""
    recipients = re.findall(_BRIEF_FIELD_RE.format("(?:RECIPIENT|DESTINATAIRE)"), brief, re.MULTILINE)
    return len(recipients) > 1 or len(_BRIEF_START_RE.findall(brief)) > 1


def writer_task_error(task_list: list[dict[str, Any]], types: list[Optional[dict[str, Any]]],
                      task_schemas: Optional[list[Any]] = None) -> Optional[str]:
    """Why a writer task is refused, or None. One writer task = one message returned as plain text: on 16/11 one
    task for 4 drafts with an output_schema came back as one JSON blob, one ledger entry for four messages."""
    for i, (task, type_def) in enumerate(zip(task_list, types)):
        if not is_writer_type(type_def):
            continue
        name = type_def.get("name")
        if (task_schemas and i < len(task_schemas) and task_schemas[i]) or task.get("output_schema"):
            return (f"agent_type {name!r} returns one message as plain text: remove output_schema. "
                    f"Call again: one delegate_task per message, agent_type: {name}, context starting with BRIEF :")
        if asks_several_messages(task.get("goal"), task.get("context")):
            return (f"agent_type {name!r} writes ONE message per task, and this task asks for several. "
                    f"Call again: one delegate_task per message, agent_type: {name}, context starting with BRIEF : "
                    "(several tasks in one call are fine: one entry of `tasks` per message).")
    return None


def resolve_task_types(task_list: list[dict[str, Any]], top_level: Optional[str] = None,
                       cron: Optional[bool] = None) -> tuple[list[Optional[dict[str, Any]]], Optional[str]]:
    """One type (or None) per task; per-task ``agent_type`` beats the top-level one. (types, error).
    ``cron`` (default: read from the session) also refuses an untyped drafting task."""
    cache: dict[str, dict[str, Any]] = {}
    out: list[Optional[dict[str, Any]]] = []
    for task in task_list:
        name = str(task.get("agent_type") or top_level or "").strip()
        if not name:
            if cron is None:
                cron = _is_cron_session()
            if cron and is_drafting_request(task.get("goal"), task.get("context")):
                return [], DRAFTING_REFUSAL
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
        # 21/11 voice study: the 18:00 sweeps of 18-20/11 drafted LinkedIn replies with "writer" (session model)
        # instead of "writer-pro" (Koitrin's freelance voice). In a cron, a LinkedIn brief always goes to writer-pro.
        if name == "writer" and _LINKEDIN_BRIEF_RE.search(str(task.get("context") or "")):
            if cron is None:
                cron = _is_cron_session()
            if cron:
                return [], ('A LinkedIn brief went to agent_type "writer". In a cron every LinkedIn message is '
                            'freelance: call again with agent_type: writer-pro, same brief.')
        out.append(cache[name])
    return out, None


_LINKEDIN_BRIEF_RE = re.compile(r"^\s*CHANNEL\s*:\s*linkedin\b", re.IGNORECASE | re.MULTILINE)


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


_TEXT_KEYS = ("texte", "text", "message", "body", "corps", "draft", "brouillon", "reponse", "réponse", "reply", "content")
_LIST_KEYS = ("drafts", "brouillons", "messages", "textes", "texts", "replies", "reponses", "réponses", "results", "items")
_META_KEYS = frozenset({"subject", "objet", "sujet", "recipient", "destinataire", "to", "name", "nom", "channel", "canal",
                        "thread", "fil", "language", "langue", "id", "title", "titre", "label", "company", "societe"})
_RECIPIENT_KEYS = ("recipient", "destinataire", "to", "name", "nom")
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*\n(.*)\n```\s*$", re.DOTALL)


def _message_texts(value: Any) -> list[tuple[str, str]]:
    """(text, recipient) for each message held by a parsed JSON summary; [] when none is found."""
    if isinstance(value, str):
        return [(value.strip(), "")] if value.strip() else []
    if isinstance(value, list):
        return [pair for item in value for pair in _message_texts(item)]
    if not isinstance(value, dict):
        return []
    recipient = next((str(value[k]).strip() for k in _RECIPIENT_KEYS if isinstance(value.get(k), str)), "")
    lowered = {str(k).lower(): v for k, v in value.items()}
    for key in _LIST_KEYS:
        if isinstance(lowered.get(key), (list, dict)):
            return _message_texts(lowered[key])
    for key in _TEXT_KEYS:
        if isinstance(lowered.get(key), str) and lowered[key].strip():
            return [(lowered[key].strip(), recipient)]
    # {"reply_clara": "…", "reply_benjamin": "…"} or {"13": {...}, "14": {...}}: every value that is not a label
    out: list[tuple[str, str]] = []
    for key, item in lowered.items():
        if key in _META_KEYS:
            continue
        if isinstance(item, str):
            if len(item.strip()) >= 20:
                out.append((item.strip(), recipient))
        else:
            out.extend(_message_texts(item))
    return out


def summary_messages(summary: Any) -> list[tuple[str, str]]:
    """The message texts of a writer's summary. Plain text is one message; a JSON summary ({"texte": …},
    {"drafts": […]}, {"subject", "body"}) is unwrapped so each ledger entry is the text Koitrin would send."""
    if not isinstance(summary, str):
        return _message_texts(summary)
    text = summary.strip()
    fenced = _FENCE_RE.match(text)
    candidate = fenced.group(1).strip() if fenced else text
    if candidate[:1] in "{[":
        try:
            found = _message_texts(json.loads(candidate))
        except (TypeError, ValueError):
            found = []
        if found:
            return found
    return [(text, "")] if text else []


def record_writer_outputs(results: list[dict[str, Any]], task_list: list[dict[str, Any]],
                          types: list[Optional[dict[str, Any]]]) -> int:
    """Append each completed output of a writer-like type (one with context_files/command) to WRITER_LEDGER,
    one entry per message text. Returns the number of entries written."""
    lines = []
    for entry in results or []:
        idx = entry.get("task_index")
        type_def = types[idx] if isinstance(idx, int) and 0 <= idx < len(types) else None
        if not is_writer_type(type_def):
            continue
        if entry.get("status") != "completed" or not entry.get("summary"):
            continue
        brief = (task_list[idx] or {}).get("context") or ""
        for text, recipient in summary_messages(entry["summary"]):
            lines.append(json.dumps({
                "ts": time.time(), "type": type_def.get("name"), "text": text,
                "channel": _brief_field(brief, "CHANNEL", "CANAL"),
                "recipient": _brief_field(brief, "RECIPIENT", "DESTINATAIRE") or recipient,
                "thread": _brief_field(brief, "THREAD", "FIL", "MAIL"),
            }, ensure_ascii=False))
    if not lines:
        return 0
    try:
        os.makedirs(os.path.dirname(WRITER_LEDGER), exist_ok=True)
        with open(WRITER_LEDGER, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except OSError:
        logger.warning("writer ledger: could not record %d output(s)", len(lines), exc_info=True)
        return 0
    return len(lines)


def record_from_tool_result(result_json: str, task_list: list[dict[str, Any]],
                            types: list[Optional[dict[str, Any]]]) -> None:
    """Same, from a delegate_task result that carries the children's results (the aggregate JSON). Keyed on what
    the call returned, not on the background flag the model sent: a cron « ran SYNCHRONOUSLY » fallback returns
    results too (backlog 154). A real background dispatch returns a handle with no results: nothing to record."""
    if not any(is_writer_type(t) for t in types):
        return
    try:
        payload = json.loads(result_json)
    except (TypeError, ValueError):
        return
    if isinstance(payload, dict):
        results = [e for key in ("results", "inline_results") if isinstance(payload.get(key), list)
                   for e in payload[key] if isinstance(e, dict)]
        record_writer_outputs(results, task_list, types)


def schema_property() -> dict[str, Any]:
    names = available_types()
    prop: dict[str, Any] = {
        "type": "string",
        "description": ("Named subagent type (~/.hermes/agents/<name>.md). writer-pro: ONE message Koitrin "
                        "sends (LinkedIn reply, mail), context starting with « BRIEF : »; it gets his voice guide "
                        "and the live thread. writer: the same on the session model. reader: read files or web "
                        "pages and report. extractor: pull fields out of files. researcher: web research. Omit "
                        "only for a generic helper that needs your tools; never for a draft."),
    }
    if names:
        prop["enum"] = names
    return prop
