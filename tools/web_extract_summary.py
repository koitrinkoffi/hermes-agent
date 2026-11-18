"""Auxiliary-model summaries of long web_extract pages for the top-level agent (hermes-mods).

Upstream #54843 replaced the LLM summarizer with truncate-and-store. This brings the summary back
behind ``web.extract_summarize``: a page over SUMMARY_MIN_CHARS is summarized by the
``auxiliary.web_extract`` model and the full text is stored in cache/web with a read_file pointer,
so the main context gets ~5k chars instead of up to 15k and nothing is lost. Subagents keep the raw
truncate-and-store path (their context is throwaway and their job is to read the source itself), and
an explicit ``char_limit`` means the model wants raw text.

The configured client is called directly: ``async_call_llm``'s fallback ladder would summarize on
the main model instead, which is slower than returning the raw page. Pages are summarized one at a
time (the Ollama Cloud free plan allows one concurrent request). A 402 fails at once; 429, timeouts
and 5xx retry once; any failure sends the page down the raw path with a one-line notice.
"""

import asyncio
import logging
from typing import Optional

from tools.web_tools_truncate import _binary_payload_kind, _store_full_text, convert_base64_images_to_links

logger = logging.getLogger("tools.web_tools")

SUMMARY_MIN_CHARS = 5000
SUMMARY_MAX_CHARS = 5000
# Above this, a single summarization call is not worth the latency/credits; the raw truncate path
# (with its stored full text) is used instead.
SUMMARY_MAX_INPUT_CHARS = 400_000

_SUMMARY_SYSTEM_PROMPT = (
    "You are an expert content analyst. You turn one web page into a compact, "
    "faithful markdown digest that replaces the page in another model's context.\n"
    "Rules:\n"
    "1. Keep every key fact, figure, date, price, name and condition, with its "
    "original wording when precision matters. Quote short passages and code verbatim.\n"
    "2. Never add, infer or complete anything the page does not state.\n"
    "3. Write in the page's own language.\n"
    f"4. Stay under {SUMMARY_MAX_CHARS - 500:,} characters. Use headers and bullets; "
    "no introduction, no conclusion."
)


def summarize_enabled() -> bool:
    """``web.extract_summarize`` (off by default)."""
    from tools.web_tools import _load_web_config  # lazy: tests patch tools.web_tools._load_web_config
    value = _load_web_config().get("extract_summarize", False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def is_subagent_task(task_id: Optional[str]) -> bool:
    """True when *task_id* belongs to a delegate_task child; unknown means "not a child"."""
    try:
        from tools.delegate_tool_registry import get_subagent_attribution
        return get_subagent_attribution(task_id) is not None
    except Exception:
        return False


def _error_label(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    return f"HTTP {status}" if status else type(exc).__name__


async def _summarize_page(content: str, url: str, title: str) -> tuple[Optional[str], str]:
    """``(summary, model)`` on success or ``(None, error_label)`` on failure."""
    from agent.auxiliary_client import _get_task_extra_body, _get_task_timeout, get_text_auxiliary_client

    try:
        client, model = get_text_auxiliary_client("web_extract")
    except Exception as exc:
        return None, _error_label(exc)
    if client is None or not model:
        return None, "no auxiliary model configured"

    header = f"URL: {url}\n" + (f"Title: {title}\n" if title else "")
    messages = [
        {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": f"{header}\nPAGE CONTENT:\n{content}"},
    ]
    timeout = _get_task_timeout("web_extract")
    # auxiliary.web_extract.reasoning_effort / extra_body: a reasoning model left on its default spends
    # the whole max_tokens thinking and returns no text (Nemotron 3.5 on OpenRouter, 2026-11-18).
    extra = {"extra_body": eb} if (eb := _get_task_extra_body("web_extract")) else {}
    last_error = "unknown error"
    for attempt in range(2):
        try:
            response = await asyncio.to_thread(
                client.chat.completions.create,
                model=model, messages=messages, temperature=0.1, max_tokens=2500, timeout=timeout, **extra,
            )
        except Exception as exc:
            last_error = _error_label(exc)
            status = getattr(exc, "status_code", None)
            retryable = status is None or status == 429 or status >= 500
            if attempt == 0 and retryable:
                await asyncio.sleep(2)
                continue
            return None, last_error
        try:
            text = (response.choices[0].message.content or "").strip()
        except (AttributeError, IndexError, TypeError):
            text = ""
        if text:
            if len(text) > SUMMARY_MAX_CHARS:
                text = text[:SUMMARY_MAX_CHARS] + "\n\n[... summary truncated ...]"
            return text, model
        last_error = "empty response"
    return None, last_error


async def summarize_with_footer(content: str, url: str, title: str) -> tuple[Optional[str], str]:
    """``(model_text, model)`` with a [SUMMARIZED] footer pointing at the stored full text, or
    ``(None, error_label)``."""
    if len(content) > SUMMARY_MAX_INPUT_CHARS:
        return None, f"page too large to summarize ({len(content):,} chars)"
    summary, model_or_error = await _summarize_page(content, url, title)
    if summary is None:
        return None, model_or_error
    stored_path = _store_full_text(url, content)
    footer = ["", "─" * 8 + " [SUMMARIZED] " + "─" * 8,
              f"Summary by {model_or_error} of {len(content):,} clean characters. It can miss details."]
    if stored_path:
        footer.append(f"Full text saved to: {stored_path}")
        footer.append(f'To check a detail: read_file path="{stored_path}" offset=1 limit=200')
    footer.append("─" * 30)
    return summary + "\n" + "\n".join(footer), model_or_error


async def summarize_results(results: list[dict], debug_call_data: dict) -> None:
    """In place, before truncation: replace each long page's content with its summary and mark it
    ``_summarized`` (truncation skips it); a failed page gets ``_summary_failure`` so truncation
    appends a one-line notice to the raw page. Sequential on purpose (one concurrent request)."""
    for result in results:
        raw_content = result.get("raw_content", "") or result.get("content", "")
        if result.get("error") or not raw_content or _binary_payload_kind(raw_content):
            continue
        clean = convert_base64_images_to_links(raw_content)
        if len(clean) <= SUMMARY_MIN_CHARS:
            continue
        url = result.get("url", "")
        summarized, model_or_error = await summarize_with_footer(clean, url, result.get("title", ""))
        if summarized is None:
            result["_summary_failure"] = model_or_error
            logger.info("%s summary unavailable (%s); raw fallback", url, model_or_error)
            continue
        result["content"] = summarized
        result.pop("raw_content", None)
        result["_summarized"] = True
        if "llm_summary" not in debug_call_data["processing_applied"]:
            debug_call_data["processing_applied"].append("llm_summary")
        logger.info("%s (summarized %d chars by %s)", url, len(clean), model_or_error)
