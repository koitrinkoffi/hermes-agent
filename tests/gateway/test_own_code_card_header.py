"""The own-code approval card says what it is (21/11): « Hermès veut modifier son propre code », not the
command header. Command cards keep « Hermes wants to run a command that needs your OK ». Mocked, no card sent."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)

from gateway.config import PlatformConfig
from gateway.platforms.base_exec_approval import ea_header_text
from gateway.run import _format_exec_approval_fallback
from plugins.platforms.telegram.adapter import TelegramAdapter
from tools.file_tools_write_guards import OWN_CODE_CARD_HEADER

COMMAND_HEADER = "Hermes wants to run a command that needs your OK"


def _telegram():
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token", extra={}))
    adapter._bot = AsyncMock()
    msg = MagicMock()
    msg.message_id = 7
    adapter._bot.send_message = AsyncMock(return_value=msg)
    adapter._app = MagicMock()
    return adapter


def test_header_constant_and_command_default():
    assert OWN_CODE_CARD_HEADER == "Hermès veut modifier son propre code"
    assert ea_header_text() == COMMAND_HEADER  # display.language en: the frame stays English


@pytest.mark.asyncio
async def test_telegram_own_code_card_has_its_own_header():
    adapter = _telegram()
    await adapter.send_exec_approval(
        chat_id="12345", command="modifier ~/.hermes/plugins/linkedin/tools.py", session_key="s",
        description="Hermès veut modifier son propre code : ~/.hermes/plugins/linkedin/tools.py. Rien n'est écrit "
                    "sans ton accord.", allow_permanent=False, allow_session=False, header=OWN_CODE_CARD_HEADER)
    text = adapter._bot.send_message.call_args[1]["text"]
    assert text.startswith("⚠️ <b>Hermès veut modifier son propre code</b>\n\n")
    assert COMMAND_HEADER not in text
    assert "modifier ~/.hermes/plugins/linkedin/tools.py" in text


@pytest.mark.asyncio
async def test_telegram_command_card_is_unchanged():
    adapter = _telegram()
    await adapter.send_exec_approval(chat_id="12345", command="rm -rf /tmp/x", session_key="s",
                                     description="dangerous deletion")
    text = adapter._bot.send_message.call_args[1]["text"]
    assert text.startswith(f"⚠️ <b>{COMMAND_HEADER}</b>\n\n")


def test_text_fallback_uses_the_header_too():
    own = _format_exec_approval_fallback("modifier x", "…", "/", allow_permanent=False, allow_session=False,
                                         header=OWN_CODE_CARD_HEADER)
    assert f"**{OWN_CODE_CARD_HEADER}**" in own and COMMAND_HEADER not in own
    assert f"**{COMMAND_HEADER}**" in _format_exec_approval_fallback("rm x", "…", "/")


def test_runner_passes_the_gate_header_to_the_card_and_nothing_for_commands(monkeypatch):
    """_render_approval_sync forwards approval_data["header"]; a command approval sends no header kwarg."""
    import gateway.run_turn_runner as R

    calls = []

    class _Adapter:
        typed_command_prefix = "/"

        def pause_typing_for_chat(self, chat_id):
            pass

        async def send_exec_approval(self, **kw):
            calls.append(kw)

    runner = R.TurnRunner.__new__(R.TurnRunner)
    ctx = MagicMock()
    ctx._status_adapter = _Adapter()
    ctx._status_chat_id, ctx.session_key, ctx._status_thread_metadata = "c", "s", None
    runner._ctx = ctx
    monkeypatch.setattr(runner, "_close_native_stream_boundary", lambda *_: None, raising=False)
    monkeypatch.setattr(R, "_renders_exec_approval_buttons", lambda cls: True)

    def schedule(coro, _msg):
        import asyncio
        asyncio.run(coro)  # then None = « loop unavailable »: the runner falls back to text, stopped here
    monkeypatch.setattr(runner, "_schedule", schedule, raising=False)
    import gateway.run as GR

    class _Stop(Exception):
        pass

    def stop(*_a, **_k):
        raise _Stop
    monkeypatch.setattr(GR, "_format_exec_approval_fallback", stop)
    for data in ({"command": "modifier x", "description": "d", "allow_permanent": False, "allow_session": False,
                  "header": OWN_CODE_CARD_HEADER},
                 {"command": "rm -rf /tmp/x", "description": "d"}):
        with pytest.raises(_Stop):
            runner._render_approval_sync(data)
    assert calls[0]["header"] == OWN_CODE_CARD_HEADER
    assert "header" not in calls[1]


def test_own_code_gate_sends_the_header(monkeypatch):
    import tools.approval as A
    import tools.approval_context as ctx
    import tools.approval_gateway_wait as wait
    import tools.file_tools_write_guards as G
    sent = {}
    monkeypatch.setattr(ctx, "_no_user_can_answer", lambda: False)
    monkeypatch.setattr(ctx, "get_current_session_key", lambda default="default": "sess-1")
    monkeypatch.setitem(A._gateway_notify_cbs, "sess-1", lambda data: None)
    monkeypatch.setattr(wait, "_await_gateway_decision",
                        lambda sk, cb, data, surface="gateway": sent.update(data) or {"resolved": True, "choice": "deny"})
    assert "he refused" in G.ask_own_code_approval("modifier x", "…")
    assert sent["header"] == OWN_CODE_CARD_HEADER
