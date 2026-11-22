"""Attention ledger (observe only): records, never blocks, never raises."""
from __future__ import annotations

import asyncio
import json

import pytest

import hermes_attention as ha


@pytest.fixture(autouse=True)
def _ledger_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_ATTENTION_DIR", str(tmp_path / "attention"))
    return tmp_path / "attention"


def _lines(directory):
    files = sorted(directory.glob("ledger-*.jsonl"))
    return [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines()]


def test_record_raw_writes_one_line(_ledger_dir):
    ha.record_raw("script", "sendMessage",
                  {"chat_id": -100, "message_thread_id": 2, "text": "Fini — note : Passe", "disable_notification": True},
                  {"message_id": 42}, caller="test")
    [row] = _lines(_ledger_dir)
    assert row["path"] == "script" and row["endpoint"] == "sendMessage"
    assert row["chat"] == "-100" and row["thread"] == 2
    assert row["notify"] is False and row["message_id"] == 42
    assert row["chars"] == len("Fini — note : Passe") and row["caller"] == "test"


def test_typing_and_reads_are_not_recorded(_ledger_dir):
    ha.record_raw("gateway", "sendChatAction", {"chat_id": 1})
    ha.record_raw("gateway", "getUpdates", {})
    ha.record_raw("gateway", "deleteMessage", {"chat_id": 1})
    assert _lines(_ledger_dir) == []


def test_record_never_raises(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("HERMES_ATTENTION_DIR", str(blocker / "sub"))  # cannot mkdir under a file
    ha.record_raw("script", "sendMessage", {"text": "x"})  # no exception


class _FakeData:
    def __init__(self, parameters):
        self.parameters = parameters


class _FakeRequest:
    __slots__ = ("calls",)

    def __init__(self):
        self.calls = 0

    async def post(self, url, request_data=None, *args, **kwargs):
        self.calls += 1
        return {"message_id": 7}


def test_instrumented_request_records_and_returns_result(_ledger_dir):
    request = ha.instrument_request(_FakeRequest(), "gateway")
    result = asyncio.run(request.post("https://api.telegram.org/botX/sendMessage",
                                      _FakeData({"chat_id": 5, "text": "hello"})))
    assert result == {"message_id": 7} and request.calls == 1
    [row] = _lines(_ledger_dir)
    assert row["path"] == "gateway" and row["message_id"] == 7 and row["notify"] is True
    assert "test_hermes_attention.py" in row["caller"]


def test_instrument_twice_records_once(_ledger_dir):
    request = ha.instrument_request(ha.instrument_request(_FakeRequest(), "gateway"), "gateway")
    asyncio.run(request.post("https://x/botX/editMessageText", _FakeData({"chat_id": 5, "text": "e"})))
    assert len(_lines(_ledger_dir)) == 1


def test_failed_send_is_not_recorded(_ledger_dir):
    class _Failing(_FakeRequest):
        __slots__ = ()

        async def post(self, url, request_data=None, *args, **kwargs):
            raise RuntimeError("network")

    request = ha.instrument_request(_Failing(), "gateway")
    with pytest.raises(RuntimeError):
        asyncio.run(request.post("https://x/botX/sendMessage", _FakeData({"text": "x"})))
    assert _lines(_ledger_dir) == []


def test_real_ptb_request_can_be_instrumented():
    from telegram.request import HTTPXRequest

    request = ha.instrument_request(HTTPXRequest(), "hermes_send")
    assert isinstance(request, HTTPXRequest)
    assert type(request)._hermes_attention_path == "hermes_send"


def test_report_counts_new_ringing_and_edits(_ledger_dir):
    ha.record_raw("gateway", "sendMessage", {"text": "a"}, caller="gateway/stream_consumer.py:x")
    ha.record_raw("gateway", "sendMessage", {"text": "b", "disable_notification": True},
                  caller="gateway/stream_consumer.py:x")
    ha.record_raw("gateway", "editMessageText", {"text": "c"}, caller="gateway/run.py:y")
    out = ha.report()
    day_line = out.splitlines()[1].split()
    assert day_line[1:] == ["2", "1", "1"]  # new, ring, edits
    assert "gateway | gateway/stream_consumer.py:x" in out
