"""Multi-stream GPU arbiter (``cron.gpu_arbiter_max_streams``, hermes-mods, 2026-11-21).

Koitrin: halogen serves 4 sessions from one pooled KV cache, so cron jobs no longer need the
GPU to themselves. With max_streams > 1 the gate admits a job while fewer than N generations
run (conversations in flight + cron-held slots, or the backend's own count when higher).
max_streams = 1 must keep the original single-lease behaviour (tests/cron/test_gpu_arbiter.py).
"""

import contextlib
import time

import pytest

from cron import gpu_arbiter as G


def cfg(streams=4, quiet=0):
    return {"cron": {"gpu_arbiter": True, "gpu_arbiter_max_streams": streams,
                     "gpu_arbiter_quiet_minutes": quiet}}


class _Conn:
    def __init__(self, leases, age):
        self.leases, self.age = leases, age

    def execute(self, sql, params=()):
        if "MAX(" in sql:
            return _R([{"t": None if self.age is None else time.time() - self.age}])
        if "COUNT(*)" in sql:
            live = [k for k, (h, exp) in self.leases.items()
                    if exp > time.time() and not k.startswith(G.GLOBAL_LEASE_KEY) and k != G.WAITER_KEY]
            return _R([{"n": len(live)}])
        row = self.leases.get(params[0])
        return _R([{"holder": row[0], "expires_at": row[1]}] if row else [])


class _R:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


@pytest.fixture
def env(monkeypatch, tmp_path):
    state = {"leases": {}, "age": None, "backend": None}
    monkeypatch.setattr(G, "_state_path", lambda: tmp_path / "arb.json")

    @contextlib.contextmanager
    def _conn():
        yield _Conn(state["leases"], state["age"])

    monkeypatch.setattr(G, "_readonly_conn", _conn)
    monkeypatch.setattr(G, "_backend_in_flight", lambda config=None: state["backend"])
    monkeypatch.setattr(G, "_holder_is_dead", lambda holder: False)
    return state


JOB = {"id": "j1", "name": "immo"}
LATER = time.time() + 600


def test_max_streams_defaults_to_one():
    assert G.max_streams({"cron": {}}) == 1
    assert G.max_streams(cfg(4)) == 4
    assert G.max_streams({"cron": {"gpu_arbiter_max_streams": "zero"}}) == 1


def test_slot_keys_keep_the_historical_key_first():
    keys = G._slot_keys(cfg(4))
    assert keys[0] == G.GLOBAL_LEASE_KEY and len(keys) == 4 and len(set(keys)) == 4


def test_admits_alongside_a_conversation(env):
    env["leases"]["chat-1"] = ("turn:telegram:pid=1", LATER)
    assert G.cron_gate(JOB, cfg()).allowed


def test_admits_alongside_another_cron(env):
    env["leases"][G.GLOBAL_LEASE_KEY] = ("cron:mailflow:pid=2", LATER)
    assert G.cron_gate(JOB, cfg()).allowed


def test_defers_when_all_streams_are_used(env):
    env["leases"]["chat-1"] = ("turn:telegram:pid=1", LATER)
    env["leases"][G.GLOBAL_LEASE_KEY] = ("cron:a:pid=2", LATER)
    env["leases"][G.GLOBAL_LEASE_KEY + ":1"] = ("cron:b:pid=3", LATER)
    env["leases"][G.GLOBAL_LEASE_KEY + ":2"] = ("cron:c:pid=4", LATER)
    d = G.cron_gate(JOB, cfg())
    assert not d.allowed and "4/4" in d.reason


def test_a_conversation_holding_a_slot_is_not_counted_twice(env):
    env["leases"]["chat-1"] = ("turn:telegram:pid=1", LATER)
    env["leases"][G.GLOBAL_LEASE_KEY] = ("turn:telegram:pid=1", LATER)
    env["leases"][G.GLOBAL_LEASE_KEY + ":1"] = ("cron:b:pid=3", LATER)
    assert G.cron_gate(JOB, cfg()).allowed      # 2 in use, not 3


def test_backend_count_wins_when_higher(env):
    env["backend"] = 4                           # e.g. scripts calling halogen directly
    assert not G.cron_gate(JOB, cfg()).allowed
    env["backend"] = 3
    assert G.cron_gate(JOB, cfg()).allowed


def test_quiet_period_zero_means_no_wait_after_a_message(env):
    env["age"] = 5
    assert G.cron_gate(JOB, cfg(quiet=0)).allowed
    assert not G.cron_gate(JOB, cfg(quiet=10)).allowed


def test_single_stream_still_defers_on_a_conversation(env):
    env["leases"]["chat-1"] = ("turn:telegram:pid=1", LATER)
    assert not G.cron_gate(JOB, cfg(streams=1)).allowed


def test_halogen_health_format(monkeypatch):
    import io
    import json as _json

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen",
                        lambda url, timeout=0: _Resp(_json.dumps({"in_flight": 2, "queued": 1}).encode()))
    assert G._backend_in_flight(cfg()) == 3
    assert G._backend_busy(cfg()) is True
