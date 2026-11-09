"""Tests for the local GPU arbiter mod (``hermes-mods``).

These exist because the mod lives in files upstream rewrites constantly. When
a merge conflicts in ``cron/scheduler.py``, ``cron/jobs.py`` or
``agent/turn_facade.py`` and you resolve it, this file is what tells you
whether the resolution kept the behaviour.

The arbiter is inert under pytest by design (see ``is_enabled``), so every
test here passes an explicit ``config`` to opt in — that is the documented
escape hatch, not a workaround.
"""

import time

import pytest

from cron import gpu_arbiter as G

ON = {"cron": {"gpu_arbiter": True}}


class _FakeConn:
    """Minimal stand-in for the read-only state.db handle."""

    def __init__(self, leases=None, last_message_age=None):
        self._leases = leases or {}
        self._age = last_message_age

    def execute(self, sql, params=()):
        if "MAX(" in sql:
            value = None if self._age is None else time.time() - self._age
            return _Result([{"t": value}])
        if "COUNT(*)" in sql:
            live = [
                k
                for k, (h, exp) in self._leases.items()
                if exp > time.time() and k not in (G.GLOBAL_LEASE_KEY, G.WAITER_KEY)
            ]
            return _Result([{"n": len(live)}])
        key = params[0]
        row = self._leases.get(key)
        if row is None:
            return _Result([])
        return _Result([{"holder": row[0], "expires_at": row[1]}])


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


@pytest.fixture
def gate_env(monkeypatch, tmp_path):
    """Drive the gate off an in-memory lease table with no backend probe."""
    state = {"leases": {}, "age": None, "busy": False}
    monkeypatch.setattr(G, "_state_path", lambda: tmp_path / "arb.json")

    import contextlib

    @contextlib.contextmanager
    def _conn():
        yield _FakeConn(state["leases"], state["age"])

    monkeypatch.setattr(G, "_readonly_conn", _conn)
    monkeypatch.setattr(G, "_backend_busy", lambda config=None: state["busy"])
    return state


# ── policy grammar ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", [None, "", "   "])
def test_normalize_gpu_policy_clears(value):
    assert G.normalize_gpu_policy(value) is None


@pytest.mark.parametrize("value,expected", [("defer", "defer"), ("ALWAYS", "always")])
def test_normalize_gpu_policy_canonicalises(value, expected):
    assert G.normalize_gpu_policy(value) == expected


def test_normalize_gpu_policy_rejects_unknown():
    with pytest.raises(ValueError):
        G.normalize_gpu_policy("urgent")


def test_resolve_job_gpu_policy_precedence():
    assert G.resolve_job_gpu_policy({}, config={}) == "defer"
    assert G.resolve_job_gpu_policy({}, config={"cron": {"gpu_policy": "always"}}) == "always"
    # The per-job pin beats the fleet default.
    assert (
        G.resolve_job_gpu_policy(
            {"gpu_policy": "defer"}, config={"cron": {"gpu_policy": "always"}}
        )
        == "defer"
    )


# ── the switch ──────────────────────────────────────────────────────────────


def test_disabled_by_config_admits_everything(gate_env):
    gate_env["leases"][G.GLOBAL_LEASE_KEY] = ("cron:other:pid=1", time.time() + 60)
    off = {"cron": {"gpu_arbiter": False}}
    assert G.cron_gate({"id": "j", "name": "j"}, config=off).allowed


def test_inert_under_pytest_without_explicit_optin(monkeypatch):
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "yes")
    assert G.is_enabled(config={}) is False
    assert G.is_enabled(config=ON) is True


# ── the gate ────────────────────────────────────────────────────────────────


def test_gate_admits_on_an_idle_machine(gate_env):
    assert G.cron_gate({"id": "j", "name": "j"}, config=ON).allowed


def test_gate_defers_while_a_turn_is_in_flight(gate_env):
    gate_env["leases"]["some-conversation"] = ("pid=1:turn=x", time.time() + 60)
    decision = G.cron_gate({"id": "j", "name": "j"}, config=ON)
    assert not decision.allowed
    assert "interactive turn" in decision.reason


def test_gate_defers_while_a_human_is_queued(gate_env):
    gate_env["leases"][G.WAITER_KEY] = ("turn:cli:pid=1", time.time() + 30)
    decision = G.cron_gate({"id": "j", "name": "j"}, config=ON)
    assert not decision.allowed
    assert "queued" in decision.reason


def test_gate_defers_during_the_quiet_period(gate_env):
    gate_env["age"] = 60  # last message one minute ago
    cfg = {"cron": {"gpu_arbiter": True, "gpu_arbiter_quiet_minutes": 10}}
    decision = G.cron_gate({"id": "j", "name": "j"}, config=cfg)
    assert not decision.allowed
    assert "quiet period" in decision.reason


def test_gate_admits_once_the_session_has_gone_quiet(gate_env):
    gate_env["age"] = 3600
    cfg = {"cron": {"gpu_arbiter": True, "gpu_arbiter_quiet_minutes": 10}}
    assert G.cron_gate({"id": "j", "name": "j"}, config=cfg).allowed


def test_gate_defers_when_the_lease_is_taken(gate_env):
    gate_env["leases"][G.GLOBAL_LEASE_KEY] = ("cron:mailflow-process:pid=1", time.time() + 60)
    decision = G.cron_gate({"id": "j", "name": "j"}, config=ON)
    assert not decision.allowed
    assert "mailflow-process" in decision.reason


def test_gate_ignores_an_expired_lease(gate_env):
    gate_env["leases"][G.GLOBAL_LEASE_KEY] = ("cron:stale:pid=1", time.time() - 1)
    assert G.cron_gate({"id": "j", "name": "j"}, config=ON).allowed


def test_gate_defers_when_the_backend_is_busy(gate_env):
    gate_env["busy"] = True
    decision = G.cron_gate({"id": "j", "name": "j"}, config=ON)
    assert not decision.allowed
    assert "backend" in decision.reason


def test_no_agent_jobs_bypass_the_gate(gate_env):
    """Script-only jobs burn no GPU AND re-drive refused processors."""
    gate_env["leases"][G.GLOBAL_LEASE_KEY] = ("cron:other:pid=1", time.time() + 60)
    assert G.cron_gate({"id": "j", "name": "j", "no_agent": True}, config=ON).allowed


def test_always_policy_bypasses_the_gate(gate_env):
    gate_env["leases"][G.GLOBAL_LEASE_KEY] = ("cron:other:pid=1", time.time() + 60)
    job = {"id": "j", "name": "j", "gpu_policy": "always"}
    assert G.cron_gate(job, config=ON).allowed


def test_gate_fails_open_when_a_probe_raises(monkeypatch):
    """A broken probe must never be able to stop the automation fleet."""

    def _boom(*a, **k):
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(G, "_readonly_conn", _boom)
    assert G.cron_gate({"id": "j", "name": "j"}, config=ON).allowed


# ── holder tokens ───────────────────────────────────────────────────────────


def test_holder_token_carries_a_reclaimable_pid():
    """hermes_state only reclaims dead holders spelled ``pid=<n>`` that carry this process'
    pid-namespace stamp (hermes_state_pidns.holder_pid_checkable)."""
    import re

    from hermes_state_pidns import holder_pid_checkable

    token = G._holder_token("cron", "some-job")
    assert re.search(r"(?:^|:)pid=(\d+)(?::|$)", token) is not None
    assert holder_pid_checkable(token)


def test_holder_token_sanitises_colons():
    assert ":" not in G._holder_token("cron", "a:b").split(":")[1]


@pytest.mark.parametrize(
    "holder,expected",
    [
        ("cron:mailflow-process:pid=7", "mailflow-process"),
        ("cron:mailflow-process:pid=7:pidns=4026531836", "mailflow-process"),
        ("turn:telegram:pid=7", "another session (telegram)"),
        (None, "another run"),
    ],
)
def test_pretty_holder(holder, expected):
    assert G._pretty_holder(holder) == expected


# ── deferral bookkeeping ────────────────────────────────────────────────────


def test_deferrals_accumulate_and_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "_state_path", lambda: tmp_path / "arb.json")
    job = {"id": "job1", "name": "job1"}
    G.record_deferral(job, "busy")
    count, _ = G.deferral_summary("job1")
    assert count == 1
    G.record_deferral(job, "busy")
    count, _ = G.deferral_summary("job1")
    assert count == 2
    assert G.clear_deferrals("job1")[0] == 2
    assert G.deferral_summary("job1") is None


def test_starvation_alert_fires_once_per_episode(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "_state_path", lambda: tmp_path / "arb.json")
    cfg = {"cron": {"gpu_arbiter_defer_alert_minutes": 1 / 60.0}}  # one second
    job = {"id": "job2", "name": "job2"}
    _, _, alert = G.record_deferral(job, "busy", config=cfg)
    assert alert is False
    time.sleep(1.2)
    _, _, alert = G.record_deferral(job, "busy", config=cfg)
    assert alert is True, "the alert must not depend on a successful run"
    _, _, alert = G.record_deferral(job, "busy", config=cfg)
    assert alert is False, "one alert per starvation episode, not per tick"


def test_deferral_state_survives_an_unreadable_file(tmp_path, monkeypatch):
    path = tmp_path / "arb.json"
    path.write_text("not json at all", encoding="utf-8")
    monkeypatch.setattr(G, "_state_path", lambda: path)
    count, _, _ = G.record_deferral({"id": "job3", "name": "job3"}, "busy")
    assert count == 1


# ── interactive acquisition ─────────────────────────────────────────────────


class _FakeDB:
    """A SessionDB stand-in with just the three lease methods we use."""

    def __init__(self, held=None):
        self.rows = dict(held or {})

    def try_acquire_session_turn_lease(self, key, holder, *, ttl_seconds=300.0, **kw):
        current = self.rows.get(key)
        if current is None or current == holder:
            self.rows[key] = holder
            return True
        return False

    def refresh_session_turn_lease(self, key, holder, *, ttl_seconds=300.0, **kw):
        return self.rows.get(key) == holder

    def release_session_turn_lease(self, key, holder):
        if self.rows.get(key) == holder:
            del self.rows[key]


def test_interactive_acquires_when_free(monkeypatch):
    db = _FakeDB()
    monkeypatch.setattr(G, "_lease_held_by_this_process", lambda conn: False)
    outcome, holder = G.acquire_interactive("cli", config=ON, db=db)
    assert outcome == "acquired"
    assert db.rows[G.GLOBAL_LEASE_KEY] == holder
    G.release_interactive(holder, db=db)
    assert G.GLOBAL_LEASE_KEY not in db.rows


def test_interactive_overrides_after_the_cap(monkeypatch):
    """The turn must ALWAYS proceed; a lost message is the wrong trade."""
    db = _FakeDB({G.GLOBAL_LEASE_KEY: "cron:other:pid=1"})
    monkeypatch.setattr(G, "_lease_held_by_this_process", lambda conn: False)
    monkeypatch.setattr(G.time, "sleep", lambda s: None)
    cfg = {"cron": {"gpu_arbiter": True, "gpu_arbiter_interactive_wait_seconds": 0}}
    outcome, holder = G.acquire_interactive("cli", config=cfg, db=db)
    assert outcome == "override"
    assert holder is None
    # The waiter flag must not be left behind for the cron gate to trip over.
    assert G.WAITER_KEY not in db.rows


def test_interactive_marks_a_waiter_while_blocked(monkeypatch):
    db = _FakeDB({G.GLOBAL_LEASE_KEY: "cron:other:pid=1"})
    monkeypatch.setattr(G, "_lease_held_by_this_process", lambda conn: False)
    seen = {}

    def _fake_sleep(_s):
        seen["waiter"] = db.rows.get(G.WAITER_KEY)
        raise KeyboardInterrupt  # break out of the wait loop deterministically

    monkeypatch.setattr(G.time, "sleep", _fake_sleep)
    cfg = {"cron": {"gpu_arbiter": True, "gpu_arbiter_interactive_wait_seconds": 60}}
    with pytest.raises(KeyboardInterrupt):
        G.acquire_interactive("cli", config=cfg, db=db)
    assert seen["waiter"] is not None, "a queued human must be visible to the gate"


def test_interactive_aborts_immediately_on_interrupt(monkeypatch):
    db = _FakeDB({G.GLOBAL_LEASE_KEY: "cron:other:pid=1"})
    monkeypatch.setattr(G, "_lease_held_by_this_process", lambda conn: False)
    cfg = {"cron": {"gpu_arbiter": True, "gpu_arbiter_interactive_wait_seconds": 600}}
    outcome, holder = G.acquire_interactive(
        "cli", config=cfg, db=db, should_abort=lambda: True
    )
    assert outcome == "override"
    assert holder is None


def test_reentrancy_reads_the_pid_field_not_the_suffix(gate_env):
    """Holders end in a ``pidns`` stamp now, so the pid is parsed, not matched as a suffix."""
    import os

    gate_env["leases"][G.GLOBAL_LEASE_KEY] = (G._holder_token("cron", "j"), time.time() + 60)
    with G._readonly_conn() as conn:
        assert G._lease_held_by_this_process(conn)
    gate_env["leases"][G.GLOBAL_LEASE_KEY] = (f"cron:j:pid={os.getpid() + 1}", time.time() + 60)
    with G._readonly_conn() as conn:
        assert not G._lease_held_by_this_process(conn)


def test_interactive_is_reentrant_within_one_process(monkeypatch):
    """A cron run's own agent turn must not queue behind its parent."""
    monkeypatch.setattr(G, "_lease_held_by_this_process", lambda conn: True)
    outcome, holder = G.acquire_interactive("cli", config=ON, db=_FakeDB())
    assert outcome == "inherited"
    assert holder is None


def test_release_interactive_is_safe_without_a_holder():
    G.release_interactive(None)
    G.release_interactive("")


def test_gate_ignores_a_lease_whose_holder_is_dead(gate_env):
    """The gate must not be stricter than the acquire path.

    try_acquire_session_turn_lease reclaims a dead holder's lease, so a gate
    that still honoured it would defer every cron job for the rest of the TTL
    after a hard gateway kill, while interactive turns sailed past.
    """
    from hermes_state_pidns import holder_namespace_token

    holder = f"cron:killed:pid=999999{holder_namespace_token()}"
    gate_env["leases"][G.GLOBAL_LEASE_KEY] = (holder, time.time() + 900)
    assert G.cron_gate({"id": "j", "name": "j"}, config=ON).allowed


# ── v0.22 seams: the job record, run_one_job, the turn facade ─────────────


@pytest.fixture
def temp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    yield tmp_path


def test_defer_rearms_and_releases_the_claim(temp_home):
    """tick and claim_job_for_fire already advanced next_run_at: a plain skip drops the run."""
    from datetime import datetime

    from cron.jobs import GPU_DEFERRAL_KEY, create_job, defer_job_for_gpu, get_job, load_jobs, save_jobs

    job = create_job(prompt="x", schedule="0 7 * * *", name="daily")
    jobs = load_jobs()
    jobs[0]["fire_claim"] = {"at": "2026-08-24T07:00:05+00:00", "by": "host:1:abc"}
    save_jobs(jobs)

    assert defer_job_for_gpu(job["id"], 60, expected_owner="host:1:abc")
    stored = get_job(job["id"])
    assert stored["fire_claim"] is None
    retry = datetime.fromisoformat(stored["next_run_at"])
    assert 0 < (retry - datetime.now(retry.tzinfo)).total_seconds() <= 61
    assert stored[GPU_DEFERRAL_KEY] == {"at": stored["next_run_at"], "expr": "0 7 * * *"}


def test_defer_leaves_a_claim_another_fire_took(temp_home):
    from cron.jobs import create_job, defer_job_for_gpu, get_job, load_jobs, save_jobs

    job = create_job(prompt="x", schedule="every 5m", name="t")
    jobs = load_jobs()
    jobs[0]["fire_claim"] = {"at": "2026-08-24T07:00:05+00:00", "by": "other"}
    save_jobs(jobs)
    assert defer_job_for_gpu(job["id"], 60, expected_owner="mine") is False
    assert get_job(job["id"])["fire_claim"]["by"] == "other"


def test_a_completed_run_clears_the_deferral_marker(temp_home):
    from cron.jobs import GPU_DEFERRAL_KEY, create_job, defer_job_for_gpu, get_job, mark_job_run

    job = create_job(prompt="x", schedule="every 5m", name="t")
    defer_job_for_gpu(job["id"], 60)
    assert GPU_DEFERRAL_KEY in get_job(job["id"])
    mark_job_run(job["id"], True)
    assert GPU_DEFERRAL_KEY not in get_job(job["id"])


def test_gpu_policy_is_validated_at_the_store(temp_home):
    from cron.jobs import create_job, get_job, update_job

    job = create_job(prompt="x", schedule="every 5m", name="t", gpu_policy="ALWAYS")
    assert get_job(job["id"])["gpu_policy"] == "always"
    with pytest.raises(ValueError):
        update_job(job["id"], {"gpu_policy": "urgent"})
    assert get_job(job["id"])["gpu_policy"] == "always"
    update_job(job["id"], {"gpu_policy": ""})
    assert get_job(job["id"])["gpu_policy"] is None
    assert "gpu_policy" not in create_job(prompt="x", schedule="every 5m", name="u")


def test_run_one_job_defers_before_the_body(temp_home, monkeypatch):
    """A refused job never reaches _run_one_job_body: no claim_dispatch, no side effect."""
    from cron import scheduler
    from cron.executions import create_execution, get_execution
    from cron.jobs import create_job, get_job

    job = create_job(prompt="x", schedule="every 5m", name="t")
    execution = create_execution(job["id"], source="builtin")
    monkeypatch.setattr(G, "cron_gate", lambda j, config=None: G.GateDecision(False, "busy"))
    monkeypatch.setattr(G, "_state_path", lambda: temp_home / "arb.json")
    monkeypatch.setattr(
        scheduler, "_run_one_job_body",
        lambda *a, **k: pytest.fail("the body must not run while deferred"))

    assert scheduler.run_one_job(dict(get_job(job["id"]), execution_id=execution["id"]))
    finished = get_execution(execution["id"])
    assert finished["status"] == "failed"
    assert finished["error"].startswith("Deferred by the GPU arbiter")
    assert G.deferral_summary(job["id"])[0] == 1


def test_lease_taken_elsewhere_defers_unless_always(temp_home, monkeypatch):
    import contextlib

    from cron import scheduler_gpu_gate as gate

    @contextlib.contextmanager
    def _taken(label, prefix="cron"):
        yield False

    monkeypatch.setattr(G, "is_enabled", lambda config=None: True)
    monkeypatch.setattr(G, "hold_global_lease", _taken)
    deferred = []
    monkeypatch.setattr(gate, "defer_job", lambda *a, **k: deferred.append(a))

    with gate.gpu_run_lease({"id": "j", "name": "j"}, "e1") as admitted:
        assert admitted is False
    assert len(deferred) == 1
    with gate.gpu_run_lease({"id": "j", "name": "j", "gpu_policy": "always"}, "e2") as admitted:
        assert admitted is True
    with gate.gpu_run_lease({"id": "j", "name": "j", "no_agent": True}, "e3") as admitted:
        assert admitted is True
    assert len(deferred) == 1


def test_a_run_that_waited_says_so_on_its_delivery():
    from cron.scheduler_gpu_gate import append_deferral_note

    job = {"_gpu_deferral_note": "*(deferred 2x, 3 min waiting for the GPU)*"}
    assert append_deferral_note(job, "report").endswith("waiting for the GPU)*")
    assert append_deferral_note({}, "report") == "report"


def test_turn_hook_waits_then_releases(monkeypatch):
    """agent/turn_facade.py calls acquire_for_turn / release_for_turn around the loop."""
    db = _FakeDB()
    monkeypatch.setattr(G, "_lease_held_by_this_process", lambda conn: False)
    monkeypatch.setattr(G, "is_enabled", lambda config=None: True)

    class _Agent:
        _session_db = db
        _interrupt_requested = False
        statuses = []

        def _emit_status(self, text):
            self.statuses.append(text)

    agent = _Agent()
    holder = G.acquire_for_turn(agent, "telegram")
    assert db.rows[G.GLOBAL_LEASE_KEY] == holder
    G.release_for_turn(agent, holder)
    assert G.GLOBAL_LEASE_KEY not in db.rows


# ── 2026-09-16: plain-language wait notice ────────────────────────────────


def test_upcoming_jobs_soonest_first_skipping_paused(temp_home):
    from cron.jobs import create_job, load_jobs, pause_job, save_jobs

    for name, at in (("late", "2026-08-24T09:00:00+00:00"), ("soon", "2026-08-24T08:00:00+00:00"),
                     ("held", "2026-08-24T07:30:00+00:00"), ("running", "2026-08-24T07:00:00+00:00")):
        create_job(prompt="x", schedule="every 5m", name=name)
    jobs = load_jobs()
    for j, at in zip(jobs, ("2026-08-24T09:00:00+00:00", "2026-08-24T08:00:00+00:00",
                            "2026-08-24T07:30:00+00:00", "2026-08-24T07:00:00+00:00")):
        j["next_run_at"] = at
    save_jobs(jobs)
    pause_job("held")
    assert G.upcoming_cron_jobs(exclude="running") == ["soon", "late"]


def test_upcoming_jobs_never_raises(temp_home):
    (temp_home / "cron").mkdir(exist_ok=True)
    (temp_home / "cron" / "jobs.json").write_text("{broken", encoding="utf-8")
    assert G.upcoming_cron_jobs() == []


def test_wait_notice_names_the_job_and_the_queue(monkeypatch):
    db = _FakeDB({G.GLOBAL_LEASE_KEY: "cron:immo-watch:pid=1"})
    monkeypatch.setattr(G, "_lease_held_by_this_process", lambda conn: False)
    monkeypatch.setattr(G, "is_enabled", lambda config=None: True)
    monkeypatch.setattr(G, "interactive_wait_seconds", lambda config=None: 0.5)
    monkeypatch.setattr(G, "_lease_holder", lambda conn, key: "cron:immo-watch:pid=1")
    monkeypatch.setattr(G, "upcoming_cron_jobs", lambda exclude="", limit=3: ["mailflow-watch"])
    monkeypatch.setattr(G.time, "sleep", lambda s: None)

    class _Agent:
        _session_db = db
        _interrupt_requested = False
        statuses = []

        def _emit_status(self, text):
            self.statuses.append(text)

    agent = _Agent()
    assert G.acquire_for_turn(agent, "telegram") is None
    assert "**immo-watch** is running right now" in agent.statuses[0]
    assert "Scheduled after it: mailflow-watch." in agent.statuses[0]
    assert "Ctrl+C" not in "".join(agent.statuses)
    assert agent.statuses[-1].startswith("Starting your answer now")


# ── 2026-10-15: crons chain without a dead gap, first come first served ───


def _state_db(tmp_path, rows):
    """A real state.db shape: (source, role, content, finish_reason, age_s)."""
    import sqlite3

    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL)")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, "
                 "content TEXT, tool_calls TEXT, timestamp REAL, finish_reason TEXT)")
    now = time.time()
    for i, (source, role, content, finish, age) in enumerate(rows):
        conn.execute("INSERT OR IGNORE INTO sessions VALUES (?, ?)", (source, source))
        conn.execute("INSERT INTO messages VALUES (?, ?, ?, ?, NULL, ?, ?)",
                     (i, source, role, content, now - age, finish))
    conn.commit()
    conn.row_factory = sqlite3.Row
    return conn


def test_quiet_period_ignores_cron_runs_and_mirrored_deliveries(tmp_path):
    conn = _state_db(tmp_path, [
        ("telegram", "user", "[Koitrin] salut", None, 3600),
        ("telegram", "assistant", "Salut !", "stop", 3590),
        ("cron", "assistant", "report", "stop", 30),           # a cron run
        ("subagent", "assistant", "draft", "stop", 25),        # its subagent
        ("telegram", "user", "[Cron delivery: x]\nreport", None, 20),  # cron mirror
        ("telegram", "assistant", "☀️ Brief", None, 10),       # hermes send mirror
    ])
    age = G._seconds_since_last_session_activity(conn)
    assert 3500 < age < 3700, "only Koitrin's own exchange counts"


def test_quiet_period_still_counts_his_messages(tmp_path):
    conn = _state_db(tmp_path, [("cron", "assistant", "r", "stop", 5),
                                ("telegram", "user", "[Koitrin] go", None, 60)])
    assert 50 < G._seconds_since_last_session_activity(conn) < 70


def test_oldest_waiting_job_goes_first(gate_env):
    G.record_deferral({"id": "old", "name": "prospection-midi"}, "busy")
    time.sleep(0.01)
    decision = G.cron_gate({"id": "new", "name": "mailflow-process"}, ON)
    assert not decision.allowed and "prospection-midi" in decision.reason
    assert G.cron_gate({"id": "old", "name": "prospection-midi"}, ON).allowed


def test_a_job_that_stopped_retrying_does_not_hold_the_queue(gate_env, monkeypatch):
    G.record_deferral({"id": "gone", "name": "paused-job"}, "busy")
    real = time.time
    monkeypatch.setattr(G.time, "time", lambda: real() + G._QUEUE_FRESH_SECONDS + 5)
    assert G.cron_gate({"id": "new", "name": "x"}, ON).allowed


def test_an_unclosed_old_episode_restarts(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "_state_path", lambda: tmp_path / "arb.json")
    job = {"id": "j", "name": "j"}
    G.record_deferral(job, "busy")
    real = time.time
    monkeypatch.setattr(G.time, "time", lambda: real() + G._EPISODE_STALE_SECONDS + 60)
    count, waited, _ = G.record_deferral(job, "busy")
    assert count == 1 and waited < 5
