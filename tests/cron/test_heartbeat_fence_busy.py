"""LOCAL MOD (hermes-mods, 2026-10-15): a busy fire fence is not a lost claim.

prospection-matin completed at 06:14:25; its Telegram delivery held the job's
fire fence for 40 s; the heartbeat thread gave up on the fence after 30 s and
the completed run was recorded as « Interrupted by shutdown ».
"""

from __future__ import annotations

import threading

import pytest


@pytest.fixture
def temp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    yield tmp_path


def test_a_busy_fence_is_told_apart_from_a_lost_claim(temp_home, monkeypatch):
    import cron.jobs as J

    job = J.create_job(prompt="x", schedule="every 5m", name="t")
    monkeypatch.setattr(J, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.2)
    held, release = threading.Event(), threading.Event()

    def _hold():
        with J._fire_job_lock(job["id"]):
            held.set()
            release.wait(5)

    t = threading.Thread(target=_hold)
    t.start()
    held.wait(5)
    try:
        assert J.heartbeat_fire_claim(job["id"], expected_owner="me") is False
        assert J.fire_fence_busy(job["id"]) is True
    finally:
        release.set()
        t.join()
    # Fence free again: a False from the heartbeat is a real loss.
    assert J.fire_fence_busy(job["id"]) is False
    assert J.heartbeat_fire_claim(job["id"], expected_owner="me") is False
