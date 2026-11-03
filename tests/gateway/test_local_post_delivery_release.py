"""A local turn fires and drops its post-delivery callbacks once the turn ends.

A messaging adapter's handler wrapper does this in its finally. A local turn runs ``_handle_message``
straight from the FIFO drain (``execute_admission``), so the background-review release stayed on the
adapter for good, and its closure kept the turn's AIAgent alive (one leaked agent per local session).
"""
import pytest

from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_local_turn_releases_its_post_delivery_callback(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Principal, Submission
    from gateway.session_local import create_local_session
    from hermes_state import SessionDB

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    db = SessionDB(tmp_path / "state.db")
    runner.session_store._db = runner._session_db = db
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner", db=db)
    fired = []

    async def answer(event):
        # What TurnRunner does for the background-review release: register on the delivery adapter.
        live = authority.sessions[ref.session_id]
        adapter = runner._delivery_adapter_for(live.source)
        adapter.register_post_delivery_callback(live.route, lambda: fired.append(event.text), generation=1)
        return "ok"

    monkeypatch.setattr(runner, "_handle_message", answer)
    try:
        viewer = Principal("test-owner", "default", frozenset(
            {"session:create", "session:submit", "session:read"}), "viewer")
        ref = create_local_session(authority, viewer, dict(request_id="cli", source="cli", model="fixture",
                                                          toolsets=[]))
        live = authority.sessions[ref.session_id]
        await authority.attach(viewer, ref)
        await authority.submit(viewer, Submission("typed", ref, {"text": "first"}, "queue"))
        await async_wait_until(lambda: fired == ["first"], timeout=10, what="the first turn's release")
        adapter = runner._delivery_adapter_for(live.source)
        assert live.route not in adapter._post_delivery_callbacks

        await authority.submit(viewer, Submission("typed2", ref, {"text": "second"}, "queue"))
        await async_wait_until(lambda: fired == ["first", "second"], timeout=10, what="the second turn's release")
        assert live.route not in adapter._post_delivery_callbacks
    finally:
        db.close()
