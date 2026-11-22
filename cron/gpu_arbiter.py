"""Single-GPU arbitration between interactive turns and cron runs.

LOCAL MOD (``hermes-mods`` branch), no upstream equivalent. Signature string for the upgrade
skill's mod inventory: ``__hermes_gpu_arbiter__``.

WHY THIS EXISTS
---------------
This install serves every model from one local inference server on a single integrated GPU
(Strix Halo, unified memory). The server holds several models resident at once and has no
cross-model request queue: two clients hitting two models simply contend. The observed symptom
is an interactive turn slowing to a crawl because a cron job woke up and started generating on
the same, or another, model. ``cron.max_parallel_jobs`` only bounds cron against cron; nothing
upstream treats the GPU as a resource shared with interactive turns, so this module adds one.

It is *advisory*: it changes WHO WAITS, never what runs. Every probe fails open: if one raises,
the caller proceeds exactly as upstream would.

THE CONTRACT
------------
1. A cron job about to make an LLM call must pass ``cron_gate()``: no interactive turn in
   flight, no human queued behind the arbiter, the session quiet for ``quiet_minutes``, the
   backend not generating, and the global lease free.
2. An interactive turn takes the global lease (``acquire_interactive``) and shows the user what
   it is waiting for. It ALWAYS proceeds: a user interrupt or the wait cap releases it.
3. ``no_agent`` cron jobs bypass everything: they burn no GPU, and they are what re-drives a
   refused processor, so gating them would break the recovery loop.

WHY THE LEASE TABLE IS REUSED
-----------------------------
``SessionDB.try_acquire_session_turn_lease`` already gives the primitive needed: atomic
cross-process acquisition, TTL expiry, reclamation of leases whose holder PID is dead. Its key
is opaque (an id that is not a real session resolves to itself in
``_session_turn_lease_key_on_conn``), so reserved keys give a global mutex and a "human is
queued" flag with no schema change to a table upstream owns.

DEFERRAL BOOKKEEPING (counts, starvation alert) lives in its own JSON file next to jobs.json:
jobs.json is rewritten wholesale on every edit. The one field kept on the job record is
``gpu_deferral`` (see ``defer_job_for_gpu`` in cron/jobs.py), because the due scan must see it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Reserved lease keys. Session ids are uuid-shaped, so the dunders cannot collide with one.
GLOBAL_LEASE_KEY = "__hermes_gpu_arbiter__"
WAITER_KEY = "__hermes_gpu_waiter__"

# Persisted on a job record while a GPU deferral re-arm is pending (cron/jobs.py).
STATE_KEY = "gpu_deferral"

# Defaults. Every one is overridable under ``cron:`` in config.yaml.
_DEFAULT_QUIET_MINUTES = 10.0
_DEFAULT_INTERACTIVE_WAIT_SECONDS = 120.0
_DEFAULT_DEFER_ALERT_MINUTES = 60.0
_DEFAULT_HEALTH_URL = "http://localhost:13305/api/v1/health"
_DEFAULT_HEALTH_TIMEOUT = 2.0

# A cron run can last minutes (HERMES_CRON_TIMEOUT is idle time, not wall clock), so the lease
# TTL must outlive a normal run; it is refreshed while the run is alive and released in a
# finally. The TTL only matters when a holder dies hard; dead-PID reclamation usually beats it.
_LEASE_TTL_SECONDS = 900.0
_LEASE_REFRESH_SECONDS = 60.0

# The waiter flag is a hint, not a lock: a client that dies mid-wait cannot starve the cron
# fleet for longer than this.
_WAITER_TTL_SECONDS = 30.0

VALID_GPU_POLICIES = ("defer", "always")

_PID_RE = re.compile(r"(?:^|:)pid=(\d+)(?::|$)")

_state_file_lock = threading.Lock()
# Holder -> refresher, for the acquire/release pair used by the turn facade.
_ACTIVE_INTERACTIVE_LEASES: dict[str, _HeldLease] = {}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_CONFIG_CACHE_TTL_SECONDS = 5.0
_config_cache: tuple[float, dict] = (0.0, {})


def _config(config: Optional[dict] = None) -> dict:
    """Resolved config, memoised for a few seconds: the gate and the turn prologue ask on every
    fire and every turn, and a YAML parse each time is measurable per-turn work."""
    if isinstance(config, dict):
        return config
    global _config_cache
    now = time.monotonic()
    cached_at, cached = _config_cache
    if cached and (now - cached_at) < _CONFIG_CACHE_TTL_SECONDS:
        return cached
    try:
        from hermes_cli.config import load_config_readonly

        resolved = load_config_readonly() or {}
    except Exception:
        resolved = {}
    _config_cache = (now, resolved)
    return resolved


def _cron_config(config: Optional[dict] = None) -> dict:
    section = _config(config).get("cron")
    return section if isinstance(section, dict) else {}


def is_enabled(config: Optional[dict] = None) -> bool:
    """Master switch. Only a literal ``false`` disables the arbiter (``cron.gpu_arbiter``).

    INERT UNDER PYTEST unless the config opts in explicitly: upstream's suite drives thousands
    of simulated turns and cron fires with no GPU behind them, and arbitrating them would make
    upstream results depend on this mod's timing. ``PYTEST_CURRENT_TEST`` is set by pytest
    itself, so this cannot mask the mod in production.
    """
    setting = _cron_config(config).get("gpu_arbiter", None)
    if setting is True:
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return setting is not False


def _float_setting(key: str, default: float, config: Optional[dict] = None) -> float:
    raw = _cron_config(config).get(key)
    try:
        if raw is None:
            return default
        value = float(raw)
        return value if value >= 0 else default
    except (TypeError, ValueError):
        logger.warning("Invalid cron.%s=%r; using %s", key, raw, default)
        return default


def quiet_seconds(config: Optional[dict] = None) -> float:
    return _float_setting("gpu_arbiter_quiet_minutes", _DEFAULT_QUIET_MINUTES, config) * 60.0


def interactive_wait_seconds(config: Optional[dict] = None) -> float:
    return _float_setting(
        "gpu_arbiter_interactive_wait_seconds", _DEFAULT_INTERACTIVE_WAIT_SECONDS, config)


def defer_alert_seconds(config: Optional[dict] = None) -> float:
    return _float_setting(
        "gpu_arbiter_defer_alert_minutes", _DEFAULT_DEFER_ALERT_MINUTES, config) * 60.0


def max_streams(config: Optional[dict] = None) -> int:
    """How many generations may run at once (``cron.gpu_arbiter_max_streams``, default 1).

    2026-11-21 (Koitrin): halogen serves 4 sessions from one pooled KV cache, so cron jobs no
    longer need the GPU to themselves; overlaps are accepted, the arbiter only caps the count.
    1 keeps the original single-lease behaviour exactly."""
    raw = _cron_config(config).get("gpu_arbiter_max_streams")
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return 1
    return max(n, 1)


def _slot_keys(config: Optional[dict] = None) -> list[str]:
    """Lease keys, one per stream. Slot 0 is the historical global key (back-compatible)."""
    return [GLOBAL_LEASE_KEY] + [f"{GLOBAL_LEASE_KEY}:{i}" for i in range(1, max_streams(config))]


def _health_url(config: Optional[dict] = None) -> str:
    raw = _cron_config(config).get("gpu_arbiter_health_url")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else _DEFAULT_HEALTH_URL


# ---------------------------------------------------------------------------
# Per-job policy
# ---------------------------------------------------------------------------


def normalize_gpu_policy(value: Any) -> Optional[str]:
    """Validate a per-job GPU policy at the storage choke point, like
    ``cron.jobs._normalize_reasoning_effort``: None/empty clears the pin (the job follows
    ``cron.gpu_policy``), anything invalid raises."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text not in VALID_GPU_POLICIES:
        raise ValueError(
            f"Invalid gpu_policy {value!r}. Valid values: "
            f"{', '.join(VALID_GPU_POLICIES)} (empty string clears the pin).")
    return text


def resolve_job_gpu_policy(job: dict, config: Optional[dict] = None) -> str:
    """Per-job pin, then ``cron.gpu_policy``, then ``defer``."""
    pinned = job.get("gpu_policy") if isinstance(job, dict) else None
    if isinstance(pinned, str) and pinned.strip().lower() in VALID_GPU_POLICIES:
        return pinned.strip().lower()
    fleet = _cron_config(config).get("gpu_policy")
    if isinstance(fleet, str) and fleet.strip().lower() in VALID_GPU_POLICIES:
        return fleet.strip().lower()
    return "defer"


# ---------------------------------------------------------------------------
# State-database probes (read-only, fail-open)
# ---------------------------------------------------------------------------


def _state_db_path() -> Optional[Path]:
    try:
        from hermes_state import _default_db_path

        return Path(_default_db_path())
    except Exception:
        logger.debug("gpu_arbiter: cannot resolve state db path", exc_info=True)
        return None


@contextlib.contextmanager
def _readonly_conn():
    """Read-only connection to state.db, independent of SessionDB internals. WAL means these
    reads never block a writer."""
    path = _state_db_path()
    if path is None or not path.exists():
        yield None
        return
    conn = None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        yield conn
    except Exception:
        logger.debug("gpu_arbiter: read-only state db open failed", exc_info=True)
        yield None
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()


def _holder_is_dead(holder: str) -> bool:
    """True when the holder's PID is provably gone. ``try_acquire_session_turn_lease`` reclaims
    such a lease with the same predicate; without this the gate would be stricter than the
    acquire, and a gateway killed mid-run would defer every cron job for the rest of the TTL."""
    try:
        from hermes_state import _compression_lock_holder_process_is_dead

        return bool(_compression_lock_holder_process_is_dead(holder))
    except Exception:
        return False  # any doubt: treat the lease as live


def _lease_holder(conn, key: str) -> Optional[str]:
    """The live holder of *key*, or None when free, expired or dead."""
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT holder, expires_at FROM session_turn_leases WHERE conversation_id = ?",
            (key,),
        ).fetchone()
    except Exception:
        return None
    if row is None:
        return None
    try:
        if float(row["expires_at"]) <= time.time():
            return None
    except (TypeError, ValueError):
        return None
    holder = str(row["holder"])
    return None if _holder_is_dead(holder) else holder


def _lease_held_by_this_process(conn) -> bool:
    """Reentrancy guard: True when THIS process already owns the global lease. A cron run holds
    it for its whole execution, and the agent it runs goes through the same turn prologue as a
    user turn; without this the inner turn would queue behind its own parent."""
    for key in _slot_keys():
        match = _PID_RE.search(_lease_holder(conn, key) or "")
        if match and int(match.group(1)) == os.getpid():
            return True
    return False


def _pretty_holder(holder: Optional[str]) -> str:
    """``cron:mailflow-process:pid=1234:pidns=…`` -> ``mailflow-process``. Holder tokens are
    machine-shaped (the pid is what makes dead-holder reclamation work) but end up in a message
    a human reads while waiting."""
    if not holder:
        return "another run"
    parts = [
        p for p in str(holder).split(":")
        if p and not p.startswith("pid=") and not p.startswith("pidns=")
    ]
    if len(parts) >= 2:
        kind, label = parts[0], ":".join(parts[1:])
        return label if kind == "cron" else f"another session ({label})"
    return parts[0] if parts else "another run"


def upcoming_cron_jobs(exclude: str = "", limit: int = 3) -> list[str]:
    """Names of the next scheduled jobs, soonest first, for the wait notice. Never raises.

    Runs on the interactive turn's critical path, so it reads jobs.json directly, without the
    store lock, and returns [] on any problem rather than delay a reply.
    """
    try:
        from cron.jobs import _current_cron_store

        raw = json.loads(_current_cron_store().jobs_file.read_text(encoding="utf-8-sig"))
        jobs = raw.get("jobs", []) if isinstance(raw, dict) else raw
        rows = []
        for j in jobs if isinstance(jobs, list) else []:
            if not isinstance(j, dict) or not j.get("enabled", True):
                continue
            if j.get("paused_at") or str(j.get("state") or "") in {"paused", "completed"}:
                continue
            name = str(j.get("name") or "")
            if not name or name == exclude or not j.get("next_run_at"):
                continue
            rows.append((str(j["next_run_at"]), name))
        rows.sort()
        return [name for _, name in rows[:limit]]
    except Exception:
        return []


def _turns_in_flight(conn) -> int:
    """How many real conversations hold an unexpired turn lease. The reserved arbiter keys (the
    stream slots and the waiter flag) are excluded, or the gate would count itself."""
    if conn is None:
        return 0
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM session_turn_leases "
            "WHERE expires_at > ? AND conversation_id NOT IN (?, ?) AND conversation_id NOT LIKE ?",
            (time.time(), GLOBAL_LEASE_KEY, WAITER_KEY, GLOBAL_LEASE_KEY + ":%"),
        ).fetchone()
    except Exception:
        return 0
    return int(row["n"]) if row else 0


def _any_turn_in_flight(conn) -> bool:
    """True when any real conversation holds an unexpired turn lease."""
    return _turns_in_flight(conn) > 0


# Messages that mean "the user is talking to Hermes" (2026-10-15). Cron runs and their
# subagents are excluded: crons are already serialised by the global lease, and counting their
# messages only added a dead quiet period after every run (prospection-midi waited on
# mailflow-process). Deliveries mirrored into the user's chat are not him either: the cron
# mirror is a user-role turn prefixed "[Cron delivery:" (cron/scheduler_delivery.py), and
# `hermes send` mirrors are assistant rows with no finish_reason (a real reply always has one).
_HUMAN_ACTIVITY_SQL = """
    SELECT MAX(m.timestamp) AS t
    FROM messages m JOIN sessions s ON s.id = m.session_id
    WHERE s.source NOT IN ('cron', 'subagent')
      AND (m.role IN ('user', 'tool')
           OR (m.role = 'assistant' AND (m.finish_reason IS NOT NULL OR m.tool_calls IS NOT NULL)))
      AND COALESCE(m.content, '') NOT LIKE '[Cron delivery:%'
"""


def _seconds_since_last_session_activity(conn) -> Optional[float]:
    """Age of the user's newest conversation message, in seconds: the quiet-period signal. The
    turn lease only covers a turn in flight; between two turns of a live back-and-forth it is
    released, and a cron started in that gap would put the user behind it on their next
    message. Cron activity does not count (see _HUMAN_ACTIVITY_SQL)."""
    if conn is None:
        return None
    try:
        row = conn.execute(_HUMAN_ACTIVITY_SQL).fetchone()
    except Exception:
        # Schema drift: fall back to the stricter "any message" signal.
        try:
            row = conn.execute("SELECT MAX(timestamp) AS t FROM messages").fetchone()
        except Exception:
            return None
    if row is None or row["t"] is None:
        return None
    try:
        return max(0.0, time.time() - float(row["t"]))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Backend probe
# ---------------------------------------------------------------------------


def _backend_in_flight(config: Optional[dict] = None) -> Optional[int]:
    """Requests the inference server reports in flight (+ queued), or None when unknown.

    Two formats: halogen's ``/health`` ({"in_flight", "queued"}, port 8731) and lemonade's
    ``all_models_loaded`` list (busy entries counted). Unreachable or garbled -> None."""
    url = _health_url(config)
    try:
        import urllib.request

        with urllib.request.urlopen(url, timeout=_DEFAULT_HEALTH_TIMEOUT) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None
    if isinstance(payload, dict) and "in_flight" in payload:
        try:
            return int(payload.get("in_flight") or 0) + int(payload.get("queued") or 0)
        except (TypeError, ValueError):
            return None
    models = payload.get("all_models_loaded") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return None
    return sum(1 for e in models if isinstance(e, dict) and (e.get("is_busy") or e.get("is_streaming")))


def _backend_busy(config: Optional[dict] = None) -> bool:
    """True when the inference server reports a loaded model mid-request.

    Secondary guard only: it catches clients the lease cannot see, but an interactive turn
    spends long stretches idle between tool calls, and a cron admitted in such a gap is exactly
    the collision this module prevents. Unreachable or garbled means "not busy": failing closed
    would stop the cron fleet whenever the server restarts.
    """
    n = _backend_in_flight(config)
    return bool(n)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


class GateDecision:
    """Result of evaluating the cron gate. An empty reason means admitted."""

    __slots__ = ("allowed", "reason")

    def __init__(self, allowed: bool, reason: str = "") -> None:
        self.allowed = allowed
        self.reason = reason

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.allowed

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"GateDecision(allowed={self.allowed!r}, reason={self.reason!r})"


def _cron_slots_held(conn, config: Optional[dict] = None) -> int:
    """Stream slots held by cron runs (a conversation holding a slot is already counted as a
    turn in flight, so it is not counted twice)."""
    n = 0
    for key in _slot_keys(config):
        holder = _lease_holder(conn, key)
        if holder and not str(holder).startswith("turn:"):
            n += 1
    return n


def _multi_stream_gate(job: dict, streams: int, config: Optional[dict] = None) -> GateDecision:
    """Admit while fewer than *streams* generations run: conversations in flight + cron slots
    held, or what the backend itself reports when that is higher."""
    with _readonly_conn() as conn:
        idle = _seconds_since_last_session_activity(conn)
        quiet = quiet_seconds(config)
        if quiet > 0 and idle is not None and idle < quiet:
            return GateDecision(
                False, f"session active {int(idle)}s ago (quiet period {int(quiet)}s)")
        in_use = _turns_in_flight(conn) + _cron_slots_held(conn, config)
        ahead = _older_waiting_job(job)
        if ahead:
            return GateDecision(False, f"waiting its turn behind {ahead}")
    backend = _backend_in_flight(config)
    if backend is not None:
        in_use = max(in_use, backend)
    if in_use >= streams:
        return GateDecision(False, f"{in_use}/{streams} streams in use")
    return GateDecision(True)


def cron_gate(job: dict, config: Optional[dict] = None) -> GateDecision:
    """Decide whether *job* may start its LLM call now. Every failure mode admits the job."""
    try:
        if not is_enabled(config) or not isinstance(job, dict):
            return GateDecision(True)
        if job.get("no_agent"):
            return GateDecision(True)
        if resolve_job_gpu_policy(job, config) == "always":
            return GateDecision(True)

        streams = max_streams(config)
        if streams > 1:
            return _multi_stream_gate(job, streams, config)

        with _readonly_conn() as conn:
            if _any_turn_in_flight(conn):
                return GateDecision(False, "an interactive turn is in flight")
            if _lease_holder(conn, WAITER_KEY):
                return GateDecision(False, "a user turn is queued for the GPU")
            idle = _seconds_since_last_session_activity(conn)
            quiet = quiet_seconds(config)
            if idle is not None and idle < quiet:
                return GateDecision(
                    False, f"session active {int(idle)}s ago (quiet period {int(quiet)}s)")
            holder = _lease_holder(conn, GLOBAL_LEASE_KEY)
            if holder:
                return GateDecision(False, f"the GPU is in use by {_pretty_holder(holder)}")
            ahead = _older_waiting_job(job)
            if ahead:
                return GateDecision(False, f"waiting its turn behind {ahead}")

        if _backend_busy(config):
            return GateDecision(False, "inference backend is busy")
        return GateDecision(True)
    except Exception:
        logger.warning("gpu_arbiter: gate evaluation failed; admitting", exc_info=True)
        return GateDecision(True)


# ---------------------------------------------------------------------------
# Lease acquisition
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _shared_db():
    db = None
    try:
        from hermes_state_registry import acquire

        db = acquire()
    except Exception:
        logger.debug("gpu_arbiter: shared session db unavailable", exc_info=True)
        db = None
    try:
        yield db
    finally:
        if db is not None:
            with contextlib.suppress(Exception):
                from hermes_state_registry import release_or_close

                release_or_close(db)


@contextlib.contextmanager
def _borrowed_or_shared_db(db: Any = None):
    """Yield *db* when the caller lent one (never released here), else borrow from the
    registry."""
    if db is not None and callable(getattr(type(db), "try_acquire_session_turn_lease", None)):
        yield db
        return
    with _shared_db() as borrowed:
        yield borrowed


def _holder_token(prefix: str, label: str) -> str:
    """``<prefix>:<label>:pid=<n>[:pidns=<id>]``.

    The ``pid=`` field and the namespace stamp are NOT cosmetic: hermes_state reclaims a lease
    whose holder PID is provably gone only for holders matching ``(?:^|:)pid=(\\d+)(?::|$)``,
    and on Linux only when the holder carries this process' ``pidns`` stamp
    (``hermes_state_pidns.holder_pid_checkable``). Without either, a gateway killed mid-run
    strands the GPU lease for the full TTL. Colons in the label would break the parse.
    """
    try:
        from hermes_state_pidns import holder_namespace_token

        ns = holder_namespace_token()
    except Exception:
        ns = ""
    safe = str(label or "?").replace(":", "-")
    return f"{prefix}:{safe}:pid={os.getpid()}{ns}"


class _HeldLease:
    """A held global lease with a background refresher: a run outlives the TTL, and without
    renewal a long run would drop its own lease mid-run and let another job in."""

    def __init__(self, holder: str, key: str = GLOBAL_LEASE_KEY) -> None:
        self.holder = holder
        self.key = key
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start_refresh(self) -> None:
        def _loop() -> None:
            while not self._stop.wait(_LEASE_REFRESH_SECONDS):
                with _shared_db() as db:
                    if db is None:
                        continue
                    try:
                        db.refresh_session_turn_lease(
                            self.key, self.holder, ttl_seconds=_LEASE_TTL_SECONDS)
                    except Exception:
                        logger.debug("gpu_arbiter: lease refresh failed", exc_info=True)

        self._thread = threading.Thread(target=_loop, name="gpu-arbiter-refresh", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            with contextlib.suppress(Exception):
                self._thread.join(timeout=2.0)


@contextlib.contextmanager
def hold_global_lease(label: str, *, prefix: str = "cron"):
    """Try to take the global lease for the block. Yields True when taken (released on exit),
    False when already held: the caller decides, which for a cron job means standing down."""
    holder = _holder_token(prefix, label)
    acquired = False
    key = GLOBAL_LEASE_KEY
    lease: Optional[_HeldLease] = None
    try:
        with _shared_db() as db:
            if db is not None:
                for key in _slot_keys():      # one slot per stream; slot 0 alone when max is 1
                    try:
                        acquired = bool(db.try_acquire_session_turn_lease(
                            key, holder, ttl_seconds=_LEASE_TTL_SECONDS))
                    except Exception:
                        logger.debug("gpu_arbiter: lease acquire failed", exc_info=True)
                        acquired = False
                    if acquired:
                        break
        if acquired:
            lease = _HeldLease(holder, key)
            lease.start_refresh()
        yield acquired
    finally:
        if lease is not None:
            lease.stop()
        if acquired:
            with _shared_db() as db:
                if db is not None:
                    with contextlib.suppress(Exception):
                        db.release_session_turn_lease(key, holder)


def _set_waiter(db, holder: str) -> bool:
    """Assert or renew the "a human is queued" flag. ``try_acquire`` is INSERT-OR-IGNORE, so
    re-calling it while we own the row does not push ``expires_at`` out: without the explicit
    refresh the flag would lapse mid-wait and a cron job could slip in."""
    try:
        if db.refresh_session_turn_lease(WAITER_KEY, holder, ttl_seconds=_WAITER_TTL_SECONDS):
            return True
    except Exception:
        pass
    try:
        return bool(db.try_acquire_session_turn_lease(
            WAITER_KEY, holder, ttl_seconds=_WAITER_TTL_SECONDS))
    except Exception:
        return False


def acquire_interactive(
    label: str,
    *,
    on_wait: Optional[Callable[[float, str], None]] = None,
    should_abort: Optional[Callable[[], bool]] = None,
    config: Optional[dict] = None,
    db: Any = None,
) -> tuple[str, Optional[str]]:
    """Take the GPU for an interactive turn. Returns ``(outcome, holder)``.

    Outcomes: ``acquired`` (holder set, the caller MUST ``release_interactive``), ``inherited``
    (this process already holds it), ``override`` (proceeding without the lease), ``disabled``.

    Unlike the session turn lease, which guards conversation integrity and so discards the
    message on contention, this is a performance courtesy: the turn ALWAYS proceeds, holding
    the lease when it is free, without it on ``should_abort()`` (user interrupt) or once the
    wait cap passes. While waiting, the WAITER flag tells the cron gate a human is queued, so
    the next job does not grab the lease at the handover.
    """
    if not is_enabled(config):
        return "disabled", None

    with _readonly_conn() as conn:
        if _lease_held_by_this_process(conn):
            return "inherited", None

    holder = _holder_token("turn", label)
    deadline = time.monotonic() + interactive_wait_seconds(config)
    started = time.monotonic()
    announced = False
    last_notice = 0.0
    acquired = False

    # One handle for the whole wait: the turn's own SessionDB when lent, else one borrowed from
    # the refcounted registry (acquiring once a second would churn the connection).
    with _borrowed_or_shared_db(db) as handle:
        while handle is not None:
            if should_abort is not None:
                try:
                    if should_abort():
                        break
                except Exception:
                    pass
            try:
                acquired = bool(handle.try_acquire_session_turn_lease(
                    GLOBAL_LEASE_KEY, holder, ttl_seconds=_LEASE_TTL_SECONDS))
            except Exception:
                logger.debug("gpu_arbiter: turn lease acquire failed", exc_info=True)
                break
            if acquired:
                break
            _set_waiter(handle, holder)
            if time.monotonic() >= deadline:
                break
            with _readonly_conn() as conn:
                blocker = _pretty_holder(_lease_holder(conn, GLOBAL_LEASE_KEY))
            elapsed = time.monotonic() - started
            if on_wait is not None and (not announced or (elapsed - last_notice) >= 15.0):
                announced = True
                last_notice = elapsed
                with contextlib.suppress(Exception):
                    on_wait(elapsed, blocker)
            time.sleep(1.0)

        # Inside the with-block: a lent handle is the only one we may use. Leaving the waiter
        # flag set on the override path would block cron for the rest of its TTL after the
        # human had already given up waiting.
        if not acquired and handle is not None:
            with contextlib.suppress(Exception):
                handle.release_session_turn_lease(WAITER_KEY, holder)

    if acquired:
        lease = _HeldLease(holder)
        lease.start_refresh()
        _ACTIVE_INTERACTIVE_LEASES[holder] = lease
        return "acquired", holder
    return "override", None


def release_interactive(holder: Optional[str], *, db: Any = None) -> None:
    """Release a lease taken by :func:`acquire_interactive`. Never raises."""
    if not holder:
        return
    lease = _ACTIVE_INTERACTIVE_LEASES.pop(holder, None)
    if lease is not None:
        with contextlib.suppress(Exception):
            lease.stop()
    with _borrowed_or_shared_db(db) as handle:
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.release_session_turn_lease(GLOBAL_LEASE_KEY, holder)
            with contextlib.suppress(Exception):
                handle.release_session_turn_lease(WAITER_KEY, holder)


# ---------------------------------------------------------------------------
# Deferral bookkeeping and starvation alerting
# ---------------------------------------------------------------------------


def _state_path() -> Path:
    """Next to the active profile's jobs.json (the cron store scope is per profile)."""
    try:
        from cron.jobs import _current_cron_store

        return _current_cron_store().cron_dir / "gpu_arbiter_state.json"
    except Exception:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "cron" / "gpu_arbiter_state.json"


def _load_state() -> dict[str, Any]:
    path = _state_path()
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        logger.debug("gpu_arbiter: unreadable state file", exc_info=True)
    return {}


def _save_state(state: dict[str, Any]) -> None:
    path = _state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        logger.debug("gpu_arbiter: cannot persist state", exc_info=True)


# A tick-fired job still waiting re-defers every ticker minute, so its last_deferred_at stays
# fresh. An older entry belongs to a job that stopped retrying (paused, removed, or a manual run
# whose caller re-drives on its own schedule) and must not hold the queue.
_QUEUE_FRESH_SECONDS = 180.0
# A deferral entry this old is a past episode that was never closed (the run it waited for was
# lost): start a new episode instead of alerting on it.
_EPISODE_STALE_SECONDS = 2 * 3600.0


def _older_waiting_job(job: dict) -> Optional[str]:
    """Name of a job that has waited for the GPU longer than *job*, or None.

    First come, first served (2026-10-15): otherwise whichever due job grabbed the lease first
    won, and a pass waiting since 11:00 could be overtaken by a job due at 11:05.
    """
    job_id = str(job.get("id") or "")
    now = time.time()
    with _state_file_lock:
        state = _load_state()
    mine = state.get(job_id) if isinstance(state.get(job_id), dict) else {}
    my_since = float(mine.get("first_deferred_at") or now) if mine else now
    best: Optional[tuple[float, str]] = None
    for other_id, entry in state.items():
        if other_id == job_id or not isinstance(entry, dict):
            continue
        try:
            since = float(entry.get("first_deferred_at") or 0)
            last = float(entry.get("last_deferred_at") or 0)
        except (TypeError, ValueError):
            continue
        if not since or now - last > _QUEUE_FRESH_SECONDS or since >= my_since:
            continue
        if best is None or since < best[0]:
            best = (since, str(entry.get("name") or other_id))
    if best is None:
        return None
    return f"{best[1]} (waiting since {time.strftime('%H:%M', time.localtime(best[0]))})"


def record_deferral(
    job: dict, reason: str, config: Optional[dict] = None,
) -> tuple[int, float, bool]:
    """Count one deferral. Returns ``(count, waited_seconds, should_alert)``.

    ``should_alert`` goes True once per starvation episode, when the cumulative wait crosses
    ``cron.gpu_arbiter_defer_alert_minutes``. A deferred job is silent by design, so if the gate
    ever wedges shut nothing else would say so: this alert does not depend on a successful run.
    """
    job_id = str(job.get("id") or "?")
    now = time.time()
    should_alert = False
    with _state_file_lock:
        state = _load_state()
        entry = state.get(job_id)
        if isinstance(entry, dict) and (
                now - float(entry.get("last_deferred_at") or now) > _EPISODE_STALE_SECONDS):
            entry = None
        if not isinstance(entry, dict):
            entry = {"count": 0, "first_deferred_at": now, "alerted_at": None}
        entry["count"] = int(entry.get("count") or 0) + 1
        entry.setdefault("first_deferred_at", now)
        entry["last_deferred_at"] = now
        entry["last_reason"] = reason
        entry["name"] = job.get("name") or job_id
        waited = max(0.0, now - float(entry.get("first_deferred_at") or now))
        threshold = defer_alert_seconds(config)
        if threshold > 0 and waited >= threshold and not entry.get("alerted_at"):
            entry["alerted_at"] = now
            should_alert = True
        state[job_id] = entry
        _save_state(state)
    return int(entry["count"]), waited, should_alert


def deferral_summary(job_id: str) -> Optional[tuple[int, float]]:
    """``(count, waited_seconds)`` for a job currently in a deferral episode."""
    entry = _load_state().get(str(job_id))
    if not isinstance(entry, dict):
        return None
    count = int(entry.get("count") or 0)
    if count <= 0:
        return None
    first = float(entry.get("first_deferred_at") or time.time())
    return count, max(0.0, time.time() - first)


def clear_deferrals(job_id: str) -> Optional[tuple[int, float]]:
    """End a job's deferral episode; returns what it went through, if anything."""
    summary = deferral_summary(job_id)
    if summary is None:
        return None
    with _state_file_lock:
        state = _load_state()
        if state.pop(str(job_id), None) is not None:
            _save_state(state)
    return summary


def format_deferral_note(count: int, waited_seconds: float) -> str:
    minutes = int(waited_seconds // 60)
    if minutes >= 1:
        return f"*(deferred {count}x, {minutes} min waiting for the GPU)*"
    return f"*(deferred {count}x, {int(waited_seconds)}s waiting for the GPU)*"


def format_starvation_alert(job: dict, count: int, waited_seconds: float, reason: str) -> str:
    minutes = int(waited_seconds // 60)
    name = job.get("name") or job.get("id") or "?"
    return (
        f"⚠️ Cron job `{name}` has been deferred {count} times over {minutes} min "
        f"and has not run.\n\nLast reason: {reason}\n\n"
        "If no interactive session has been active that long, the GPU arbiter "
        "may be stuck holding its lease. Disable it with "
        "`hermes config set cron.gpu_arbiter false` and report the incident.")


# ---------------------------------------------------------------------------
# Interactive turn hooks (agent/turn_facade.py)
# ---------------------------------------------------------------------------


def acquire_for_turn(agent: Any, platform: str) -> Optional[str]:
    """Take the GPU for one agent turn and tell the user what it waits for. Returns the holder
    to hand to :func:`release_for_turn`, or None. Never raises, never blocks past the cap."""
    # Plain language: the reader may be on Telegram, where "the GPU" and Ctrl+C mean nothing.
    # Name the job that runs and what is queued behind it.
    def _wait_notice(elapsed: float, blocker: str) -> None:
        line = (f"⏳ **{blocker}** is running right now — I'll answer as soon as it finishes "
                f"({int(elapsed)}s so far).")
        queued = upcoming_cron_jobs(exclude=str(blocker or ""))
        if queued:
            line += "\nScheduled after it: " + ", ".join(queued) + "."
        agent._emit_status(line)

    try:
        outcome, holder = acquire_interactive(
            str(platform or "turn"),
            on_wait=_wait_notice,
            should_abort=lambda: getattr(agent, "_interrupt_requested", False),
            # Lend the turn's own SessionDB: borrowing one from the registry would build and
            # tear down a whole SessionDB per turn in a process holding no other reference.
            db=getattr(agent, "_session_db", None),
        )
        if outcome == "override":
            agent._emit_status(
                "Starting your answer now — a scheduled job is still finishing in the background, "
                "so this reply may be a little slower.")
        return holder
    except Exception:
        logger.debug("gpu_arbiter: interactive acquisition skipped", exc_info=True)
        return None


def release_for_turn(agent: Any, holder: Optional[str]) -> None:
    """Release what :func:`acquire_for_turn` took. Never raises."""
    if not holder:
        return
    try:
        release_interactive(holder, db=getattr(agent, "_session_db", None))
    except Exception:
        logger.error("Failed to release the GPU arbiter lease", exc_info=True)
