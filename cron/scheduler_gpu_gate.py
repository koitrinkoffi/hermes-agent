"""GPU arbiter glue for ``run_one_job`` (LOCAL MOD, see cron/gpu_arbiter.py).

Two refusal points, both before ``_run_one_job_body`` (so before ``claim_dispatch`` consumes a
one-shot's dispatch and before any side effect):

* ``deferred_by_gate``: a cheap pre-check in the dispatching process, so a job that is going to
  be deferred does not first pay for a detached worker. A race here is harmless.
* ``gpu_run_lease``: the authoritative one. The global lease is taken by the process that
  actually runs the job (with a restart-safe worker, the child: it re-enters ``run_one_job``)
  and held for the whole run. Subagents delegated inside the run inherit it (the arbiter's
  reentrancy guard is PID-based).

Nothing here raises into the scheduler: an arbiter failure runs the job unarbitrated.
"""

import contextlib
import logging

logger = logging.getLogger("cron.scheduler")

# One ticker tick: the deferred fire is retried on the next minute.
GPU_DEFER_RETRY_SECONDS = 60.0

_DEFER_ERROR_PREFIX = "Deferred by the GPU arbiter"


def _arbiter():
    try:
        from cron import gpu_arbiter

        return gpu_arbiter
    except Exception:
        logger.debug("gpu_arbiter unavailable; cron runs unarbitrated", exc_info=True)
        return None


def _is_tick_fired(execution_id: str) -> bool:
    """True when this fire came from a ticker rather than a manual run; a property of the
    INVOCATION, not of the job, so every future cron inherits the right deferral shape: a tick
    fire must be re-armed or its occurrence is lost, a manual (``direct``) caller re-drives on
    its own schedule and re-arming would fight it."""
    try:
        from cron.executions import get_execution

        execution = get_execution(execution_id) or {}
        return str(execution.get("source") or "").strip().lower() != "direct"
    except Exception:
        return True  # unknown provenance: losing an occurrence is worse than a retry


def stamp_deferral_note(job: dict) -> None:
    """End the job's deferral episode now that it runs, and stash the wait on the job so the
    delivery it makes can mention it (a working arbiter stays invisible, a struggling one not)."""
    gpu = _arbiter()
    if gpu is None:
        return
    try:
        summary = gpu.clear_deferrals(str(job.get("id")))
    except Exception:
        logger.debug("gpu_arbiter: could not clear deferral episode", exc_info=True)
        return
    if summary:
        job["_gpu_deferral_note"] = gpu.format_deferral_note(*summary)


def defer_job(job: dict, execution_id: str, reason: str, adapters=None, loop=None) -> None:
    """Record a deferral, release the fire claim (re-arming when needed), alert on starvation
    and close the execution row."""
    gpu = _arbiter()
    if gpu is None:
        return
    name = job.get("name", job.get("id", "?"))
    try:
        count, waited, should_alert = gpu.record_deferral(job, reason)
    except Exception:
        logger.debug("gpu_arbiter: deferral bookkeeping failed", exc_info=True)
        count, waited, should_alert = 0, 0.0, False
    logger.info("Job '%s': GPU arbiter deferred this run (%s); deferral #%s", name, reason, count)

    claim = job.get("fire_claim")
    owner = str(claim.get("by") or "") if isinstance(claim, dict) else ""
    try:
        from cron.jobs import defer_job_for_gpu

        defer_job_for_gpu(
            job["id"], GPU_DEFER_RETRY_SECONDS, rearm=_is_tick_fired(execution_id),
            expected_owner=owner or None)
    except Exception:
        logger.warning("Job '%s': GPU deferral could not update the job record", name, exc_info=True)

    if should_alert:
        # The one notice that does NOT ride a successful run: a wedged gate is otherwise silent.
        try:
            from cron.scheduler import _deliver_result, _fire_secret_scope

            with _fire_secret_scope():
                _deliver_result(
                    job, gpu.format_starvation_alert(job, count, waited, reason),
                    adapters, loop, for_failure=True)
        except Exception:
            logger.error("Job '%s': GPU starvation alert could not be delivered", name, exc_info=True)

    try:
        from cron.executions import finish_execution

        finish_execution(execution_id, success=False, error=f"{_DEFER_ERROR_PREFIX}: {reason}")
    except Exception:
        logger.debug("gpu_arbiter: finish_execution failed", exc_info=True)


def deferred_by_gate(job: dict, execution_id: str, adapters=None, loop=None) -> bool:
    """Pre-check; True when the job was deferred and the caller must return."""
    gpu = _arbiter()
    if gpu is None:
        return False
    try:
        decision = gpu.cron_gate(job)
    except Exception:
        logger.debug("gpu_arbiter: gate raised; admitting", exc_info=True)
        return False
    if decision.allowed:
        return False
    defer_job(job, execution_id, decision.reason, adapters, loop)
    return True


@contextlib.contextmanager
def gpu_run_lease(job: dict, execution_id: str, adapters=None, loop=None):
    """Hold the global GPU lease around the run. Yields False when the job was deferred (the
    caller returns without running), True otherwise."""
    gpu = _arbiter()
    try:
        arbitrated = gpu is not None and gpu.is_enabled() and not job.get("no_agent")
    except Exception:
        arbitrated = False
    if not arbitrated:
        yield True
        return
    with contextlib.ExitStack() as stack:
        try:
            held = stack.enter_context(
                gpu.hold_global_lease(str(job.get("name") or job.get("id"))))
        except Exception:
            logger.debug("gpu_arbiter: lease acquisition raised; running unarbitrated", exc_info=True)
            held = True
        # An ``always`` job is never held back, but it still takes the lease when free so that
        # everything else sees it and waits. This is a second, independent refusal point: an
        # earlier version honoured ``always`` at the gate and then deferred the job here anyway.
        if not held and gpu.resolve_job_gpu_policy(job) != "always":
            defer_job(job, execution_id, "the GPU is in use by another run", adapters, loop)
            yield False
            return
        stamp_deferral_note(job)
        yield True


def append_deferral_note(job: dict, content: str) -> str:
    """The delivery text with the deferral note appended, when this run had waited."""
    note = job.pop("_gpu_deferral_note", None)
    if note and isinstance(content, str) and content.strip():
        return f"{content}\n\n{note}"
    return content
