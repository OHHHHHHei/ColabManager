"""A per-account FIFO backed by run records and the existing detached monitors."""

import time
import uuid
from threading import Event

from .colab import Colab, Instance, retry_after
from .jobs import WAITING, Phase, Run, reservations, runs
from .local import problem

BACKOFF = (120, 300, 600, 900)
UNCERTAIN = {"http_502", "http_503", "http_504", "network_error"}
CANCEL = "cancel-requested"


def stop_reason(run: Run) -> str | None:
    if (run.folder / CANCEL).exists():
        return "cancelled"
    if run.deadline is not None and time.time() >= run.deadline:
        return "wait_timeout"
    return None


def finish(run: Run, phase: Phase, error: str | None = None) -> None:
    run.allocation.finished_at = time.time()
    run.allocation.next_attempt_at = None
    run.phase, run.error = phase, error
    run.save()


def stopped(run: Run, stop: Event | None = None) -> bool:
    reason = "cancelled" if stop and stop.is_set() else stop_reason(run)
    if not reason:
        return False
    finish(run, "cancelled" if reason == "cancelled" else "timed_out", reason)
    return True


def wait_for_turn(run: Run, stop: Event | None = None) -> None:
    """Followers check local records only. Sleep in short slices for cancellation."""
    while run.phase in WAITING and not stopped(run, stop):
        now = time.time()
        remaining = (run.allocation.next_attempt_at or 0) - now
        if remaining <= 0:
            if (
                run.phase != "waiting_account"
                or reservations(runs()).get(run.account) == run.spec.id
            ):
                return
            remaining = 5
        if run.deadline is not None:
            remaining = min(remaining, run.deadline - now)
        delay = max(0, min(5, remaining))
        if stop:
            stop.wait(delay)
        else:
            time.sleep(delay)


def defer(run: Run, reason: str, minimum: float = 0) -> None:
    if stopped(run):
        return
    if not run.spec.wait_limit:
        finish(run, "blocked", reason)
        return
    entry = run.allocation
    if reason == "account_busy":
        run.phase = "waiting_account"
        delay = 60
    else:
        run.phase = "waiting_gpu"
        delay = BACKOFF[min(entry.rounds, len(BACKOFF) - 1)]
        entry.rounds += 1
    entry.reason = reason
    entry.next_attempt_at = time.time() + max(delay, minimum)
    run.error = None
    run.save()


def preflight_error(run: Run, exc: Exception) -> None:
    """No allocation was submitted, so a transient usage lookup is safe to retry."""
    code = problem(exc).code
    if code in UNCERTAIN or code == "http_429":
        defer(run, code, retry_after(exc))
    else:
        finish(run, "blocked", code)


def reconcile(run: Run, api: Colab, reason: str) -> Instance | None:
    """Claim only a response to this request, never an unrelated active runtime."""
    entry = run.allocation
    if entry.target and entry.request_id:
        try:
            vm = api.lookup(entry.target, entry.request_id)
            if vm or not api.instances():
                return vm
        except Exception as exc:
            reason = problem(exc).code
    finish(run, "allocation_unknown", reason)
    return None


def acquire(run: Run, api: Colab, stop: Event | None = None) -> Instance | None:
    """Try each eligible model in order. Rate limits apply to the entire account."""
    entry = run.allocation
    if run.phase == "allocating":
        vm = reconcile(run, api, "interrupted_allocation")
        if not vm and run.phase == "allocating":
            defer(run, "interrupted_allocation")
        return vm

    usage = run.usage = api.usage()
    previous_rate = run.previous[-1].usage.cu_per_hour if run.previous else None
    reason = run.budget_spec.availability(usage, previous_rate)
    if reason == "busy":
        # A VM can appear during backoff after a timed-out creation request.
        if entry.reason in UNCERTAIN:
            vm = reconcile(run, api, entry.reason)
            if vm or run.phase == "allocation_unknown":
                return vm
        defer(run, "account_busy")
        return None
    if reason != "ready":
        finish(run, "blocked", reason)
        return None

    for target in run.spec.eligible_targets(usage):
        if stopped(run, stop):
            return None
        if entry.target != target or not entry.request_id:
            entry.target, entry.request_id = target, str(uuid.uuid4())
        entry.attempts += 1
        entry.next_attempt_at = None
        run.phase, run.error = "allocating", None
        run.save()
        try:
            return api.allocate(target, entry.request_id)
        except Exception as exc:
            reason = problem(exc).code
            if reason in UNCERTAIN:
                vm = reconcile(run, api, reason)
                if vm or run.phase == "allocation_unknown":
                    return vm
            elif reason not in {"capacity_unavailable", "http_429"}:
                phase: Phase = (
                    "blocked"
                    if reason in {"allocation_refused", "http_400", "http_401", "http_403"}
                    else "allocation_unknown"
                )
                finish(run, phase, reason)
                return None
            minimum = retry_after(exc)
            if minimum or reason == "http_429":
                defer(run, reason, minimum)
                return None
    defer(run, reason)
    return None
