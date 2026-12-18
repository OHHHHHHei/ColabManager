"""Compete for one training slot using independent, recoverable account queues."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock

from . import agent, scheduler
from .colab import Colab, Instance
from .jobs import TERMINAL, WAITING, Run
from .local import problem

Winner = tuple[Run, Colab, Instance]


def _request(
    entry: Run, connect: Callable[[str], Colab], stop: Event
) -> tuple[Colab, Instance] | None:
    """Use the same FIFO, eligibility, request IDs and backoff as a single account."""
    api = None
    while entry.phase not in TERMINAL:
        scheduler.wait_for_turn(entry, stop)
        if entry.phase in TERMINAL:
            break
        try:
            if api is None:
                api = connect(entry.account)
            # An interrupted POST still needs a read-only lookup, even after cancellation.
            vm = scheduler.acquire(entry, api, stop)
            if vm:
                return api, vm
        except Exception as exc:
            if entry.phase not in WAITING:
                scheduler.finish(entry, "allocation_unknown", problem(exc).code)
                break
            scheduler.preflight_error(entry, exc)

    # A timed-out POST may have completed while this account was in backoff.
    reason = entry.allocation.reason
    if (
        api
        and entry.phase in {"cancelled", "timed_out"}
        and reason in scheduler.UNCERTAIN
        and entry.allocation.request_id
    ):
        vm = scheduler.reconcile(entry, api, reason)
        if vm:
            return api, vm
    return None


def select(
    run: Run,
    pool: ThreadPoolExecutor,
    connect: Callable[[str], Colab],
    release: Callable[[Run, Colab | None, Instance | None], Run],
) -> tuple[Colab, Instance] | None:
    """Return the first matching VM immediately. Other workers drain their own requests."""
    stop, claim = Event(), Lock()
    if run.endpoint:
        stop.set()
    else:
        run.phase = "allocating"
        run.save()

    def compete(entry: Run) -> Winner | None:
        if entry.phase == "releasing":
            release(entry, None, None)
            return None
        assigned = _request(entry, connect, stop)
        if not assigned:
            if entry.phase == "allocation_unknown":
                agent.warn(entry, "allocation_unknown")
            return None

        api, vm = assigned
        with claim:
            reason = scheduler.stop_reason(entry)
            if vm.hardware != entry.allocation.target:
                reason = "hardware_mismatch"
            if not reason and not stop.is_set():
                stop.set()
                return entry, api, vm

        # A POST already accepted by Colab cannot be cancelled locally.
        entry.endpoint, entry.failure = vm.endpoint, reason or "cancelled"
        scheduler.finish(entry, "releasing")
        release(entry, api, vm)
        return None

    entries = [e for e in run.queue_entries() if e is not run]
    futures = [pool.submit(compete, entry) for entry in entries if entry.phase not in TERMINAL]
    if run.endpoint:
        return None  # Reattached to an existing winner. Only cleanup was scheduled.

    for future in as_completed(futures):
        winner = future.result()
        if winner:
            chosen, api, vm = winner
            run.account, run.usage, run.endpoint = chosen.account, chosen.usage, vm.endpoint
            run.allocation = chosen.allocation
            run.allocation.reason = None
            scheduler.finish(run, "staging")
            return api, vm

    run.allocation.attempts = sum(e.allocation.attempts for e in entries)
    unknown = next((e for e in entries if e.phase == "allocation_unknown"), None)
    if unknown:
        scheduler.finish(run, "allocation_unknown", unknown.error)
    elif not scheduler.stopped(run):
        errors = {e.error for e in entries}
        scheduler.finish(
            run, "blocked", errors.pop() if len(errors) == 1 else "no_available_account"
        )
    return None
