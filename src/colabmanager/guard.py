"""Track useful work and bound how long a managed runtime waits for its trainer."""

import time
from typing import Any

from . import agent
from .colab import Colab, Instance
from .jobs import Run
from .local import problem
from .progress import progress, reports
from .remote import STOP


def observe(run: Run, receipt: dict[str, Any]) -> None:
    """Wall-clock heartbeats alone do not establish that a training step advanced."""
    log = receipt["log"]
    tail = run.folder / "tail.log"
    version = receipt.get("checkpoint_version")
    samples = list(reports(log))
    sample = progress(samples)
    if sample:
        if run.first_progress is None:
            run.first_progress = progress(samples[:1])
        run.measurements.observe_training(samples)
        previous = run.progress or {}
        prior = previous.get("current")
        advanced = (
            sample["phase"] != previous.get("phase")
            or not isinstance(prior, int)
            or sample["current"] > prior
        )
    else:
        advanced = (version is not None and version != run.observed_checkpoint_version) or (
            bool(log) and (not tail.exists() or tail.read_text() != log)
        )
    if advanced or run.last_activity is None:
        run.last_activity = time.time()
    tail.write_text(log)
    run.progress = sample
    # A version skipped by the download policy must not reset the stall clock on every poll.
    run.observed_checkpoint_version = version
    run.observed_checkpoint_bytes = receipt.get("checkpoint_bytes")
    if run.usage and run.observed_checkpoint_bytes:
        run.save_in_minutes = run.budget_spec.save_in(run.usage)


def sample_budget(run: Run, api: Colab) -> None:
    try:
        run.usage = api.usage()
        run.measurements.observe_usage(run.usage)
        run.save_in_minutes = run.budget_spec.save_in(run.usage)
    except Exception as exc:
        run.usage = None
        run.save_in_minutes = None
        run.error = problem(exc).code


def expired(run: Run) -> bool:
    started = run.stop_requested_at
    return started is not None and time.time() - started >= run.spec.grace_minutes * 60


def check(run: Run, vm: Instance) -> None:
    """Acknowledge a remote timer or request a save. Keep deadlines across reattachment."""
    now = time.time()
    if run.phase not in {"running", "saving"}:
        return
    if expired(run):
        run.failure, run.phase = "stop_timeout", "releasing"
        return
    if run.phase == "saving":
        if run.stop_requested_at is None:
            run.stop_requested_at = now
        return
    if run.last_activity is None:
        run.last_activity = now
    marker = run.folder / STOP
    limit = run.spec.stall_minutes
    if run.pause_reason is None:
        if marker.exists():
            run.pause_reason = "requested"
        elif run.save_in_minutes == 0:
            run.pause_reason = "budget"
        elif limit is not None and now - run.last_activity >= limit * 60:
            run.pause_reason = "stalled"
        else:
            return
    if run.stop_requested_at is None:
        run.stop_requested_at = now
        run.save()
    marker.touch()
    vm.upload(marker, STOP)
    run.phase = "saving"
    if run.pause_reason == "stalled":
        agent.warn(run, "progress_stalled")
