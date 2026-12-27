"""Run one experiment and supervise its dedicated Colab instance."""

import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from importlib.resources import files
from typing import Any

from . import agent, followup, gpuops, guard, race, scheduler
from .colab import Colab, Instance
from .jobs import TERMINAL, WAITING, Experiment, Run, run_dir
from .local import Problem, problem, timestamp
from .remote import RECEIPT

SYNC_ATTEMPTS = 3


def payload(spec: Experiment, *, resume: bool = False) -> str:
    """Execute the same standard-library wrapper that is exercised by local tests."""
    source = files("colabmanager").joinpath("remote.py").read_text()
    args = [spec.script, *spec.args]
    if resume and spec.resume_flag and spec.checkpoint:
        args.extend([spec.resume_flag, spec.checkpoint])
    return source + (
        f"\nsupervise('/content', {args!r}, {spec.checkpoint!r}, "
        f"{spec.max_minutes!r}, {spec.grace_minutes!r})"
    )


def launch(vm: Instance, run: Run) -> Future[None]:
    """Keep the kernel busy with real work while the controller polls via Contents."""
    done: Future[None] = Future()

    def execute() -> None:
        try:
            vm.execute(payload(run.spec, resume=bool(run.previous)))
        except Exception as exc:
            done.set_exception(problem(exc))
        else:
            done.set_result(None)

    threading.Thread(target=execute, daemon=True).start()
    return done


def start(run: Run, api: Colab, vm: Instance | None = None) -> Future[None] | None:
    spec = run.spec
    if run.phase == "staging":
        vm = vm or api.instances()[str(run.endpoint)]
    else:
        vm = scheduler.acquire(run, api)
        if vm is None:
            return None
        run.endpoint = vm.endpoint
        run.allocation.reason = None
        scheduler.finish(run, "staging")
    # A slow request may have succeeded after the user cancelled or time ran out.
    run.failure = scheduler.stop_reason(run)
    if vm.hardware != (run.allocation.target or spec.hardware):
        run.failure = "hardware_mismatch"
    if run.failure:
        run.phase = "releasing"
        run.save()
        return None
    try:
        for name in spec.uploads:
            vm.upload(run.folder / "inputs" / name, name)
        if run.previous and spec.checkpoint:
            vm.upload(run.artifacts / spec.checkpoint, spec.checkpoint)
    except Exception:
        # No training was submitted, so this newly allocated VM can be released.
        run.phase, run.error = "releasing", "upload_failed"
        run.save()
        return None
    run.phase = "running"
    run.last_activity = time.time()
    run.save()
    execution = launch(vm, run)
    agent.started(run)
    return execution


def collect(run: Run, vm: Instance, receipt: dict[str, Any]) -> None:
    """A receipt records process exit, while IDLE or a closed socket does not."""
    guard.observe(run, receipt)
    if receipt["stop_requested"] and not run.pause_reason:
        run.pause_reason = "timer"
        run.phase = "saving"
    if receipt.get("forced"):
        run.failure = "stop_timeout"
    run.exit_code = receipt["exit_code"]
    if run.exit_code is not None:
        run.phase = "syncing"
        run.save()

    checkpoint = run.spec.checkpoint
    version = receipt["checkpoint_version"]
    if checkpoint and version is not None and version != run.checkpoint_version:
        vm.download(checkpoint, run.artifacts / checkpoint)
        run.checkpoint_version = version
        run.checkpoint_at = timestamp()
        # A receipt describes the trainer's output, not the contents of an opaque checkpoint.
        run.checkpoint_progress = run.progress
        run.save()

    if run.exit_code is None:
        return

    missing = []
    for name in run.spec.outputs:
        try:
            vm.download(name, run.artifacts / name)
        except FileNotFoundError:
            if run.exit_code == 0:
                missing.append(name)
    if run.exit_code == 75 and run.checkpoint_version is None:
        raise Problem("checkpoint_missing", "Trainer paused without publishing a checkpoint.")
    if missing:
        raise Problem("output_missing", f"Missing outputs: {', '.join(missing)}.")
    run.phase = "releasing"
    run.save()


def released(run: Run, *, lost: bool = False) -> None:
    run.released = True
    run.measurements.lost = lost
    run.save_in_minutes = None
    if run.failure in {"cancelled", "wait_timeout"}:
        run.phase = "cancelled" if run.failure == "cancelled" else "timed_out"
        run.error = run.failure
    elif run.failure:
        run.phase, run.error = "failed", run.failure
    elif lost:
        run.phase, run.error = "lost", "instance_lost"
    elif run.exit_code == 0:
        run.phase = "succeeded"
        run.error = None
    elif run.exit_code == 75:
        run.phase = "paused"
        run.pause_reason = run.pause_reason or "trainer"
        run.error = None
    else:
        run.phase = "failed"
    if (
        run.phase in {"paused", "lost"}
        and not run.alternates
        and run.pause_reason not in {"stalled", "requested"}
        and run.spec.lab
        and run.checkpoint_version is not None
        and run.exit_code in (75, None)
    ):
        run.phase = "lab_pending"
    run.save()


def poll_trainer(run: Run, vm: Instance, execution: Future[None] | None) -> None:
    receipt = run.folder / "receipt.json"
    # Once exit is known, retry just the artifacts against that final receipt.
    if run.phase != "syncing":
        try:
            vm.download(RECEIPT, receipt)
        except FileNotFoundError:
            run.error = "receipt_pending"
            if execution and execution.done() and execution.exception():
                run.error = "execution_uncertain"
            return
    collect(run, vm, json.loads(receipt.read_text()))


def supervise_trainer(run: Run, vm: Instance, execution: Future[None] | None) -> None:
    """Keep save deadlines active even when receipt or checkpoint downloads fail."""
    try:
        poll_trainer(run, vm, execution)
    except Exception as exc:
        if run.phase != "syncing":
            guard.check(run, vm)
            if run.phase != "releasing":
                raise
            return
        run.sync_attempts += 1
        if run.sync_attempts < SYNC_ATTEMPTS:
            run.save()
            raise
        run.failure = run.failure or problem(exc).code
        run.phase = "releasing"
    else:
        guard.check(run, vm)


def tick(run: Run, api: Colab, execution: Future[None] | None, vm: Instance | None = None) -> None:
    """Observe ownership and collect results before releasing this one endpoint."""
    if not run.endpoint:
        raise Problem("missing_endpoint", "Cannot locate the assigned runtime.")
    # A late assignment can be released directly from its creation response.
    vm = vm or api.instances().get(run.endpoint)
    if not vm:
        released(run, lost=run.phase != "releasing")
        return
    if run.phase != "releasing":
        run.error = None
        guard.sample_budget(run, api)
        supervise_trainer(run, vm, execution)
        run.save()
    if run.phase == "releasing":
        api.release(run.endpoint)
        if run.endpoint not in api.instances():
            released(run)
        else:
            agent.warn(run, "release_pending")


def finish_handoff(run: Run) -> None:
    """Allow a short outage during transfer or acceptance without duplicating work."""
    for attempt in range(3):
        try:
            gpuops.handoff(run)
        except Problem as exc:
            run.error = exc.code
            run.save()
            if exc.code not in {"transfer_failed", "gpuops_unavailable"}:
                return
        if run.phase in TERMINAL or attempt == 2:
            return
        time.sleep(run.spec.poll_seconds)


@contextmanager
def locked_run(run_id: str) -> Iterator[Run]:
    """Serialize monitor and agent decisions with the same per-experiment lock."""
    with (Run.load(run_id).folder / "monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Problem("already_watching", "This run already has a monitor.") from exc
        yield Run.load(run_id)


def watch(run_id: str) -> Run:
    """Reattach using the saved phase. Never resubmit code after a disconnect."""
    with locked_run(run_id) as run:
        if run.spec.keep_awake and sys.platform == "darwin":
            # macOS drops this idle-sleep assertion when the controller process exits.
            subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        result = monitor(run)
        agent.notify(result)
        followup.dispatch(result)
        return result


def cancel(run_id: str) -> Run:
    """Signal a live monitor, or finish cancellation here if it has stopped."""
    run = Run.load(run_id)
    if run.phase not in WAITING and run.phase != "allocating":
        raise Problem("not_waiting", "Cancel is only for queued or allocating jobs.")
    (run.folder / scheduler.CANCEL).touch()
    try:
        with locked_run(run_id) as current:
            if current.phase in WAITING or current.phase == "allocating":
                result = monitor(current)
                followup.dispatch(result)
                return result
            return current
    except Problem as exc:
        if exc.code != "already_watching":
            raise
        return Run.load(run_id)


def monitor(run: Run) -> Run:
    if not run.race_accounts or (not run.endpoint and run.phase in TERMINAL):
        return _monitor(run)
    with ThreadPoolExecutor(max_workers=len(run.race_accounts)) as pool:
        winner = race.select(run, pool, Colab, _monitor)
        if winner:
            return _monitor(run, *winner)
        return _monitor(run)


def _monitor(run: Run, api: Colab | None = None, vm: Instance | None = None) -> Run:
    execution = None
    consecutive_errors = 0
    while run.phase not in TERMINAL:
        if run.phase in {"lab_pending", "lab_unknown"}:
            finish_handoff(run)
            return run
        if run.phase in WAITING:
            scheduler.wait_for_turn(run)
            if run.phase in TERMINAL:
                return run
        try:
            if api is None:
                api = Colab(run.account)
            if run.phase in WAITING or run.phase in {"staging", "allocating"}:
                execution = start(run, api, vm)
                vm = None
                if run.phase in TERMINAL:
                    return run
                if run.phase in WAITING:
                    continue
                if execution:
                    time.sleep(2)
            current, vm = vm, None
            tick(run, api, execution, current)
            consecutive_errors = 0
        except Exception as exc:
            if run.phase in WAITING:
                scheduler.preflight_error(run, exc)
                api = None
                continue
            if run.phase == "allocating":
                scheduler.finish(run, "allocation_unknown", problem(exc).code)
                return run
            run.error = problem(exc).code
            run.save()
            consecutive_errors += 1
            if run.phase == "releasing" or consecutive_errors >= 2:
                agent.warn(run, run.error)
            api = None
        if run.phase not in TERMINAL and run.phase != "lab_pending":
            time.sleep(run.spec.poll_seconds)
    return run


def spawn_monitor(run_id: str) -> None:
    subprocess.Popen(
        [sys.executable, "-m", "colabmanager", "watch", run_id, "--json"],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=run_dir(run_id),
    )
