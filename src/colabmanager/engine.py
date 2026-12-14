"""Run one experiment and supervise its dedicated Colab instance."""

import fcntl
import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from importlib.resources import files
from typing import Any

from . import agent, gpuops, handoff
from .colab import Colab, Instance
from .jobs import TERMINAL, Experiment, Run, run_dir
from .local import Problem, problem
from .progress import progress
from .remote import RECEIPT, STOP


def payload(spec: Experiment, *, resume: bool = False) -> str:
    """Execute the same standard-library wrapper that is exercised by local tests."""
    source = files("colabmanager").joinpath("remote.py").read_text()
    args = [spec.script, *spec.args]
    if resume and spec.resume_flag and spec.checkpoint:
        args.extend([spec.resume_flag, spec.checkpoint])
    return source + f"\nsupervise('/content', {args!r}, {spec.checkpoint!r}, {spec.max_minutes!r})"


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


def start(run: Run, api: Colab) -> Future[None] | None:
    spec = run.spec
    if run.phase == "queued":
        usage = api.usage()
        run.usage = usage
        if run.previous:
            reason = handoff.availability(spec, usage, run.previous[-1].usage.cu_per_hour)
        elif usage.balance_cu <= spec.reserve_cu:
            reason = "reserve_reached"
        elif spec.hardware in (usage.ineligible_gpus or []):
            reason = "hardware_ineligible"
        else:
            reason = "ready"
        if reason != "ready":
            run.phase, run.error = "blocked", reason
            run.save()
            return None
        run.phase, run.error = "allocating", None
        run.save()
        try:
            vm = api.allocate(spec.hardware)
        except Exception as exc:
            run.error = problem(exc).code
            run.phase = "blocked" if run.error == "allocation_refused" else "allocation_unknown"
            run.save()
            return None
        run.endpoint = vm.endpoint
        run.phase = "staging"
        run.save()
    else:
        vm = api.instances()[str(run.endpoint)]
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
    run.save()
    return launch(vm, run)


def request_save(run: Run, vm: Instance) -> None:
    marker = run.folder / STOP
    marker.touch()
    vm.upload(marker, STOP)
    run.pause_reason = "budget" if run.save_in_minutes == 0 else "requested"
    run.phase = "saving"
    run.save()


def collect(run: Run, vm: Instance, receipt: dict[str, Any]) -> None:
    """A receipt records process exit, while IDLE or a closed socket does not."""
    (run.folder / "tail.log").write_text(receipt["log"])
    run.progress = progress(receipt["log"])
    run.exit_code = receipt["exit_code"]
    if run.exit_code is not None:
        run.phase = "syncing"
        run.save()

    checkpoint = run.spec.checkpoint
    version = receipt["checkpoint_version"]
    if checkpoint and version is not None and version != run.checkpoint_version:
        vm.download(checkpoint, run.artifacts / checkpoint)
        run.checkpoint_version = version
        run.save()

    if run.exit_code is None:
        if receipt["stop_requested"]:
            run.phase = "saving"
        return

    if run.exit_code == 75 and run.checkpoint_version is None:
        raise Problem("checkpoint_missing", "Trainer paused without publishing a checkpoint.")
    for name in run.spec.outputs:
        try:
            vm.download(name, run.artifacts / name)
        except FileNotFoundError:
            if run.exit_code == 0:
                raise Problem("output_missing", f"Expected output {name} is missing.") from None
    run.phase = "releasing"
    run.save()


def released(run: Run, *, lost: bool = False) -> None:
    run.released = True
    run.save_in_minutes = None
    if lost:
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
        and run.spec.lab
        and run.checkpoint_version is not None
        and run.exit_code in (75, None)
    ):
        run.phase = "lab_pending"
    run.save()


def tick(run: Run, api: Colab, execution: Future[None] | None) -> None:
    """Observe ownership and collect results before releasing this one endpoint."""
    if not run.endpoint:
        raise Problem("missing_endpoint", "Cannot locate the assigned runtime.")
    vm = api.instances().get(run.endpoint)
    if not vm:
        released(run, lost=run.phase != "releasing")
        return
    if run.phase != "releasing":
        run.error = None
        if run.phase == "running":
            try:
                run.usage = api.usage()
                run.save_in_minutes = run.spec.save_in(run.usage)
            except Exception as exc:
                run.usage = None
                run.save_in_minutes = None
                run.error = problem(exc).code
            if run.save_in_minutes == 0 or (run.folder / STOP).exists():
                request_save(run, vm)
        receipt = run.folder / "receipt.json"
        try:
            vm.download(RECEIPT, receipt)
        except FileNotFoundError:
            # Startup and a lost execution channel both require fresh evidence.
            run.error = "receipt_pending"
            if execution and execution.done() and execution.exception():
                run.error = "execution_uncertain"
            run.save()
            return
        collect(run, vm, json.loads(receipt.read_text()))
        run.save()
    if run.phase == "releasing":
        api.release(run.endpoint)
        if run.endpoint not in api.instances():
            released(run)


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
        result = monitor(run)
        agent.notify(result)
        return result


def monitor(run: Run) -> Run:
    if run.phase == "allocating":
        run.phase, run.error = "allocation_unknown", "interrupted_allocation"
        run.save()
    execution = None
    api = None
    while run.phase not in TERMINAL:
        if run.phase in {"lab_pending", "lab_unknown"}:
            finish_handoff(run)
            return run
        try:
            if api is None:
                api = Colab(run.account)
            if run.phase in {"queued", "staging"}:
                execution = start(run, api)
                if run.phase in TERMINAL:
                    return run
                if execution:
                    time.sleep(2)
            tick(run, api, execution)
        except Exception as exc:
            run.error = problem(exc).code
            run.save()
            if run.phase == "queued":
                return run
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
