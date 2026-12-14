"""Deliver a checkpoint notice to the original Codex conversation, as GPUOps does."""

import os
import shutil
import subprocess

from .jobs import Notification, Run
from .local import Problem


def current_thread() -> str:
    thread = os.environ.get("CODEX_THREAD_ID")
    if not thread or not shutil.which("codex"):
        raise Problem("unbound_agent", "Use --notify in a Codex thread with codex on PATH.")
    return thread


def _send(run: Run, message: str) -> Notification:
    try:
        thread = (run.folder / "codex-thread").read_text()
        process = subprocess.run(
            ["codex", "queue", "--thread", thread, "--message", message],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
        )
    except OSError:
        return "failed"
    except subprocess.TimeoutExpired:
        return "unknown"
    return "queued" if process.returncode == 0 else "failed"


def started(run: Run) -> None:
    entry = run.allocation
    if entry.notification or not (run.folder / "codex-thread").exists():
        return
    if run.spec.hardware == "CPU" and not run.spec.wait_limit:
        return
    entry.notification = _send(
        run,
        f"[ColabManager] {run.spec.id} on {run.account} acquired {entry.target} "
        f"and launched after {entry.attempts} attempt(s). Check colabmgr job {run.spec.id} --json. "
        "Monitoring is active. Do not start a duplicate run.",
    )
    run.save()


def warn(run: Run, reason: str) -> None:
    """Record the first incident immediately, independently of the final notice."""
    if run.warning:
        return
    run.warning = reason
    run.save()
    if (run.folder / "codex-thread").exists():
        run.warning_notification = _send(
            run,
            f"[ColabManager] {run.spec.id} on {run.account} reported {reason}. "
            f"Check colabmgr job {run.spec.id} --json and the latest logs. "
            "The monitor is still active. Do not start a duplicate run.",
        )
        run.save()


def notify(run: Run) -> None:
    route = run.folder / "codex-thread"
    if not route.exists() or run.notification not in {None, "failed"}:
        return
    if run.phase == "cancelled" or (run.phase not in {"paused", "failed"} and not run.error):
        return

    name = run.spec.id
    message = (
        f"[ColabManager] {name} on {run.account}: {run.phase} "
        f"({run.error or run.pause_reason or run.exit_code}). Check colabmgr job {name} --json. "
        "Ignore this event if the account or phase has changed. "
    )
    if run.phase == "timed_out":
        message += (
            f"The local wait for {', '.join(run.spec.targets)} expired. "
            "Report the reason and any authorized lab option. Do not resubmit automatically."
        )
    if run.phase in {"paused", "lost"} and run.pause_reason == "budget" and run.alternates:
        message += (
            f"Check checkpoint availability with colabmgr plan {name} --json. "
            "Use the colab-manager skill and the existing experiment authorization. "
            "Continue on a ready account or use the configured lab if the plan offers it. "
            "Do not switch accounts on a service restriction."
        )

    run.notification = "pending"
    run.save()
    run.notification = _send(run, message)
    run.save()
