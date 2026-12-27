"""Control chat delivery independently of monitoring and the local job record."""

import json
import os
import shutil
import subprocess
from typing import Literal

from .jobs import Notification, Run
from .local import Problem, write_json

NotificationMode = Literal["off", "alerts", "all"]


def current_thread() -> str:
    thread = os.environ.get("CODEX_THREAD_ID")
    if not thread or not shutil.which("codex"):
        raise Problem("unbound_agent", "Enable notifications in a Codex thread with codex on PATH.")
    return thread


def notification_mode(run: Run) -> NotificationMode:
    """Read the current choice at delivery time, including for parallel GPU requests."""
    if not (run.folder / "codex-thread").exists():
        return "off"
    path = run.folder / "notifications.json"
    # Older jobs opted in by binding a thread, with no separate mode.
    return json.loads(path.read_text())["mode"] if path.exists() else "all"


def configure(run: Run, mode: NotificationMode) -> None:
    """Keep the original destination across changes, reattachment and budget handoffs."""
    if notification_mode(run) == mode:
        return
    route = run.folder / "codex-thread"
    if mode != "off" and not route.exists():
        route.write_text(current_thread())
    # A running monitor owns run.json. This setting can change while it holds the lock.
    write_json(run.folder / "notifications.json", {"mode": mode})


def _send(run: Run, message: str) -> Notification:
    try:
        thread = (run.folder / "codex-thread").read_text()
    except OSError:
        return "failed"
    return queue(thread, message)


def queue(thread: str, message: str) -> Notification:
    """Queue one explicit message without assuming the agent has received it."""
    try:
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
    if entry.notification or notification_mode(run) != "all":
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
    if notification_mode(run) != "off":
        run.warning_notification = _send(
            run,
            f"[ColabManager] {run.spec.id} on {run.account} reported {reason}. "
            f"Check colabmgr job {run.spec.id} --json and the latest logs. "
            "The monitor is still active. Do not start a duplicate run.",
        )
        run.save()


def notify(run: Run) -> None:
    if notification_mode(run) == "off" or run.notification not in {None, "failed"}:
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
