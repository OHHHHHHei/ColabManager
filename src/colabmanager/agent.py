"""Deliver a checkpoint notice to the original Codex conversation, as GPUOps does."""

import os
import shutil
import subprocess

from .jobs import Run
from .local import Problem


def current_thread() -> str:
    thread = os.environ.get("CODEX_THREAD_ID")
    if not thread or not shutil.which("codex"):
        raise Problem("unbound_agent", "Use --notify in a Codex thread with codex on PATH.")
    return thread


def notify(run: Run) -> None:
    route = run.folder / "codex-thread"
    if not route.exists() or run.notification not in {None, "failed"}:
        return
    if run.phase not in {"paused", "failed"} and not run.error:
        return

    name = run.spec.id
    message = (
        f"[ColabManager] {name} on {run.account}: {run.phase} "
        f"({run.error or run.pause_reason or run.exit_code}). Check colabmgr job {name} --json. "
        "Ignore this event if the account or phase has changed. "
    )
    if run.phase == "paused" and run.pause_reason == "budget" and run.alternates:
        message += (
            f"Checkpoint saved and VM released. Read colabmgr plan {name} --json. "
            "Use the colab-manager skill and the existing experiment authorization. "
            "Continue on a ready account or use the configured lab if the plan offers it. "
            "Do not switch accounts on a service restriction."
        )

    run.notification = "pending"
    run.save()
    try:
        process = subprocess.run(
            ["codex", "queue", "--thread", route.read_text(), "--message", message],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
        )
    except OSError:
        run.notification = "failed"
    except subprocess.TimeoutExpired:
        run.notification = "unknown"
    else:
        run.notification = "queued" if process.returncode == 0 else "failed"
    run.save()
