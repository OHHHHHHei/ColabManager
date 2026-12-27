"""Select new trainer checkpoints and measure completed transfers."""

import time
from datetime import datetime

from .colab import Instance
from .jobs import CheckpointSync, Run
from .local import timestamp


def due(run: Run) -> bool:
    """Apply cadence only to intermediate saves after the first successful download."""
    if run.exit_code is not None or run.phase == "saving" or not run.checkpoint_at:
        return True
    if run.save_in_minutes is not None and run.save_in_minutes * 60 <= (
        run.estimated_transfer_seconds or 0
    ):
        # An intermediate transfer would delay the stop request past the save window.
        return False
    seconds = run.spec.checkpoint_interval_seconds
    steps = run.spec.checkpoint_interval_steps
    if seconds and time.time() - datetime.fromisoformat(run.checkpoint_at).timestamp() >= seconds:
        return True
    if steps and run.progress and run.checkpoint_progress:
        before, now = run.checkpoint_progress, run.progress
        start, current = before.get("current"), now.get("current")
        if isinstance(start, int) and isinstance(current, int):
            if before.get("phase") != now.get("phase") or current < start:
                return True
            return current - start >= steps
    # Unstructured trainers can still use a timer. Without one, keep every new version.
    return seconds is None


def sync(run: Run, vm: Instance) -> None:
    target = run.checkpoint_path
    version = run.observed_checkpoint_version
    if target is None or version is None:
        return
    if run.checkpoint_ready and (version == run.checkpoint_version or not due(run)):
        return
    started = time.monotonic()
    vm.download(target.name, target)
    elapsed = time.monotonic() - started
    size = target.stat().st_size
    run.checkpoint_sync = CheckpointSync(
        bytes=size, seconds=elapsed, bytes_per_second=size / elapsed if elapsed else None
    )
    run.checkpoint_version = version
    run.checkpoint_at = timestamp()
    # A receipt describes trainer output, not the contents of an opaque checkpoint.
    run.checkpoint_progress = run.progress
    if run.usage:
        # Balance was sampled before the download, which may itself take minutes.
        remaining = run.budget_spec.save_in(run.usage)
        run.save_in_minutes = None if remaining is None else max(0.0, remaining - elapsed / 60)
    run.save()
