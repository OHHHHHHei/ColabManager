"""Small standard-library supervisor executed inside the allocated Colab kernel."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

RECEIPT = "colabmgr-receipt.json"
STOP = "colabmgr-save"
LOG = "colabmgr-output.log"
LOG_TAIL_BYTES = 65536


def supervise(
    directory: str,
    argv: list[str],
    checkpoint: str | None,
    max_minutes: float | None,
    grace_minutes: float = 5,
) -> None:
    """Publish bounded observations even when the controller's socket disconnects."""
    work = Path(directory)
    log = work / LOG
    stop = work / STOP
    receipt = work / RECEIPT
    env = dict(os.environ, COLABMGR_STOP=str(stop))
    if checkpoint:
        env["COLABMGR_CHECKPOINT"] = str(work / checkpoint)
    # A restored input is not evidence that the new trainer saved its state.
    path = work / checkpoint if checkpoint else None
    initial = path.stat().st_mtime_ns if path and path.is_file() else None
    start = time.monotonic()
    stop_at = None
    forced = False
    with log.open("wb") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", *argv],
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    while True:
        code = process.poll()
        now = time.monotonic()
        if code is None and stop_at is None:
            if max_minutes and now - start >= max_minutes * 60:
                stop.touch(exist_ok=True)
            if stop.exists():
                stop_at = now
        if code is None and stop_at is not None and now - stop_at >= grace_minutes * 60:
            forced = True
            process.terminate()
            try:
                code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()
        with log.open("rb") as output:
            size = output.seek(0, os.SEEK_END)
            length = min(size, LOG_TAIL_BYTES)
            output.seek(size - length)
            tail = output.read(length).decode("utf-8", errors="replace")
        saved = checkpoint_bytes = None
        if path and path.is_file():
            info = path.stat()
            if info.st_mtime_ns != initial:
                saved, checkpoint_bytes = info.st_mtime_ns, info.st_size
        data = {
            "exit_code": code,
            "stop_requested": stop.exists(),
            "forced": forced,
            "checkpoint_version": saved,
            "checkpoint_bytes": checkpoint_bytes,
            "log": tail,
            "log_bytes": size,
            "timestamp": time.time(),
        }
        partial = receipt.with_suffix(".tmp")
        partial.write_text(json.dumps(data))
        partial.replace(receipt)
        if code is not None:
            return
        time.sleep(2)
