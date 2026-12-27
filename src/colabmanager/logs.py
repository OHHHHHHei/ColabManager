"""Read the bounded Colab console with session-relative byte offsets."""

import json

from .jobs import Run
from .local import Problem
from .remote import LOG_TAIL_BYTES


def _snapshot(run: Run) -> tuple[bytes, int]:
    tail = run.folder / "tail.log"
    if not tail.exists():
        # On resume the previous tail is archived before the next receipt arrives.
        return b"", 0
    path = run.folder / "receipt.json"
    if path.exists():
        receipt = json.loads(path.read_text())
        if "log_bytes" in receipt:
            # Read the cursor and its text from the same downloaded observation.
            return receipt["log"].encode(), receipt["log_bytes"]
    # Older supervisors only retained the tail, with no absolute byte position.
    data = tail.read_bytes()
    return data, len(data)


def read(
    run: Run, *, tail_bytes: int | None = None, offset: int | None = None
) -> dict[str, object]:
    """Return the latest available bytes after offset, flagging any gap."""
    data, end = _snapshot(run)
    requested = end - (offset or 0)
    if requested < 0:
        raise Problem("invalid_offset", "Log offset past session end. Restart at --offset 0.")
    length = min(requested, len(data), LOG_TAIL_BYTES)
    if tail_bytes is not None:
        length = min(length, tail_bytes)
    # A byte limit may cut through the first UTF-8 character.
    log = data[len(data) - length :].decode("utf-8", errors="ignore")
    returned = len(log.encode())
    return {
        "log": log,
        "next_offset": end,
        "returned_bytes": returned,
        "truncated": returned < requested,
    }
