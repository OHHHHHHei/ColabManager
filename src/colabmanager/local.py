"""Private controller storage and errors safe to return to an agent."""

import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from google.auth.exceptions import RefreshError, TransportError
from keyring.errors import KeyringError


class Problem(Exception):
    """Known operational error with no credential-bearing request details."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def problem(error: Exception) -> Problem:
    if isinstance(error, Problem):
        return error
    if isinstance(error, KeyringError):
        return Problem("keyring_unavailable", "Unlock the system keyring and retry.")
    if isinstance(error, RefreshError):
        if "invalid_grant" in str(error):
            return Problem("reauth_required", "Run colabmgr account login for this alias.")
        return Problem("refresh_failed", "Google could not refresh access. Retry later.")
    response = getattr(error, "response", None)
    if response is not None:
        code = response.status_code
        return Problem(f"http_{code}", f"Service returned HTTP {code}.")
    if isinstance(error, (requests.RequestException, TransportError)):
        return Problem("network_error", "Connection failed. Retry later.")
    if isinstance(error, FileNotFoundError):
        return Problem("missing_file", "Required file or command not found.")
    return Problem("operation_failed", f"Operation failed ({type(error).__name__}).")


def root() -> Path:
    default = Path.home() / ".local" / "share" / "colabmanager"
    return Path(os.environ.get("COLABMANAGER_HOME", default)).expanduser().resolve()


def identifier(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", value):
        raise Problem(
            "invalid_id", "Use a lowercase letter or digit followed by up to 63 [a-z0-9._-]."
        )
    return value


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False)
    Path(f.name).replace(path)
