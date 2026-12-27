"""Exercise the same rolling receipt produced in Colab, without a runtime."""

import json
from pathlib import Path

import pytest

from colabmanager import guard, logs, remote
from colabmanager.jobs import Run
from colabmanager.local import Problem


@pytest.fixture
def run() -> Run:
    return Run.prepare(Path(__file__).resolve().parents[1] / "examples" / "cpu.json", "demo")


def test_cursor_survives_rolling_tail_and_limits_new_output(run: Run, tmp_path: Path) -> None:
    remote.supervise(str(tmp_path), ["-c", "print('x' * 70000)"], None, None)
    receipt = json.loads((tmp_path / remote.RECEIPT).read_text())
    snapshot = run.folder / "receipt.json"
    snapshot.write_text(json.dumps(receipt))
    guard.observe(run, receipt)
    first = logs.read(run)
    assert first["next_offset"] == 70001
    assert first["returned_bytes"] == 65536 and first["truncated"]
    assert logs.read(run, offset=70001)["log"] == ""

    extra = "训练\n"
    receipt["log"] = receipt["log"][len(extra.encode()) :] + extra
    receipt["log_bytes"] += len(extra.encode())
    snapshot.write_text(json.dumps(receipt))
    guard.observe(run, receipt)
    changed = logs.read(run, offset=70001)
    assert changed == {
        "log": extra,
        "returned_bytes": 7,
        "next_offset": 70008,
        "truncated": False,
    }
    limited = logs.read(run, offset=70001, tail_bytes=5)
    assert limited["log"] == "练\n" and limited["truncated"]
    assert limited["returned_bytes"] == 4 and limited["next_offset"] == 70008
    assert logs.read(run, offset=1)["truncated"]


def test_rolling_boundary_inside_utf8_character(run: Run) -> None:
    raw = "训".encode() * 25000
    tail = raw[-remote.LOG_TAIL_BYTES :].decode(errors="replace")
    (run.folder / "tail.log").write_text(tail)
    receipt = {"log": tail, "log_bytes": len(raw)}
    (run.folder / "receipt.json").write_text(json.dumps(receipt))
    result = logs.read(run)
    assert result["log"] == "训" * (remote.LOG_TAIL_BYTES // 3)
    assert result["next_offset"] == len(raw) and result["truncated"]


def test_legacy_tail_and_new_session_without_receipt(run: Run) -> None:
    tail = run.folder / "tail.log"
    tail.write_text("before\nafter\n")
    (run.folder / "receipt.json").write_text(json.dumps({"log": tail.read_text()}))
    assert logs.read(run)["log"] == tail.read_text()
    assert logs.read(run, offset=7)["log"] == "after\n"
    assert logs.read(run, tail_bytes=6)["next_offset"] == 13
    tail.rename(run.folder / "session-demo.log")
    assert logs.read(run)["next_offset"] == 0
    with pytest.raises(Problem, match="--offset 0"):
        logs.read(run, offset=13)
