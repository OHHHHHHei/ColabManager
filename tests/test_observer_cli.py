"""Independent CLI readers sharing a temporary controller and no cloud accounts."""

import json
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from colabmanager import engine, remote, scheduler
from colabmanager.colab import Usage
from colabmanager.jobs import Run

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu.json"


@pytest.fixture(autouse=True)
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("codex", "gpuops"):
        command = tmp_path / name
        command.write_text('#!/bin/sh\necho "$0" >> "$HOME/invoked"\n')
        command.chmod(0o700)
    yield
    assert not (tmp_path / "invoked").exists()


def invoke(*args: str, code: int = 0) -> dict:
    result = subprocess.run(
        [sys.executable, "-m", "colabmanager", *args, "--json"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == code, (result.stdout, result.stderr)
    assert "private-" not in result.stdout
    return json.loads(result.stdout)


def interrupt_waiter(*args: str) -> None:
    # Interrupt only this process, once it has read the first snapshot and begun waiting.
    program = """
import signal
import time
from colabmanager.cli import main

time.sleep = lambda _: signal.raise_signal(signal.SIGINT)
raise SystemExit(main())
"""
    result = subprocess.run(
        [sys.executable, "-c", program, *args, "--json"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 130, (result.stdout, result.stderr)


def test_interrupt_leaves_other_waiters_monitor_and_training_alone() -> None:
    done = Run.prepare(EXAMPLE, "one", "done")
    done.exit_code = 0
    engine.released(done)
    live = Run.prepare(EXAMPLE, "two", "training", thread="private-thread", gpu="T4")
    live.phase, live.endpoint = "running", "private-endpoint"
    live.spec.args.append("private-argument")
    live.save()
    record = live.folder / "run.json"
    saved_at = record.stat().st_mtime_ns

    with engine.locked_run("training"), ThreadPoolExecutor(max_workers=2) as pool:
        args = ("wait", "done", "training", "--until", "action", "--timeout", "1s")
        readers = [pool.submit(invoke, *args, code=124) for _ in range(2)]
        interrupt_waiter(*args)
        for reader in readers:
            result = reader.result()
            assert result["pending_run_ids"] == ["training"]
            assert {row["id"]: row["status"] for row in result["jobs"]} == {
                "done": "succeeded",
                "training": "running",
            }
        assert Run.load("training") == live
        assert record.stat().st_mtime_ns == saved_at
        assert not (live.folder / scheduler.CANCEL).exists()
        assert not (live.folder / remote.STOP).exists()


def test_new_session_discovers_budget_pause_and_respects_requested_pause() -> None:
    for reason in ("budget", "requested"):
        run = Run.prepare(EXAMPLE, "one", reason, alternates=["two"], thread="private-thread")
        run.spec.args.append("private-argument")
        run.usage = Usage(currentBalance=2, consumptionRateHourly=4, assignmentsCount=1)
        run.pause_reason, run.exit_code, run.checkpoint_version = reason, 75, 2
        (run.artifacts / "checkpoint.json").write_text('{"step": 12}')
        engine.released(run)

    inbox = invoke("inbox")
    assert [item["id"] for item in inbox["jobs"]] == ["budget"]
    brief = invoke("job", "budget", "--brief")
    assert "run" not in brief
    wait = invoke("wait", "budget", "--until", "action", "--timeout", "1s")
    for row in (inbox["jobs"][0], brief, wait["jobs"][0]):
        assert row["id"] == "budget" and row["status"] == "paused"
        assert row["next_action"] == "plan" and row["actor"] == "agent"
    assert invoke("job", "requested", "--brief")["next_action"] not in {"plan", "resume"}
    assert Run.load("requested").phase == Run.load("budget").phase == "paused"
