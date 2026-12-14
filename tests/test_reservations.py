"""Exercise reservations across separate CLI processes sharing one controller."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import engine
from colabmanager.colab import Usage
from colabmanager.jobs import Run, reservations, runs
from colabmanager.local import Problem

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu.json"


def test_two_processes_one_account() -> None:
    program = """
import sys
from pathlib import Path
from colabmanager.jobs import Run
from colabmanager.local import Problem
sys.stdin.readline()
try:
    Run.prepare(Path(sys.argv[1]), "one", sys.argv[2])
except Problem as exc:
    print(exc.code)
else:
    print("reserved")
"""
    contenders = [
        subprocess.Popen(
            [sys.executable, "-c", program, str(EXAMPLE), name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for name in ("first", "second")
    ]
    for contender in contenders:
        assert contender.stdin
        contender.stdin.write("go\n")
        contender.stdin.flush()
    replies = [contender.communicate(timeout=20)[0].strip() for contender in contenders]
    assert sorted(replies) == ["account_busy", "reserved"]
    assert len(runs()) == 1


def test_claim_lasts_through_release_and_is_independent_across_accounts() -> None:
    first = Run.prepare(EXAMPLE, "one", "first")
    Run.prepare(EXAMPLE, "two", "other")
    first.phase = "releasing"
    first.save()
    with pytest.raises(Problem, match="first"):
        Run.prepare(EXAMPLE, "one", "second")
    first.exit_code = 0
    engine.released(first)
    Run.prepare(EXAMPLE, "one", "second")
    assert reservations(runs()) == {"one": "second", "two": "other"}


def test_existing_external_runtime_blocks_fresh_allocation() -> None:
    run = Run.prepare(EXAMPLE, "one")
    api = Mock()
    api.usage.return_value = Usage(balance_cu=50, cu_per_hour=0, assignments=1)
    engine.start(run, api)
    assert run.phase == "blocked" and run.error == "account_busy"
    api.allocate.assert_not_called()
    api.release.assert_not_called()
    assert reservations(runs()) == {}
