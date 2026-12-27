import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import agent, engine, handoff, remote
from colabmanager.colab import Usage
from colabmanager.jobs import Lab, Run
from colabmanager.local import Problem

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def budget(balance: float, rate: float = 0) -> Usage:
    return Usage(balance_cu=balance, cu_per_hour=rate, assignments=0, eligible_gpus=["T4"])


@pytest.fixture
def paused() -> Run:
    run = Run.prepare(
        EXAMPLES / "cpu.json", "alpha", alternates=["beta", "gamma"], thread="chat-fixture"
    )
    run.spec.lab = Lab(host="node", directory="/tmp/work")
    run.endpoint = "first"
    run.usage = budget(1.5, 4)
    run.checkpoint_version = 12
    run.exit_code = 75
    run.pause_reason = "budget"
    (run.folder / remote.STOP).touch()
    (run.folder / "tail.log").write_text("first session")
    (run.artifacts / "checkpoint.json").write_text('{"step":15}')
    engine.released(run)
    assert run.phase == "paused"
    return run


@pytest.fixture
def balances(monkeypatch: pytest.MonkeyPatch) -> dict[str, Usage]:
    available = {"beta": budget(15), "gamma": budget(40)}

    def client(alias: str) -> Mock:
        api = Mock()
        api.usage.return_value = available[alias]
        return api

    monkeypatch.setattr(handoff, "Colab", client)
    return available


def test_plan_only_offers_lab_after_all_budgets_low(paused: Run, balances: dict) -> None:
    options = handoff.plan(paused)
    assert options.minimum_balance_cu == 2
    assert options.recommended_account == "gamma" and not options.lab_host
    with pytest.raises(Problem, match="current plan"):
        handoff.prepare(paused, None)
    balances["gamma"] = budget(2)
    assert handoff.plan(paused).recommended_account == "beta"
    balances["beta"] = budget(0)
    assert handoff.plan(paused).lab_host == "node"
    assert handoff.prepare(paused, None).phase == "lab_pending"


def test_third_account_then_lab_same_experiment(paused: Run, balances: dict) -> None:
    created_at = paused.created_at
    for target in ("beta", "gamma"):
        assert handoff.plan(paused).lab_host is None
        paused = handoff.prepare(paused, target)
        assert not (paused.folder / remote.STOP).exists()
        assert paused.account == target and paused.phase == "queued"
        assert paused.endpoint is None and paused.checkpoint_version is None
        assert paused.exit_code is None and not paused.released
        assert Run.load(paused.spec.id).created_at == created_at
        paused.usage, paused.pause_reason = budget(1.2, 4), "budget"
        paused.exit_code, paused.checkpoint_version = 75, 15
        engine.released(paused)
    assert [s.account for s in paused.previous] == ["alpha", "beta"]
    assert handoff.plan(paused).candidates == []
    assert handoff.prepare(paused, None).phase == "lab_pending"


def test_busy_unknown_or_ineligible_is_not_low_budget(paused: Run, balances: dict) -> None:
    paused.spec.hardware = "T4"
    balances["beta"].assignments = 1
    balances["gamma"].eligible_gpus = []
    options = handoff.plan(paused)
    assert [item.reason for item in options.candidates] == ["busy", "hardware_ineligible"]
    assert options.lab_host is None and options.recommended_account is None
    balances["gamma"].eligible_gpus = None
    del balances["beta"]
    options = handoff.plan(paused)
    assert [item.reason for item in options.candidates] == [
        "operation_failed",
        "eligibility_unknown",
    ]
    assert options.lab_host is None and options.recommended_account is None


def test_depleted_source_only_allows_lab(paused: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    lookup = Mock()
    monkeypatch.setattr(handoff, "inspect", lookup)
    paused.usage = budget(0)
    plan = handoff.plan(paused)
    assert plan.lab_host == "node" and plan.recommended_account is None
    assert plan.candidates == []
    with pytest.raises(Problem, match="ready account"):
        handoff.prepare(paused, "beta")
    assert handoff.prepare(paused, None).phase == "lab_pending"
    lookup.assert_not_called()


def test_lab_only_after_depletion_and_confirmed_loss(paused: Run) -> None:
    paused.usage, paused.exit_code = budget(0), None
    engine.released(paused, lost=True)
    assert handoff.plan(paused).lab_host == "node"
    (paused.artifacts / "checkpoint.json").unlink()
    with pytest.raises(Problem, match="downloaded checkpoint"):
        handoff.prepare(paused, None)


def test_no_account_handoff_after_a_limit_or_lost_instance(paused: Run, balances: dict) -> None:
    paused.usage = budget(0)
    paused.pause_reason = "requested"
    balances["alpha"] = budget(0)
    assert handoff.plan(paused).recommended_account is None
    balances["alpha"] = budget(30)
    options = handoff.plan(paused)
    assert options.recommended_account == "alpha" and options.lab_host is None
    assert [row.account for row in options.candidates] == ["alpha"]
    paused.pause_reason, paused.spec.lab = "budget", None
    with pytest.raises(Problem, match="depleted"):
        handoff.plan(paused)
    paused.usage = budget(3)
    paused.pause_reason = "trainer"
    with pytest.raises(Problem, match="pause reason"):
        handoff.plan(paused)
    engine.released(paused, lost=True)
    with pytest.raises(Problem, match="released pause"):
        handoff.plan(paused)


def test_manual_pause_does_not_infer_lab_need(paused: Run, balances: dict) -> None:
    paused.pause_reason = "requested"
    balances["gamma"] = balances["beta"] = budget(0)
    assert handoff.plan(paused).lab_host is None


def test_refused_allocation_stops_with_saved_state(paused: Run, balances: dict) -> None:
    run = handoff.prepare(paused, "beta")
    api = Mock()
    api.usage.return_value = balances["beta"]
    api.allocate.side_effect = Problem("allocation_refused", "Rejected")
    engine.start(run, api)
    api.allocate.assert_called_once()
    assert run.phase == "blocked" and run.error == "allocation_refused"
    assert (run.artifacts / "checkpoint.json").is_file()
    with pytest.raises(Problem, match="released pause"):
        handoff.prepare(run, "gamma")


def test_invalid_or_stale_decisions_cannot_start_work(paused: Run, balances: dict) -> None:
    for alias in ["alpha", "other"]:
        with pytest.raises(Problem, match="ready account"):
            handoff.prepare(paused, alias)
    balances["gamma"] = budget(0)
    with pytest.raises(Problem, match="ready account"):
        handoff.prepare(paused, "gamma")
    handoff.prepare(paused, "beta")
    with pytest.raises(Problem, match="released pause"):
        handoff.prepare(Run.load(paused.spec.id), "gamma")


def test_plan_skips_locally_reserved_target(paused: Run, balances: dict) -> None:
    Run.prepare(EXAMPLES / "cpu.json", "gamma", "another")
    plan = handoff.plan(paused)
    assert plan.recommended_account == "beta"
    assert plan.candidates[1].reserved_by == "another"
    with pytest.raises(Problem, match="ready account"):
        handoff.prepare(paused, "gamma")
    assert Run.load(paused.spec.id).phase == "paused"


def test_lost_file_stops_handoff_before_lookup(paused: Run) -> None:
    (paused.artifacts / "checkpoint.json").unlink()
    with pytest.raises(Problem, match="downloaded checkpoint"):
        handoff.plan(paused)


def test_resume_stages_checkpoint_and_executes_real_trainer(
    paused: Run, balances: dict, tmp_path: Path
) -> None:
    resumed = handoff.prepare(paused, "beta")
    api, vm = Mock(), Mock()
    api.usage.return_value = balances["beta"]
    api.allocate.return_value = vm
    vm.endpoint, vm.hardware = "second", "CPU"
    work = tmp_path / "new-vm"
    work.mkdir()

    def copy(source: Path, name: str) -> None:
        (work / name).write_bytes(source.read_bytes())

    vm.upload.side_effect = copy
    vm.execute.side_effect = lambda code: exec(code.replace("'/content'", repr(str(work))), {})
    done = engine.start(resumed, api)
    assert done is not None
    done.result(timeout=10)
    receipt = json.loads((work / remote.RECEIPT).read_text())
    assert "Starting from step 15" in receipt["log"]
    assert receipt["exit_code"] == 0 and receipt["checkpoint_version"] is not None
    assert json.loads((work / "result.json").read_text()) == {"completed": 16}
    assert (resumed.folder / "session-alpha.log").read_text() == "first session"
    assert not (work / "codex-thread").exists()


def test_recheck_on_allocation_never_tries_another_account(paused: Run, balances: dict) -> None:
    run = handoff.prepare(paused, "beta")
    api = Mock()
    api.usage.return_value = budget(0)
    engine.start(run, api)
    api.allocate.assert_not_called()
    assert run.phase == "blocked"
    assert (run.artifacts / "checkpoint.json").is_file()


def test_unmodified_input_is_not_a_fresh_checkpoint(tmp_path: Path) -> None:
    (tmp_path / "saved").write_text("old")
    remote.supervise(str(tmp_path), ["-c", "raise SystemExit(75)"], "saved", None)
    receipt = json.loads((tmp_path / remote.RECEIPT).read_text())
    assert receipt["checkpoint_version"] is None


def test_notification_once_to_original_thread(paused: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    send = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(agent.subprocess, "run", send)
    monkeypatch.setenv("CODEX_THREAD_ID", "unrelated")
    for _ in range(2):
        assert engine.watch(paused.spec.id).notification == "queued"
    send.assert_called_once()
    args = send.call_args.args[0]
    assert args[:5] == ["codex", "queue", "--thread", "chat-fixture", "--message"]
    assert f"colabmgr plan {paused.spec.id}" in args[-1]
    assert "chat-fixture" not in paused.model_dump_json()


def test_notification_failure_does_not_block_resume(
    paused: Run, monkeypatch: pytest.MonkeyPatch, balances: dict
) -> None:
    monkeypatch.setattr(agent.subprocess, "run", Mock(side_effect=OSError()))
    run = engine.watch(paused.spec.id)
    assert run.notification == "failed" and run.phase == "paused"
    resumed = handoff.prepare(run, "beta")
    assert resumed.notification is None
    assert resumed.previous[0].notification == "failed"


def test_unknown_notification_is_not_resubmitted(
    paused: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = Mock(side_effect=subprocess.TimeoutExpired("codex", 30))
    monkeypatch.setattr(agent.subprocess, "run", send)
    assert engine.watch(paused.spec.id).notification == "unknown"
    assert engine.watch(paused.spec.id).notification == "unknown"
    send.assert_called_once()
