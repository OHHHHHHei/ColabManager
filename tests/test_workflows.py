"""Exercise grouped and recovery commands with temporary local records."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import accounts, cli, engine, gpuops, observer, status
from colabmanager.colab import Usage
from colabmanager.jobs import Run
from colabmanager.local import Problem

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LINEAR = [str(EXAMPLES / name) for name in ("linear.json", "linear-29.json")]


def invoke(*args: str) -> dict:
    parsed = cli.parser().parse_args([*args, "--json"])
    return parsed.handler(parsed)


def register(*names: str) -> None:
    for name in names:
        profile = accounts.profile(name)
        profile.parent.mkdir(exist_ok=True)
        profile.touch()


def test_group_to_recap_with_existing_monitor_interface(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(engine, "spawn_monitor", calls.append)
    args = ("batch", "submit", "fit", *LINEAR, "--accounts", "one", "two")
    assert invoke(*args, "--dry-run")["dry_run"]
    assert not calls and not invoke("batch", "list")["batches"]
    register("one", "two")
    assert invoke(*args)["ok"]
    assert calls == ["linear-demo", "linear-seed-29"]
    assert len(invoke("batch", "show", "fit")["jobs"]) == 2
    assert len(invoke("history", "--batch", "fit")["jobs"]) == 2
    assert not invoke("inbox", "--batch", "fit")["jobs"]
    assert invoke("wait", "--batch", "fit", "--timeout", "0")["error"] == "wait_timeout"
    for index, name in enumerate(calls):
        run = Run.load(name)
        assert run.spec.outputs == ["result.json"]
        assert run.spec.args == ["--seed", str(run.spec.seed)]
        (run.artifacts / "result.json").write_text(json.dumps({"mse": 0.5 + index}))
        run.exit_code = 0
        engine.released(run)
    assert invoke("wait", "--batch", "fit")["all_terminal"]
    (group,) = invoke("batch", "list", "--project", "linear")["batches"]
    assert group["phases"] == {"succeeded": 2}
    result = invoke("recap", "--batch", "fit", "--metric", "mse")
    assert result["groups"][0]["mean"] == 1 and result["groups"][0]["seeds"] == [7, 29]
    with pytest.raises(Problem, match="fresh experiment ID"):
        invoke(*args)
    assert len(calls) == 2


def test_invalid_group_starts_nothing_and_single_account_uses_fifo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register("one")
    spawn = Mock()
    monkeypatch.setattr(engine, "spawn_monitor", spawn)
    start = ("batch", "submit", "fit")
    with pytest.raises(Problem, match="Register"):
        invoke(*start, *LINEAR, "--accounts", "one", "unknown")
    with pytest.raises(Problem, match="--wait"):
        invoke(*start, *LINEAR, "--accounts", "one")
    assert not invoke("history")["jobs"]
    spawn.assert_not_called()
    result = invoke(*start, *LINEAR, "--accounts", "one", "--wait", "5m")
    assert [r["phase"] for r in result["jobs"]] == ["queued", "waiting_account"]
    assert not invoke("batch", "list", "--project", "other")["batches"]


def test_partial_batch_reports_accepted_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    register("one")
    spawn = Mock(side_effect=[None, FileNotFoundError()])
    monkeypatch.setattr(engine, "spawn_monitor", spawn)
    result = invoke(
        "batch",
        "submit",
        "fit",
        *LINEAR,
        str(EXAMPLES / "cpu.json"),
        "--accounts",
        "one",
        "--wait",
        "5m",
    )
    assert result["failed_id"] == "linear-seed-29"
    assert result["not_started"] == ["counter-demo"]
    assert result["jobs"][0]["phase"] == "queued" and spawn.call_count == 2


def test_diagnosis_and_explicit_recovery_preserve_session_milestones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Run.prepare(EXAMPLES / "cpu.json", "one", batch_id="trial")
    run.phase, run.endpoint = "running", "private-endpoint"
    run.usage = Usage(balance_cu=20, cu_per_hour=1, assignments=1)
    run.checkpoint_at, run.checkpoint_version = run.updated_at, 1
    run.checkpoint_progress = {"current": 14}
    (run.artifacts / "checkpoint.json").write_text('{"step":14}')
    for _ in range(4):
        run.save()
    engine.released(run, lost=True)
    spawn = Mock()
    monkeypatch.setattr(engine, "spawn_monitor", spawn)
    monkeypatch.setattr(
        status,
        "snapshot",
        lambda alias: {
            "account": alias,
            "errors": {},
            "instances": [],
            "usage": Usage(balance_cu=20, cu_per_hour=0, assignments=0).model_dump(),
        },
    )
    active = invoke("doctor", "--batch", "trial")
    assert active["attention"] == [run.spec.id]
    assert active["jobs"][0]["category"] == "runtime"
    assert invoke("inbox")["jobs"][0]["next_action"] == "recover"
    preview = invoke("recover", run.spec.id)
    assert preview["can_recover"] and preview["dry_run"]
    assert Run.load(run.spec.id) == run
    spawn.assert_not_called()
    assert invoke("recover", run.spec.id, "--apply")["phase"] == "queued"
    spawn.assert_called_once_with(run.spec.id)
    events = invoke("events", run.spec.id)["events"]
    assert sum(e["event"] == "running" for e in events) == 1
    assert events[-1]["session"] == 2 and events[-1]["event"] == "queued"
    assert "private-endpoint" not in str(events)
    assert invoke("job", run.spec.id, "--brief")["source_checkpoint_progress"] == {"current": 14}
    with pytest.raises(Problem, match="Cannot recover"):
        invoke("recover", run.spec.id, "--apply")
    spawn.assert_called_once()


def test_missing_monitor_reattaches_without_resubmitting(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Run.prepare(EXAMPLES / "cpu.json", "one")
    monkeypatch.setattr(observer, "STARTUP_GRACE", 0)
    spawn = Mock()
    monkeypatch.setattr(engine, "spawn_monitor", spawn)
    assert invoke("recover", run.spec.id)["next_action"] == "watch"
    invoke("recover", run.spec.id, "--apply")
    spawn.assert_called_once_with(run.spec.id)
    assert Run.load(run.spec.id) == run


def test_doctor_live_distinguishes_unknown_from_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Run.prepare(EXAMPLES / "cpu.json", "one")
    run.phase, run.endpoint = "running", "sensitive-endpoint"
    run.save()
    snapshot = {"account": "one", "errors": {"instances": "network_error"}, "instances": None}
    monkeypatch.setattr(status, "snapshot", lambda alias: snapshot)
    monkeypatch.setattr(
        gpuops,
        "invoke",
        Mock(
            return_value={
                "servers": [
                    {
                        "server": {"id": "node", "ssh_host": "private-host"},
                        "online": True,
                        "data": {"telemetry_ok": True},
                    }
                ]
            }
        ),
    )
    report = invoke("doctor", run.spec.id, "--live", "--with-lab")
    assert report["accounts"][0]["missing_run_ids"] is None
    assert report["lab"][0]["telemetry_ok"]
    assert "private-host" not in str(report) and "sensitive-endpoint" not in str(report)
    snapshot.update(instances=[], errors={})
    seen = invoke("doctor", run.spec.id, "--live")
    assert seen["accounts"][0]["missing_run_ids"] == [run.spec.id]
    assert Run.load(run.spec.id) == run


def test_route_and_batch_distinguish_old_requests_from_new_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = Run.prepare(EXAMPLES / "cpu.json", "one", "old")
    old.phase = "allocation_unknown"
    old.save()
    monkeypatch.setattr(
        status,
        "snapshot",
        lambda alias: {
            "account": alias,
            "errors": {},
            "instances": [],
            "usage": Usage(balance_cu=9, cu_per_hour=0, assignments=0).model_dump(),
        },
    )
    plan = invoke("route", LINEAR[0], "--accounts", "one", "--dry-run")
    assert plan["candidates"][0]["uncertain_run_ids"] == ["old"]
    preview = invoke("batch", "submit", "seeds", LINEAR[0], "--accounts", "one", "--dry-run")
    (row,) = preview["jobs"]
    assert not row["registered"] and row["uncertain_run_ids"] == ["old"]
    assert len(invoke("history")["jobs"]) == 1


@pytest.mark.parametrize("name", ["doctor", "wait", "recap", "inbox", "history"])
def test_unknown_group_never_reports_success(name: str) -> None:
    with pytest.raises(Problem, match="No runs"):
        invoke(name, "--batch", "typo")


def test_keep_awake_is_limited_to_opted_in_mac_monitor(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Run.prepare(EXAMPLES / "cpu.json", "one")
    run.exit_code = 0
    engine.released(run)
    launch = Mock()
    monkeypatch.setattr(engine.subprocess, "Popen", launch)
    monkeypatch.setattr(engine.sys, "platform", "darwin")
    engine.watch(run.spec.id)
    launch.assert_not_called()
    run.spec.keep_awake = True
    run.save()
    engine.watch(run.spec.id)
    launch.assert_called_once_with(["/usr/bin/caffeinate", "-i", "-w", str(engine.os.getpid())])
