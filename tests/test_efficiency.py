"""Offline measurements across real run records, checkpoints and CLI selectors."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from colabmanager import cli, efficiency, guard, handoff, status
from colabmanager.colab import Usage
from colabmanager.jobs import Allocation, Experiment, Run
from colabmanager.local import Problem
from colabmanager.progress import PREFIX

LINEAR = Path(__file__).resolve().parents[1] / "examples" / "linear.json"
START = "2026-01-01T00:00:00+00:00"
END = "2026-01-01T00:10:00+00:00"


def invoke(*args: str) -> dict:
    parsed = cli.parser().parse_args([*args, "--json"])
    return parsed.handler(parsed)


def report(phase: str, step: int, elapsed: float) -> str:
    return PREFIX + json.dumps(
        dict(phase=phase, current=step, total=10000, elapsed_seconds=elapsed, timestamp=elapsed)
    )


def usage(rate: float, count: int = 1) -> Usage:
    return Usage(
        balance_cu=100, cu_per_hour=rate, assignments=count, eligible_gpus=["A100", "T4", "L4"]
    )


def measured(name: str, hardware: str, rate: float, seconds: float) -> Run:
    spec = Experiment.read(LINEAR, gpu=hardware)
    spec.id = name
    spec.batch_id = "study"
    run = Run(
        spec=spec,
        account="one",
        endpoint="private-endpoint",
        phase="succeeded",
        exit_code=0,
        released=True,
        allocation=Allocation(entered_at=100, finished_at=125, target=hardware),
        milestones={"staging": START, "running": START, "released": END},
    )
    run.save()
    api = Mock()
    api.usage.return_value = usage(rate)
    guard.sample_budget(run, api)
    log = "\n".join(
        [
            report("restore", 100, 0),
            report("fit", 100, 2),
            report("fit", 1100, seconds + 2),
            report("fit", 1100, seconds + 14),
            report("evaluate", 10, 5),
        ]
    )
    guard.observe(run, {"log": log})
    run.save()
    return run


def test_resume_counts_only_session_deltas_and_stops_at_last_observation() -> None:
    run = measured("resume", "T4", 2, 100)
    run.measurements.observe_usage(usage(4))
    run.pause_reason = "budget"
    resumed = handoff._resume_colab(run, "two")
    resumed.allocation = Allocation(entered_at=0, finished_at=10, target="T4")
    resumed.phase, resumed.released, resumed.endpoint = "lost", True, "private-new"
    resumed.milestones.update(staging=START, running=START, released=END)
    resumed.usage = usage(6)
    resumed.measurements.observe_usage(resumed.usage)
    resumed.measurements.sampled_at = datetime.fromisoformat(START).timestamp() + 120
    log = "\n".join([report("fit", 1100, 0), report("fit", 1600, 50)])
    guard.observe(resumed, {"log": log})
    resumed.save()
    result = invoke("cost", "--batch", "study", "--since", "7d")
    assert "private-" not in str(result)
    (job,) = result["jobs"]
    assert job["estimated_cu"] == pytest.approx(0.5 + 0.2)
    assert job["queue_seconds"] == 35 and job["training_seconds"] == 150
    assert job["interruption_rate"] == 0.5
    first, second = job["details"]
    assert first["cu_per_hour"] == 3 and first["rate_samples"] == 2
    assert first["training_seconds"] == 100 and first["observed_steps"] == 1000
    assert second["observed_steps"] == 500 and second["uncertainty"] == "last_observation"
    assert result["projects"][0]["estimated_cu"] == result["total"]["estimated_cu"]
    (group,) = invoke("benchmark", "resume")["groups"]
    assert group["seconds_per_1k_steps"] == 100
    assert group["cu_per_1k_steps"] == pytest.approx(4.5 * 100 / 3600)
    assert group["cu_per_1k_steps_samples"] == 2 and group["run_ids"] == ["resume"]


def test_active_cost_ends_at_sample_and_is_excluded_from_benchmark() -> None:
    run = measured("active", "L4", 6, 50)
    run.phase, run.released, run.exit_code = "running", False, None
    del run.milestones["released"]
    run.measurements.sampled_at = datetime.fromisoformat(START).timestamp() + 120
    run.save()
    (row,) = invoke("cost", "active", "active")["jobs"]
    assert row["estimated_cu"] == pytest.approx(0.2)
    assert row["finished_sessions"] == 0 and row["interruption_rate"] is None
    assert invoke("benchmark", "active")["groups"] == []


def test_shared_account_never_credits_aggregate_burn_to_training() -> None:
    run = measured("shared", "T4", 2, 60)
    run.measurements.observe_usage(usage(20, count=2))
    run.measurements.observe_usage(usage(2))
    run.save()
    (row,) = invoke("cost", "shared")["jobs"][0]["details"]
    assert row["uncertainty"] == "shared_account" and row["estimated_cu"] is None
    (group,) = invoke("benchmark", "--project", "linear")["groups"]
    assert group["cu_per_1k_steps"] is None and group["cu_per_1k_steps_samples"] == 0
    assert group["seconds_per_1k_steps"] == 60


def test_legacy_missing_intervals_and_mismatched_phases_stay_unknown() -> None:
    source = measured("old", "T4", 3, 180)
    data = source.model_dump(exclude={"allocation", "measurements", "milestones"})
    old = Run.model_validate(data)
    (row,) = efficiency.cost([old])["jobs"][0]["details"]
    assert row["training_seconds"] is None and row["queue_seconds"] is None
    assert row["estimated_cu"] is None and row["uncertainty"] == "duration_unknown"
    old.first_progress = source.measurements.first_training.model_dump()
    old.progress = source.measurements.last_training.model_dump()
    assert efficiency.benchmark([old])["groups"][0]["seconds_per_1k_steps"] == 180
    old.progress["elapsed_seconds"] = 0
    assert efficiency.cost([old])["total"]["training_seconds"] is None


@pytest.mark.parametrize("command", ["cost", "benchmark"])
def test_cli_reads_only_selected_records(command: str) -> None:
    chosen = measured("chosen", "T4", 2, 30)
    other = measured("other", "L4", 4, 40)
    other.spec.project = "different"
    other.save()
    record = chosen.folder / "run.json"
    updated = record.stat().st_mtime_ns
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "colabmanager",
            command,
            "--project",
            "linear",
            "--since",
            "7d",
            "--json",
        ],
        text=True,
    )
    assert json.loads(out)["ok"] and "chosen" in out and "other" not in out
    assert record.stat().st_mtime_ns == updated
    with pytest.raises(Problem, match="Choose run IDs"):
        invoke(command, "chosen", "--batch", "study")


def test_route_uses_comparable_history_only_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = {"usage": usage(0, count=0).model_dump(), "instances": [], "errors": {}}
    monkeypatch.setattr(status, "snapshot", lambda alias: snapshot)
    fast = measured("fast", "A100", 12, 50)
    cheap = measured("cheap", "T4", 3, 100)
    cheap.spec.seed, cheap.spec.args = 29, ["--seed=29"]
    cheap.save()
    unrelated = measured("different", "T4", 1, 1)
    unrelated.spec.args.append("private-dataset")
    unrelated.save()

    def route(gpus: str, *args: str) -> dict:
        return invoke("route", str(LINEAR), "--dry-run", "--accounts", "a", "--gpu", gpus, *args)

    assert route("A100,T4")["recommended_hardware"] == "A100"
    result = route("A100,T4", "--optimize", "cost")
    assert "private-" not in str(result)
    assert result["recommended_hardware"] == "T4"
    assert result["optimization"]["models"]["T4"]["samples"] == 1
    assert result["candidates"][0]["skipped_targets"] == {"A100": "benchmark_preference"}
    assert route("T4,A100", "--optimize", "time")["recommended_hardware"] == "A100"
    assert route("T4", "--optimize", "time")["recommended_hardware"] == "T4"
    fallback = route("L4,T4", "--optimize", "cost")
    assert fallback["recommended_hardware"] == "L4"
    assert fallback["optimization"]["reason"] == "incomplete_history"
    # A faster GPU cannot displace the required reserve and checkpoint window.
    snapshot["usage"]["balance_cu"] = 3
    constrained = route("A100,T4", "--optimize", "time")
    assert constrained["optimization"]["order"] == ["A100", "T4"]
    assert constrained["recommended_hardware"] == "T4"
    assert constrained["candidates"][0]["skipped_targets"] == {"A100": "low_budget"}
    fast.measurements.shared = True
    fast.save()
    assert route("A100,T4", "--optimize", "cost")["optimization"]["reason"] == "incomplete_history"
