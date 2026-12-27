"""Exercise dry-run selection with isolated records and read-only snapshots."""

from typing import Any
from unittest.mock import Mock

import pytest

from colabmanager import gpuops, routing, status
from colabmanager.colab import Usage
from colabmanager.jobs import Experiment, Lab, Run, SessionSummary, run_dir
from colabmanager.local import Problem


@pytest.fixture
def spec() -> Experiment:
    return Experiment(
        id="candidate", script="train.py", hardware="A100", fallback_gpus=["L4"], reserve_cu=2
    )


@pytest.fixture
def snapshots(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    monkeypatch.setattr(routing, "aliases", lambda: list(rows))
    monkeypatch.setattr(status, "snapshot", rows.__getitem__)
    monkeypatch.setattr(gpuops, "invoke", Mock(side_effect=AssertionError("unexpected lab call")))
    return rows


def idle(balance: float, *gpus: str) -> dict[str, Any]:
    usage = Usage(balance_cu=balance, cu_per_hour=0, assignments=0, eligible_gpus=list(gpus))
    return {"usage": usage.model_dump(), "instances": [], "errors": {}}


def session(model: str | None, rate: float, count: int = 1) -> SessionSummary:
    return SessionSummary(
        account="old",
        hardware=model,
        ended_at="2026-01-01",
        usage=Usage(balance_cu=4, cu_per_hour=rate, assignments=count),
        progress=None,
        reason="budget",
    )


def test_eligibility_reservations_and_partial_errors(spec: Experiment, snapshots: dict) -> None:
    owner = Run(spec=spec.model_copy(update={"id": "running"}), account="reserved")
    owner.save()
    snapshots["login"] = {"usage": None, "errors": {"auth": "reauth_required"}}
    snapshots["low"] = idle(2, "A100")
    snapshots["active"] = idle(60, "A100")
    snapshots["active"]["usage"]["assignments"] = 1
    snapshots["other"] = idle(70, "A100")
    snapshots["other"]["instances"] = [{"endpoint": "private-endpoint"}]
    snapshots["unknown"] = idle(80, "A100")
    snapshots["unknown"]["usage"]["eligible_gpus"] = None
    snapshots["ineligible"] = idle(90, "A100", "T4")
    snapshots["ineligible"]["usage"]["ineligible_gpus"] = ["A100"]
    snapshots["offline"] = idle(100, "A100") | {
        "instances": None,
        "errors": {"instances": "http_502"},
    }
    result = routing.route(spec, ["reserved", *snapshots])
    assert result["recommended_account"] is None and result["reason"] == "no_ready_account"
    rows = result["candidates"]
    assert rows[0]["reserved_by"] == "running"
    assert [row["reason"] for row in rows] == [
        "busy",
        "reauth_required",
        "reserve_reached",
        "busy",
        "busy",
        "eligibility_unknown",
        "hardware_ineligible",
        "http_502",
    ]
    assert "private-endpoint" not in str(result)
    assert not run_dir(spec.id).exists()


def test_historical_rates_and_preferred_fitting_fallback(spec: Experiment, snapshots: dict) -> None:
    prior = Run(
        spec=spec.model_copy(update={"id": "history"}),
        account="old",
        phase="succeeded",
        released=True,
        endpoint="previous",
        usage=session("L4", 6).usage,
        previous=[
            session("A100", 20),
            session("L4", 2),
            session("L4", 0),
            session("L4", 100, 2),
            session(None, 100),
        ],
    )
    prior.allocation.target = "L4"
    prior.save()
    spec.expected_minutes = 70
    spec.fallback_gpus.append("T4")
    snapshots["unknown"] = idle(500, "T4")
    snapshots["short"] = idle(15, "A100")
    snapshots["fit"] = idle(10, "A100", "L4")
    result = routing.route(spec)
    assert result["recommended_account"] == "fit" and result["recommended_hardware"] == "L4"
    assert result["reason"] == "fits_expected"
    unknown, short, fit = result["candidates"]
    assert unknown["estimate"]["cu_per_hour"] is None
    assert unknown["estimate"]["fits_expected"] is None
    assert short["reason"] == "insufficient_runtime"
    assert short["estimate"]["uncertainty"] == "single_sample"
    assert fit["skipped_targets"] == {"A100": "insufficient_runtime"}
    assert fit["estimate"] == {
        "samples": 2,
        "uncertainty": "historical",
        "cu_per_hour": 4,
        "expected_cu": pytest.approx(4 * 70 / 60),
        "observed_cu_per_hour_range": [2, 6],
        "minutes_to_reserve": 120,
        "save_in_minutes": 105,
        "fits_expected": True,
    }
    snapshots["empty"] = idle(3, "L4")
    result = routing.route(spec, ["short", "empty"])
    assert result["recommended_account"] is None
    assert result["candidates"][1]["reason"] == "low_budget"


def test_unknown_rates_use_hardware_order_balance_then_input_order(
    spec: Experiment, snapshots: dict
) -> None:
    snapshots.update(
        backup=idle(200, "L4"), small=idle(10, "A100"), b=idle(50, "A100"), a=idle(50, "A100")
    )
    result = routing.route(spec)
    assert result["recommended_account"] == "b"
    assert result["reason"] == "rate_unknown"
    assert result["candidates"][0]["estimate"]["save_in_minutes"] is None
    spec.max_minutes, spec.expected_minutes = 10, 15
    assert routing.route(spec)["recommended_account"] is None
    with pytest.raises(Problem, match="only once"):
        routing.route(spec, ["a", "a"])


def test_lab_checks_only_configured_worker(
    spec: Experiment, snapshots: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert routing.route(spec, with_lab=True)["lab"] == {"error": "lab_not_configured"}
    spec.checkpoint = "save.pt"
    spec.lab = Lab(host="node", directory="/work")
    row = {
        "server": {"id": "node", "ssh_host": "private"},
        "online": True,
        "worker": {"ready": False},
    }
    invoke = Mock(return_value={"servers": [row]})
    monkeypatch.setattr(gpuops, "invoke", invoke)
    result = routing.route(spec, with_lab=True)
    invoke.assert_called_once_with("status", "--server", "node")
    assert result["reason"] == "no_accounts"
    assert result["lab"] == {"host": "node", "online": True, "worker_ready": False}
    invoke.side_effect = Problem("gpuops_unavailable", "private")
    assert routing.route(spec, with_lab=True)["lab"] == {
        "host": "node",
        "error": "gpuops_unavailable",
    }
