"""Run the production scheduler with a virtual clock and no network traffic."""

import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from colab_cli.client import ColabRequestError

from colabmanager import agent, engine, scheduler, status
from colabmanager.colab import Colab, Usage, retry_after
from colabmanager.jobs import Run, reservations, runs
from colabmanager.local import Problem

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu.json"


def http(code: int, retry: str | None = None) -> ColabRequestError:
    response = requests.Response()
    response.status_code = code
    if retry:
        response.headers["Retry-After"] = retry
    return ColabRequestError("simulation", None, response)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [1000.0]

    def advance(seconds: float) -> None:
        now[0] += seconds
        if now[0] > 10000:
            pytest.fail("Queue failed to stop on deadline")

    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", advance)
    return now


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> Mock:
    client = Mock()
    client.usage.return_value = Usage(
        balance_cu=30, cu_per_hour=0, assignments=0, eligible_gpus=["G4", "A100"]
    )
    client.lookup.return_value = None
    client.instances.return_value = {}
    monkeypatch.setattr(engine, "Colab", lambda alias: client)
    monkeypatch.setattr(agent, "_send", Mock(return_value="queued"))
    return client


def test_fifo_preserves_owner_waits_locally_and_releases_next(api: Mock, clock: list) -> None:
    owner = Run.prepare(EXAMPLE, "one", "start")
    mid = Run.prepare(EXAMPLE, "one", "z", gpu="G4")
    clock[0] += 1
    end = Run.prepare(EXAMPLE, "one", "a", gpu="A100")
    Run.prepare(EXAMPLE, "other", "independent", gpu="G4")
    assert reservations(runs()) == {"one": "start", "other": "independent"}
    rows = status.queue("one")["jobs"]
    assert [r["id"] for r in rows] == ["start", "z", "a"]
    assert [r["position"] for r in rows] == [1, 2, 3]
    assert mid.phase == end.phase == "waiting_account"
    assert engine.cancel(mid.spec.id).phase == "cancelled"
    assert reservations(runs())["one"] == "start"
    owner.exit_code = 0
    engine.released(owner)
    assert reservations(runs())["one"] == "a"
    api.allocate.side_effect = Problem("allocation_refused", "stop")
    assert engine.watch(end.spec.id).phase == "blocked"
    api.allocate.assert_called_once()


def test_queued_timeout_does_not_access_google(api: Mock) -> None:
    Run.prepare(EXAMPLE, "one", "owner")
    Run.prepare(EXAMPLE, "one", "next", gpu="G4", wait=15, thread="demo")
    result = engine.watch("next")
    assert result.phase == "timed_out" and result.error == "wait_timeout"
    assert result.notification == "queued" and result.allocation.attempts == 0
    assert reservations(runs())["one"] == "owner"
    assert not api.mock_calls


def test_wait_and_retry_start_once_collect_and_release(api: Mock, clock: list) -> None:
    run = Run.prepare(EXAMPLE, "alpha", gpu="G4", wait=3600, thread="demo")
    vm = Mock(endpoint="ep", hardware="G4")
    vm.download.side_effect = lambda name, path: path.write_text(
        json.dumps(
            {"log": "done", "checkpoint_version": None, "exit_code": 0, "stop_requested": False}
        )
    )
    live = {}
    calls = []

    def assign(target: str, request: str) -> Mock:
        calls.append((clock[0], target, request))
        if len(calls) < 6:
            raise http(503)
        live["ep"] = vm
        return vm

    api.allocate.side_effect = assign
    api.instances.return_value = live
    api.release.side_effect = live.pop
    result = engine.watch(run.spec.id)
    assert [t for t, _, _ in calls] == [1000, 1120, 1420, 2020, 2920, 3820]
    assert {target for _, target, _ in calls} == {"G4"}
    assert len({request for _, _, request in calls}) == 1
    assert result.phase == "succeeded" and result.released
    assert result.allocation.attempts == 6 and result.allocation.notification == "queued"
    assert result.allocation.next_attempt_at is None
    api.release.assert_called_once_with("ep")
    vm.execute.assert_called_once()
    assert not status.queue(None)["jobs"]


def test_priority_list_skips_ineligible_gpu_tries_next_on_shortage(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="H100,G4,A100")
    api.allocate.side_effect = [
        Problem("capacity_unavailable", "busy"),
        Mock(hardware="A100", endpoint="ok"),
    ]
    done = engine.start(run, api)
    assert done
    done.result(timeout=2)
    assert [call.args[0] for call in api.allocate.call_args_list] == ["G4", "A100"]
    assert run.allocation.target == "A100" and run.spec.hardware == "H100"


def test_rate_limit_survives_restart_and_skips_fallback(api: Mock, clock: list) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4,A100", wait=600)
    api.allocate.side_effect = http(429, "420")
    engine.start(run, api)
    assert run.phase == "waiting_gpu"
    assert status.queue("one")["jobs"][0]["next_attempt_at"] == 1420
    clock[0] += 20
    scheduler.wait_for_turn(Run.load(run.spec.id))
    assert clock[0] == 1420
    assert api.allocate.call_count == 1
    assert retry_after(http(429, "Thu, 01 Jan 1970 00:25:00 GMT")) == 80
    assert retry_after(http(429, "unset")) == 0


@pytest.mark.parametrize("failure", [http(403), Problem("allocation_refused", "limit")])
def test_denial_does_not_try_other_hardware_or_accounts(api: Mock, failure: Exception) -> None:
    run = Run.prepare(EXAMPLE, "alpha", gpu="G4,A100", alternates=["beta"])
    api.allocate.side_effect = failure
    assert engine.watch(run.spec.id).phase == "blocked"
    api.allocate.assert_called_once()


def test_expired_budget_while_waiting_stops_allocations(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4")
    api.allocate.side_effect = http(503)
    engine.start(run, api)
    api.usage.return_value.balance_cu = 0
    assert engine.watch(run.spec.id).error == "reserve_reached"
    api.allocate.assert_called_once()


def test_repeated_server_failure_honors_deadline_and_notifies_once(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4", wait=300, thread="test")
    api.allocate.side_effect = http(503)
    result = engine.watch(run.spec.id)
    assert result.phase == "timed_out" and result.allocation.reason == "http_503"
    assert status.queue_info(result)["waited_seconds"] == 300
    assert result.allocation.attempts == 2
    assert engine.watch(run.spec.id).notification == "queued"
    agent._send.assert_called_once()


def test_external_session_waits_then_request_is_cancelled(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4")
    api.usage.return_value.assignments = 1
    engine.start(run, api)
    assert run.phase == "waiting_account"
    assert engine.cancel(run.spec.id).phase == "cancelled"
    api.allocate.assert_not_called()
    api.release.assert_not_called()


@pytest.mark.parametrize("cancel", [True, False])
def test_late_success_is_released_without_launch(api: Mock, clock: list, cancel: bool) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4", wait=60)
    vm = Mock(hardware="G4", endpoint="ours")

    def allocated_late(*args: object) -> Mock:
        if cancel:
            assert engine.cancel(run.spec.id).phase == "allocating"
        else:
            clock[0] += 61
        return vm

    api.allocate.side_effect = allocated_late
    api.instances.side_effect = [{"ours": vm}, {}]
    result = engine.watch(run.spec.id)
    assert result.phase == ("cancelled" if cancel else "timed_out")
    assert result.released
    api.release.assert_called_once_with("ours")
    vm.upload.assert_not_called()
    vm.execute.assert_not_called()


def test_uncertain_request_never_claims_other_vm(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4,A100")
    api.allocate.side_effect = requests.ReadTimeout()
    api.instances.return_value = {"unrelated": Mock()}
    result = engine.watch(run.spec.id)
    assert result.phase == "allocation_unknown"
    api.allocate.assert_called_once()
    api.release.assert_not_called()


def test_read_only_recovery_after_interrupted_request(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4")
    run.phase = "allocating"
    run.allocation.target = "G4"
    run.allocation.request_id = "original"
    run.save()
    api.lookup.return_value = Mock(endpoint="original-vm", hardware="G4")
    done = engine.start(Run.load(run.spec.id), api)
    assert done
    done.result(timeout=2)
    api.lookup.assert_called_once_with("G4", "original")
    api.allocate.assert_not_called()
    assert Run.load(run.spec.id).endpoint == "original-vm"
    with pytest.raises(Problem, match="queued or allocating"):
        engine.cancel(run.spec.id)


def test_client_finds_assignment_after_503_without_second_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = Mock()
    monkeypatch.setattr("colabmanager.colab.connect", lambda _: session)
    monkeypatch.setenv("COLAB_CLI_ASSIGN_RETRIES", "0")
    api = Colab("demo")
    run = Run.prepare(EXAMPLE, "demo", gpu="G4,A100")
    payloads = [
        (
            200,
            {
                "currentBalance": 10,
                "consumptionRateHourly": 0,
                "assignmentsCount": 0,
                "eligibleGpus": ["G4", "A100"],
            },
        ),
        (200, {"acc": "G4", "nbh": "demo", "token": "private", "variant": "GPU"}),
        (503, {}),
        (
            200,
            {
                "endpoint": "ours",
                "runtimeProxyInfo": {
                    "url": "https://example.org",
                    "token": "private",
                    "tokenExpiresInSeconds": 60,
                },
            },
        ),
    ]
    session.request.side_effect = [
        Mock(ok=code == 200, status_code=code, text=json.dumps(body), headers={})
        for code, body in payloads
    ]
    vm = scheduler.acquire(run, api)
    assert vm and vm.endpoint == "ours"
    assert [call.args[0] for call in session.request.call_args_list] == [
        "GET",
        "GET",
        "POST",
        "GET",
    ]
    assert len({c.args[1] for c in session.request.call_args_list[1:]}) == 1
    assert "private" not in run.model_dump_json()


def test_late_assignment_is_recognized_on_wakeup(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4")
    api.allocate.side_effect = requests.ReadTimeout()
    engine.start(run, api)
    assert run.phase == "waiting_gpu"
    api.usage.return_value.assignments = 1
    api.lookup.return_value = Mock(hardware="G4", endpoint="late")
    scheduler.wait_for_turn(run)
    done = engine.start(run, api)
    assert done
    done.result(timeout=2)
    assert run.endpoint == "late"
    api.allocate.assert_called_once()
    assert api.lookup.call_args_list[0] == api.lookup.call_args_list[1]


def test_hardware_mismatch_is_released_without_upload(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "one", gpu="G4")
    vm = Mock(hardware="T4", endpoint="wrong")
    api.allocate.return_value = vm
    api.instances.side_effect = [{"wrong": vm}, {}]
    result = engine.watch(run.spec.id)
    assert result.error == "hardware_mismatch" and result.released
    vm.upload.assert_not_called()
    api.release.assert_called_once_with("wrong")


def test_no_wait_or_ineligible_stops_promptly(api: Mock) -> None:
    api.allocate.side_effect = http(503)
    run = Run.prepare(EXAMPLE, "alpha", gpu="G4", wait=0)
    assert engine.watch(run.spec.id).phase == "blocked"
    second = Run.prepare(EXAMPLE, "alpha", "second", gpu="H100")
    assert engine.watch(second.spec.id).error == "hardware_ineligible"
    api.allocate.assert_called_once()


def test_account_errors_free_the_queue(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "alpha", gpu="G4")
    api.usage.side_effect = [http(503), Problem("reauth_required", "expired")]
    result = engine.watch(run.spec.id)
    assert result.error == "reauth_required" and result.phase == "blocked"
    assert status.queue_info(result)["waited_seconds"] == 120
    api.allocate.assert_not_called()
    assert reservations(runs()) == {}


def test_unconfirmed_assignment_stops_after_lookup_failure(api: Mock) -> None:
    run = Run.prepare(EXAMPLE, "alpha", gpu="G4,A100")
    api.allocate.side_effect = http(503)
    api.lookup.side_effect = requests.ReadTimeout()
    result = engine.watch(run.spec.id)
    assert result.phase == "allocation_unknown"
    api.allocate.assert_called_once()
    api.release.assert_not_called()
