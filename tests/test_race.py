"""Race real scheduler threads with deterministic Colab replies."""

import json
import time
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
import requests

from colabmanager import agent, engine, scheduler, status
from colabmanager.colab import Usage
from colabmanager.jobs import Run, reservations, runs
from colabmanager.local import Problem

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu.json"


@pytest.fixture
def accounts(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    clients = {}
    for alias in ("alpha", "beta", "gamma"):
        api = Mock()
        api.usage.return_value = Usage(
            balance_cu=20, cu_per_hour=0, assignments=0, eligible_gpus=["A100", "T4"]
        )
        api.vm = Mock(endpoint=f"vm-{alias}", hardware="T4")
        api.vm.download.side_effect = lambda name, path: path.write_text(
            json.dumps(
                {"log": "done", "checkpoint_version": None, "exit_code": 0, "stop_requested": False}
            )
        )
        api.instances.return_value = {api.vm.endpoint: api.vm}
        api.release.side_effect = api.instances.return_value.pop
        api.allocate.return_value = api.vm
        clients[alias] = api
    monkeypatch.setattr(engine, "Colab", clients.__getitem__)
    monkeypatch.setattr(agent, "_send", Mock(return_value="queued"))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    return clients


def prepare(**options) -> Run:
    return Run.prepare(EXAMPLE, "alpha", race=["beta", "gamma"], gpu="T4", **options)


@pytest.mark.parametrize("late", [True, False])
def test_three_requests_launch_once_and_drain_late_assignments(accounts: dict, late: bool) -> None:
    run = prepare(wait=0, thread="test")
    barrier, launched = Barrier(3, timeout=3), Event()

    def allocate(api: Mock) -> Mock:
        barrier.wait()  # No call can succeed until all three are in flight.
        if late and api is not accounts["beta"]:
            assert launched.wait(3)
        return api.vm

    for api in accounts.values():
        api.allocate.side_effect = lambda *_, client=api: allocate(client)
        api.vm.execute.side_effect = lambda _: launched.set()
    assert reservations(runs()) == dict.fromkeys(accounts, run.spec.id)
    result = engine.watch(run.spec.id)
    assert result.phase == "succeeded" and result.released
    if late:
        assert result.account == "beta"
    info = status.queue_info(result)
    assert info["winner"] == result.account and info["attempts"] == 3
    assert len({a.allocate.call_args.args[1] for a in accounts.values()}) == 3
    for alias, api in accounts.items():
        assert api.vm.execute.call_count == api.vm.upload.call_count == int(alias == result.account)
        api.release.assert_called_once_with(api.vm.endpoint)
        if alias != result.account:
            assert info["requests"][alias]["phase"] == "cancelled"
            assert info["requests"][alias]["released"]
    agent._send.assert_called_once()
    assert not reservations(runs())


def test_cancelling_in_flight_releases_all_without_execution(accounts: dict) -> None:
    run = prepare(wait=60)
    barrier = Barrier(3, action=lambda: engine.cancel(run.spec.id), timeout=3)
    for api in accounts.values():
        api.allocate.side_effect = lambda *_, client=api: (barrier.wait(), client.vm)[1]
    result = engine.watch(run.spec.id)
    assert result.phase == "cancelled" and not result.endpoint
    for api in accounts.values():
        api.vm.upload.assert_not_called()
        api.vm.execute.assert_not_called()
        api.release.assert_called_once_with(api.vm.endpoint)
    assert not reservations(runs())


def test_cancel_queued_race_without_network(accounts: dict) -> None:
    run = prepare()
    assert engine.cancel(run.spec.id).phase == "cancelled"
    assert not reservations(runs())
    assert all(not api.mock_calls for api in accounts.values())


def test_muting_job_covers_outstanding_account_requests(accounts: dict) -> None:
    run = prepare(thread="test")
    requests = list(run.queue_entries())
    agent.configure(run, "off")
    for entry in requests:
        agent.warn(entry, "release_pending")
    agent._send.assert_not_called()
    assert all(
        row["warning"] == "release_pending" for row in status.queue_info(run)["requests"].values()
    )


def test_busy_and_unfunded_accounts_are_not_used(accounts: dict) -> None:
    Run.prepare(EXAMPLE, "alpha", "existing")
    accounts["beta"].usage.return_value.balance_cu = 0
    run = prepare(wait=0)
    assert reservations(runs())["alpha"] == "existing"
    result = engine.watch(run.spec.id)
    assert result.account == "gamma" and result.phase == "succeeded"
    assert not accounts["alpha"].mock_calls
    accounts["beta"].allocate.assert_not_called()
    assert reservations(runs()) == {"alpha": "existing"}


def test_winner_cancels_fifo_and_backoff_without_waiting(accounts: dict) -> None:
    Run.prepare(EXAMPLE, "alpha", "existing")
    run = prepare(wait=60)
    beta, gamma = accounts["beta"], accounts["gamma"]
    waiting = Event()
    beta.allocate.side_effect = Problem("capacity_unavailable", "full")

    def choose(*_) -> Mock:
        assert waiting.wait(3)
        return gamma.vm

    gamma.allocate.side_effect = choose
    original = scheduler.wait_for_turn

    def observe(entry, stop=None) -> None:
        if entry.phase == "waiting_gpu":
            waiting.set()
        original(entry, stop)

    assert [row["id"] for row in status.queue("alpha")["jobs"]] == ["existing", run.spec.id]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scheduler, "wait_for_turn", observe)
        result = engine.watch(run.spec.id)
    assert result.phase == "succeeded" and result.account == "gamma"
    assert not accounts["alpha"].mock_calls
    beta.allocate.assert_called_once()
    assert reservations(runs()) == {"alpha": "existing"}


def test_no_success_stops_after_one_round(accounts: dict) -> None:
    run = prepare(wait=0)
    for api in accounts.values():
        api.allocate.side_effect = Problem("capacity_unavailable", "full")
    result = engine.watch(run.spec.id)
    assert result.phase == "blocked" and result.error == "capacity_unavailable"
    assert result.allocation.attempts == 3
    assert not reservations(runs())


def test_recovery_after_winner_only_reconciles_owned_requests(accounts: dict) -> None:
    run = prepare()
    for entry in run.queue_entries():
        entry.phase = "allocating"
        entry.allocation.target = "T4"
        entry.allocation.request_id = entry.account
        entry.save()
    run.phase, run.account, run.endpoint = "running", "beta", "vm-beta"
    run.save()
    alpha, gamma = accounts["alpha"], accounts["gamma"]
    alpha.lookup.return_value = alpha.vm
    gamma.lookup.return_value = None
    gamma.instances.return_value = {"external": Mock()}
    result = engine.watch(run.spec.id)
    assert result.phase == "succeeded"
    alpha.lookup.assert_called_once_with("T4", "alpha")
    alpha.release.assert_called_once_with("vm-alpha")
    gamma.release.assert_not_called()
    assert status.queue_info(result)["requests"]["gamma"]["phase"] == "allocation_unknown"
    for api in accounts.values():
        api.allocate.assert_not_called()
        api.vm.execute.assert_not_called()


def test_wrong_hardware_and_reconciled_timeout_cannot_double_launch(accounts: dict) -> None:
    run = prepare(wait=0)
    barrier = Barrier(3, timeout=3)
    alpha, beta, gamma = accounts.values()
    alpha.vm.hardware = "L4"
    alpha.allocate.side_effect = lambda *_: (barrier.wait(), alpha.vm)[1]
    beta.allocate.side_effect = lambda *_: (barrier.wait(), beta.vm)[1]
    launched = Event()
    beta.vm.execute.side_effect = lambda _: launched.set()

    def timeout(*_) -> None:
        barrier.wait()
        assert launched.wait(3)
        raise requests.ReadTimeout()

    gamma.allocate.side_effect = timeout
    gamma.lookup.return_value = gamma.vm
    result = engine.watch(run.spec.id)
    assert result.account == "beta" and result.phase == "succeeded"
    for api in (alpha, gamma):
        api.vm.execute.assert_not_called()
        api.release.assert_called_once_with(api.vm.endpoint)
    gamma.lookup.assert_called_once_with(*gamma.allocate.call_args.args)


def test_reattach_retries_unfinished_release_without_allocating(accounts: dict) -> None:
    run = prepare()
    first, second, third = run.queue_entries()
    first.phase, first.endpoint, first.failure = "releasing", "vm-alpha", "cancelled"
    first.save()
    third.phase = "cancelled"
    third.save()
    run.phase, run.account, run.endpoint = "succeeded", second.account, "vm-beta"
    run.released = True
    run.save()
    alpha = accounts["alpha"]
    alpha.instances.side_effect = [{"vm-alpha": alpha.vm}, {"vm-alpha": alpha.vm}, {}]
    alpha.release.side_effect = [requests.ReadTimeout(), None]
    assert reservations(runs()) == {"alpha": run.spec.id}
    result = engine.watch(run.spec.id)
    assert result.phase == "succeeded"
    assert alpha.release.call_count == 2
    assert not reservations(runs())
    assert not accounts["beta"].mock_calls and not accounts["gamma"].mock_calls
    alpha.allocate.assert_not_called()


def test_expired_race_has_one_timeout_notice(accounts: dict) -> None:
    run = prepare(wait=1, thread="test")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(time, "time", lambda: run.deadline + 1)
        result = engine.watch(run.spec.id)
    assert result.phase == "timed_out"
    assert not reservations(runs())
    agent._send.assert_called_once()
    assert all(not api.mock_calls for api in accounts.values())
