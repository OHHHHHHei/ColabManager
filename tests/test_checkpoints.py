"""Checkpoint policies exercised with local trainer receipts and no remote services."""

import json
import shutil
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from pydantic import ValidationError

from colabmanager import checkpoints, diagnostics, engine, gpuops, guard, handoff, observer, remote
from colabmanager.colab import Instance, Usage
from colabmanager.jobs import Experiment, Lab, Run
from colabmanager.local import Problem

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu.json"


def receipt(version: int, step: int | None = None, *, code: int | None = None) -> dict:
    log = ""
    if step is not None:
        sample = dict(phase="train", current=step, total=100, elapsed_seconds=step, timestamp=step)
        log = "GPUOPS_PROGRESS " + json.dumps(sample)
    return dict(log=log, checkpoint_version=version, exit_code=code, stop_requested=False)


@pytest.fixture
def run() -> Run:
    run = Run.prepare(EXAMPLE, "alpha")
    run.phase = "running"
    run.spec.outputs = []
    return run


@pytest.mark.parametrize("code", [0, 1, 75])
def test_first_step_timer_and_final_sync_survive_reattachment(run: Run, code: int) -> None:
    run.spec.checkpoint_interval_steps = 10
    run.spec.checkpoint_interval_seconds = 600
    vm = Mock()
    vm.download.side_effect = lambda name, path: path.write_bytes(b"snapshot")
    engine.collect(run, vm, receipt(1, 3))
    run = Run.load(run.spec.id)
    engine.collect(run, vm, receipt(2, 12))
    assert run.checkpoint_version == 1
    engine.collect(run, vm, receipt(3, 13))
    assert run.checkpoint_version == 3
    run.checkpoint_at = "2020-01-01T10:00:00+00:00"
    engine.collect(run, vm, receipt(4, 14))
    assert run.checkpoint_version == 4
    engine.collect(run, vm, receipt(5, 15, code=code))
    engine.collect(run, vm, receipt(5, 15, code=code))
    assert vm.download.call_count == 4 and run.checkpoint_version == 5


def test_skipped_version_is_activity_once_and_saving_bypasses_timer(run: Run) -> None:
    run.spec.checkpoint_interval_seconds = 600
    vm = Mock()
    vm.download.side_effect = lambda name, path: path.write_bytes(b"snapshot")
    engine.collect(run, vm, receipt(1))
    engine.collect(run, vm, receipt(2))
    run.last_activity = 10
    run.save()
    run = Run.load(run.spec.id)
    engine.collect(run, vm, receipt(2))
    assert run.last_activity == 10 and vm.download.call_count == 1
    run.phase = "saving"
    engine.collect(run, vm, receipt(2))
    assert run.checkpoint_version == 2


def test_partial_download_keeps_previous_file_and_measurements(run: Run) -> None:
    vm = Instance.__new__(Instance)
    vm._files = Mock()

    def download(name: str, destination: str) -> None:
        assert name == "content/checkpoint.json"
        Path(destination).write_bytes(b"stable" if vm._files.download.call_count == 1 else b"x")
        if vm._files.download.call_count > 1:
            raise TimeoutError

    vm._files.download.side_effect = download
    engine.collect(run, vm, receipt(1, 1))
    before = run.checkpoint_sync
    with pytest.raises(TimeoutError):
        engine.collect(run, vm, receipt(2, 2))
    assert run.checkpoint_sync == before and run.checkpoint_version == 1
    assert run.checkpoint_path and run.checkpoint_path.read_bytes() == b"stable"
    assert not list(run.artifacts.glob("*.part"))


def test_last_measured_speed_and_larger_pending_file_trigger_early_save(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.spec.save_minutes = 1
    run.spec.checkpoint_interval_steps = 10
    run.usage = Usage(currentBalance=6, consumptionRateHourly=60, assignmentsCount=1)
    vm = Mock()
    vm.download.side_effect = lambda name, path: path.write_bytes(b"x" * 120)
    monkeypatch.setattr(checkpoints, "time", Mock(monotonic=Mock(side_effect=[0, 120])))
    engine.collect(run, vm, receipt(1, 1))
    row = observer.brief(run)
    assert row["checkpoint_sync"] == {"bytes": 120, "seconds": 120, "bytes_per_second": 1}
    assert row["effective_save_minutes"] == pytest.approx(125 / 60)
    assert run.save_in_minutes == pytest.approx((300 - 125 - 120) / 60)
    engine.collect(run, vm, {**receipt(2, 2), "checkpoint_bytes": 600})
    assert vm.download.call_count == 1 and run.save_in_minutes == 0
    guard.check(run, vm)
    assert run.phase == "saving" and run.pause_reason == "budget"
    run.spec.save_minutes = 30
    assert run.budget_spec.save_minutes == 30


def test_mounted_checkpoint_is_the_only_copy_for_both_handoffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount = tmp_path / "training volume"
    mount.mkdir()
    manifest = tmp_path / "experiment.json"
    shutil.copy(EXAMPLE.parent / "counter.py", tmp_path)
    manifest.write_text(
        json.dumps({**json.loads(EXAMPLE.read_text()), "checkpoint_dir": str(mount)})
    )
    run = Run.prepare(manifest, "alpha", alternates=["beta"])
    run.spec.lab = Lab(host="node", directory="/tmp/lab")
    run.pause_reason = "budget"
    run.usage = Usage(currentBalance=2, consumptionRateHourly=4, assignmentsCount=1)
    vm = Mock()
    vm.download.side_effect = lambda name, path: path.write_text('{"step": 15}')
    engine.collect(run, vm, receipt(1, 15, code=75))
    engine.released(run)
    path = mount / run.spec.id / "checkpoint.json"
    assert run.checkpoint_ready and run.checkpoint_path == path
    assert not (run.artifacts / path.name).exists()
    job = gpuops.manifest(run)
    assert str(mount) not in json.dumps(job) and str(mount) not in engine.payload(run.spec)
    with monkeypatch.context() as patch:
        patch.setattr(gpuops, "_ssh_host", lambda host: host)
        copy = Mock()
        patch.setattr(gpuops.subprocess, "run", copy)
        gpuops.transfer(run, job)
        assert str(path) in copy.call_args.args[0]

    candidate = handoff.Candidate(account="beta", reason="ready")
    monkeypatch.setattr(handoff, "inspect", Mock(return_value=candidate))
    resumed = handoff.prepare(Run.load(run.spec.id), "beta")
    assert resumed.previous[0].checkpoint_sync == run.checkpoint_sync
    assert any("checkpoint_sync" in event for event in diagnostics.events(resumed))
    api = Mock()
    api.usage.return_value = Usage(currentBalance=20, consumptionRateHourly=0, assignmentsCount=0)
    api.allocate.return_value = vm
    vm.hardware, vm.endpoint = "CPU", "new"
    work = tmp_path / "vm"
    work.mkdir()
    vm.upload.side_effect = lambda source, name: shutil.copyfile(source, work / name)
    vm.download.side_effect = lambda name, target: shutil.copyfile(work / name, target)
    vm.execute.side_effect = lambda code: exec(code.replace("'/content'", repr(str(work))), {})
    done = engine.start(resumed, api)
    assert done is not None
    done.result(timeout=10)
    assert call(path, "checkpoint.json") in vm.upload.call_args_list
    final = json.loads((work / remote.RECEIPT).read_text())
    engine.collect(resumed, vm, final)
    assert final["checkpoint_bytes"] == path.stat().st_size
    assert observer.brief(resumed)["restored_step"] == 15
    assert json.loads(path.read_text()) == {"step": 16}
    assert not (resumed.artifacts / path.name).exists()


def test_bad_settings_and_missing_mount_are_rejected_before_submission(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Experiment(id="x", script="counter.py", checkpoint_interval_steps=1)
    for settings in ({"checkpoint_interval_seconds": 0}, {"checkpoint_dir": "relative"}):
        with pytest.raises(ValidationError):
            Experiment.model_validate({**json.loads(EXAMPLE.read_text()), **settings})
    manifest = tmp_path / "experiment.json"
    data = {**json.loads(EXAMPLE.read_text()), "checkpoint_dir": str(tmp_path / "absent")}
    manifest.write_text(json.dumps(data))
    with pytest.raises(Problem, match="Mount"):
        Run.prepare(manifest, "alpha")
    assert not (tmp_path / "absent").exists()


def test_intermediate_transfer_cannot_use_the_final_save_window(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    run.spec.save_minutes = 1
    run.usage = Usage(currentBalance=6, consumptionRateHourly=60, assignmentsCount=1)
    vm = Mock()
    vm.download.side_effect = lambda name, path: path.write_bytes(b"x" * 120)
    monkeypatch.setattr(checkpoints, "time", Mock(monotonic=Mock(side_effect=[0, 120, 180, 300])))
    engine.collect(run, vm, receipt(1, 1))
    # 180s of budget remain after the first transfer, with 125s needed to save.
    run.usage.balance_cu = 4
    engine.collect(run, vm, {**receipt(2, 2), "checkpoint_bytes": 120})
    assert run.save_in_minutes == pytest.approx(55 / 60)
    assert vm.download.call_count == 1 and run.checkpoint_version == 1
    engine.collect(run, vm, receipt(3, 3, code=75))
    assert vm.download.call_count == 2 and run.checkpoint_version == 3


def test_missing_output_cannot_remove_checkpoint_named_like_a_partial_download(run: Run) -> None:
    run.spec.checkpoint, run.spec.outputs = "state.part", ["state"]
    vm = Instance.__new__(Instance)
    vm._files = Mock()

    def download(name: str, destination: str) -> None:
        if name == "content/state":
            raise FileNotFoundError
        Path(destination).write_bytes(b"saved")

    vm._files.download.side_effect = download
    engine.collect(run, vm, receipt(2, 2, code=75))
    assert run.checkpoint_ready
    assert (run.artifacts / "state.part").read_bytes() == b"saved"
