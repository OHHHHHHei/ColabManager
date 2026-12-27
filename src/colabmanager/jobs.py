"""Experiment inputs and durable controller records."""

import fcntl
import shutil
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .colab import Usage
from .local import Problem, identifier, root, timestamp, write_json
from .measurements import Measurements

Filename = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$")]
GPU = Literal["T4", "L4", "A100", "G4", "H100"]


class Lab(BaseModel):
    """A prepared GPUOps host and a parent directory for per-run workspaces."""

    model_config = ConfigDict(extra="forbid")
    host: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    directory: str = Field(pattern=r"^/[a-zA-Z0-9_/.-]+$")
    python: str = "python3"
    resume_flag: str = "--resume"
    memory_mib: int = Field(default=0, ge=0)
    gpu_count: int = Field(default=1, ge=1)
    exclusive: bool = True

    @model_validator(mode="after")
    def shared_memory(self) -> Self:
        if not self.exclusive and self.memory_mib == 0:
            raise ValueError("Shared GPUOps jobs require a positive memory_mib per GPU")
        return self

    @field_validator("host")
    @classmethod
    def explicit_target(cls, value: str) -> str:
        if value == "auto":
            raise ValueError("A checkpoint needs a named destination")
        return value


class Experiment(BaseModel):
    """Paths are flat file names beside the manifest. Uploads are explicit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    project: str = Field(default="colabmanager", min_length=1, max_length=96)
    batch_id: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    purpose: str | None = Field(default=None, min_length=1, max_length=256)
    variant: str | None = Field(default=None, min_length=1, max_length=96)
    seed: int | None = Field(default=None, strict=True)
    result_path: Filename | None = None
    expected_minutes: float | None = Field(default=None, gt=0)
    keep_awake: bool = False
    script: Filename
    hardware: Literal["CPU", GPU] = "CPU"
    fallback_gpus: list[GPU] = []
    wait_seconds: int | None = Field(default=None, ge=0)
    args: list[str] = []
    inputs: list[Filename] = []
    outputs: list[Filename] = []
    checkpoint: Filename | None = None
    checkpoint_dir: str | None = None
    checkpoint_interval_seconds: int | None = Field(default=None, gt=0, strict=True)
    checkpoint_interval_steps: int | None = Field(default=None, gt=0, strict=True)
    resume_flag: str | None = "--resume"
    lab: Lab | None = None
    reserve_cu: float = Field(default=0, ge=0)
    save_minutes: float = Field(default=15, ge=0)
    max_minutes: float | None = Field(default=None, gt=0)
    stall_minutes: float | None = Field(default=30, gt=0)
    grace_minutes: float = Field(default=5, gt=0)
    poll_seconds: int = Field(default=60, ge=5)

    @property
    def targets(self) -> list[str]:
        return [self.hardware, *self.fallback_gpus]

    @property
    def wait_limit(self) -> int:
        if self.wait_seconds is not None:
            return self.wait_seconds
        return 0 if self.hardware == "CPU" else 6 * 3600

    def eligible_targets(self, usage: Usage) -> list[str]:
        if self.hardware == "CPU":
            return self.targets
        return [
            gpu
            for gpu in self.targets
            if gpu in (usage.eligible_gpus or []) and gpu not in (usage.ineligible_gpus or [])
        ]

    def availability(self, usage: Usage, previous_rate: float | None = None) -> str:
        """Budget a save window at the previous rate when resuming a checkpoint."""
        if usage.balance_cu <= self.minimum_balance(previous_rate or 0):
            return "low_budget" if previous_rate is not None else "reserve_reached"
        if usage.assignments:
            return "busy"
        if not self.eligible_targets(usage):
            return "eligibility_unknown" if usage.eligible_gpus is None else "hardware_ineligible"
        return "ready"

    @property
    def uploads(self) -> list[str]:
        return [self.script, *self.inputs]

    @model_validator(mode="after")
    def gpu_choices(self) -> Self:
        if self.hardware == "CPU" and self.fallback_gpus:
            raise ValueError("GPU alternatives require a primary GPU")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("List each GPU only once")
        return self

    @model_validator(mode="after")
    def distinct_files(self) -> Self:
        if self.lab and not self.checkpoint:
            raise ValueError("A lab destination requires a checkpoint")
        if self.checkpoint_dir is not None and not Path(self.checkpoint_dir).is_absolute():
            raise ValueError("Use an absolute controller path for checkpoint_dir")
        settings = (
            self.checkpoint_dir,
            self.checkpoint_interval_seconds,
            self.checkpoint_interval_steps,
        )
        if not self.checkpoint and any(settings):
            raise ValueError("Checkpoint settings require a checkpoint file name")
        if self.result_path and self.result_path not in self.outputs:
            self.outputs.append(self.result_path)
        names = self.uploads + self.outputs + ([self.checkpoint] if self.checkpoint else [])
        if any(name.startswith("colabmgr-") for name in names):
            raise ValueError("File names starting with colabmgr- are reserved for the supervisor")
        if len(set(names)) != len(names):
            raise ValueError("Script, inputs, outputs and checkpoint must be distinct files")
        return self

    def save_in(self, usage: Usage) -> float | None:
        if usage.balance_cu <= self.reserve_cu:
            return 0.0
        remaining = usage.minutes(self.reserve_cu)
        return None if remaining is None else max(0.0, remaining - self.save_minutes)

    def minimum_balance(self, rate: float) -> float:
        """A new session needs more than the reserve and one save window."""
        return self.reserve_cu + rate * self.save_minutes / 60

    @classmethod
    def read(cls, manifest: Path, gpu: str | None = None, wait: int | None = None) -> Self:
        try:
            spec = cls.model_validate_json(manifest.read_text())
            if gpu is not None:
                first, *others = (item.strip().upper() for item in gpu.split(","))
                if first == "CPU":
                    raise Problem("invalid_gpu", "Use --gpu with one or more GPU models.")
                spec = cls.model_validate(
                    {**spec.model_dump(), "hardware": first, "fallback_gpus": others}
                )
            if wait is not None:
                spec.wait_seconds = wait
        except ValidationError as exc:
            issue = exc.errors(include_input=False)[0]
            field = ".".join(str(item) for item in issue["loc"]) or "manifest"
            raise Problem("invalid_manifest", f"{field} — {issue['msg']}") from exc
        if spec.checkpoint_dir and not Path(spec.checkpoint_dir).is_dir():
            raise Problem("checkpoint_dir_unavailable", "Mount checkpoint_dir on the controller.")
        for name in spec.uploads:
            if not (manifest.parent / name).is_file():
                raise Problem("missing_input", f"Missing input {name}.")
        return spec


def run_dir(run_id: str) -> Path:
    return root() / "runs" / identifier(run_id)


Phase = Literal[
    "queued",
    "waiting_account",
    "waiting_gpu",
    "allocating",
    "staging",
    "running",
    "saving",
    "syncing",
    "releasing",
    "lab_pending",
    "lab_unknown",
    "lab_submitted",
    "succeeded",
    "failed",
    "paused",
    "lost",
    "blocked",
    "cancelled",
    "timed_out",
    "allocation_unknown",
]
WAITING = {"queued", "waiting_account", "waiting_gpu"}
TERMINAL = {
    "succeeded",
    "failed",
    "lost",
    "paused",
    "lab_submitted",
    "blocked",
    "cancelled",
    "timed_out",
    "allocation_unknown",
}


Notification = Literal["pending", "queued", "failed", "unknown"]


class Allocation(BaseModel):
    """One local queue entry per Colab session, including recovery of an in-flight request."""

    entered_at: float = Field(default_factory=lambda: time.time())
    finished_at: float | None = None
    attempts: int = 0
    rounds: int = 0
    target: str | None = None
    request_id: str | None = None
    reason: str | None = None
    next_attempt_at: float | None = None
    notification: Notification | None = None


class CheckpointSync(BaseModel):
    """Last successful transfer as measured on the controller."""

    bytes: int
    seconds: float
    bytes_per_second: float | None


class SessionSummary(BaseModel):
    """Evidence from a released Colab session under the same experiment ID."""

    account: str
    hardware: str | None = None
    waited_seconds: float | None = None
    milestones: dict[str, str] = {}
    measurements: Measurements = Field(default_factory=Measurements)
    checkpoint_at: str | None = None
    checkpoint_sync: CheckpointSync | None = None
    checkpoint_progress: dict[str, object] | None = None
    first_progress: dict[str, object] | None = None
    ended_at: str
    usage: Usage
    progress: dict[str, object] | None
    reason: str
    notification: Notification | None = None


class Run(BaseModel):
    """Persist an endpoint, never the session object containing its proxy token."""

    spec: Experiment
    account: str
    race_accounts: list[str] = []
    alternates: list[str] = []
    previous: list[SessionSummary] = []
    pause_reason: Literal["budget", "requested", "trainer", "stalled", "timer"] | None = None
    notification: Notification | None = None
    warning: str | None = None
    warning_notification: Notification | None = None
    last_activity: float | None = None
    stop_requested_at: float | None = None
    sync_attempts: int = 0
    failure: str | None = None
    phase: Phase = "queued"
    allocation: Allocation = Field(default_factory=Allocation)
    endpoint: str | None = None
    created_at: str = Field(default_factory=timestamp)
    updated_at: str = Field(default_factory=timestamp)
    milestones: dict[str, str] = {}
    measurements: Measurements = Field(default_factory=Measurements)
    released: bool = False
    exit_code: int | None = None
    checkpoint_version: int | None = None
    observed_checkpoint_version: int | None = None
    observed_checkpoint_bytes: int | None = None
    checkpoint_at: str | None = None
    checkpoint_sync: CheckpointSync | None = None
    checkpoint_progress: dict[str, object] | None = None
    first_progress: dict[str, object] | None = None
    recovery_attempts: int = 0
    progress: dict[str, object] | None = None
    usage: Usage | None = None
    save_in_minutes: float | None = None
    error: str | None = None
    lab_run_id: str | None = None

    @property
    def waited_seconds(self) -> float | None:
        """Legacy records have no observed queue interval."""
        entry = self.allocation
        if entry.finished_at is not None:
            return max(0.0, entry.finished_at - entry.entered_at)
        if "allocation" in self.model_fields_set and self.phase in WAITING | {"allocating"}:
            return max(0.0, time.time() - entry.entered_at)
        return None

    @property
    def deadline(self) -> float | None:
        limit = self.spec.wait_limit
        return self.allocation.entered_at + limit if limit else None

    @property
    def folder(self) -> Path:
        return run_dir(self.spec.id)

    @property
    def artifacts(self) -> Path:
        return self.folder / "artifacts"

    @property
    def checkpoint_path(self) -> Path | None:
        if not self.spec.checkpoint:
            return None
        directory = self.spec.checkpoint_dir
        folder = Path(directory) / self.spec.id if directory else self.artifacts
        return folder / self.spec.checkpoint

    @property
    def checkpoint_ready(self) -> bool:
        path = self.checkpoint_path
        return self.checkpoint_version is not None and path is not None and path.is_file()

    @property
    def estimated_transfer_seconds(self) -> float | None:
        """Use the latest observed file size and the last completed transfer."""
        sync = self.checkpoint_sync
        if not sync and self.previous:
            sync = self.previous[-1].checkpoint_sync
        if not sync or not sync.bytes_per_second:
            return None
        size = self.observed_checkpoint_bytes or sync.bytes
        return size / sync.bytes_per_second

    @property
    def budget_spec(self) -> Experiment:
        """Reserve a transfer and one poll without lowering the trainer's save window."""
        transfer = self.estimated_transfer_seconds
        if transfer is None:
            return self.spec
        minutes = (transfer + self.spec.poll_seconds) / 60
        if minutes <= self.spec.save_minutes:
            return self.spec
        return self.spec.model_copy(update={"save_minutes": minutes})

    def save(self) -> None:
        self.updated_at = timestamp()
        # One entry per stage, even through repeated allocation backoff and polling.
        if self.checkpoint_at:
            self.milestones["checkpoint"] = self.checkpoint_at
        if self.released:
            self.milestones.setdefault("released", self.updated_at)
        self.milestones.setdefault(self.phase, self.updated_at)
        write_json(self.folder / "run.json", self.model_dump())

    def queue_entries(self) -> Iterator["Run"]:
        """After selection, the main record owns the winning account."""
        if not self.race_accounts:
            yield self
        for alias in self.race_accounts:
            if self.endpoint and self.account == alias:
                yield self
            else:
                yield Contender.read(self, alias)

    @classmethod
    def load(cls, run_id: str) -> Self:
        path = run_dir(run_id) / "run.json"
        if not path.exists():
            raise Problem("unknown_run", f"No local record for {run_id}.")
        return cls.model_validate_json(path.read_text())

    @classmethod
    def prepare(
        cls,
        manifest: Path,
        alias: str,
        run_id: str | None = None,
        *,
        race: list[str] | None = None,
        alternates: list[str] | None = None,
        thread: str | None = None,
        batch_id: str | None = None,
        gpu: str | None = None,
        wait: int | None = None,
    ) -> Self:
        spec = Experiment.read(manifest, gpu, wait)
        if batch_id is not None:
            if spec.batch_id and spec.batch_id != batch_id:
                raise Problem("batch_mismatch", f"{spec.id} already names another batch.")
            spec.batch_id = identifier(batch_id)
        if run_id is not None:
            spec.id = identifier(run_id)
        choices = [identifier(name) for name in (alternates or [])]
        if choices and not spec.checkpoint:
            raise Problem("checkpoint_required", "Account handoff requires a checkpoint.")
        entrants = [identifier(name) for name in [alias, *(race or [])]]
        if len(set(entrants)) != len(entrants) or len(set(choices)) != len(choices):
            raise Problem("duplicate_account", "List each account only once.")
        if not race and alias in choices:
            raise Problem("duplicate_account", "List each account only once.")
        with ExitStack() as locks:
            # Publish all queue entries together, using the same locks as single submissions.
            busy = {
                name
                for name in sorted(entrants)
                if locks.enter_context(reserve_account(name, enqueue=bool(race or spec.wait_limit)))
            }
            run = cls(
                spec=spec, account=alias, alternates=choices, race_accounts=entrants if race else []
            )
            if busy and not race:
                run.phase = "waiting_account"
                run.allocation.reason = "account_busy"
            try:
                run.folder.mkdir(parents=True)
            except FileExistsError as exc:
                raise Problem(
                    "run_exists", f"Inspect the existing run with colabmgr job {spec.id}."
                ) from exc
            if spec.checkpoint_dir:
                try:
                    (Path(spec.checkpoint_dir) / spec.id).mkdir(mode=0o700)
                except OSError as exc:
                    run.folder.rmdir()
                    raise Problem(
                        "checkpoint_dir_unavailable",
                        "Cannot create a new run directory in checkpoint_dir. Check the mount "
                        "and choose an unused experiment ID.",
                    ) from exc
            run.artifacts.mkdir()
            if thread:
                # Keep the chat address out of the job JSON and remote input bundle.
                (run.folder / "codex-thread").write_text(thread)
            files = run.folder / "inputs"
            files.mkdir()
            for name in spec.uploads:
                shutil.copyfile(manifest.parent / name, files / name)
            for name in run.race_accounts:
                contender = Contender(
                    spec=spec, account=name, allocation=run.allocation.model_copy()
                )
                if name in busy:
                    contender.allocation.reason = "account_busy"
                    if spec.wait_limit:
                        contender.phase = "waiting_account"
                    else:
                        contender.phase, contender.error = "blocked", "account_busy"
                contender.save()
            run.save()
        return run


class Contender(Run):
    """An account's private queue entry. Only the parent run can launch the trainer."""

    def save(self) -> None:
        self.updated_at = timestamp()
        write_json(self.folder / "requests" / f"{self.account}.json", self.model_dump())

    @classmethod
    def read(cls, run: Run, alias: str) -> Self:
        path = run.folder / "requests" / f"{identifier(alias)}.json"
        return cls.model_validate_json(path.read_text())


def runs() -> list[Run]:
    return [Run.load(p.parent.name) for p in sorted((root() / "runs").glob("*/run.json"))]


def uncertain_requests(records: list[Run]) -> dict[str, list[str]]:
    """Historical ownership gaps are distinct from current account occupancy."""
    result: dict[str, list[str]] = {}
    for run in records:
        for entry in run.queue_entries():
            if entry.phase == "allocation_unknown":
                result.setdefault(entry.account, []).append(run.spec.id)
    return result


def active_queue(records: list[Run]) -> list[Run]:
    """Keep the current owner first and order followers by their own session's arrival."""
    active = [
        entry
        for run in records
        for entry in run.queue_entries()
        if not entry.released and entry.phase not in TERMINAL
    ]
    return sorted(
        active,
        key=lambda r: (r.account, r.phase == "waiting_account", r.allocation.entered_at, r.spec.id),
    )


def reservations(records: list[Run]) -> dict[str, str]:
    owners: dict[str, str] = {}
    for run in active_queue(records):
        owners.setdefault(run.account, run.spec.id)
    return owners


@contextmanager
def reserve_account(alias: str, *, enqueue: bool = False) -> Iterator[str | None]:
    """Serialize checking and publishing the queued record across local agents."""
    locks = root() / "locks"
    locks.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (locks / f"{identifier(alias)}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        owner = reservations(runs()).get(alias)
        if owner and not enqueue:
            raise Problem(
                "account_busy", f"{alias} is reserved by {owner}. Inspect colabmgr job {owner}."
            )
        yield owner
