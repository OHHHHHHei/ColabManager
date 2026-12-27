"""Adapter for the pinned google-colab-cli package. Keep proxy credentials in memory."""

import contextlib
import time
import uuid
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from colab_cli.client import (
    TUN_ENDPOINT,
    Accelerator,
    Assignment,
    Client,
    Prod,
    TooManyAssignmentsError,
    Variant,
    resolve_assign_shape,
)
from colab_cli.contents import ContentsClient
from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState
from pydantic import BaseModel, ConfigDict, Field

from .accounts import connect
from .local import Problem


def retry_after(error: Exception) -> float:
    """The server can supply either a delay in seconds or an HTTP date."""
    response = getattr(error, "response", None)
    value = response.headers.get("Retry-After") if response is not None else None
    if not value:
        return 0
    if value.isdecimal():
        return float(value)
    try:
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        return 0


def _options(hardware: str) -> dict[str, Any]:
    accelerator = Accelerator.NONE if hardware == "CPU" else Accelerator(hardware)
    return {
        "variant": Variant.DEFAULT if hardware == "CPU" else Variant.GPU,
        "accelerator": accelerator,
        "shape": resolve_assign_shape(accelerator),
    }


class Usage(BaseModel):
    """The CLI's usage response also carries per-user GPU eligibility on some backends."""

    model_config = ConfigDict(populate_by_name=True, allow_inf_nan=False)
    balance_cu: float = Field(alias="currentBalance")
    cu_per_hour: float = Field(alias="consumptionRateHourly", ge=0)
    assignments: int = Field(alias="assignmentsCount", ge=0)
    eligible_gpus: list[str] | None = Field(default=None, alias="eligibleGpus")
    ineligible_gpus: list[str] | None = Field(default=None, alias="ineligibleGpus")

    def minutes(self, reserve: float = 0) -> float | None:
        if self.cu_per_hour == 0:
            return None
        return 60 * max(0, self.balance_cu - reserve) / self.cu_per_hour


class Instance:
    def __init__(self, assignment: Any, hardware: str):
        self.endpoint: str = assignment.endpoint
        self.hardware = hardware
        proxy = assignment.runtime_proxy_info
        self._session = SessionState(
            name=self.endpoint, endpoint=self.endpoint, url=proxy.url, token=proxy.token
        )
        self._files = ContentsClient(self._session)

    def upload(self, source: Path, name: str) -> None:
        self._files.upload(str(source), f"content/{name}")

    def download(self, name: str, target: Path) -> None:
        # Preserve the last complete checkpoint during a transfer.
        temp = target.with_suffix(target.suffix + ".part")
        try:
            self._files.download(f"content/{name}", str(temp))
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)

    def execute(self, code: str) -> None:
        runtime = ColabRuntime(self._session.url, self._session.token)
        try:
            output = runtime.execute_code(code, timeout=0)
            if any(item.get("output_type") == "error" for item in output):
                raise Problem("kernel_error", "The runtime could not execute the training wrapper.")
        finally:
            with contextlib.suppress(Exception):
                runtime.stop()


class Colab:
    def __init__(self, alias: str):
        self.session = connect(alias)
        self.client = Client(Prod(), self.session)

    def usage(self) -> Usage:
        # get_consumption_user_info drops eligibleGpus. Retain those fields in one call.
        return self.client._issue_request(
            f"{Prod().domain}{TUN_ENDPOINT}/ccu-info", schema=Usage, timeout=20
        )

    def instances(self) -> dict[str, Instance]:
        return {
            a.endpoint: Instance(
                a, "CPU" if a.accelerator == Accelerator.NONE else a.accelerator.value
            )
            for a in self.client.list_assignments()
        }

    def lookup(self, hardware: str, request_id: str) -> Instance | None:
        """Use the same read-only reconciliation as Client.assign, without a new POST."""
        result = self.client._get_assignment(uuid.UUID(request_id), **_options(hardware))
        return Instance(result, hardware) if isinstance(result, Assignment) else None

    def allocate(self, hardware: str, request_id: str) -> Instance:
        try:
            assignment = self.client.assign(uuid.UUID(request_id), **_options(hardware))
        except TooManyAssignmentsError as exc:
            # A generic 412 can also mean a usage limit. Only retry explicit shortages.
            body = str(getattr(exc.__context__, "response_body", "")).lower()
            if any(
                key in body for key in ("insufficient capacity", "no capacity", "out_of_capacity")
            ):
                raise Problem("capacity_unavailable", "No capacity for this GPU.") from exc
            raise Problem("allocation_refused", "Colab refused the requested allocation.") from exc
        actual = getattr(assignment, "accelerator", None)
        if actual is not None:
            hardware = "CPU" if actual == Accelerator.NONE else actual.value
        return Instance(assignment, hardware)

    def release(self, endpoint: str) -> None:
        self.client.unassign(endpoint)
