"""The lab owns scheduling. Talk to its published JSON CLI, never its queue files."""

import json
import subprocess
from pathlib import PurePosixPath
from typing import Any

from .jobs import Run
from .local import Problem, write_json


def invoke(*args: str) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["gpuops", *args, "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=100,
            check=False,
        )
        data = json.loads(result.stdout)
        if isinstance(data, list):
            return {"ok": result.returncode == 0, "servers": data}
        return data
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        raise Problem(
            "gpuops_unavailable", "Check local GPUOps installation and connectivity."
        ) from exc


def fleet() -> dict[str, Any]:
    result = {}
    for command in ("status", "queue"):
        try:
            result[command] = invoke(command)
        except Problem as error:
            result[command] = {"ok": False, "error": error.code}
    return result


def manifest(run: Run) -> dict[str, Any]:
    spec = run.spec
    if not spec.lab or not spec.checkpoint:
        raise Problem("lab_not_configured", "Set lab and checkpoint in the manifest.")
    lab = spec.lab
    return {
        "api_version": "gpuops/v1",
        "id": spec.id,
        "project": "colabmanager",
        "working_directory": str(PurePosixPath(lab.directory) / spec.id),
        "command": [lab.python, spec.script, *spec.args, lab.resume_flag, spec.checkpoint],
        "resources": {
            "host": lab.host,
            "gpu_count": lab.gpu_count,
            "memory_mib": lab.memory_mib,
            "exclusive": lab.exclusive,
        },
    }


def transfer(run: Run, job: dict[str, Any]) -> None:
    host = job["resources"]["host"]
    servers = invoke("server", "list").get("servers", [])
    ssh = next((s["ssh_host"] for s in servers if s["id"] == host), None)
    if not ssh:
        raise Problem("unknown_host", f"{host} is not registered in GPUOps.")
    remote = job["working_directory"]
    files = [run.folder / "inputs" / name for name in run.spec.uploads]
    if run.spec.checkpoint:
        files.append(run.artifacts / run.spec.checkpoint)
    try:
        subprocess.run(
            ["ssh", "-oBatchMode=yes", ssh, "mkdir", "-p", remote],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=45,
        )
        subprocess.run(
            ["scp", "-B", *map(str, files), f"{ssh}:{remote}/"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=1800,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Problem("transfer_failed", f"Could not transfer the checkpoint to {host}.") from exc


def handoff(run: Run) -> None:
    """An ambiguous submit is reconciled on this controller with the original ID."""
    if run.phase == "lab_unknown":
        if not run.lab_run_id:
            raise Problem("missing_run_id", "Cannot reconcile without a GPUOps run ID.")
        result = invoke("reconcile", run.lab_run_id)
    else:
        job = manifest(run)
        path = run.folder / "resume.json"
        write_json(path, job)
        if not invoke("validate", str(path)).get("valid"):
            raise Problem("invalid_lab_manifest", "GPUOps rejected the lab manifest.")
        transfer(run, job)
        run.lab_run_id = f"{run.spec.id}.lab1"
        run.phase = "lab_unknown"
        run.save()
        result = invoke("submit", str(path), "--run-id", run.lab_run_id)
    match result.get("submission_state"):
        case "accepted":
            run.phase = "lab_submitted"
            run.error = None
        case "not_accepted":
            run.phase = "blocked"
            run.error = "lab_rejected"
        case _:
            run.error = "lab_acceptance_unknown"
    run.save()
