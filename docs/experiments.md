# Experiment guide

The controller creates a dedicated Colab runtime for a single Python process. A small standard-library supervisor in the kernel writes process exit, a bounded console tail and the last checkpoint modification time to a receipt. The controller can read it while the kernel is busy. The receipt contains no Google credentials.

## Manifest

Start with [cpu.json](../examples/cpu.json) and [counter.py](../examples/counter.py). Place the manifest beside the listed files. Validate with `colabmgr validate FILE --json`.

| Field | Meaning |
|---|---|
| `id` | Unique local run ID. Use 1–64 lowercase letters, digits, dots, underscores or hyphens. Start with a letter or digit. |
| `script`, `args` | Python entry point and optional string arguments. The controller invokes an argument vector without a shell. |
| `hardware` | CPU by default. GPU choices in this release are T4, L4, G4, A100 and H100, subject to the selected account and capacity. |
| `inputs` | Extra files to copy beside the script. List only files needed for this experiment. |
| `outputs` | Files to download before releasing a successfully completed runtime. |
| `checkpoint` | Optional single checkpoint file, copied periodically and after completion. |
| `reserve_cu` | Account balance to retain. Defaults to 0. The controller checks this before allocation. |
| `save_minutes` | Time to allow for saving and transfer. Defaults to 15 minutes. |
| `max_minutes` | Optional elapsed time at which the remote supervisor signals the trainer to save. |
| `poll_seconds` | Monitor interval, 60 seconds by default and at least 5. |
| `lab` | Optional GPUOps destination. A checkpoint is required. |

File names are flat, distinct, and start with a letter, digit or underscore. Subsequent characters may also include dots and hyphens. The supervisor reserves the prefix `colabmgr-`. Inputs are copied to the local run directory at submission. Dependencies, data outside the input list, and server-specific paths remain the experiment's responsibility.

## Saving and resuming

In the training loop, periodically save all state needed to resume, including the step, model, optimizer, scheduler and any required random or sampler state. Write to a temporary file in the same directory and rename it into place once complete. The [counter example](../examples/counter.py) implements this with a single integer.

```python
from pathlib import Path
import os

stop = os.getenv("COLABMGR_STOP")
if stop and Path(stop).exists():
    save_training_state(Path(os.environ["COLABMGR_CHECKPOINT"]))
    raise SystemExit(75)
```

The trainer supplies `save_training_state`. Code 0 means success, code 75 means paused with a checkpoint, and other exit codes indicate failure. Run the lab side with the same script and arguments plus `--resume CHECKPOINT`. The environment variables above apply to Colab. Allow the same script to run without them on the lab server.

Report progress through stdout using the [GPUOps convention](https://github.com/OHHHHHHei/GPUOps/blob/main/docs/PROGRESS.md). The controller needs two advancing observations in the same phase to estimate its remaining seconds. Ordinary output remains readable in the latest 64 KiB of logs.

## Budget decisions

For a positive account burn rate, the monitor estimates minutes to the reserve by dividing the spendable CU by CU per hour and multiplying by 60. When that falls to `save_minutes`, it uploads a stop request. A reserve already reached also triggers a request. Unknown consumption or a zero rate yields no depletion estimate.

The remote supervisor can issue the same request at `max_minutes`. Both thresholds are cooperative. An unmodified trainer may ignore them. Allow for the polling interval, delays in usage reporting and the duration of a training step. Simultaneous account activity changes the aggregate rate.

A Colab runtime may disappear before the next save. Choose a checkpoint cadence that limits lost work. The pinned CLI transfers files through the [Jupyter Contents client](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/contents.py) and buffers whole files. Measure RAM and transfer time before using multi-gigabyte checkpoints.

## GPUOps handoff

1. Install [GPUOps](https://github.com/OHHHHHHei/GPUOps) on the same controller, configure an SSH alias with noninteractive access and register the server. Check `gpuops server list --json` and `gpuops status --json`.
2. Copy [lab.json](../examples/lab.json) and the example script to your project. Replace `lab.host` with a registered ID and `lab.directory` with a writable absolute parent directory. Use `lab.python` for a prepared Python interpreter and `lab.resume_flag` for the trainer's resume option.
3. Select `lab.gpu_count` (default 1), `lab.memory_mib` (per GPU) and `lab.exclusive` (default true). Shared jobs require a positive memory budget. The sample is a CPU counter. For real training request the expected peak memory. The sample's short timer deliberately triggers a handoff.
4. Run `colabmgr submit lab.json --account research --json`. Check `colabmgr job counter-resume --json` until the top-level status is terminal.

After confirmed pause and checkpoint transfer to the controller, ColabManager releases the Colab instance. It stages the script, inputs and checkpoint in `<lab.directory>/<id>` using SSH and SCP. Use a fresh ID for each experiment. GPUOps receives a `gpuops/v1` manifest with a stable run ID ending in `.lab1`. GPUOps schedules the job, manages logs and selects physical GPUs. Lab outputs remain in the remote working directory. No Google login or SSH private key is copied to the VM.

`run.phase = lab_submitted` records acceptance by the GPUOps queue. The top-level `status` of `job` reflects the live GPUOps job. Use `logs ID --colab` to read the original counter or `logs ID` to read the lab execution. Use the GPUOps follow-up interface with the returned server and lab run ID for chat notifications.

## Recovery

Each run has one detached local monitor. With `submit --foreground`, the submitting terminal hosts the monitor. The monitor exits after cleanup or lab acceptance. Keep the controller awake and online for regular artifact sync. After a restart use `colabmgr history --json` and `colabmgr watch ID --json` to reattach. A second monitor for the same ID is refused.

| State | Action |
|---|---|
| `queued` | Check `run.error` for a login or connectivity problem. Resume with `watch` after correcting it. |
| `allocation_unknown` | Inspect the account's assignments before creating another run. The tool cannot claim an allocation whose endpoint was never recorded. |
| `running`, `saving` | Look at progress and the receipt. A lost connection alone never starts another copy or releases a VM. |
| `syncing`, `releasing` | Check `run.error`. Missing required outputs or interrupted transfers can leave an instance allocated and consuming units. Resolve the problem or inspect the runtime manually. |
| `lost` | The recorded endpoint disappeared. If a checkpoint and lab destination were already available the monitor can hand off the saved step. |
| `lab_pending`, `lab_unknown` | After bounded retries, correct SSH or GPUOps problems and run `watch` again. Uncertain submissions use `gpuops reconcile` with the original ID. |
| `blocked` | Check budget, hardware eligibility or the GPUOps rejection. No automatic switch to a different account or server occurs. |

## Local data

The controller stores account identifiers, manifests, script copies, bounded logs, progress and artifacts in `~/.local/share/colabmanager`. Set `COLABMANAGER_HOME` to an absolute path to relocate it. Credential entries remain in the OS keyring under service `ColabManager`, keyed by alias. Keep secrets out of arguments, output and input bundles. A local login belongs to the controller user.

The Colab adapter pins the upstream CLI for programmatic access. It preserves optional GPU eligibility fields from the same response used by [the CLI's usage command](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/client.py). If the backend omits those fields, `status` reports unavailable eligibility while keeping the balance and other observations.
