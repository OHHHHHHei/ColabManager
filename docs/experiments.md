# Experiment guide

The controller creates a dedicated Colab runtime for a single Python process. A small standard-library supervisor in the kernel writes process exit, a bounded console tail and the last checkpoint modification time to a receipt. The controller can read it while the kernel is busy. The receipt contains no Google credentials.

## Manifest

Start with [cpu.json](../examples/cpu.json) and [counter.py](../examples/counter.py). Place the manifest beside the listed files. Validate with `colabmgr validate FILE --json`.

| Field | Meaning |
|---|---|
| `id` | Unique local run ID. Use 1–64 lowercase letters, digits, dots, underscores or hyphens. Start with a letter or digit. |
| `project` | Optional project label, 1–96 characters. Defaults to `colabmanager`. The GPUOps handoff preserves it. |
| `batch_id`, `purpose`, `variant`, `seed` | Optional experiment labels. Pass the actual seed and other hyperparameters to your trainer in `args`. |
| `result_path` | Flat JSON file name. Automatically included in required outputs. |
| `expected_minutes` | Positive duration estimate for the read-only route preview. |
| `keep_awake` | Default false. On macOS, opt in to preventing idle system sleep while the local monitor runs. |
| `script`, `args` | Python entry point and optional string arguments. The controller invokes an argument vector without a shell. |
| `hardware` | CPU by default. GPU choices in this release are T4, L4, G4, A100 and H100, subject to the selected account and capacity. |
| `fallback_gpus` | Optional ordered list of additional acceptable GPUs, for example `["A100", "L4"]` after a primary G4. |
| `wait_seconds` | Maximum local queue time per Colab session. The GPU default is 21600 seconds, CPU defaults to 0. |
| `inputs` | Extra files to copy beside the script. List only files needed for this experiment. |
| `outputs` | Files to download before releasing a successfully completed runtime. |
| `checkpoint` | Optional single checkpoint file, copied periodically and after completion. |
| `checkpoint_interval_seconds`, `checkpoint_interval_steps` | Optional positive integers. The first threshold reached permits a new intermediate download. See [sync policy](checkpoints.md). |
| `checkpoint_dir` | Existing absolute directory on the controller. Checkpoints go in a new subdirectory for this run ID. |
| `resume_flag` | Option added before the checkpoint name on a resumed Colab session. Defaults to `--resume`. Set to `null` for a trainer that reads `COLABMGR_CHECKPOINT` on startup. |
| `reserve_cu` | Account balance to retain. Defaults to 0. The controller checks this before allocation. |
| `save_minutes` | Time to allow for saving and transfer. Defaults to 15 minutes. |
| `max_minutes` | Optional elapsed time at which the remote supervisor signals the trainer to save. |
| `stall_minutes` | Request a save after this many minutes without progress. Defaults to 30. Use `null` for jobs with long silent phases. |
| `grace_minutes` | Grace period after a save request, including requests from the remote timer. Defaults to 5 minutes. |
| `poll_seconds` | Monitor interval, 60 seconds by default and at least 5. |
| `lab` | Optional GPUOps destination. A checkpoint is required. |

File names are flat, distinct, and start with a letter, digit or underscore. Subsequent characters may also include dots and hyphens. The supervisor reserves the prefix `colabmgr-`. Inputs are copied to the local run directory at submission. Dependencies, data outside the input list, and server-specific paths remain the experiment's responsibility.

## Account selection

```sh
colabmgr route train.json --dry-run --accounts first second --gpu A100,T4 --with-lab --json
```

`route` is always read-only. Omit `--accounts` to inspect all registered aliases. Explicitly choose the authorized set for the experiment. The local queue, live assignments, GPU eligibility, CU reserve and expected save window affect the recommendation. An unverified request in `uncertain_run_ids` calls for inspection. It does not prove a VM is currently active. With a configured lab, `--with-lab` checks the named GPUOps worker.

For each model, the estimate uses the median positive hourly rate from recorded sessions with a single assignment. `samples`, `uncertainty` and the observed range describe this evidence. The actual consumption rate applies to a whole account. A projected cost in `expected_cu` is not a bill. With no sample the rate stays unknown. `expected_minutes` helps prefer a model that can cover the expected duration before the save threshold or timer. Ties follow model order, then higher balance, then account order. Optionally set `--optimize time` or `--optimize cost` to rank permitted GPUs using [comparable historical runs](efficiency.md).

Read `candidates` even on a successful query. If an allowed fallback fits better, `skipped_targets` explains why. Pass `recommended_hardware` explicitly as `--gpu MODEL` for a strict GPU submission. Use a CPU manifest without `--gpu` for CPU. A recommendation reserves nothing. The monitor checks actual account availability when the job reaches the front of its queue.

## Batches and results

```sh
colabmgr batch submit fit examples/linear.json examples/linear-29.json --accounts first second --dry-run --json
colabmgr batch submit fit examples/linear.json examples/linear-29.json --accounts first second --json
colabmgr batch list --project linear --json
colabmgr batch show fit --with-lab --json
colabmgr wait --batch fit --until action --timeout 15m --json
colabmgr recap --batch fit --metric mse --json
```

The second command allocates real resources. Each manifest needs a unique run ID. Supply one alias per file in order, or use one alias with a positive queue allowance such as `--wait 10m` for serial work. A batch submission runs silently. Use individual `submit FILE --batch ID` commands for different notification, race or handoff policies. All members use the same scheduling and locking rules as standalone jobs.

The local preview validates manifests and reports `registered` without contacting a provider. A submission checks the entire group before launching the first job. If a later launch fails, inspect `failed_id`, `not_started` and `batch show`. Previous jobs continue. A failed monitor launch can leave a saved job ready to reattach. Inspect existing IDs before submitting remaining work.

The controller groups saved records by `batch_id`. The current members are selected when `wait` starts. `history`, `inbox`, `doctor` and `recap` also accept `--batch`. You can pass individual IDs to `doctor` and `recap`. With no selectors, `recap` reads the controller history including accepted lab jobs.

`recap` reports training, file and metric states separately. To read a metric, declare `result_path` and pass `--metric mse`. Use a JSON object such as `{"mse":0.12}` or `{"metrics":{"mse":0.12}}`. Only the named finite number from a successful job is returned. The limit is 64 KiB. A missing, stale, reused or unreadable result cannot contribute a value.

For a lab handoff, ColabManager forwards `project` and the GPUOps metadata fields `purpose`, `variant`, `seed`, `result_path` and `colabmanager.batch_id`. It uses GPUOps result observations and only fetches the declared file via SSH for an explicit metric request. It leaves full lab artifacts in place.

Groups require the same project, batch, purpose and variant and at least two distinct seeds. All entries for a repeated seed are excluded from the aggregate. Check the measurement and dataset before interpreting the mean and range. Labels do not establish experimental validity by themselves.

## GPU queue

`validate` and `submit` accept the same overrides. `--gpu G4` replaces the whole hardware list with a single G4. `--gpu G4,A100` permits either model, in that order, on each round. `--wait` accepts integer seconds or a duration such as `90s`, `30m` or `6h`. Zero disables waiting. These choices carry over to a Colab checkpoint resume, which starts a fresh wait window.

Each account has a local first-in, first-out queue under `COLABMANAGER_HOME`. Only its first monitor requests resources. Followers check local run records. The head checks the budget, GPU eligibility and active assignments before each round. If an external session already occupies the account, the head rechecks once per minute. Other accounts run independently.

`colabmgr queue --json` lists active owners and waiting jobs. Filter it with `--account ALIAS`. The local `position` starts at 1. `attempts` counts requests across candidate models, `target` is the last model tried, and `waited_seconds` stops increasing at allocation. `deadline` and `next_attempt_at` are Unix timestamps in seconds. A deadline takes priority over a later retry. Google controls GPU supply and provides no guaranteed start time.

After temporary capacity failures, the monitor waits 2, 5, 10 and then 15 minutes between rounds. Rate limits defer the entire round, including alternatives. A longer server `Retry-After` takes precedence. After a timeout or HTTP 502/503/504, the monitor checks the original request ID before trying again. It never adopts a separate runtime. A service refusal, authorization failure or depleted balance stops allocation. Waiting never rotates accounts.

Use `colabmgr cancel ID --json` before training starts. A live monitor acknowledges the request on its next check. If a VM arrives after cancellation or expiry, the monitor releases it without uploading the trainer. An in-flight request can outlast the deadline. Use `job ID` to confirm the outcome. The training timer `max_minutes` starts separately on the VM.

With `--notify`, a GPU launch has its own `run.allocation.notification`. Timeout and failure notices go to the original conversation, where the agent can consider an authorized lab job. A timeout alone never submits work to GPUOps.

## Parallel requests

```sh
colabmgr submit train.json --race alpha beta gamma --gpu A100 --wait 2h --json
colabmgr job ID --json
```

`--race` replaces `--account` for a single submission. Choose two or more distinct, funded aliases authorized for the experiment. The monitor enters each account's local queue under the same run ID and deadline. Free accounts can apply immediately in parallel. Busy accounts keep their existing order. With `--wait 0`, busy accounts skip this round. Each account follows its own eligibility, CU reserve, retry delay and service restrictions. Never use multiple accounts to bypass [Colab limits](https://research.google.com/colaboratory/faq.html).

Only the first matching assignment receives the training files and executes code. With `--gpu G4,A100`, each account tries G4 first, and the first acceptable assignment across accounts wins. Use a single model if it is required. The monitor stops pending waits and retries as soon as it picks a winner. An allocation already sent to Colab may still succeed and incur a charge. The monitor releases those extra endpoints and checks that they disappear.

Read `queue.winner` (initially null) and `queue.requests` in `job ID`. Each entry shows its last GPU, attempts, phase, next attempt and release status. A cancelled request with `released: true` received a VM and released it. Before selection, `cancel ID` withdraws the entire group. After an interrupted monitor, use `watch ID` to reconcile outstanding requests and finish cleanup. An `allocation_unknown` entry needs inspection even if training succeeded on another account. Unrelated instances are left alone.

The initial race needs no checkpoint. For a later budget handoff, explicitly list allowed destinations with `--alternates` and configure a checkpoint. The handoff plan skips the winning account. A resume uses the selected destination only.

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

For a positive account burn rate, the monitor estimates minutes to the reserve by dividing the spendable CU by CU per hour and multiplying by 60. When that falls to `effective_save_minutes`, it uploads a stop request. This window starts at `save_minutes` and grows when a measured transfer plus one poll would take longer. A reserve already reached also triggers a request. Unknown consumption or a zero rate yields no depletion estimate.

The remote supervisor can issue the same request at `max_minutes`. Allow for the polling interval, delays in usage reporting and the duration of a training step. Simultaneous account activity changes the aggregate rate.

A Colab runtime may disappear before the next save. Choose a checkpoint cadence that limits lost work. The pinned CLI transfers files through the [Jupyter Contents client](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/contents.py) and buffers whole files. Measure RAM and transfer time before using multi-gigabyte checkpoints.

## Runtime protection

From version 0.3, the defaults also apply to older manifests. On a shared controller, submission and resume reserve the alias while publishing the queued record. The reservation lasts through runtime release. `status` reports the owning experiment under `reserved_by`. Reattach to an interrupted monitor with `watch ID`. Separate computers or different `COLABMANAGER_HOME` directories do not share reservations. The runtime preflight also checks Google's active assignment count.

The monitor counts a phase change or a higher cumulative step as progress. A new heartbeat with the same step does not reset the clock. For trainers without structured progress, changed nonempty output or an updated checkpoint counts. A silent but healthy step can exceed the default threshold. Set `stall_minutes` above your longest expected gap or disable it with `null`. The budget trigger, manual pause and `max_minutes` still work.

When a stall triggers a save, the controller records `progress_stalled`. A cooperative trainer leaves a paused checkpoint for inspection. A stalled job never transfers automatically. If the trainer ignores a stop request, the remote supervisor terminates its child after `grace_minutes`. The controller can also release the owned VM if the deadline passes with no exit receipt. The result is `failed` with `stop_timeout`. Deadlines survive monitor reattachment. The controller checks them at polling time, so API delays and file transfers can extend actual runtime.

After process exit, the controller makes up to three final sync attempts. Missing required outputs after success, a missing checkpoint after a pause or a persistent transfer error cause failure and release. Downloaded files remain under `artifacts`. Files still on the VM can be lost. A release request is retried until the assignment disappears. When the controller is offline, the local monitor cannot release the VM, even if the remote timer has stopped the trainer.

The monitor records the first warning per session in `warning` for stalled progress, repeated monitoring errors or an unconfirmed release. Delivery is recorded separately in `warning_notification`. The final pause or failure notice has its own `notification` field.

## Read-only observation

Use these commands on the controller that submitted the experiment. They share the existing records and do not submit work, change notification settings, release runtimes or start monitors.

```sh
colabmgr inbox --since 7d --json
colabmgr job run-a --brief --json
colabmgr wait run-a run-b --until action --timeout 30m --json
colabmgr history --project speech --status paused --json
```

`inbox` returns rows owned by an agent or user. Use [event receipts](actions.md) to acknowledge work once and record a conclusion. Completed incidents stay hidden unless you pass `--include-completed`. Manual pauses stay out of the inbox unless explicitly escalated. Use `inbox --with-lab` to include GPUOps checks. Both `history` and `inbox` accept filters for `--account` (including previous sessions and race participants), `--project`, `--status` (the saved local phase) and `--since` (time since the local update, in seconds or with s, m, h, d suffixes). These filters apply before any lab lookup.

`job --brief` returns a single row. The full `job` adds the run, queue and artifact location. `job.ok` describes the query. Read `status` for the trainer outcome and `cleanup` for the Colab resources. Cleanup can be `none`, `active`, `pending`, `released` or `unknown`. A winner can succeed with an unresolved request elsewhere. `checkpoint_ready` means the recorded checkpoint was downloaded and the local file exists.

| `next_action` | How to respond |
|---|---|
| `wait` | The monitor or GPUOps is responsible. For a queued retry, `next_attempt_at` is a Unix timestamp. |
| `plan` | Run `colabmgr plan ID --json` to check authorized destinations and current budgets. The brief only checks local prerequisites. |
| `recover` | Preview `colabmgr recover ID --json` and check the saved checkpoint. An eligible loss can be retried once on the original account. |
| `watch` | Recheck the original job and reattach the monitor. The observer allows ten seconds for startup and checks the monitor lock, including during long backoffs. |
| `inspect_allocation`, `inspect_release` | Check `uncertain_accounts` or `releasing_accounts` and the full queue details. Aliases in `missing_request_ids` have insufficient evidence for an ownership lookup. |
| `inspect_queue`, `inspect_checkpoint`, `inspect_failure` | Inspect the reason, full job and available files before deciding how to proceed. |
| `inspect_lab` | Check GPUOps connectivity and the original lab ID. A previous observation may be stale. |
| `reauth`, `unlock_keyring` | Ask the user to sign in for `reauth_accounts` or unlock the local keyring. |
| `review` | Read the pending decision in `summary` and ask the user. |
| `none` | No intervention is due. Respect a requested pause. |

`wait` returns `jobs` in first-input order plus `all_terminal` and `pending_run_ids`. By default, `--until action` returns for an open action, a pending user decision or a settled group. Acknowledged and completed events still contribute to the overall outcome. Use `--until terminal` when other agents are handling interventions. A released pause ends the current session. A pending release keeps the job open. Unknown allocations require inspection even when the trainer has finished.

| Exit | Meaning |
|---|---|
| 0 | The condition was met, including a pause or an action on a running job. Check the returned rows. |
| 1 | An unsuccessful terminal outcome, an observation error, or an invalid request. A queue expiry appears as `timed_out`. |
| 124 | The observer reached `--timeout`. Continue with the original IDs or just the pending ones. |

Omitting `--timeout` allows an indefinite wait. Use `--timeout 0` for one local snapshot. Interrupting a reader leaves the monitor and other readers alone. The queue deadline comes from `submit --wait`.

For accepted lab jobs, `wait` uses the installed `gpuops wait` CLI in batches by server. Keep the original Colab ID. `lab_run_id` identifies the remote job and `colab_progress` is the last Colab sample. Lab status can remain `lab_submitted` when the wait ends before a remote reply. An `observation_error` preserves the last known status in the current wait and leaves that ID pending.

### Incremental logs

Start with `colabmgr logs ID --tail-bytes 4096 --json`. Pass the returned `next_offset` as `--offset N` on the next Colab read. This gives the newest available bytes after the offset. `returned_bytes` counts the UTF-8 bytes returned. If the requested range exceeds the retained tail or your byte limit, `truncated` is true and the cursor still advances to the end.

Colab retains up to 64 KiB. Offsets start at zero for each Colab session. Older supervisors lack an absolute cursor, so offsets are relative to their current tail. GPUOps accepts `--tail-bytes` up to 1 MiB. After a handoff, use `--colab` to read the original log with offsets.

## Diagnostics and recovery

```sh
colabmgr doctor --live --with-lab --since 1d --json
colabmgr events ID --json
colabmgr recover ID --json
```

By default `doctor` uses local records for active jobs and issues. `--live` checks the Colab accounts. With a successful lookup, `missing_run_ids` lists expected assignments absent from that snapshot. A failed lookup yields `null`. Let the monitor confirm loss. `--with-lab` includes GPUOps diagnostics and checks accepted jobs. Read account errors and each job's `next_action` even if the diagnostic command ran successfully.

`events` reconstructs each session's first visit to each stage and its latest checkpoint download. Routine polls add no events. Older runs may lack these timestamps. The latest observed step at download (`checkpoint_progress`) can lag the trainer's actual file contents. After resuming, the brief distinguishes `source_checkpoint_progress` from `first_progress`. If the first `GPUOPS_PROGRESS` record after loading is in phase `restore`, `restored_step` reports the trainer's declared step. See [linear.py](../examples/linear.py) for loading both model and optimizer.

`recover` defaults to a local preview. Within existing authorization, use `colabmgr recover ID --apply --json` for either of these decisions.

- `watch` reattaches a missing monitor to the original ID. A live monitor continues to own its lock.
- `recover` starts one new Colab session on the same account after confirmed unexpected runtime loss. The source must be released, have a downloaded checkpoint, sufficient budget and no unresolved parallel allocation. Live account checks precede the new session. A failed preflight leaves the checkpoint and attempt intact. The scheduler checks again before allocation.

A budget pause still uses `plan` and `resume`. Intentional pauses, failed training, missing outputs and service restrictions do not authorize a restart. The retry allowance applies to the whole experiment. No daemon retries failed workloads.

On macOS, `keep_awake` uses `caffeinate -i` for the monitor process lifetime. It does not prevent deliberate sleep, lid closure or shutdown. On other systems this field has no effect.

## Chat notifications

Choose one mode per experiment. With no flag or `--no-notify`, the monitor stays silent (`off`). A background agent can check `job ID --json`, including warnings, progress, pause reason and release status. If that agent will stop checking, `--notify-alerts` (`alerts`) can prompt a Codex follow-up on a warning, pause, timeout or failure. The existing `--notify` flag (`all`) also reports GPU launches and CPU launches with a wait limit. Successful completion and cancellation stay silent in every mode.

`colabmgr notifications ID --json` reads the current mode. Append the mode after the ID to change it, for example `colabmgr notifications ID alerts --json`. Changes apply to future delivery attempts, including active parallel requests, reattached monitors and checkpoint resumes. Changing the setting does not send a test message or retract messages already queued. A previously bound job keeps its original destination. Enabling delivery for the first time requires a Codex thread and the `codex` CLI. The thread ID stays out of job JSON and remote inputs.

The top-level `notification_mode` in `submit`, `resume` and `job` reports the current choice. `history` and `status` show it per job. Silencing chat does not schedule a separate agent. Use [follow-up ownership](followup.md) to share context across sessions or delegate a wake-up to GPUOps.

## Agent handoff

Pass the project's other authorized account aliases with `submit --account alpha --alternates beta gamma`. A checkpoint is required. To receive pause messages, use `--notify-alerts` in a Codex session with `CODEX_THREAD_ID` and the `codex` CLI on the controller. Other agents can call the JSON commands directly.

1. At the local budget threshold, the monitor requests a cooperative save. The trainer must exit with code 75. The monitor retrieves the checkpoint and confirms release of the source runtime before reporting `paused`. This also works when the agent is busy. For a deliberate pause, use `colabmgr pause ID --json`.
2. Read `colabmgr job ID --json` and check the account and phase. Ignore stale notices. `colabmgr plan ID --json` queries unused aliases without allocating. After a requested pause it also checks the original account, which can continue with `resume ID --same-account` even without alternates. A candidate needs more than `minimum_balance_cu = reserve_cu + previous_cu_per_hour × effective_save_minutes / 60`, no active assignment and eligibility for the requested hardware. The previous account's aggregate burn rate is an estimate. The largest ready balance wins, with command-line order breaking ties.
3. Choose a ready alias with `colabmgr resume ID --account beta --json`. The controller rechecks eligibility, starts a new runtime and uploads the original script, declared inputs and saved checkpoint. The same monitor code supervises the new session. Check `logs` for the trainer's restored step. The [PyTorch example](../examples/linear.py) loads model and Adam state. The experiment ID stays fixed. Earlier sessions appear in `run.previous`, with each log tail stored beside the run record as `session-ALIAS.log`.
4. When previous account changes were due to budget and all remaining candidates are below the project threshold, the plan offers `lab_host` if configured. Use `colabmgr resume ID --lab --foreground --json` to wait for GPUOps acceptance. A busy, inaccessible or ineligible account does not count as a low balance. With no suitable destination, keep the checkpoint and resolve the reported reason.

Cross-account handoff skips previously used aliases. A manual pause or recovery can resume on the same account. If the source reaches zero during a budget pause and the VM has been released or confirmed lost, a locally saved checkpoint can go directly to the configured lab. This path makes no Colab requests. No other alias is offered. Runtime loss, a trainer timer, depleted credit and Google service restrictions do not authorize retries through another alias. Follow [Colab's resource rules](https://research.google.com/colaboratory/faq.html).

The monitor uses the same `codex queue` transport as GPUOps. The private thread ID stays on the controller. A `queued` notification means the CLI accepted the message. Desktop processes it when the original conversation is loaded and idle. If delivery fails, `job` and `history` retain the pause and delivery state. For `failed`, run `watch ID` to retry delivery. For `unknown` or `pending`, inspect the original chat first. The checkpoint remains available without chat delivery.

## GPUOps handoff

1. Install [GPUOps](https://github.com/OHHHHHHei/GPUOps) on the same controller, configure an SSH alias with noninteractive access and register the server. Check `gpuops server list --json` and `gpuops status --json`.
2. Copy [lab.json](../examples/lab.json) and the example script to your project. Replace `lab.host` with a registered ID and `lab.directory` with a writable absolute parent directory. Use `lab.python` for a prepared Python interpreter and `lab.resume_flag` for the trainer's resume option.
3. Select `lab.gpu_count` (default 1), `lab.memory_mib` (per GPU) and `lab.exclusive` (default true). Shared jobs require a positive memory budget. The sample is a CPU counter. For real training request the expected peak memory. The sample's short timer deliberately triggers a handoff.
4. Run `colabmgr submit lab.json --account research --json`. Follow it with `colabmgr wait counter-resume --timeout 30m --json`.

Without alternates, a configured lab handoff can start automatically after a budget, timer or trainer pause, checkpoint transfer and release. Manual and stalled pauses stay paused. With alternates, the agent requests the lab through `resume --lab`. Both use SSH and SCP to stage the script, inputs and checkpoint in `<lab.directory>/<id>`. Use a fresh ID for each experiment. GPUOps receives a `gpuops/v1` manifest with a stable run ID ending in `.lab1`. GPUOps schedules the job, manages logs and selects physical GPUs. Lab outputs remain in the remote working directory. No Google login or SSH private key is copied to the VM.

`run.phase = lab_submitted` records acceptance by the GPUOps queue. The top-level `status` of `job` reflects the live GPUOps job. Use `logs ID --colab` to read the original counter or `logs ID` to read the lab execution. Use the GPUOps follow-up interface with the returned server and lab run ID for chat notifications.

## Recovery

Each run has one detached local monitor. With `submit --foreground`, the submitting terminal hosts the monitor. The monitor exits after cleanup or lab acceptance. Keep the controller awake and online for regular artifact sync. After a restart use `colabmgr history --json` and `colabmgr watch ID --json` to reattach. A second monitor for the same ID is refused.

| State | Action |
|---|---|
| `queued`, `waiting_account`, `waiting_gpu` | Inspect `queue`, or use `cancel ID` to withdraw. Reattach a stopped monitor with `watch ID`, preserving its deadline and backoff. |
| `allocating` | Creation is in progress. On reattachment the monitor checks the stored request ID first. |
| `timed_out`, `cancelled` | Waiting ended. Review the last reason and check `released` if an endpoint was assigned. |
| `allocation_unknown` | Reconciliation could not establish ownership. Inspect assignments before creating another run. |
| `running`, `saving` | Look at progress and the receipt. A lost connection alone never starts another copy or releases a VM. |
| `syncing`, `releasing` | Check `run.error` and `sync_attempts`. Keep the monitor online for cleanup. Until release is confirmed the instance can consume units. |
| `failed` | Read the error and check `released`, logs and saved artifacts. A trainer exit code of 0 can still accompany `output_missing`. |
| `paused` | Use `plan` for an authorized budget handoff. Otherwise inspect the checkpoint and the pause reason. |
| `lost` | The recorded endpoint disappeared. For an unexpected loss check `recover`. A configured direct lab handoff can use a saved step. For a depleted budget pause with alternates, check `plan` for a lab-only recovery. |
| `lab_pending`, `lab_unknown` | After bounded retries, correct SSH or GPUOps problems and run `watch` again. Uncertain submissions use `gpuops reconcile` with the original ID. |
| `blocked` | Check budget, hardware eligibility or the GPUOps rejection. No automatic switch to a different account or server occurs. |

## Local data

The controller stores account identifiers, manifests, script copies, bounded logs, progress, event receipts, follow-up notes and default artifacts in `~/.local/share/colabmanager`. Set `COLABMANAGER_HOME` to an absolute path to relocate it. Credential entries remain in the OS keyring under service `ColabManager`, keyed by alias. Keep secrets out of arguments, output and input bundles. A local login belongs to the controller user.

The Colab adapter pins the upstream CLI for programmatic access. It preserves optional GPU eligibility fields from the same response used by [the CLI's usage command](https://github.com/googlecolab/google-colab-cli/blob/v0.8.1/src/colab_cli/client.py). If the backend omits those fields, `status` reports unavailable eligibility while keeping the balance and other observations.
