---
name: colab-manager
description: Choose Google Colab resources, run or diagnose single and batched experiments, recover checkpoints, and summarize results across Colab and a GPUOps lab.
---

# Colab experiments

Use `colabmgr` on the controller. Keep the same experiment ID across waits, monitor restarts and checkpoint handoffs.

## Pick up existing work

- Without an ID, start with `colabmgr inbox --json`. Use `--with-lab` to check accepted GPUOps jobs too. This view derives tasks from local records, including old failures. Check relevance to the user's project before acting. For normal active or completed jobs use `colabmgr history --since 7d --json`. Both accept `--account`, `--project`, `--since` and `--status` (local phase).
- With an ID, read `colabmgr job ID --brief --json`. Use `job ID --json` for the full run, queue, warnings, artifact directory and any live lab details. A successful query can describe a failed trainer. Read `status`, `cleanup`, `reason`, `next_action`, `actor` and `needs_user`.
- Follow one or several experiments with `colabmgr wait ID1 ID2 --until action --timeout 30m --json`. Run it in the background when the harness resumes the conversation on command exit. It returns when an agent or user needs to act or all jobs settle. Multiple readers can share the monitor. Use `--until terminal` to wait for the entire group when someone else is handling interventions.
- Read every `jobs[]` row on any exit. Exit 124 ends only this wait. Continue with the same IDs or `pending_run_ids`. A queue expiry is `status=timed_out`. Interrupting the wait leaves the monitor and training in place. A handoff in `lab_submitted` is accepted by GPUOps and can still be queued. Keep waiting with the original Colab ID. On `observation_error`, the status may be stale. Check GPUOps connectivity and the original job before retrying the read.
- Read bounded output with `colabmgr logs ID --tail-bytes 4096 --json`. On Colab pass the returned `next_offset` to `--offset N` next time. A truncated tail may skip bytes. Reset the offset after switching sessions. GPUOps supports tail reads. Use `--colab` for the original log.
- For a relevant open incident use `colabmgr acknowledge EVENT_ID --json` with the exact event ID. If `first_receipt=false`, check existing ownership before acting. Acknowledged events stay in the inbox and stop interrupting group waits. Record the outcome with `colabmgr complete EVENT_ID --summary TEXT --json`. Add `--needs-user` for an unresolved decision. Recheck cleanup independently. Read previous decisions with `events ID`.

## Decide what to do

- For `wait`, leave the monitor in charge. For `watch`, confirm the interruption with a fresh brief and reattach once with `colabmgr watch ID --json` in a long-lived process. If already watched, return to read-only waiting.
- For an incident, use `colabmgr doctor ID --live --json` and `colabmgr events ID --json`. Add `--with-lab` for GPUOps. An unavailable account query cannot confirm loss. Each session shows the first visit to a stage and the last checkpoint transfer.
- On `recover`, preview `colabmgr recover ID --json`. If the work is authorized and the decision still permits it, use `colabmgr recover ID --apply --json` once. This can reattach a missing monitor or restore an unexpectedly lost VM on the original account. Preserve deliberate stops. Inspect failed preflights before retrying. Follow the same ID and check `restored_step` or the trainer's restore log. `source_checkpoint_progress` is an observation during download and may differ from the saved step.
- For `plan`, check the saved budget pause and follow the authorized handoff below. `colabmgr pause ID --json` requests a cooperative stop. Respect a requested pause and leave it paused until asked to resume. Then check `plan ID` and use `resume ID --same-account` if the original account is ready.
- For `inspect_allocation`, check `uncertain_accounts`, full `queue.requests` and account assignments even if training succeeded. An alias in `missing_request_ids` lacks evidence of ownership. Leave unrelated or unverified instances alone. For pending cleanup check `releasing_accounts` and let a live monitor retry.
- For other `inspect_*` actions, inspect the full job, logs and saved artifacts. A stalled trainer can be saving. A zero exit can still have missing outputs. Preserve the checkpoint and report the actual obstacle. Avoid duplicate submissions.
- For revoked access, check `reauth_accounts` and have the user run `colabmgr account login ALIAS` locally for the affected aliases. For a new account use `colabmgr account add ALIAS`. Ask the user to unlock the system keyring if needed. Never request credentials or codes in chat.

## Submit and choose notifications

Check `colabmgr status --json` for account errors, available balances, `reserved_by` and live instances. Add `--with-lab` for GPUOps. Eligibility does not guarantee GPU supply. Estimated minutes use account-wide consumption. Use only authorized accounts and respect service limits.

Put a JSON manifest beside the script. Set `id`, `script`, and optional `project`, `hardware` (default CPU), `args`, `inputs`, `outputs` and `checkpoint`. Validate with `colabmgr validate FILE --json`. Submit once with `colabmgr submit FILE --account ALIAS --json`. Local acceptance can still mean queued.

When choosing resources, run `colabmgr route FILE --dry-run --accounts A B --json` on authorized aliases. Set `expected_minutes` for a budget estimate. Inspect `candidates`, rate samples, `uncertain_run_ids` and skipped models. An unknown rate cannot guarantee sufficient budget. The recommendation reserves nothing. For an acceptable GPU use the chosen alias and `--gpu MODEL`. A Mac controller can opt into `keep_awake` to prevent idle sleep while monitoring. Closing the lid or shutting down can still interrupt it.

Honor the user's chat preference. Otherwise use the default `--no-notify` when an agent can follow the wait. Silent monitoring saves and releases without waking a chat by itself. When nobody can follow and a warning, pause, timeout or failure needs attention, Codex can use `--notify-alerts`. Use `--notify` for launch notices too. Outside Codex use the JSON commands. Avoid duplicate reminders.

Read `notification_mode` in the brief. Change it in place with `colabmgr notifications ID off --json` or choose `alerts` or `all`. Changes apply across concurrent requests and resumed sessions. Verify that a queued notice still matches the current account and phase.

## Batches and comparisons

Check a group locally with `colabmgr batch submit BATCH FILE1 FILE2 --accounts A B --dry-run --json`. Each file must have a fresh ID. Remove `--dry-run` to submit within scope. Use one alias with `--wait 2h` to queue serially, or supply one alias per file. For per-job race, notifications or handoff, use individual `submit` commands with `--batch BATCH`. On partial failure read `failed_id`, `not_started` and `batch show BATCH --json` before acting. Do not repeat accepted work.

Discover with `colabmgr batch list --json`. Use `colabmgr wait --batch BATCH --timeout 30m --json` and `colabmgr recap --batch BATCH --metric NAME --json`. Declare `project`, `purpose`, `variant`, numeric `seed` and a flat JSON `result_path` (up to 64 KiB). Pass the real seed in the training arguments. Check job, file and metric status separately. Only combine comparable measurements from distinct seeds. Verify the evaluation protocol before drawing conclusions.

## Share ownership

- Check `colabmgr followup list --json` and `followup show ID --json` for the current owner and task. Verify the latest job before acting, including when woken from an old message.
- With ordinary alerts off, use `colabmgr followup register ID --owner OWNER --action TEXT --context TEXT --json`. Owners are `codex`, `claude-code` and `antigravity`. Keep notes free of secrets. Use `followup transfer ID --owner OWNER` to hand over and `followup stop ID` to end delivery. Neither stops training.
- Registration and transfer default to silent. Use a background wait when your harness supports it. For a requested wake in the current Codex chat add `--wake`. For lab-only delivery use `--wake-on-lab` in a supported desktop chat. GPUOps handles lab delivery. Claude Code Desktop and Antigravity adapters are experimental. Check `delivery` and investigate unknown outcomes before retrying.

## Compare time and cost

- Read `colabmgr cost ID --json` for the Colab sessions, or filter by project or batch. Check sample coverage and uncertainty. CU figures are estimates. Missing rates, shared accounts and lab time cannot be charged to this run from those samples.
- Use `colabmgr benchmark --project PROJECT --json` for observed medians and ranges per 1,000 training steps. Use distinct variants for workloads that differ despite identical filenames. For a requested priority, preview `route MANIFEST --optimize time` or `--optimize cost`. Report the evidence, fallback reason and permitted order before choosing a model. Keep account and budget constraints.

## GPU queue

Use `--gpu G4` for a strict request or `--gpu G4,A100` for ordered alternatives. The submission flag `--wait 2h` limits queue time including other jobs on that account. GPUs default to six hours, CPU to one round. Use `--wait 0` for one round. Check `colabmgr queue --json` for positions and retries. Use `colabmgr cancel ID --json` to withdraw pending requests and confirm with `job`.

For the first available GPU across approved, funded accounts, submit one experiment with `colabmgr submit FILE --race ALIAS1 ALIAS2 ALIAS3 --gpu A100 --wait 2h --json`. The first match launches the trainer. Other assignments may briefly incur charges before release. Inspect `queue.winner` and `queue.requests`. Never add accounts to bypass a service restriction. Budget destinations require explicit `--alternates`.

## Large checkpoints

- For a trainer writing one checkpoint file, use `checkpoint_interval_seconds` and/or `checkpoint_interval_steps` to limit intermediate downloads. The first and final new versions take priority. A longer interval increases potential rollback on a lost runtime.
- Set `checkpoint_dir` to an existing writable absolute directory on the controller for mounted storage. Keep it mounted and allow room for both files during a download. The Colab client still buffers the whole file.
- Review `checkpoint_sync` and `effective_save_minutes` in the brief. Allow time for serialization and upload too. Confirm `restored_step` from a trainer's initial `restore` progress report, or inspect the restore log.

## Checkpoints and GPUOps

Follow the [trainer contract](https://github.com/OHHHHHHei/ColabManager/blob/main/docs/experiments.md). Publish complete checkpoints at `COLABMGR_CHECKPOINT`. Check `COLABMGR_STOP` after safe steps, save and exit 75 on request. Emit cumulative `GPUOPS_PROGRESS`, starting a resumed session with phase `restore` after loading the checkpoint. Allow enough time for silent stages and transfers. After `stall_minutes` (default 30) without progress, the controller requests a save. Use `null` for intentionally quiet trainers when appropriate. After `grace_minutes` (default 5) it can stop training and release. Three failed final sync attempts also trigger release. Unsynced files can be lost.

For authorized account handoff use `colabmgr submit FILE --account A --alternates B C --json`, a CU reserve, a save window and a trainer supporting checkpoint resume. Configure a prepared lab host only within scope. The controller downloads the checkpoint and releases the VM before reporting a budget pause.

1. Run `colabmgr plan ID --json` for a released budget pause with a usable checkpoint. A depleted source, including confirmed loss during a budget pause, can offer only the configured lab.
2. Choose a ready account, normally `recommended_account`, with `colabmgr resume ID --account ALIAS --json`. Check the restored step in the logs. If the plan offers `lab_host`, use `colabmgr resume ID --lab --foreground --json` for GPUOps acceptance. Follow either with `wait` on the same ID.
3. If no eligible destination is offered, preserve the checkpoint and report the reason. Busy accounts, failed queries, service refusals and queue expiry have separate causes. Stay within the existing authorization.
