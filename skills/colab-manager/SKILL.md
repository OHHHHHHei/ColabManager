---
name: colab-manager
description: Inspect Colab accounts, queue a GPU job or request the first available GPU across authorized accounts, and monitor silently or select Codex alerts per job. Resume authorized work on a funded Colab account or the configured GPUOps lab.
---

# Colab experiments

Use `colabmgr status --json` from the controller. Add `--with-lab` for GPUOps. Read each account's errors before interpreting missing data. Check `reserved_by` for an existing local experiment and `instances` for live allocations. Handle `account_busy` by inspecting the owner and leaving its work alone. GPU eligibility is separate from actual availability. Budget minutes use account-wide consumption.

Select the account authorized for the project. Never rotate accounts to bypass a limit. For an unregistered or revoked account, let the user run `colabmgr account add ALIAS` or `colabmgr account login ALIAS` in a local terminal. Never ask for a code or keyring contents in chat.

Prepare a JSON file next to the Python script. Minimal fields are `id`, `script` and optional `hardware` (defaults to CPU). Use `args`, `inputs`, `outputs` and `checkpoint` for explicit flat files. Read the [experiment guide](https://github.com/OHHHHHHei/ColabManager/blob/main/docs/experiments.md) for budgets and lab handoff.

For unattended training, use a framework callback to publish a complete checkpoint at the path in `COLABMGR_CHECKPOINT`. Check for file existence at `COLABMGR_STOP` after each safe step. On request save, then exit 75. Emit cumulative `GPUOPS_PROGRESS` records. Configure a named, prepared GPUOps host only within the user's scope.

- Validate with `colabmgr validate FILE --json`. Submit once with `colabmgr submit FILE --account ALIAS --json` and choose chat delivery as described below. A queued response is local acceptance. Keep the ID.
- Read `colabmgr job ID --json` and `colabmgr logs ID --json`. For a lab handoff, use top-level `status` and `lab.job`. Use the returned server and run ID for GPUOps follow-ups. `logs ID --colab --json` reads the original Colab tail.
- `colabmgr pause ID --json` requests a cooperative save. Without alternates it can start an existing lab handoff. If the controller stopped, reattach with `colabmgr watch ID --json`. An uncertain allocation or execution calls for inspecting the original job and assignments before taking action.
- External sessions have no managed run ID. Leave them alone. A missing log or idle indicator alone cannot establish completion.

## Choose chat delivery per job

Honor the user's preference. Otherwise choose the mode yourself based on who will check the job.

- When you or another agent are following the job in the background, use `--no-notify` (the default). Check `colabmgr job ID --json` at the next planned check. Handle warnings and pauses directly. Keep routine polls and launch events out of chat. Report results and decisions that need the user.
- When no agent will be checking and a warning, pause, timeout or failure needs follow-up, use `--notify-alerts` in Codex. This skips launch messages. Silent monitoring still saves and releases, but a paused job with alternates needs an agent to run `plan` and `resume`.
- Use `--notify` when the user also wants a launch message. Outside Codex, follow the job through the JSON commands.

Read `notification_mode` in `job`. Change it in place with `colabmgr notifications ID off --json` when taking over background checks, or select `alerts` or `all` when follow-up needs change. Preserve explicit user preferences. Concurrent requests and resumed sessions share the setting. Changing it keeps the current monitor and training process running.

## Waiting for a GPU

Pass `--gpu G4` for a strict request. Use `--gpu G4,A100` only when both are acceptable. Set the user's wait limit with `--wait 2h`, for example. GPU jobs default to six hours, CPU jobs to one round. Use `--wait 0` for one immediate round. The local queue includes time behind other experiments on that account.

Use `colabmgr queue --json` to see positions, attempts and the next retry time. The detached monitor retries and starts training. Do not submit another copy. To withdraw a waiting or allocating job, use `colabmgr cancel ID --json` and confirm the outcome with `job`. Reattach an interrupted monitor with `watch ID`.

With `--notify`, check the run on launch or timeout. A launch notice may arrive after completion. For `timed_out`, report the last queue reason and consider authorized lab options. For `allocation_unknown`, inspect the original account's instances before acting. Neither outcome is a budget handoff.

## First available GPU across accounts

When the user wants the first available GPU across several authorized, funded accounts, submit **one** experiment with `colabmgr submit FILE --race ALIAS1 ALIAS2 ALIAS3 --gpu A100 --wait 2h --json`. Substitute the approved aliases, model and wait limit. Each eligible account enters its own queue concurrently. Never add accounts in response to a service restriction.

Track the single ID with `job ID --json`. Use `queue.winner` to identify the training account. Check `queue.requests` for the other accounts. Already submitted requests can incur a brief charge before automatic release. For `allocation_unknown`, inspect that alias even if training succeeded. Reattach with `watch ID` after interruption. Use `cancel ID` to withdraw all pending requests together. Budget handoff destinations still require explicit `--alternates` and a checkpoint.

## Runtime protection

Before launching, account for the longest silent stage and checkpoint duration. The controller requests a save after `stall_minutes` (default 30) without progress. Set it to `null` for intentionally silent work when appropriate. After `grace_minutes` (default 5) without a trainer exit, the tool can terminate training and release the VM. Three failed final sync attempts also trigger release. Unsynced files can be lost.

An early warning can arrive while the monitor is working. Inspect `job` and `logs`, preserve any saved artifacts and check `released`. Never relaunch a stalled experiment based on the warning. On `stop_timeout`, `output_missing` or `checkpoint_missing`, report the actual failure and available recovery files. A zero trainer exit alone cannot establish successful sync.

## Agent handoff

When the user authorizes multiple funded accounts for one experiment, include exactly those aliases at submission. Use `colabmgr submit FILE --account A --alternates B C --json`. Set the project's CU reserve, save window and optional prepared lab in the manifest. The trainer needs to accept `--resume CHECKPOINT` or its configured equivalent. The monitor retrieves the checkpoint and releases the VM before reporting a pause. Keep the original ID throughout.

On a scheduled check or a ColabManager notice, read `colabmgr job ID --json`. An outdated account or phase means this decision has already passed. Do not repeat it. For a released budget pause, read `colabmgr plan ID --json` and check that the destination suits this experiment. Also check the plan if the instance was lost during a budget pause with zero balance. A depleted source can only resume locally saved state on the configured lab. Follow the user's existing authorization without waiting for another confirmation.

- Resume on a ready account, normally `recommended_account`, with `colabmgr resume ID --account ALIAS --json`. Check the job and logs for restored progress.
- Only when the plan offers `lab_host`, use `colabmgr resume ID --lab --foreground --json`. Register the accepted lab job for GPUOps follow-up in this chat.
- If neither is offered, keep the checkpoint and report the specific obstacle. Do not treat sign-in errors, a busy account, a runtime cutoff or a service refusal as insufficient budget. Honor intentional user pauses.
