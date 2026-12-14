---
name: colab-manager
description: Inspect Colab accounts, run checkpointed experiments and handle ColabManager budget notices in the original chat. Resume authorized work on a funded Colab account or the configured GPUOps lab.
---

# Colab experiments

Use `colabmgr status --json` from the controller. Add `--with-lab` for GPUOps. Read each account's errors before interpreting missing data. GPU eligibility is separate from actual availability. Budget minutes use account-wide consumption.

Select the account authorized for the project. Never rotate accounts to bypass a limit. For an unregistered or revoked account, let the user run `colabmgr account add ALIAS` or `colabmgr account login ALIAS` in a local terminal. Never ask for a code or keyring contents in chat.

Prepare a JSON file next to the Python script. Minimal fields are `id`, `script` and optional `hardware` (defaults to CPU). Use `args`, `inputs`, `outputs` and `checkpoint` for explicit flat files. Read the [experiment guide](https://github.com/OHHHHHHei/ColabManager/blob/main/docs/experiments.md) for budgets and lab handoff.

For unattended training, use a framework callback to publish a complete checkpoint at the path in `COLABMGR_CHECKPOINT`. Check for file existence at `COLABMGR_STOP` after each safe step. On request save, then exit 75. Emit cumulative `GPUOPS_PROGRESS` records. Configure a named, prepared GPUOps host only within the user's scope.

- Validate with `colabmgr validate FILE --json`. To run, use `colabmgr submit FILE --account ALIAS --json`. A queued response is local acceptance. Keep the ID.
- Read `colabmgr job ID --json` and `colabmgr logs ID --json`. For a lab handoff, use top-level `status` and `lab.job`. Use the returned server and run ID for GPUOps follow-ups. `logs ID --colab --json` reads the original Colab tail.
- `colabmgr pause ID --json` requests a cooperative save. Without alternates it can start an existing lab handoff. If the controller stopped, reattach with `colabmgr watch ID --json`. An uncertain allocation or execution calls for inspecting the original job and assignments before taking action.
- External sessions have no managed run ID. Leave them alone. A missing log or idle indicator alone cannot establish completion.

## Agent handoff

When the user authorizes multiple funded accounts for one experiment, include exactly those aliases at submission. In Codex use `colabmgr submit FILE --account A --alternates B C --notify --json`. Set the project's CU reserve, save window and optional prepared lab in the manifest. The trainer needs to accept `--resume CHECKPOINT` or its configured equivalent. The monitor saves and releases before queuing a pause notice. Keep the original ID throughout.

On a ColabManager notice, read `colabmgr job ID --json`. An outdated account or phase means this decision has already passed. Do not repeat it. For a released budget pause, read `colabmgr plan ID --json` and check that the destination suits this experiment. Follow the user's existing authorization without waiting for another confirmation.

- Resume on a ready account, normally `recommended_account`, with `colabmgr resume ID --account ALIAS --json`. Check the job and logs for restored progress.
- Only when the plan offers `lab_host`, use `colabmgr resume ID --lab --foreground --json`. Register the accepted lab job for GPUOps follow-up in this chat.
- If neither is offered, keep the checkpoint and report the specific obstacle. Do not treat sign-in errors, a busy account, a runtime cutoff or a service refusal as insufficient budget. Honor intentional user pauses.
