---
name: colab-manager
description: Inspect Google Colab account budgets and runtimes, submit and monitor checkpointed experiments, and follow their GPUOps lab handoffs with colabmgr.
---

# Colab experiments

Use `colabmgr status --json` from the controller. Add `--with-lab` for GPUOps. Read each account's errors before interpreting missing data. GPU eligibility is separate from actual availability. Budget minutes use account-wide consumption.

Select the account authorized for the project. Never rotate accounts to bypass a limit. For an unregistered or revoked account, let the user run `colabmgr account add ALIAS` or `colabmgr account login ALIAS` in a local terminal. Never ask for a code or keyring contents in chat.

Prepare a JSON file next to the Python script. Minimal fields are `id`, `script` and optional `hardware` (defaults to CPU). Use `args`, `inputs`, `outputs` and `checkpoint` for explicit flat files. Read the [experiment guide](https://github.com/OHHHHHHei/ColabManager/blob/main/docs/experiments.md) for budgets and lab handoff.

For unattended training, use a framework callback to publish a complete checkpoint at the path in `COLABMGR_CHECKPOINT`. Check for file existence at `COLABMGR_STOP` after each safe step. On request save, then exit 75. Emit cumulative `GPUOPS_PROGRESS` records. Configure a named, prepared GPUOps host only within the user's scope.

- Validate with `colabmgr validate FILE --json`. To run, use `colabmgr submit FILE --account ALIAS --json`. A queued response is local acceptance. Keep the ID.
- Read `colabmgr job ID --json` and `colabmgr logs ID --json`. For a lab handoff, use top-level `status` and `lab.job`. Use the returned server and run ID for GPUOps follow-ups. `logs ID --colab --json` reads the original Colab tail.
- `colabmgr pause ID --json` requests a cooperative save. It can start the configured handoff. If the controller stopped, reattach with `colabmgr watch ID --json`. An uncertain allocation or execution calls for inspecting the original job and assignments before taking action.
- External sessions have no managed run ID. Leave them alone. A missing log or idle indicator alone cannot establish completion.
