# ColabManager

[简体中文](README.zh-CN.md) · [Experiment guide](docs/experiments.md) · [Agent skill](skills/colab-manager/SKILL.md) · [Contributing](CONTRIBUTING.md)

Manage your own Google Colab accounts from one terminal. Inspect budgets and eligible GPUs, run Python experiments and let an agent resume a saved checkpoint on an authorized Colab account or a [GPUOps](https://github.com/OHHHHHHei/GPUOps) lab server.

ColabManager is an independent, MIT-licensed project. It uses the [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) Python package. Each account has its own system keyring entry. Commands select an alias explicitly and leave the global `colab` login alone.

## Install

Use macOS or Linux, Python 3.12+, [uv](https://docs.astral.sh/uv/), and an unlocked OS keyring. On Linux, configure a working Secret Service keyring for the controller user.

```sh
git clone https://github.com/OHHHHHHei/ColabManager.git
cd ColabManager
uv tool install --python 3.12 .
colabmgr --version
```

## Inspect accounts

```sh
colabmgr account add research
colabmgr account list --json
colabmgr status --json
```

Choose the intended Google account in the browser and paste the authorization code into the local terminal's hidden prompt. Keep codes and credentials out of chat. Add another alias with `colabmgr account add another-name`. Access tokens refresh automatically. Use `account login research` for a revoked grant or `account remove research` to forget this app's local login. Removal leaves the Google-side grant and run history intact.

`status` queries all registered aliases concurrently without allocating a runtime. Use `--account research` for one account or `--with-lab` to include registered GPUOps servers and queues.

- `balance_cu` and `cu_per_hour` apply to the whole account.
- `budget_minutes` estimates time to deplete the balance at the current rate. Zero consumption yields `null`.
- `eligible_gpus` lists models the account can request. Allocation still depends on capacity.
- Each instance has a `managed_run` ID or `null` for external work. A failed lookup produces a field-level error and leaves the other results available.

## Plan, diagnose and recover

```sh
colabmgr route examples/linear.json --dry-run --accounts research second --gpu A100,T4 --json
colabmgr doctor --live --with-lab --since 1d --json
colabmgr events ID --json
colabmgr recover ID --json
```

`route` checks accounts without reserving a runtime. Set `expected_minutes` in the manifest to estimate whether a session can cover training and a save window. Historical CU rates are estimates. Eligibility does not guarantee an available GPU.

`recover` previews the next action. Within the experiment's authorization, `recover ID --apply` can reattach a stopped monitor or retry an unexpected runtime loss once from a downloaded checkpoint on the original account. For a budget pause use `plan`. See [diagnostics and recovery](docs/experiments.md#diagnostics-and-recovery).

## Try a short CPU experiment

This step creates a real Colab runtime and may consume compute units.

```sh
colabmgr validate examples/cpu.json --json
colabmgr submit examples/cpu.json --account research --json
colabmgr wait counter-demo --timeout 5m --json
colabmgr job counter-demo --json
colabmgr logs counter-demo --json
colabmgr history --json
```

The example counts to 16, writes a checkpoint and a result, then releases its runtime. Find downloaded files at the `artifacts` path returned by `job`. Use a fresh `--run-id` for an intentional repeat. A queued response means the local monitor has been launched. See `job` for the actual allocation and execution status.

## Run a pair of seeds

The first command checks both manifests locally. Remove `--dry-run` to schedule two real CPU jobs on one account. To run in parallel, pass two authorized aliases in manifest order.

```sh
colabmgr batch submit fit examples/linear.json examples/linear-29.json --accounts research --wait 10m --dry-run --json
colabmgr wait --batch fit --timeout 15m --json
colabmgr recap --batch fit --metric mse --json
```

The [batch guide](docs/experiments.md#batches-and-results) explains how to inspect a partial submission, group independent seeds, and read a declared result after a GPUOps handoff.

## Follow experiments across sessions

Use the same controller directory from Codex, Claude Code or Antigravity. A new session can find work that needs attention without knowing a run ID.

```sh
colabmgr inbox --json
colabmgr wait run-a run-b --until action --timeout 30m --json
colabmgr job run-a --brief --json
colabmgr logs run-a --tail-bytes 4096 --json
colabmgr history --project speech --since 7d --status paused --json
```

Multiple readers can wait on one monitor. By default, `wait` returns when a job needs intervention or the group finishes. Exit 124 means the observer timed out. Keep the original IDs and check `pending_run_ids`. Ending a wait leaves training and monitoring running. Lab jobs are followed through GPUOps using their original Colab IDs. Use `inbox --with-lab` to include live lab checks.

Read `status`, `cleanup`, `next_action` and `actor` together. A successful trainer can still have an unverified allocation on another account. The [observation guide](docs/experiments.md#read-only-observation) covers the JSON fields, exit codes and log offsets.

Use [event receipts](docs/actions.md) to acknowledge an incident once, record a conclusion with `complete` and let `wait` continue following other jobs. To continue a deliberate pause, check `plan ID` and use `resume ID --same-account` when ready.

[Share a follow-up](docs/followup.md) across Codex, Claude Code and Antigravity. Keep the action and context locally, transfer ownership and optionally wake a supported session. GPUOps handles delivery after a lab handoff.

Use [`cost` and `benchmark`](docs/efficiency.md) to compare observed training time and estimated Colab CU across sessions. To rank the permitted GPU models with comparable historical data, pass `--optimize time` or `--optimize cost` to `route`.

[Checkpoint synchronization](docs/checkpoints.md) supports a time or step interval, a controller-mounted directory and a save window informed by observed transfer speed. The first and final new versions bypass the interval.

## Wait for a GPU

Use `--gpu G4` for a strict request. If both models suit the experiment, use `--gpu G4,A100` to try them in that order. Use your own manifest for the following commands.

```sh
colabmgr validate train.json --gpu G4,A100 --wait 2h --json
colabmgr submit train.json --account research --gpu G4,A100 --wait 2h --no-notify --json
colabmgr queue --account research --json
```

The [local queue](docs/experiments.md#gpu-queue) serves one job at a time per account. The wait limit defaults to six hours for GPUs and zero for CPU. Use `--wait 0` for a single round. A successful allocation starts training automatically. Use `colabmgr cancel ID --json` to withdraw a waiting request. Check `job ID` for confirmation, especially if an allocation was already in flight.

## Choose chat notifications

When the host can wake the agent as a background `wait` exits, keep the default silent mode. The monitor still tracks progress, saves checkpoints and releases the runtime.

| Submit option | Mode | Codex messages |
|---|---|---|
| `--no-notify` or omitted | `off` | None |
| `--notify-alerts` | `alerts` | Warnings, pauses, timeouts and failures |
| `--notify` | `all` | Alerts plus GPU launch notices |

Run `colabmgr notifications ID --json` to read the mode. Use `colabmgr notifications ID off --json` to mute a live job. Replace `off` with `alerts` or `all` to enable delivery. The same setting applies to every account in the race and follows the job through a checkpoint resume. See [notification details](docs/experiments.md#chat-notifications).

## First available GPU across accounts

For one experiment authorized on several funded accounts, submit once with the aliases you want to use.

```sh
colabmgr submit train.json --race research second third --gpu A100 --wait 2h --json
```

Each free, eligible account requests an A100 concurrently. The first matching assignment starts training. The monitor cancels the remaining waits and releases any other instances that arrive. Simultaneous assignments can briefly consume credits on multiple accounts. Inspect `queue.winner` and `queue.requests` with `colabmgr job ID --json`. See [parallel requests](docs/experiments.md#parallel-requests) for cancellation, recovery and budget handoff.

## Agent-assisted budget handoff

For a project with three authorized, funded accounts, run the [PyTorch CPU example](examples/linear.py) from a Codex conversation. Replace the aliases with your own. This creates a real runtime.

```sh
colabmgr submit examples/linear.json --account research --alternates second third --notify-alerts --json
```

At the project's budget threshold the trainer saves, the monitor retrieves the checkpoint and releases the VM, and Codex receives a queued notice. A short run with ample budget will simply finish. To try a cooperative pause yourself, run `colabmgr pause linear-demo --json` while training.

```sh
colabmgr plan linear-demo --json
colabmgr resume linear-demo --account second --json
```

Choose a `ready` alias from the plan. The same run ID keeps the script, inputs, session history and progress. If the plan offers a configured `lab_host`, use `colabmgr resume linear-demo --lab --json` for GPUOps. This can also recover a downloaded checkpoint when the source balance reached zero during a budget pause. See [handoff and recovery](docs/experiments.md#agent-handoff) for details.

## Runtime protection

Agents sharing a controller directory reserve one Colab run per account. Check `reserved_by` in `status` when another agent has claimed an alias. Existing external runtimes prevent allocation and are left alone.

The monitor requests a save after 30 minutes without observable progress. The trainer has five minutes to stop before forced termination and release. Adjust `stall_minutes` and `grace_minutes` for slow or quiet work. After three unsuccessful final sync attempts, the monitor keeps downloaded artifacts, marks the run failed and releases the runtime. **Unsynced data can be lost.** See [runtime protection](docs/experiments.md#runtime-protection) before starting a long job.

## How unattended runs work

One local monitor per active experiment tracks a remote execution receipt and periodically copies completed checkpoints. The trainer responds to a save request at a safe step. After it exits and the required artifacts are copied, the monitor releases its own runtime. Without `--alternates`, a configured lab can receive an eligible budget or timer pause directly. A manual pause stays paused.

Keep the controller online. Sleep interrupts monitoring, transfers and handoff. Colab can reclaim runtimes. Use [the trainer contract](docs/experiments.md) for checkpoint support, cost controls, recovery and a complete handoff example. The optional [Codex skill](skills/colab-manager/SKILL.md) can be installed by copying its directory into `~/.codex/skills/`.

Follow [Colab's resource limits](https://research.google.com/colaboratory/faq.html) and [terms](https://research.google.com/colaboratory/tos_v6.html). Use only your own accounts. The tool does not switch accounts on quota or capacity errors.
