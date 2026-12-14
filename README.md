# ColabManager

[简体中文](README.zh-CN.md) · [Experiment guide](docs/experiments.md) · [Agent skill](skills/colab-manager/SKILL.md) · [Contributing](CONTRIBUTING.md)

Manage your own Google Colab accounts from one terminal. See compute-unit balances and eligible GPUs, run Python experiments in dedicated runtimes, and resume a checkpoint on a lab server through [GPUOps](https://github.com/OHHHHHHei/GPUOps).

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

## Try a short CPU experiment

This step creates a real Colab runtime and may consume compute units.

```sh
colabmgr validate examples/cpu.json --json
colabmgr submit examples/cpu.json --account research --json
colabmgr job counter-demo --json
colabmgr logs counter-demo --json
colabmgr history --json
```

The example counts to 16, writes a checkpoint and a result, then releases its runtime. Find downloaded files at the `artifacts` path returned by `job`. Use a fresh `--run-id` for an intentional repeat. A queued response means the local monitor has been launched. See `job` for the actual allocation and execution status.

## How unattended runs work

One local monitor per active experiment tracks a remote execution receipt and periodically copies completed checkpoints. The trainer responds to a save request at a safe step. After it exits and the required artifacts are copied, the monitor releases its own runtime. With a configured lab target, it transfers the saved checkpoint, script and declared inputs over SSH and submits a standard GPUOps job.

Keep the controller online. Sleep interrupts monitoring, transfers and handoff. Colab can reclaim runtimes. Use [the trainer contract](docs/experiments.md) for checkpoint support, cost controls, recovery and a complete handoff example. The optional [Codex skill](skills/colab-manager/SKILL.md) can be installed by copying its directory into `~/.codex/skills/`.

Follow [Colab's resource limits](https://research.google.com/colaboratory/faq.html) and [terms](https://research.google.com/colaboratory/tos_v6.html). Use only your own accounts. The tool does not switch accounts on quota or capacity errors.
