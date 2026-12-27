# Colab cost and training performance

Use local run records to answer two questions. How much Colab time and compute did an experiment use? Which of the allowed GPUs has historically trained the same workload faster or with fewer compute units (CU)?

## Read local evidence

```sh
colabmgr cost --since 7d --project linear --json
colabmgr cost --batch fit --json
colabmgr benchmark linear-demo linear-seed-29 --json
colabmgr benchmark --batch fit --json
```

Both commands are read-only and work offline. Choose run IDs or a batch. The usual `--account`, `--project`, `--status` and `--since` filters select whole runs. For example, `--since 7d` includes the entire history of runs updated within seven days, including earlier sessions. With no filters, the commands use all local records.

### Cost

`cost` returns `total`, `projects` and `jobs`. A job's `details` are in session order. A restored checkpoint starts a new session within the same job.

| Field | Interpretation |
| --- | --- |
| `estimated_cu` | Mean sampled CU per hour × observed runtime seconds ÷ 3,600. This is a planning estimate. Google determines the actual debit. |
| `runtime_seconds` | From assignment (`staging`) to confirmed release, including file transfers and setup. An active or lost session stops at its last observed usage sample. |
| `queue_seconds` | Time in the local queue through allocation or cancellation. Concurrent requests count once. Waiting jobs include elapsed time so far. |
| `training_seconds` | Difference between the first and last advancing training reports in the same phase. If the trainer's clock includes validation or saving between those reports, that time counts too. |
| `interruption_rate` | Unexpected instance losses divided by finished Colab training sessions. A budget pause or manual save counts as a finished session without a loss. |

Use `*_samples` alongside `sessions` to check coverage. Totals sum the sessions that have evidence for each quantity. A missing subtotal is `null`. For example, if `estimated_cu_samples` is 2 for three sessions, the estimate covers two sessions. Individual rows explain uncertainty with `single_sample`, `sample_mean`, `last_observation`, `shared_account`, `rate_unknown` or `duration_unknown`.

The monitor averages positive rates observed with a single assignment. If a usage sample reports multiple assignments, the account rate cannot be attributed to one experiment and the session's CU values stay unknown. Older records may have just a final rate or lack timing evidence. Sampling can miss changes between polls. Idle time before a delayed release can affect cost. These reports cover the selected Colab sessions. They exclude GPUOps execution and any brief extra allocations released after a parallel request.

### Benchmark

`benchmark` compares finished sessions by project, script, purpose, variant, input filenames, arguments and actual hardware. A declared seed can vary via `--seed N` or `--seed=N`. Use a distinct `variant` when changing the model, dataset, batch size or step definition. Filenames alone cannot establish identical inputs. The report includes run IDs for inspection and omits raw argument values.

Emit [GPUOps progress](https://github.com/OHHHHHHei/GPUOps/blob/main/docs/PROGRESS.md) at the restored count, periodically during training and at completion. Use a cumulative step counter and one elapsed-time baseline for a phase named `training`, `train` or `fit`. A session needs two compatible observations with increasing counter and elapsed time. Steps completed before a resume are excluded from that session's delta. Recomputed steps after an interruption represent real work.

Each group reports the median of the observed session values, sample counts and the minimum-to-maximum range for multiple samples.

- `seconds_per_1k_steps` measures elapsed training seconds × 1,000 ÷ observed steps.
- `cu_per_1k_steps` applies that session's sampled hourly rate to those training seconds. Setup and transfers outside that interval are excluded.

Missing observations stay `null`. A single sample can guide a choice but says little about variability.

## Recommend a GPU

```sh
colabmgr route examples/linear.json --gpu T4,L4 --optimize cost --dry-run --json
colabmgr route examples/linear.json --gpu T4,L4 --optimize time --dry-run --json
```

`route` reads live account eligibility and budget without allocating a runtime. With no `--optimize`, the usual hardware preference order applies. `cost` prefers lower median CU per 1,000 steps. `time` prefers lower median seconds per 1,000 steps. Neither predicts queue delay.

The `optimization` object shows the metric, per-model evidence, resulting order and reason. With `matched_history`, every requested model has a matching sample. Ties keep the requested order. With `incomplete_history` or `single_model`, the original order stays in place. Optimization cannot add a GPU, bypass reservations or override the budget and expected-duration checks.

Read `recommended_account` and `recommended_hardware` before submitting. Capacity and account balances can change. A route recommendation leaves the manifest and scheduler unchanged.
