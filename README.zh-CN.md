# ColabManager

[English](README.md) · [实验接入指南](docs/experiments.md) · [Agent 操作说明](skills/colab-manager/SKILL.md)

在一个终端里管理自己的多个 Google Colab 账号，查看余额、消耗速率、可申请的 GPU 和当前实例。训练接近项目预算线时，监控器请求保存断点并通知 Agent，由 Agent 选择已授权的 Colab 账号或 [GPUOps](https://github.com/OHHHHHHei/GPUOps) 实验室服务器续跑。

## 安装与授权

支持 macOS 和 Linux，需要 Python 3.12 及以上版本、[uv](https://docs.astral.sh/uv/) 和可用的系统钥匙串。Linux 控制机需要先配置好 Secret Service。

```sh
git clone https://github.com/OHHHHHHei/ColabManager.git
cd ColabManager
uv tool install --python 3.12 .
colabmgr account add research
colabmgr status --json
```

在浏览器选择正确的账号，把 Google 显示的授权码粘到本地终端。输入时字符不可见。请勿把授权码发给 Agent。一个账号登记一个别名，多个账号可用 `colabmgr account add lab-a lab-b` 逐一授权。

每个账号独立保存凭证，访问令牌会自动刷新。授权失效时使用 `colabmgr account login research`，忘记本地登录使用 `colabmgr account remove research`。原有官方 CLI 登录、本地实验历史和 Google 端授权不会被移除。

## 先估算算力和费用

```sh
colabmgr route examples/linear.json --dry-run --accounts research second --gpu A100,T4 --json
```

`route` 查询指定账号的占用、余额、设备资格和预留额度，并说明推荐或排除的原因。它不会排队或分配实例。清单里填写 `expected_minutes` 后可以估算额度需求和保存前能否跑完。估算采用同机型、单实例的历史消耗速率，显示样本量和范围。没有有效样本时标为未知。资格不能保证现货。

## 批量实验与指标汇总

先在本地预览两个不同种子的 PyTorch 训练。去掉 `--dry-run` 才会提交并消耗算力。一个账号按顺序运行，传两个授权账号时按清单顺序分别提交。

```sh
colabmgr batch submit fit examples/linear.json examples/linear-29.json --accounts research --wait 10m --dry-run --json
colabmgr batch list --json
colabmgr batch show fit --json
colabmgr wait --batch fit --timeout 15m --json
colabmgr recap --batch fit --metric mse --json
```

也可以在单次 `submit` 时加 `--batch fit`。清单用 `result_path` 声明 JSON 指标文件。汇总分别报告程序状态、文件状态和指标，项目、批次、实验目的、变体一致且有至少两个不同种子的有效结果才计算均值和范围。重复种子单列。详见[批次和结果](docs/experiments.md#batches-and-results)。

## 排障与断点恢复

```sh
colabmgr doctor --live --with-lab --since 1d --json
colabmgr events ID --json
colabmgr recover ID --json
```

`doctor` 默认读取本地记录，`--live` 核实 Colab 实例，`--with-lab` 查询 GPUOps。`events` 列出每段运行的阶段和最近下载的断点。下载时的日志进度可能滞后。训练器加载断点后上报 `restore` 进度时，摘要会给出 `restored_step`。

`recover` 默认只给建议。确认符合已有授权后，Agent 可执行 `colabmgr recover ID --apply --json` 接回中断的监控，或在实例意外消失后从本地断点在原账号重试一次。恢复前复查授权、预算与占用。额度暂停继续用 `plan`，人工暂停保持暂停。

在 Mac 的实验清单中设置 `"keep_awake": true`，监控期间会通过系统自带的 `caffeinate` 防止空闲休眠。合盖、主动睡眠、断网和关机仍会中断本地监控。

## 指定 GPU 和排队

用 `--gpu G4` 只等 G4。如果实验在两种卡上都能跑，用 `--gpu G4,A100` 按这个顺序尝试。拿到卡后监控器会直接上传文件并启动训练。以下命令假设你已经准备好 `train.json`。

```sh
colabmgr validate train.json --gpu G4,A100 --wait 2h --json
colabmgr submit train.json --account research --gpu G4,A100 --wait 2h --no-notify --json
colabmgr queue --account research --json
```

GPU 默认最多等 6 小时，CPU 默认不等待。用 `--wait 0` 只试一轮。同一账号按提交顺序排队，只有队首会申请实例。等待账号空闲的时间也计入时限。队列位次只反映本机任务的顺序，Google 的实际供卡时间未知。

用 `colabmgr cancel ID --json` 取消等待，再看 `job ID` 确认结果。如果申请还在途中，监控器会先确认结果，释放迟到的专属实例。已开始训练的任务仍用 `pause` 请求保存。

临时缺卡后依次等待 2、5、10、15 分钟，之后每 15 分钟再试。服务端要求更长冷却时间时按其要求等待。权限或额度受限时停止。申请结果无法核实时保留 `allocation_unknown`，由 Agent 检查。详情见[队列说明](docs/experiments.md#gpu-queue)。

## 让 Agent 静默等待和跨会话接手

Codex、Claude Code 和 Antigravity 可以共用同一台控制机的本地记录。新会话不知道实验 ID 时，先看 `inbox`。需要同时查看已交给 GPUOps 的任务时加 `--with-lab`。

```sh
colabmgr inbox --json
colabmgr wait run-a run-b --until action --timeout 30m --json
colabmgr job run-a --brief --json
colabmgr logs run-a --tail-bytes 4096 --json
colabmgr history --project speech --since 7d --status paused --json
```

多个 Agent 可以同时等待同一组实验。任一任务需要接手或整组结束时，`wait` 返回。退出码 124 表示本次观察超时，可以用原 ID 或 `pending_run_ids` 继续等。退出等待不影响训练、监控和预算保护。拿卡的排队时限由提交时的 `--wait` 单独控制。

摘要里的 `status` 表示任务状态，`cleanup` 表示实例清理情况。主训练成功后，其他账号仍可能需要核查。结合 `next_action`、`actor` 和 `needs_user` 决定下一步。预算暂停后可按 `plan` 检查续跑条件。手动暂停会保持暂停。交给 GPUOps 后，继续用原实验 ID 等待实际结果。

Colab 日志可把上次的 `next_offset` 传给 `--offset`，切换账号后从 0 重新读取。`truncated=true` 表示这次只取回了部分日志。详见[观察命令说明](docs/experiments.md#read-only-observation)。

用 `acknowledge EVENT_ID` 认领待办，`complete EVENT_ID --summary TEXT` 记录结论。等待一组实验时，已认领的旧故障不会挡住其他实验。需要用户决定时加 `--needs-user`。手动暂停后可先看 `plan ID`，再用 `resume ID --same-account` 从原账号续跑。详见[待办与续跑](docs/actions.md)。

[跨会话交接](docs/followup.md)支持 Codex、Claude Code 和 Antigravity。用 `followup register` 登记任务，`followup show` 读取上下文，`followup transfer` 转交。默认静默，实验室阶段可选 GPUOps 唤醒。

用 [`cost` 和 `benchmark`](docs/efficiency.md) 比较不同会话的训练时间、每千步耗时与预估 CU。`route --optimize time` 或 `--optimize cost` 只在允许的 GPU 型号都有可比数据时调整顺序。

[断点同步](docs/checkpoints.md)支持按时间或训练步数下载，指定控制机上的挂载目录，并根据传输速度调整保存窗口。首个和退出时的新断点会优先同步。

## 让 Agent 按任务选择通知

宿主支持后台命令结束后唤回 Agent 时，优先用静默模式配合 `wait`。监控器照常排队、保存断点和释放实例。静默模式本身不会唤醒 Agent，预算暂停后的跨账号续训仍需要 Agent 接手。

| 提交选项 | 模式 | 发到 Codex 会话的消息 |
|---|---|---|
| 省略或 `--no-notify` | `off` | 不发消息 |
| `--notify-alerts` | `alerts` | 预警、暂停、超时、失败 |
| `--notify` | `all` | 上述消息和 GPU 开跑通知 |

运行中可以随时调整，监控器和训练进程继续运行。设置对同一实验的所有并发请求和断点续训生效。

```sh
colabmgr notifications ID --json
colabmgr notifications ID off --json
```

把 `off` 换成 `alerts` 或 `all` 即可恢复相应通知。首次启用消息时需要在 Codex 会话里操作。已进入消息队列的通知无法撤回。

## 多个账号同时申请，先拿到卡的开跑

只提交一次，列出本次实验已获授权且有额度的账号。

```sh
colabmgr submit train.json --race research second third --gpu A100 --wait 2h --json
```

空闲且有资格的账号并行申请 A100。最先拿到目标卡的账号上传文件并启动训练。其他账号停止排队和重试。如果已提交的请求也拿到了卡，监控器会立即释放并核对结果。多台实例短暂并存时可能分别计费。

用 `colabmgr job ID --json` 看 `queue.winner` 和 `queue.requests`，用 `colabmgr cancel ID --json` 一次取消整个实验的等待。`--wait 0` 只试一轮。已有实验保留原来的队列位置。详情见[并行申请](docs/experiments.md#parallel-requests)。

## 让 Agent 接手续训

在 Codex 会话里用自己的账号别名提交[小型 PyTorch 训练](examples/linear.py)。示例会创建真实的 CPU 实例，可能消耗计算额度。

```sh
colabmgr submit examples/linear.json --account research --alternates second third --notify-alerts --json
```

监控器根据账号消耗速度、预留额度 `reserve_cu` 和保存时间 `save_minutes` 决定何时请求保存。训练脚本保存状态并退出后，监控器取回断点、释放实例，再通过 `codex queue` 把消息送回提交时的会话。消息入队后，Agent 在该会话可处理消息时接手。已在后台跟进的 Agent 可以省略通知选项，直接检查任务状态。

短任务在预算充足时会直接完成。想试一次主动暂停，可以在训练期间运行 `colabmgr pause linear-demo --json`。等 `job` 显示 `paused` 后，先查看计划。以下假设 `second` 的状态为 `ready`。

```sh
colabmgr plan linear-demo --json
colabmgr resume linear-demo --account second --json
```

程序复用同一个实验编号、提交时的脚本和输入文件，上传断点并传入 `--resume`。可在 `job` 的 `run.previous` 查看各段进度。各账号的项目预算都不足时，可以用 `colabmgr resume linear-demo --lab --json` 交给实验室。使用时须事先在清单中[配置实验室目标](examples/lab.json)，并确认计划返回了 `lab_host`。

如果在预算保存期间原账号余额已经归零，且旧实例确认释放或消失、本机有已取回的断点，计划只提供配置好的实验室目标。此时无需再次访问 Google。

账号忙、授权失效、GPU 资格未知和查询失败都有单独的原因。服务拒绝分配或强制中断时，工具会保留已取回的断点，停止跨号调度。详见[交接规则](docs/experiments.md#agent-handoff)。

## 异常保护与多 Agent 调度

同一台控制机上共享数据目录的 Agent 可以并行使用不同账号。`status` 的 `reserved_by` 显示队首实验。Google 已报告有其他实例时，允许等待的任务会定期复查，外部实例保持原样。

| 触发条件 | 默认处理 |
|---|---|
| 30 分钟没有训练进展 | 告警并请求保存。优先看 `GPUOPS_PROGRESS` 步数和阶段，未上报时看日志或断点更新。长时间静默任务可调大 `stall_minutes` 或设为 `null` |
| 发出停止请求后 5 分钟仍未退出 | 终止受管训练并回收专属实例。可用 `grace_minutes` 调整宽限期 |
| 退出后缺少必要产物或同步持续失败 | 最多尝试同步 3 次，保留已取回的文件，标记失败并释放实例。未取回的远端文件可能丢失 |
| 实例释放未确认 | 记录告警，继续检查和重试。只有确认实例消失才标记 `released` |

新版本的默认值也适用于未填写这些字段的清单。长步骤或大断点训练请提前调整。单账号任务也可以加 `--notify-alerts`，让 Codex 在异常时收到预警和处理结果。控制机需要保持在线才能执行轮询、文件同步和释放。

## 常用命令

| 命令 | 用途 |
|---|---|
| `colabmgr account list --json` | 查看已登记别名 |
| `colabmgr status --json` | 并行查询所有账号，不创建实例 |
| `colabmgr status --with-lab --json` | 同时查看 GPUOps 注册的服务器及队列 |
| `colabmgr validate examples/cpu.json --json` | 离线检查清单和输入文件 |
| `colabmgr submit examples/cpu.json --account research --json` | 在专属 CPU 实例运行 16 步计数示例，可能消耗额度 |
| `colabmgr job counter-demo --json` | 查看执行状态、进度、断点和本地结果目录 |
| `colabmgr logs counter-demo --json` | 读取当前执行阶段的日志，追加 `--colab` 可查看原 Colab 日志 |
| `colabmgr pause counter-demo --json` | 请求保存并退出。手动暂停不会自动交接给 GPUOps |
| `colabmgr history --json` | 列出本地实验及 GPUOps 续跑编号 |
| `colabmgr watch counter-demo --json` | 本地监控中断后前台接续监控 |

`submit` 默认后台运行，返回 `queued` 表示本地监控已启动。重复实验时用 `--run-id` 指定新编号。用量按账号汇总，可申请型号取决于账号资格，实际分配取决于实时供应。余额预计时长不能保证实例存活。

## 接入自己的训练

把清单和训练脚本放在同一目录。可参考 [CPU 示例](examples/cpu.json)、[支持断点的训练入口](examples/counter.py) 和 [续跑示例](examples/lab.json)。续跑示例需要填写实际的 GPUOps 主机 ID、工作目录和资源需求。GPUOps 根据已有的 SSH 配置和队列策略选择物理 GPU。

训练脚本应定期把完整状态保存到 `COLABMGR_CHECKPOINT` 指向的文件。发现 `COLABMGR_STOP` 指向的文件后，在安全的训练步骤保存并以退出码 75 结束。服务器端默认用 `--resume` 恢复。预算设置依赖训练脚本配合，无法保证费用硬上限。

控制机休眠会暂停本地轮询、文件同步和迁移。大文件通过官方 CLI 的整文件接口传输，请先测量耗时和内存。仅管理自己通过本工具创建的专属实例。请遵守 [Colab 使用限制](https://research.google.com/colaboratory/faq.html)，不要通过账号轮换规避限额。
