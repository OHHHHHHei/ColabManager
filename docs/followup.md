# Hand off an experiment between agents

One follow-up belongs to one local experiment ID. Codex, Claude Code and
Antigravity can share the action and notes when they run as the same user
with the same `COLABMANAGER_HOME`. Registration is silent by default.
It works while the monitor is running and across checkpoint resumes.

```sh
colabmgr followup register trial --owner claude-code \
  --action "Check the saved validation results" \
  --context "Compare against baseline-02 using the same metric" --json
colabmgr followup list --json
colabmgr followup show trial --json
colabmgr wait trial --until action --timeout 30m --json
colabmgr followup transfer trial --owner antigravity --json
colabmgr followup stop trial --json
```

`list` shows ownership and delivery. `show` also returns the action and notes.
Use `job ID --brief` for current execution state. Keep secrets out of action
text and notes. These are stored locally and visible to the local agents.
The trainer receives neither the follow-up nor the session address.

Omit `--owner` when exactly one of `CODEX_THREAD_ID`, `CLAUDE_CODE_SESSION_ID`
and `ANTIGRAVITY_CONVERSATION_ID` identifies the caller. Otherwise choose
`codex`, `claude-code` or `antigravity`. Repeating an identical registration
keeps the existing delivery state. Use `transfer` to change the owner or
replace `--action` or `--context`. Transfer keeps omitted notes and action,
and defaults to silent even if the previous owner enabled wake-ups.

## Choose a single delivery route

An agent with a background wait or a scheduled check can use the silent
route. No additional process or message is needed. Ordinary Codex alerts
and a follow-up are separate choices. If alerts are already enabled,
registration leaves them unchanged. To switch, run
`colabmgr notifications ID off` before registering. To go back, run
`colabmgr followup stop ID`, then opt into alerts from the desired thread.

Use a wake flag only when the user wants a message in the current conversation.

```sh
colabmgr followup register trial --action "Inspect results or a pause" --wake --json
colabmgr followup transfer trial --owner antigravity --wake-on-lab --json
```

| Route | Colab stage | After GPUOps accepts the job |
| --- | --- | --- |
| Default | Local handoff and optional agent-owned wait | Same, using the original experiment ID |
| `--wake` from Codex | One `codex queue` message on a terminal outcome or pause per session | GPUOps follows the accepted lab job |
| `--wake-on-lab` | Silent | GPUOps follows the accepted lab job |

An already finished job is handled at registration. While a job is active,
the original ColabManager monitor dispatches the follow-up when it finishes.
A stopped monitor cannot deliver. The receiver should check the current
owner and job state before acting. Queued messages cannot be recalled.

GPUOps registration uses its published `followup list --run-id` and
`followup register - --json` commands. A conflicting active delivery is
reported and left alone. The registration sends the accepted server and
run ID, the selected target and instructions to read the local handoff.
It requests no email. GPUOps starts its shared macOS checker when needed.
In GPUOps 0.7.2 the supported desktop targets are Codex, Claude Code Desktop
(`CLAUDE_CODE_ENTRYPOINT=claude-desktop`) and Antigravity. The latter two
are experimental. Ordinary Claude Code CLI and local Antigravity jobs can
use their own background wait. A local owner name alone cannot address a
desktop conversation.

`queued` records queue acceptance. `delegated` records the GPUOps group ID.
Use `gpuops followup show GROUP_ID --json` for that group's current state.
If delivery is `unknown`, inspect the destination before attempting another
wake. For lab problems inspect `gpuops followup list --run-id LAB_RUN_ID --json`.
Stopping or transferring a delegated follow-up stops its own group first.
These commands leave the experiment, checkpoint and monitor running.
