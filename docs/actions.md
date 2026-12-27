# Handling an event once

Read `job ID --brief --json` or a row in `wait` or `inbox`. Copy the whole `event_id` as returned. The same observation keeps its ID across reads. A new session or cause produces a different ID.

```bash
colabmgr acknowledge "$event_id" --json
colabmgr complete "$event_id" --summary "Saved the failure log and stopped the experiment." --json
colabmgr events "$id" --json
```

- Act on `first_receipt=true` only. An acknowledged item stays visible in the inbox for handover. Check the current owner and job before taking over unfinished work.
- After acknowledgement or completion, `wait --until action` can follow the rest of a group. It still returns when the whole group settles, including earlier failures in the exit status. A read error can still interrupt the wait.
- Use `complete EVENT_ID --summary TEXT --needs-user` for an unresolved decision. It returns to the inbox with `actor=user`. Record the resolution with another `complete` when known.
- A completed incident leaves the default inbox. Use `inbox --include-completed` to see completed current incidents and `events ID` for previous decisions. Terminal successes and pauses can also have summaries. Keep secrets out of summaries.
- A receipt changes local follow-up only. It cannot stop billing, release a runtime, establish ownership, retry a job or turn a failed trainer into a success. Verify cleanup separately.

## Continue a requested pause

Wait for `paused` and `cleanup=released`. Read `colabmgr plan ID --json`. If the original account is ready and continuation is authorized, run `colabmgr resume ID --same-account --json` once, then wait on the same ID. This also works without alternate accounts. The controller still checks the checkpoint, competing assignments, available budget and hardware. Budget pauses keep their existing destination policy.
