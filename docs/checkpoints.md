# Synchronizing large checkpoints

The trainer decides when to save. ColabManager decides which complete versions to download to the controller. Only a successful download protects against loss of the Colab runtime.

## Choose a cadence

This example downloads a new version after 15 minutes or 500 reported steps, whichever comes first.

```json
{
  "id": "decoder-run-03",
  "script": "train.py",
  "checkpoint": "training.pt",
  "checkpoint_interval_seconds": 900,
  "checkpoint_interval_steps": 500,
  "checkpoint_dir": "/Volumes/research/checkpoints",
  "save_minutes": 15,
  "poll_seconds": 60
}
```

Both intervals are optional positive integers. Omit both to download every new version observed at polling time. A shorter interval than the polling period cannot make the controller see more versions.

- The first new version in each session is downloaded immediately. A restored input only counts after the trainer writes a fresh version.
- Time is measured from the last successful download. Steps use the cumulative `current` from `GPUOPS_PROGRESS` at that download. A new phase or a reset counter starts a new baseline with a download. Without comparable samples the time interval applies, or every new version if no timer was configured.
- Once a checkpoint is available locally, the controller skips an intermediate transfer if it would run into the save window. New versions during saving and on any trainer exit bypass the intervals. An already downloaded version is reused. A failed transfer leaves the previous complete file and measurements in place. Final transfers follow the [existing bounded retry and release policy](experiments.md).

Write a complete resumable state to a temporary file beside `COLABMGR_CHECKPOINT`, then replace the target atomically. Follow the [trainer contract](experiments.md) for cooperative stops, exit code 75 and restore flags. A longer interval can increase work lost on unexpected disconnection.

## Store a checkpoint on a mounted volume

Omit `checkpoint_dir` for the usual local artifacts directory. For persistent storage, mount a writable filesystem on the controller and provide an existing absolute directory. Submission creates a new `<checkpoint_dir>/<id>/` directory. Choose an unused ID. Keep the volume mounted while monitoring, recovering and transferring the experiment.

The checkpoint lives at `<checkpoint_dir>/<id>/<checkpoint>`. Outputs and the run record stay in the controller home. Colab resume and GPUOps transfer read that same file directly. Only the flat checkpoint name appears in the trainer command and the GPUOps manifest. The local path remains visible in the controller's full job record and handoff plan.

Allow space for the last complete checkpoint plus an incoming temporary file. The filesystem must support atomic replacement within one directory. Object storage URLs and sharded checkpoints are outside this single-file workflow. The official Colab Contents client still buffers whole files and transfers them through the controller. Check available memory, upload time and download time with a representative checkpoint. A mounted directory does not keep a sleeping controller online.

## Inspect transfer evidence

```sh
colabmgr job decoder-run-03 --brief --json
colabmgr events decoder-run-03 --json
```

`checkpoint_at` records successful completion time. `checkpoint_sync` reports file `bytes`, elapsed `seconds` and `bytes_per_second`. The events view retains the most recent successful transfer per session. `checkpoint_progress` is the progress visible in the associated receipt. For evidence from the restored model, have the trainer emit `GPUOPS_PROGRESS` with phase `restore` and the loaded step before ordinary training output. The next session's brief exposes that observation as `restored_step`.

The controller estimates the next transfer duration using the latest observed checkpoint size and last measured throughput. The effective save window is the larger of `save_minutes` and the estimated transfer duration plus one polling interval. The estimate also informs resume and recovery budget checks. Without a measured rate, the configured window applies. Set `save_minutes` high enough to cover the trainer's own serialization time, a final download and possible network delays. A past transfer rate cannot guarantee completion before the runtime disappears.
