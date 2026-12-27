"""CPU-only checkpoint and progress example. All state fits in a single integer."""

import argparse
import json
import os
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    count = json.loads(args.resume.read_text())["step"] if args.resume else 0
    print(f"Starting from step {count}", flush=True)
    checkpoint = Path(os.getenv("COLABMGR_CHECKPOINT", "checkpoint.json"))
    start = time.monotonic()

    def report(phase: str) -> None:
        record = {
            "phase": phase,
            "current": count,
            "total": args.steps,
            "elapsed_seconds": time.monotonic() - start,
            "timestamp": time.time(),
        }
        print("GPUOPS_PROGRESS", json.dumps(record), flush=True)

    if args.resume:
        report("restore")
    while count < args.steps:
        time.sleep(1)
        count += 1
        report("training")
        temp = checkpoint.with_suffix(".tmp")
        temp.write_text(json.dumps({"step": count}))
        temp.replace(checkpoint)
        stop = os.getenv("COLABMGR_STOP")
        if stop and Path(stop).exists() and count < args.steps:
            print(f"Paused after step {count}", flush=True)
            return 75
    Path("result.json").write_text(json.dumps({"completed": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
