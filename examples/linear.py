"""Small CPU training example. Pause at a complete optimizer step."""

import argparse
import json
import os
import time
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    x = torch.linspace(-1, 1, 64).reshape(-1, 1)
    target = 2 * x - 1
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    step = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        print(f"Resumed at step {step}, Adam step {int(optimizer.state[model.weight]['step'])}")

    checkpoint = Path(os.getenv("COLABMGR_CHECKPOINT", "linear.pt"))
    stop = os.getenv("COLABMGR_STOP")
    started = time.monotonic()

    def report(phase: str) -> None:
        progress = {
            "phase": phase,
            "current": step,
            "total": args.steps,
            "elapsed_seconds": time.monotonic() - started,
            "timestamp": time.time(),
        }
        print("GPUOPS_PROGRESS", json.dumps(progress), flush=True)

    if args.resume:
        report("restore")
    while step < args.steps:
        optimizer.zero_grad()
        loss = (model(x) - target).square().mean()
        loss.backward()
        optimizer.step()
        step += 1
        report("fit")
        state = {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}
        temp = checkpoint.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(checkpoint)
        if stop and Path(stop).exists() and step < args.steps:
            return 75
        time.sleep(0.5)  # Give the monitor time to observe this tiny example.

    with torch.no_grad():
        result = {
            "step": step,
            "adam_step": int(optimizer.state[model.weight]["step"]),
            "mse": (model(x) - target).square().mean().item(),
        }
    Path("result.json").write_text(json.dumps(result))
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
