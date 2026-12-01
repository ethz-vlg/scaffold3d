#!/usr/bin/env python3
"""Prepare a GGPT checkpoint for optimizer-state continuation with a fresh LR schedule."""

import argparse
import json
import os
from pathlib import Path

import torch


def _atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Copy a GGPT full-state checkpoint for a new run while preserving "
            "model/optimizer/scaler state, removing the old scheduler state, "
            "and setting optimizer LR fields for a fresh OneCycle schedule."
        )
    )
    parser.add_argument("--src", required=True, help="Source checkpoint path.")
    parser.add_argument("--dst", required=True, help="Destination checkpoint path.")
    parser.add_argument("--max_lr", required=True, type=float, help="New OneCycle max_lr.")
    parser.add_argument("--div_factor", type=float, default=10.0, help="New OneCycle div_factor.")
    parser.add_argument("--final_div_factor", type=float, default=100.0, help="New OneCycle final_div_factor.")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional step counter override. By default the source checkpoint step is preserved.",
    )
    args = parser.parse_args()

    ckpt = torch.load(args.src, map_location="cpu")
    if "optimizer" not in ckpt:
        raise ValueError(f"source checkpoint has no optimizer state: {args.src}")

    old_step = int(ckpt.get("steps", 0))
    new_step = old_step if args.steps is None else int(args.steps)
    ckpt["steps"] = new_step

    had_scheduler = "scheduler" in ckpt
    ckpt.pop("scheduler", None)

    initial_lr = float(args.max_lr) / float(args.div_factor)
    min_lr = initial_lr / float(args.final_div_factor)
    for group in ckpt["optimizer"]["param_groups"]:
        group["lr"] = initial_lr
        group["initial_lr"] = initial_lr
        group["max_lr"] = float(args.max_lr)
        group["min_lr"] = min_lr

    dst = Path(args.dst)
    _atomic_torch_save(ckpt, dst)

    meta = {
        "src": str(Path(args.src).resolve()),
        "dst": str(dst.resolve()),
        "old_step": old_step,
        "new_step": new_step,
        "removed_scheduler": had_scheduler,
        "max_lr": float(args.max_lr),
        "initial_lr": initial_lr,
        "min_lr": min_lr,
        "div_factor": float(args.div_factor),
        "final_div_factor": float(args.final_div_factor),
    }
    meta_path = dst.with_suffix(dst.suffix + ".continuation_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
