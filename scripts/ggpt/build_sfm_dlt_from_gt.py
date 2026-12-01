#!/usr/bin/env python3
"""Build a GGPT-train-compatible `sfm_dlt_outputs.bin` from `gt.bin`.

This is intended for smoke / overfit runs where we want to validate the GGPT
training loop on a scene folder without depending on the full upstream GGPT SfM
stack on the current node.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene-dir",
        type=Path,
        required=True,
        help="Scene folder containing at least gt.bin (and typically ff_outputs.bin).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing sfm_dlt_outputs.bin.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    scene_dir = args.scene_dir
    gt_path = scene_dir / "gt.bin"
    out_path = scene_dir / "sfm_dlt_outputs.bin"

    if not gt_path.is_file():
        raise FileNotFoundError(f"Missing gt.bin: {gt_path}")
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"{out_path} already exists; pass --overwrite to replace it")

    gt = torch.load(gt_path, map_location="cpu")
    required = ["points", "point_masks"]
    missing = [k for k in required if k not in gt]
    if missing:
        raise KeyError(f"gt.bin missing keys: {missing}")

    geo = {
        "points": gt["points"].float(),
        "point_masks": gt["point_masks"].bool(),
    }
    if "extrinsics" in gt and gt["extrinsics"] is not None:
        geo["extrinsics"] = gt["extrinsics"].float()
    if "intrinsics" in gt and gt["intrinsics"] is not None:
        geo["intrinsics"] = gt["intrinsics"].float()

    torch.save(geo, out_path)
    print(f"[build_sfm_dlt_from_gt] wrote {out_path}")


if __name__ == "__main__":
    main()
