#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm


DEFAULT_EVAL_ROOT = Path("/capstor/scratch/cscs/fraji/datasets/ggpt_preprocessed_data/eval_main6")


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Backfill missing GGPT-SfM track_length_ratio score maps in an eval root. "
            "This writes regular sfm_dlt_outputs.bin copies only for scenes whose linked "
            "source payload predates the score channel."
        )
    )
    parser.add_argument("--eval-root", default=str(DEFAULT_EVAL_ROOT))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Also rewrite regular eval-root payload files that are missing the score.",
    )
    return parser.parse_args()


def _iter_scene_dirs(eval_root: Path):
    for dataset_dir in sorted(eval_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        for scene_dir in sorted(dataset_dir.iterdir()):
            if scene_dir.is_dir() and (scene_dir / "sfm_dlt_outputs.bin").is_file():
                yield dataset_dir.name, scene_dir


def _backfill_payload(payload, *, scene_label):
    if not isinstance(payload, dict):
        raise ValueError(f"{scene_label}: expected dict sfm_dlt payload")
    point_masks = payload.get("point_masks")
    if not torch.is_tensor(point_masks) or point_masks.ndim != 3:
        raise ValueError(
            f"{scene_label}: expected point_masks [V,H,W], got "
            f"{None if not torch.is_tensor(point_masks) else tuple(point_masks.shape)}"
        )
    point_score_variants = payload.get("point_score_variants")
    if not isinstance(point_score_variants, dict):
        raise ValueError(f"{scene_label}: missing point_score_variants")
    if "track_length_ratio" in point_score_variants:
        return payload, False, None

    num_views = int(point_masks.shape[0])
    fill_value = min(1.0, 2.0 / float(max(1, num_views)))
    payload = dict(payload)
    payload["point_score_variants"] = dict(point_score_variants)
    payload["point_score_variants"]["track_length_ratio"] = point_masks.float() * fill_value

    sparse_variants = payload.get("sfm_points_score_variants")
    sparse_points = payload.get("sfm_points_world")
    if isinstance(sparse_variants, dict) and "track_length_ratio" not in sparse_variants:
        payload["sfm_points_score_variants"] = dict(sparse_variants)
        if torch.is_tensor(sparse_points) and sparse_points.ndim == 2:
            payload["sfm_points_score_variants"]["track_length_ratio"] = torch.full(
                (int(sparse_points.shape[0]),),
                fill_value,
                dtype=torch.float32,
            )
        else:
            payload["sfm_points_score_variants"]["track_length_ratio"] = torch.zeros(
                (0,),
                dtype=torch.float32,
            )
    return payload, True, {"fill_value": fill_value, "num_views": num_views}


def main():
    args = _parse_args()
    eval_root = Path(args.eval_root).expanduser().resolve()
    if not eval_root.is_dir():
        raise ValueError(f"eval root does not exist: {eval_root}")

    records = []
    scene_dirs = list(_iter_scene_dirs(eval_root))
    for dataset_name, scene_dir in tqdm(scene_dirs, desc="backfill track_length_ratio"):
        path = scene_dir / "sfm_dlt_outputs.bin"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        payload, changed, meta = _backfill_payload(
            payload,
            scene_label=f"{dataset_name}/{scene_dir.name}",
        )
        if not changed:
            continue
        if path.exists() and not path.is_symlink() and not args.overwrite:
            raise ValueError(f"{path} is a regular file; rerun with --overwrite to modify it")
        tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        torch.save(payload, tmp_path)
        if path.exists() or path.is_symlink():
            path.unlink()
        os.replace(tmp_path, path)
        records.append(
            {
                "dataset_name": dataset_name,
                "scene_name": scene_dir.name,
                "path": str(path),
                **meta,
            }
        )

    record_path = eval_root / "score_backfills.json"
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "score_name": "track_length_ratio",
                "policy": (
                    "For old eval payloads without track_length_ratio, valid dense DLT "
                    "points are assigned the minimum possible DLT track support 2/num_views; "
                    "invalid points remain 0."
                ),
                "num_backfilled": len(records),
                "records": records,
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(f"Backfilled {len(records)} scenes; wrote {record_path}")


if __name__ == "__main__":
    main()
