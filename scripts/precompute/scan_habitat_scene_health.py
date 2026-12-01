#!/usr/bin/env python3
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np
from tqdm import tqdm


@dataclass
class SceneHealth:
    scene_key: str
    valid_views: int
    missing_views: int
    invalid_pose_views: int
    zero_depth_views: int
    low_valid_pixel_views: int
    unreadable_depth_views: int

    @property
    def any_missing_files(self) -> bool:
        return self.missing_views > 0

    @property
    def is_bad(self) -> bool:
        return self.any_missing_files or self.valid_views < self.min_required_views  # type: ignore[attr-defined]


ROOT: Path
MIN_VALID_VIEWS: int
MIN_VALID_PIXELS: int


def _init_worker(root: str, min_valid_views: int, min_valid_pixels: int) -> None:
    global ROOT, MIN_VALID_VIEWS, MIN_VALID_PIXELS
    ROOT = Path(root)
    MIN_VALID_VIEWS = int(min_valid_views)
    MIN_VALID_PIXELS = int(min_valid_pixels)


def _load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def _scan_scene(scene_key: str) -> dict:
    scene_key = str(scene_key).strip().replace("\\", "/")
    scene_dir, key = scene_key.rsplit("/", 1)
    base = ROOT / scene_dir

    valid_views = 0
    missing_views = 0
    invalid_pose_views = 0
    zero_depth_views = 0
    low_valid_pixel_views = 0
    unreadable_depth_views = 0

    for view_idx in range(1, 6):
        image_path = base / f"{key}_{view_idx}.jpeg"
        depth_path = base / f"{key}_{view_idx}_depth.exr"
        camera_path = base / f"{key}_{view_idx}_camera_params.json"

        if not image_path.is_file() or not depth_path.is_file() or not camera_path.is_file():
            missing_views += 1
            continue

        camera = _load_json(camera_path)
        R = np.asarray(camera["R_cam2world"], dtype=np.float32)
        t = np.asarray(camera["t_cam2world"], dtype=np.float32)
        if not np.isfinite(R).all() or not np.isfinite(t).all():
            invalid_pose_views += 1
            continue

        depth = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
        if depth is None:
            unreadable_depth_views += 1
            continue

        valid_pixels = int((np.isfinite(depth) & (depth > 0)).sum())
        if valid_pixels < MIN_VALID_PIXELS:
            if valid_pixels == 0:
                zero_depth_views += 1
            else:
                low_valid_pixel_views += 1
            continue

        valid_views += 1

    health = SceneHealth(
        scene_key=scene_key,
        valid_views=valid_views,
        missing_views=missing_views,
        invalid_pose_views=invalid_pose_views,
        zero_depth_views=zero_depth_views,
        low_valid_pixel_views=low_valid_pixel_views,
        unreadable_depth_views=unreadable_depth_views,
    )
    setattr(health, "min_required_views", MIN_VALID_VIEWS)
    return asdict(health) | {
        "bad": health.any_missing_files or health.valid_views < MIN_VALID_VIEWS,
        "bad_reason": (
            "missing_files"
            if health.any_missing_files
            else "too_few_valid_views"
            if health.valid_views < MIN_VALID_VIEWS
            else ""
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan Habitat scene-keys for current-root health.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("datasets/mast3r_preprocessed_data/habitat"),
        help="Habitat preprocessed root.",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="File containing scene-keys to scan. Defaults to Habitat_100000_scenes_train.txt under --root.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 8) // 2),
        help="Parallel workers.",
    )
    parser.add_argument(
        "--min-valid-views",
        type=int,
        default=3,
        help="Minimum currently usable views required to keep a scene-key.",
    )
    parser.add_argument(
        "--min-valid-pixels",
        type=int,
        default=1,
        help="Minimum strictly positive finite depth pixels to treat a view as usable.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=None,
        help="Output prefix. Defaults to <root>/Habitat_missing_scene_keys_autoscan_current_root_100000_train.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    split_file = args.split_file or (root / "Habitat_100000_scenes_train.txt")
    out_prefix = args.out_prefix or (root / "Habitat_missing_scene_keys_autoscan_current_root_100000_train")

    with split_file.open("r") as f:
        scene_keys = [line.strip().replace("\\", "/") for line in f if line.strip()]

    bad_records = []
    reason_counter = Counter()
    stats_counter = Counter()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(root), args.min_valid_views, args.min_valid_pixels),
    ) as pool:
        it = pool.map(_scan_scene, scene_keys, chunksize=64)
        for rec in tqdm(it, total=len(scene_keys), desc="habitat-health", unit="scene"):
            if rec["bad"]:
                bad_records.append(rec)
                reason_counter[rec["bad_reason"]] += 1
            stats_counter["missing_views"] += rec["missing_views"]
            stats_counter["invalid_pose_views"] += rec["invalid_pose_views"]
            stats_counter["zero_depth_views"] += rec["zero_depth_views"]
            stats_counter["low_valid_pixel_views"] += rec["low_valid_pixel_views"]
            stats_counter["unreadable_depth_views"] += rec["unreadable_depth_views"]

    txt_path = out_prefix.with_suffix(".txt")
    jsonl_path = out_prefix.with_suffix(".jsonl")
    summary_path = out_prefix.with_suffix(".summary.json")

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with txt_path.open("w") as f:
        for rec in bad_records:
            f.write(f"{rec['scene_key']}\n")

    with jsonl_path.open("w") as f:
        for rec in bad_records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    summary = {
        "root": str(root),
        "split_file": str(split_file),
        "scenes_scanned": len(scene_keys),
        "bad_scene_count": len(bad_records),
        "good_scene_count": len(scene_keys) - len(bad_records),
        "min_valid_views": args.min_valid_views,
        "min_valid_pixels": args.min_valid_pixels,
        "bad_reason_counts": dict(reason_counter),
        "view_issue_totals": dict(stats_counter),
        "outputs": {
            "bad_scene_txt": str(txt_path),
            "bad_scene_jsonl": str(jsonl_path),
        },
    }
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
