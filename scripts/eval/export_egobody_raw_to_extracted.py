#!/usr/bin/env python3

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dust3r.datasets_preprocess.preprocess_egobody import (
    iter_accepted_egobody_raw_samples,
)

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2


def _load_test_recording_target_frames(*, egobody_dir: str, frame_position: float) -> tuple[list[str], dict[str, int]]:
    split_map = {}
    with open(Path(egobody_dir) / "data_splits.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for split_name, rec in row.items():
                if rec:
                    split_map[rec] = split_name

    ordered_rows = []
    seen = set()
    with open(Path(egobody_dir) / "data_info_release.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rec = row["recording_name"]
            if rec in seen:
                continue
            split_name = split_map.get(rec, "unknown")
            if split_name != "test":
                continue
            ordered_rows.append(row)
            seen.add(rec)

    assert ordered_rows, "no EgoBody test recordings found"
    ordered_recordings = []
    target_frames = {}
    for row in ordered_rows:
        rec = row["recording_name"]
        start = int(row["start_frame"])
        end = int(row["end_frame"])
        target = int(round(start + frame_position * (end - start)))
        ordered_recordings.append(rec)
        target_frames[rec] = target
    return ordered_recordings, target_frames


def _compute_common_center_crop_from_intrinsics(
    Ks: list[np.ndarray],
    width: int,
    height: int,
) -> tuple[int, int, list[tuple[int, int]]]:
    rounded_centers = []
    half_ws = []
    half_hs = []
    for idx, K in enumerate(Ks):
        cx = float(K[0, 2])
        cy = float(K[1, 2])
        if not np.isfinite(cx) or not np.isfinite(cy):
            raise AssertionError(f"non-finite principal point at idx={idx}: ({cx}, {cy})")
        cxi = int(round(cx))
        cyi = int(round(cy))
        if cxi < 0 or cxi >= width or cyi < 0 or cyi >= height:
            raise AssertionError(
                f"rounded principal point out of bounds at idx={idx}: ({cxi}, {cyi}) for ({width}, {height})"
            )
        rounded_centers.append((cxi, cyi))
        half_ws.append(min(cxi, width - 1 - cxi))
        half_hs.append(min(cyi, height - 1 - cyi))
    half_w = int(min(half_ws))
    half_h = int(min(half_hs))
    if half_w < 1 or half_h < 1:
        raise AssertionError(f"degenerate centered crop: half_w={half_w}, half_h={half_h}")
    return half_w, half_h, rounded_centers


def _write_scene(
    *,
    out_scene_root: Path,
    recording: str,
    frame_id: int,
    source_scene_name: str,
    pose_mode_name: str,
    selected_views: list[dict],
) -> None:
    scene_name = out_scene_root.name
    if out_scene_root.exists():
        raise FileExistsError(f"scene already exists: {out_scene_root}")
    images_root = out_scene_root / "images"
    depths_root = out_scene_root / "depths"
    images_root.mkdir(parents=True, exist_ok=True)
    depths_root.mkdir(parents=True, exist_ok=True)

    source_hw = (selected_views[0]["rgb"].shape[0], selected_views[0]["rgb"].shape[1])
    for view in selected_views:
        if view["rgb"].shape[:2] != source_hw or view["depth"].shape != source_hw:
            raise AssertionError(f"mixed source shapes in {scene_name}")

    crop_boxes = None
    centered_cx = None
    centered_cy = None
    Ks = [view["K"] for view in selected_views]
    src_h, src_w = source_hw
    half_w, half_h, rounded_centers = _compute_common_center_crop_from_intrinsics(Ks, src_w, src_h)
    centered_cx = float(half_w)
    centered_cy = float(half_h)
    crop_boxes = []
    for (cxi, cyi) in rounded_centers:
        left = int(cxi - half_w)
        top = int(cyi - half_h)
        right = int(left + 2 * half_w + 1)
        bottom = int(top + 2 * half_h + 1)
        crop_boxes.append((left, top, right, bottom))

    intrinsics = []
    extrinsics = []
    frames_meta = []
    for out_idx, view in enumerate(selected_views):
        rgb = view["rgb"]
        depth = view["depth"]
        K = view["K"].copy()
        left, top, right, bottom = crop_boxes[out_idx]
        rgb = rgb[top:bottom, left:right]
        depth = depth[top:bottom, left:right]
        K[0, 2] -= float(left)
        K[1, 2] -= float(top)
        shift_x = centered_cx - float(K[0, 2])
        shift_y = centered_cy - float(K[1, 2])
        if abs(shift_x) > 0.5001 or abs(shift_y) > 0.5001:
            raise AssertionError(
                f"unexpected large principal-point snap in {scene_name} image {view['image_key']}: "
                f"{shift_x:.4f}, {shift_y:.4f}"
            )
        K[0, 2] = centered_cx
        K[1, 2] = centered_cy

        img_name = f"{out_idx:06d}.jpg"
        dep_name = f"{out_idx:06d}.npy"
        ok = cv2.imwrite(
            str(images_root / img_name),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
        )
        if not ok:
            raise RuntimeError(f"failed writing image {images_root / img_name}")
        np.save(depths_root / dep_name, depth.astype(np.float32))
        intrinsics.append(K.astype(np.float32))
        extrinsics.append(np.linalg.inv(view["cam2world"]).astype(np.float32))
        frames_meta.append(
            {
                "scene_view_index": int(out_idx),
                "source_image_key": view["image_key"],
                "source_sub": view["sub"],
                "source_sub_id": int(view["sub_id"]),
                "source_cam_id": int(view["cam_id"]),
                "crop_box_xyxy": [int(left), int(top), int(right), int(bottom)],
            }
        )

    np.save(out_scene_root / "intrinsics.npy", np.stack(intrinsics, axis=0).astype(np.float32))
    np.save(out_scene_root / "extrinsics.npy", np.stack(extrinsics, axis=0).astype(np.float32))
    with (out_scene_root / "scene_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source_dataset": "EgoBody",
                "source_recording": recording,
                "source_scene_name": source_scene_name,
                "source_frame_id": int(frame_id),
                "num_views": int(len(selected_views)),
                "pose_mode": pose_mode_name,
                "principal_point_mode": "center_crop_and_snap",
                "frames": frames_meta,
            },
            f,
            indent=2,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export raw EgoBody test recordings into the canonical GGPT/Yutong extracted layout: "
            "one midpoint-nearest synchronized sample per test recording, all exocentric views, centered principal point."
        )
    )
    parser.add_argument("--egobody_dir", required=True)
    parser.add_argument("--out_root", default="datasets/ggpt_datasets/ood_data/egobody_exo")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    iter_args = argparse.Namespace(
        egobody_dir=str(args.egobody_dir),
        split="test",
        recordings="",
        target_width=0,
        target_height=0,
        depth_scale_m=1.25e-4,
        min_cameras=3,
        max_cameras=5,
        frame_stride=30,
        min_valid_pixels_per_view=2048,
        overlap_points_per_view=4096,
        min_overlap_ratio=0.05,
        max_overlap_ratio=0.98,
        min_baseline_m=0.35,
        max_baseline_m=0.0,
        min_neighbors_in_graph=2,
        pose_mode_probe_points=2048,
        pose_mode_probe_frames=3,
        pose_mode_min_overlap=0.03,
        pose_mode_min_depth_consistency=0.20,
        pose_mode="auto",
    )

    out_root = Path(args.out_root)
    if out_root.exists():
        if args.overwrite:
            shutil.rmtree(out_root)
        else:
            raise FileExistsError(f"output root already exists; pass --overwrite to replace it: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    exported = []
    ordered_recordings, target_frames = _load_test_recording_target_frames(
        egobody_dir=str(args.egobody_dir),
        frame_position=0.5,
    )
    samples_to_export = list(
        iter_accepted_egobody_raw_samples(
            iter_args,
            required_num_views=3,
            selected_recordings=ordered_recordings,
            max_samples_per_recording=1,
            recording_target_frames=target_frames,
        )
    )
    exported_recordings = {sample.recording for sample in samples_to_export}
    missing = [rec for rec in ordered_recordings if rec not in exported_recordings]
    if missing:
        raise RuntimeError(f"no accepted EgoBody sample found for recordings: {missing}")
    samples_to_export = sorted(samples_to_export, key=lambda sample: ordered_recordings.index(sample.recording))

    for sample in samples_to_export:
        selected_views = []
        for view in sample.views:
            selected_views.append(
                {
                    "image_key": view.image_key,
                    "sub": view.sub,
                    "sub_id": int(view.sub_id),
                    "cam_id": int(view.cam_id),
                    "rgb": view.rgb,
                    "depth": view.depth,
                    "K": view.intrinsics,
                    "cam2world": view.cam2world,
                }
            )

        scene_name = f"{sample.recording}__f{int(sample.frame_id):05d}__n{len(selected_views):02d}"
        _write_scene(
            out_scene_root=out_root / scene_name,
            recording=sample.recording,
            frame_id=int(sample.frame_id),
            source_scene_name=sample.source_scene_name,
            pose_mode_name=sample.pose_mode_name,
            selected_views=selected_views,
        )
        exported.append(
            {
                "scene_name": scene_name,
                "recording": sample.recording,
                "frame_id": int(sample.frame_id),
                "num_views": int(len(selected_views)),
                "pose_mode": sample.pose_mode_name,
            }
        )

    if not exported:
        raise RuntimeError("export produced zero EgoBody scenes")

    with (out_root / "export_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source_egobody_dir": str(args.egobody_dir),
                "split": "test",
                "selection_policy": "one midpoint-nearest accepted synchronized sample per test recording",
                "required_num_views": 3,
                "use_all_exo_views": True,
                "frame_stride": 30,
                "recording_frame_position": 0.5,
                "principal_point_mode": "center_crop_and_snap",
                "target_width": 0,
                "target_height": 0,
                "min_cameras": 3,
                "max_cameras": 5,
                "min_valid_pixels_per_view": 2048,
                "overlap_points_per_view": 4096,
                "min_overlap_ratio": 0.05,
                "max_overlap_ratio": 0.98,
                "min_baseline_m": 0.35,
                "max_baseline_m": 0.0,
                "min_neighbors_in_graph": 2,
                "pose_mode": "auto",
                "pose_mode_probe_points": 2048,
                "pose_mode_probe_frames": 3,
                "pose_mode_min_overlap": 0.03,
                "pose_mode_min_depth_consistency": 0.20,
                "num_scenes": int(len(exported)),
                "scenes": exported,
            },
            f,
            indent=2,
        )
    print(f"[EgoBody raw export] scenes: {len(exported)}", flush=True)
    print(f"[EgoBody raw export] output root: {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
