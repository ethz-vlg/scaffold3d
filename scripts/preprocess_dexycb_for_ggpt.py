"""Export the middle and last frames of ten DexYCB sequences in GGPT format.

The 4a, 4b and 4c splits use camera IDs 0–3, 2–5 and 4–7, respectively.
For the lt2m variants, add --max_depth_m 2.0 and choose a separate output:
    python scripts/preprocess_dexycb_for_ggpt.py --views 2,3,4,5 --max_depth_m 2.0 \
        --out_root datasets/ggpt_datasets/ood_data/dexycb_lt2m_4b
"""

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ScenePick:
    seq_name: str
    frame_idx: int
    tag: str


def _parse_views(s: str) -> list[int]:
    out: list[int] = []
    for x in s.split(","):
        x = x.strip()
        if x == "":
            continue
        out.append(int(x))
    if len(out) == 0:
        raise ValueError("views list is empty")
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate view ids in {out}")
    if min(out) < 0:
        raise ValueError(f"view ids must be >=0, got {out}")
    return out


def _list_sequences(src_root: Path, limit: int) -> list[str]:
    seqs = sorted(
        [
            p.name
            for p in src_root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and not p.name.startswith("_")
        ]
    )
    if len(seqs) == 0:
        raise RuntimeError(f"no sequences found in {src_root}")
    if limit > 0:
        seqs = seqs[:limit]
    return seqs


def _count_frames_in_view(view_root: Path) -> int:
    rgb_dir = view_root / "rgb"
    dep_dir = view_root / "depth"
    if rgb_dir.is_dir() is False:
        raise FileNotFoundError(f"missing {rgb_dir}")
    if dep_dir.is_dir() is False:
        raise FileNotFoundError(f"missing {dep_dir}")
    rgb = sorted([p for p in rgb_dir.iterdir() if p.is_file()])
    dep = sorted([p for p in dep_dir.iterdir() if p.is_file()])
    if len(rgb) == 0:
        raise RuntimeError(f"no rgb frames in {rgb_dir}")
    if len(rgb) != len(dep):
        raise AssertionError(f"rgb/depth frame count mismatch in {view_root}: {len(rgb)} vs {len(dep)}")
    return len(rgb)


def _collect_scene_picks(src_root: Path, seq_names: list[str], views: list[int]) -> list[ScenePick]:
    picks: list[ScenePick] = []
    for seq_name in seq_names:
        seq_root = src_root / seq_name
        frame_counts: list[int] = []
        for v in views:
            view_root = seq_root / f"view_{v:02d}"
            if view_root.is_dir() is False:
                raise FileNotFoundError(f"missing view folder: {view_root}")
            frame_counts.append(_count_frames_in_view(view_root))
        if len(set(frame_counts)) != 1:
            raise AssertionError(f"inconsistent frame counts for {seq_name}: {frame_counts}")
        n_frames = frame_counts[0]
        mid = n_frames // 2
        last = n_frames - 1
        picks.append(ScenePick(seq_name=seq_name, frame_idx=mid, tag="mid"))
        picks.append(ScenePick(seq_name=seq_name, frame_idx=last, tag="last"))
    return picks


def _load_view_frame(seq_root: Path, view_id: int, frame_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    view_root = seq_root / f"view_{view_id:02d}"
    rgb_files = sorted([p for p in (view_root / "rgb").iterdir() if p.is_file()])
    dep_files = sorted([p for p in (view_root / "depth").iterdir() if p.is_file()])
    if frame_idx < 0 or frame_idx >= len(rgb_files):
        raise IndexError(f"frame_idx out of range for {view_root}: {frame_idx} (n={len(rgb_files)})")
    if len(rgb_files) != len(dep_files):
        raise AssertionError(f"rgb/depth count mismatch in {view_root}")

    rgb = cv2.imread(str(rgb_files[frame_idx]), cv2.IMREAD_COLOR)
    if rgb is None:
        raise RuntimeError(f"failed to read {rgb_files[frame_idx]}")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    depth_mm = cv2.imread(str(dep_files[frame_idx]), cv2.IMREAD_UNCHANGED)
    if depth_mm is None:
        raise RuntimeError(f"failed to read {dep_files[frame_idx]}")
    if depth_mm.ndim != 2:
        raise AssertionError(f"depth must be HxW, got {depth_mm.shape} at {dep_files[frame_idx]}")
    depth_m = depth_mm.astype(np.float32) / 1000.0

    params = np.load(view_root / "intrinsics_extrinsics.npz")
    if "intrinsics" not in params or "extrinsics" not in params:
        raise AssertionError(f"intrinsics_extrinsics.npz missing expected keys in {view_root}")
    K = params["intrinsics"].astype(np.float32)[:3, :3]
    w2c = params["extrinsics"].astype(np.float32)
    if K.shape != (3, 3):
        raise AssertionError(f"bad intrinsics shape {K.shape} in {view_root}")
    if w2c.shape != (4, 4):
        raise AssertionError(f"bad extrinsics shape {w2c.shape} in {view_root}")

    return rgb, depth_m, K, w2c


def _truncate_far_depth(depth_m: np.ndarray, max_depth_m: float) -> tuple[np.ndarray, dict]:
    if depth_m.ndim != 2:
        raise AssertionError(f"depth must be HxW, got {depth_m.shape}")
    out = depth_m.copy()
    valid_before = np.isfinite(out) & (out > 0)
    clipped = valid_before & (out > float(max_depth_m))
    out[clipped] = 0.0
    valid_after = np.isfinite(out) & (out > 0)
    stats = {
        "valid_depth_before": int(valid_before.sum()),
        "valid_depth_after": int(valid_after.sum()),
        "valid_depth_clipped_far": int(clipped.sum()),
        "valid_depth_retained_frac": float(valid_after.sum() / max(int(valid_before.sum()), 1)),
        "max_depth_m": float(max_depth_m),
    }
    return out, stats


def _compute_common_center_crop_from_intrinsics(
    Ks: list[np.ndarray],
    width: int,
    height: int,
) -> tuple[int, int, list[tuple[int, int]]]:
    if len(Ks) == 0:
        raise AssertionError("Ks must be non-empty")
    rounded_centers: list[tuple[int, int]] = []
    half_ws: list[int] = []
    half_hs: list[int] = []
    for idx, K in enumerate(Ks):
        cx = float(K[0, 2])
        cy = float(K[1, 2])
        if np.isfinite(cx) is False or np.isfinite(cy) is False:
            raise AssertionError(f"non-finite principal point in view idx={idx}: ({cx}, {cy})")
        cxi = int(round(cx))
        cyi = int(round(cy))
        if cxi < 0 or cxi >= width:
            raise AssertionError(f"rounded cx out of bounds in view idx={idx}: cxi={cxi}, width={width}")
        if cyi < 0 or cyi >= height:
            raise AssertionError(f"rounded cy out of bounds in view idx={idx}: cyi={cyi}, height={height}")
        rounded_centers.append((cxi, cyi))
        half_ws.append(min(cxi, width - 1 - cxi))
        half_hs.append(min(cyi, height - 1 - cyi))
    half_w = int(min(half_ws))
    half_h = int(min(half_hs))
    if half_w < 1 or half_h < 1:
        raise AssertionError(
            f"degenerate centered crop from intrinsics: half_w={half_w}, half_h={half_h}, "
            f"width={width}, height={height}"
        )
    return half_w, half_h, rounded_centers


def _write_scene(
    out_scene_root: Path,
    src_seq_root: Path,
    seq_name: str,
    frame_idx: int,
    scene_tag: str,
    views: list[int],
    jpeg_quality: int,
    max_depth_m: float | None,
) -> dict:
    images_root = out_scene_root / "images"
    depths_root = out_scene_root / "depths"
    images_root.mkdir(parents=True, exist_ok=True)
    depths_root.mkdir(parents=True, exist_ok=True)

    loaded: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    source_Ks: list[np.ndarray] = []
    source_hw: tuple[int, int] | None = None
    for view_id in views:
        rgb, depth_m, K, w2c = _load_view_frame(src_seq_root, view_id, frame_idx)
        h, w = rgb.shape[:2]
        if source_hw is None:
            source_hw = (h, w)
        elif source_hw != (h, w):
            raise AssertionError(
                f"mixed source image sizes in scene {scene_tag}: {source_hw} vs {(h, w)} for view {view_id}"
            )
        if depth_m.shape != (h, w):
            raise AssertionError(f"depth/image size mismatch in {scene_tag} view {view_id}")
        loaded.append((rgb, depth_m, K, w2c, int(view_id)))
        source_Ks.append(K)

    assert source_hw is not None
    src_h, src_w = source_hw
    half_w, half_h, rounded_centers = _compute_common_center_crop_from_intrinsics(
        Ks=source_Ks,
        width=src_w,
        height=src_h,
    )
    crop_w = int(2 * half_w + 1)
    crop_h = int(2 * half_h + 1)
    centered_cx = float(half_w)
    centered_cy = float(half_h)

    intrinsics: list[np.ndarray] = []
    extrinsics: list[np.ndarray] = []
    frame_meta: list[dict] = []
    image_hw_ref: tuple[int, int] | None = None
    pp_shift_stats: list[dict] = []

    for i, item in enumerate(loaded):
        rgb, depth_m, K, w2c, view_id = item
        cxi, cyi = rounded_centers[i]
        left = int(cxi - half_w)
        top = int(cyi - half_h)
        right = int(left + crop_w)
        bottom = int(top + crop_h)
        if left < 0 or top < 0 or right > src_w or bottom > src_h:
            raise AssertionError(
                f"crop out of bounds for view {view_id}: "
                f"box=({left},{top},{right},{bottom}) src=({src_w},{src_h})"
            )
        rgb = rgb[top:bottom, left:right]
        depth_m = depth_m[top:bottom, left:right]
        K = K.copy()
        K[0, 2] = float(K[0, 2]) - float(left)
        K[1, 2] = float(K[1, 2]) - float(top)

        # Snap principal point to exact crop center. The adjustment is bounded by <=0.5 px
        # because we crop around rounded principal points.
        shift_x = centered_cx - float(K[0, 2])
        shift_y = centered_cy - float(K[1, 2])
        if abs(shift_x) > 0.5001 or abs(shift_y) > 0.5001:
            raise AssertionError(
                f"unexpected large principal-point snap in view {view_id}: "
                f"shift_x={shift_x:.4f}, shift_y={shift_y:.4f}"
            )
        K[0, 2] = centered_cx
        K[1, 2] = centered_cy

        h, w = rgb.shape[:2]
        if image_hw_ref is None:
            image_hw_ref = (h, w)
        elif image_hw_ref != (h, w):
            raise AssertionError(
                f"mixed image sizes in scene {scene_tag}: {image_hw_ref} vs {(h, w)} for view {view_id}"
            )
        if depth_m.shape != (h, w):
            raise AssertionError(f"depth/image size mismatch in {scene_tag} view {view_id}")

        depth_cleanup_stats = None
        if max_depth_m is not None:
            depth_m, depth_cleanup_stats = _truncate_far_depth(depth_m, max_depth_m=float(max_depth_m))

        img_name = f"{i:06d}.jpg"
        dep_name = f"{i:06d}.npy"
        ok = cv2.imwrite(
            str(images_root / img_name),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
        if ok is False:
            raise RuntimeError(f"failed to write image {images_root / img_name}")
        np.save(str(depths_root / dep_name), depth_m.astype(np.float32))

        intrinsics.append(K.astype(np.float32))
        extrinsics.append(w2c.astype(np.float32))
        frame_meta.append(
            {
                "scene_view_index": i,
                "source_view_id": int(view_id),
                "source_frame_index": int(frame_idx),
                "crop_box_xyxy": [int(left), int(top), int(right), int(bottom)],
                "depth_cleanup": depth_cleanup_stats,
            }
        )
        pp_shift_stats.append(
            {
                "source_view_id": int(view_id),
                "snap_shift_x_px": float(shift_x),
                "snap_shift_y_px": float(shift_y),
            }
        )

    intr_arr = np.stack(intrinsics, axis=0).astype(np.float32)
    extr_arr = np.stack(extrinsics, axis=0).astype(np.float32)
    if intr_arr.shape != (len(views), 3, 3):
        raise AssertionError(f"bad intrinsics stack shape: {intr_arr.shape}")
    if extr_arr.shape != (len(views), 4, 4):
        raise AssertionError(f"bad extrinsics stack shape: {extr_arr.shape}")

    np.save(str(out_scene_root / "intrinsics.npy"), intr_arr)
    np.save(str(out_scene_root / "extrinsics.npy"), extr_arr)

    meta = {
        "source_sequence": seq_name,
        "source_frame_index": int(frame_idx),
        "source_frame_tag": scene_tag,
        "num_views": int(len(views)),
        "source_views": [int(v) for v in views],
        "principal_point_mode": "center_crop_and_snap",
        "max_depth_m": None if max_depth_m is None else float(max_depth_m),
        "source_image_hw": [int(src_h), int(src_w)],
        "image_hw": [int(image_hw_ref[0]), int(image_hw_ref[1])],
        "crop_hw": [int(crop_h), int(crop_w)],
        "principal_point_snap_stats": pp_shift_stats,
        "frames": frame_meta,
    }
    with (out_scene_root / "scene_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser("Preprocess DexYCB into GGPT extracted format")
    parser.add_argument("--src_root", type=str, default="datasets/dex-ycb-multiview")
    parser.add_argument("--out_root", type=str, default="datasets/ggpt_datasets/ood_data/dexycb_4a")
    parser.add_argument("--max_sequences", type=int, default=10)
    parser.add_argument("--views", type=str, default="0,1,2,3")
    parser.add_argument("--jpeg_quality", type=int, default=95)
    parser.add_argument(
        "--max_depth_m",
        type=float,
        default=0.0,
        help="If > 0, invalidate depth farther than this threshold in meters by setting it to 0.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    if src_root.is_dir() is False:
        raise FileNotFoundError(f"missing src_root: {src_root}")
    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    views = _parse_views(args.views)
    max_depth_m = float(args.max_depth_m)
    if max_depth_m < 0:
        raise ValueError(f"--max_depth_m must be >= 0, got {max_depth_m}")
    if max_depth_m == 0:
        max_depth_m = None
    seq_names = _list_sequences(src_root, limit=int(args.max_sequences))
    picks = _collect_scene_picks(src_root, seq_names, views)

    summary: list[dict] = []
    for pick in picks:
        scene_name = f"{pick.seq_name}__{pick.tag}__f{pick.frame_idx:05d}"
        out_scene_root = out_root / scene_name
        if out_scene_root.exists():
            raise FileExistsError(f"scene already exists: {out_scene_root} (use --overwrite)")
        meta = _write_scene(
            out_scene_root=out_scene_root,
            src_seq_root=src_root / pick.seq_name,
            seq_name=pick.seq_name,
            frame_idx=pick.frame_idx,
            scene_tag=pick.tag,
            views=views,
            jpeg_quality=int(args.jpeg_quality),
            max_depth_m=max_depth_m,
        )
        summary.append({"scene_name": scene_name, **meta})
        print(f"[done] {scene_name}")

    with (out_root / "_preprocess_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "src_root": str(src_root),
                "out_root": str(out_root),
                "max_sequences": int(args.max_sequences),
                "views": [int(v) for v in views],
                "max_depth_m": None if max_depth_m is None else float(max_depth_m),
                "num_scenes": len(summary),
                "scenes": summary,
            },
            f,
            indent=2,
        )
    print(
        f"Finished. scenes={len(summary)} "
        f"(expected {2 * len(seq_names)} from middle+last over {len(seq_names)} sequences)"
    )


if __name__ == "__main__":
    main()
