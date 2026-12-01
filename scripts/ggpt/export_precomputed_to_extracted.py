#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export multiview MASt3R precomputed samples into the canonical GGPT "
            "'extracted' scene layout (images/, depths/, intrinsics.npy, extrinsics.npy)."
        )
    )
    parser.add_argument("--in_root", required=True, help="Precomputed sample root with index.jsonl and samples/.")
    parser.add_argument("--out_root", required=True, help="Output root for GGPT extracted scenes.")
    parser.add_argument(
        "--index",
        default=None,
        help="Optional override for the input index.jsonl path.",
    )
    parser.add_argument(
        "--sample_path_base",
        choices=("in_root", "index_dir"),
        default="in_root",
        help=(
            "How to resolve relative rec['sample_path'] entries: "
            "'in_root' preserves the historical behavior; "
            "'index_dir' is for shard-local export with a shard-local index."
        ),
    )
    parser.add_argument("--start_index", type=int, default=0, help="Start record index inside index.jsonl.")
    parser.add_argument("--limit", type=int, default=None, help="Export at most this many scenes.")
    parser.add_argument(
        "--datasets",
        default="",
        help="Optional comma-separated dataset-name filter using record['dataset'] values.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete out_root before exporting.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip scenes that already exist under out_root instead of failing.",
    )
    parser.add_argument(
        "--jpeg_quality",
        type=int,
        default=95,
        help="JPEG quality for exported RGB images.",
    )
    return parser.parse_args()


def _load_records(index_path: Path) -> list[dict]:
    with index_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _select_records(records: list[dict], *, start_index: int, limit: int | None, datasets: set[str]) -> list[dict]:
    selected = records[int(start_index):]
    if datasets:
        selected = [rec for rec in selected if str(rec.get("dataset")) in datasets]
    if limit is not None:
        selected = selected[: int(limit)]
    return selected


def _tensor_img_to_uint8_hwc(img: torch.Tensor) -> np.ndarray:
    if not torch.is_tensor(img):
        img = torch.as_tensor(img)
    img = img.detach().cpu().float()
    if img.ndim != 3 or img.shape[0] != 3:
        raise AssertionError(f"expected CHW image tensor, got shape={tuple(img.shape)}")

    lo = float(img.min())
    hi = float(img.max())
    if -1.001 <= lo and hi <= 1.001:
        img = ((img + 1.0) * 127.5).round()
    elif -0.001 <= lo and hi <= 1.001:
        img = (img * 255.0).round()
    elif -0.001 <= lo and hi <= 255.001:
        img = img.round()
    else:
        raise AssertionError(f"unsupported image range for export: min={lo:.4f}, max={hi:.4f}")

    img = img.clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    return np.ascontiguousarray(img)


def _save_rgb(path: Path, rgb_hwc: np.ndarray, *, jpeg_quality: int) -> None:
    ok = cv2.imwrite(
        str(path),
        cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        raise RuntimeError(f"failed writing image: {path}")


def _to_numpy_f32(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


def _resolve_sample_path(
    *,
    in_root: Path,
    index_path: Path,
    sample_path_str: str,
    sample_path_base: str,
) -> Path:
    sample_path = Path(sample_path_str)
    if sample_path.is_absolute():
        if sample_path.is_file():
            return sample_path
        raise FileNotFoundError(f"absolute sample_path does not exist: {sample_path}")

    if sample_path_base == "in_root":
        candidate = in_root / sample_path
    elif sample_path_base == "index_dir":
        candidate = index_path.parent / sample_path
    else:
        raise ValueError(f"unsupported sample_path_base={sample_path_base!r}")

    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"could not resolve sample_path={sample_path_str!r} using "
        f"sample_path_base={sample_path_base!r} from "
        f"base={str(candidate.parent)!r}"
    )


def _count_files(path: Path) -> int:
    if not path.is_dir():
        return 0
    with os.scandir(path) as it:
        return sum(1 for ent in it if ent.is_file())


def _is_complete_scene_export(scene_root: Path) -> bool:
    if not scene_root.is_dir():
        return False

    required = (
        scene_root / "intrinsics.npy",
        scene_root / "extrinsics.npy",
        scene_root / "scene_meta.json",
    )
    if any(not p.is_file() for p in required):
        return False

    images_root = scene_root / "images"
    depths_root = scene_root / "depths"
    image_count = _count_files(images_root)
    depth_count = _count_files(depths_root)
    if image_count == 0 or depth_count == 0:
        return False

    try:
        with (scene_root / "scene_meta.json").open("r", encoding="utf-8") as f:
            scene_meta = json.load(f)
    except Exception:
        return False

    frames = scene_meta.get("frames")
    if isinstance(frames, list) and len(frames) > 0:
        expected = len(frames)
        if image_count != expected or depth_count != expected:
            return False

    return True


def _export_scene(
    *,
    in_root: Path,
    index_path: Path,
    out_root: Path,
    rec: dict,
    jpeg_quality: int,
    sample_path_base: str,
) -> dict:
    sample_path = _resolve_sample_path(
        in_root=in_root,
        index_path=index_path,
        sample_path_str=rec["sample_path"],
        sample_path_base=sample_path_base,
    )
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    scene_name = str(sample.get("id_str") or rec.get("id_str") or sample_path.stem)
    scene_root = out_root / scene_name
    images_root = scene_root / "images"
    depths_root = scene_root / "depths"
    images_root.mkdir(parents=True, exist_ok=False)
    depths_root.mkdir(parents=True, exist_ok=False)

    intrinsics = []
    extrinsics = []
    frames_meta = []
    for view_idx, view in enumerate(sample["views"]):
        rgb = _tensor_img_to_uint8_hwc(view["img"])

        depth = _to_numpy_f32(view["depthmap"]).copy()
        valid_mask = np.asarray(view["valid_mask"], dtype=bool)
        if depth.shape != valid_mask.shape:
            raise AssertionError(
                f"depth/valid shape mismatch for {scene_name} view {view_idx}: "
                f"{depth.shape} vs {valid_mask.shape}"
            )
        depth[~valid_mask] = 0.0

        K = _to_numpy_f32(view["camera_intrinsics"]).copy()
        cam2world = _to_numpy_f32(view["camera_pose"]).copy()
        if cam2world.shape != (4, 4):
            raise AssertionError(f"bad cam2world shape for {scene_name} view {view_idx}: {cam2world.shape}")
        w2c = np.linalg.inv(cam2world).astype(np.float32)

        img_name = f"{view_idx:06d}.jpg"
        dep_name = f"{view_idx:06d}.npy"
        _save_rgb(images_root / img_name, rgb, jpeg_quality=jpeg_quality)
        np.save(depths_root / dep_name, depth.astype(np.float32))
        intrinsics.append(K)
        extrinsics.append(w2c)
        frames_meta.append(
            {
                "scene_view_index": int(view_idx),
                "source_view_name": rec.get("view_names", [None] * len(sample["views"]))[view_idx]
                if "view_names" in rec
                else None,
                "label": str(view.get("label", "")),
                "instance": str(view.get("instance", "")),
                "dataset": str(view.get("dataset", rec.get("dataset", ""))),
                "true_shape_hw": [int(view["true_shape"][0]), int(view["true_shape"][1])],
            }
        )

    np.save(scene_root / "intrinsics.npy", np.stack(intrinsics, axis=0).astype(np.float32))
    np.save(scene_root / "extrinsics.npy", np.stack(extrinsics, axis=0).astype(np.float32))
    with (scene_root / "scene_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source_precomputed_root": str(in_root),
                "source_sample_path": str(rec["sample_path"]),
                "source_id": int(rec.get("id", sample.get("id", -1))),
                "source_id_str": scene_name,
                "source_dataset": str(rec.get("dataset", "")),
                "source_label": str(rec.get("label", "")),
                "source_instance": str(rec.get("instance", "")),
                "num_views": int(len(sample["views"])),
                "export_layout": "ggpt_extracted",
                "extrinsics_convention": "world_to_camera_opencv",
                "camera_pose_source_convention": "cam2world",
                "frames": frames_meta,
            },
            f,
            indent=2,
        )
    return {
        "scene_name": scene_name,
        "num_views": int(len(sample["views"])),
        "sample_path": str(rec["sample_path"]),
    }


def main() -> int:
    args = _parse_args()
    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    datasets = {s.strip() for s in str(args.datasets).split(",") if s.strip()}

    if not in_root.is_dir():
        raise FileNotFoundError(f"input root does not exist: {in_root}")
    index_path = Path(args.index) if args.index else (in_root / "index.jsonl")
    if not index_path.is_file():
        raise FileNotFoundError(f"missing index.jsonl: {index_path}")

    if out_root.exists():
        if args.overwrite:
            shutil.rmtree(out_root)
        elif not args.skip_existing:
            raise FileExistsError(
                f"output root already exists: {out_root} "
                "(pass --overwrite or --skip_existing)"
            )
    out_root.mkdir(parents=True, exist_ok=True)

    records = _load_records(index_path)
    selected = _select_records(
        records,
        start_index=args.start_index,
        limit=args.limit,
        datasets=datasets,
    )
    exported = []
    skipped_existing = []
    for rec in selected:
        scene_name = str(rec.get("id_str") or Path(rec["sample_path"]).stem)
        scene_root = out_root / scene_name
        if scene_root.exists():
            if args.skip_existing:
                if _is_complete_scene_export(scene_root):
                    skipped_existing.append(scene_name)
                    continue
                print(
                    f"[export_precomputed_to_extracted] removing incomplete existing scene: {scene_root}",
                    flush=True,
                )
                shutil.rmtree(scene_root)
            else:
                raise FileExistsError(f"scene already exists: {scene_root}")
        exported.append(
            _export_scene(
                in_root=in_root,
                index_path=index_path,
                out_root=out_root,
                rec=rec,
                jpeg_quality=args.jpeg_quality,
                sample_path_base=str(args.sample_path_base),
            )
        )
        if len(exported) == 1 or len(exported) % 100 == 0:
            print(f"[export_precomputed_to_extracted] exported {len(exported)}/{len(selected)} scenes")

    meta_path = out_root.parent / f"{out_root.name}__export_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source_root": str(in_root),
                "selected_count": int(len(selected)),
                "exported_count": int(len(exported)),
                "skipped_existing_count": int(len(skipped_existing)),
                "datasets_filter": sorted(datasets),
                "start_index": int(args.start_index),
                "limit": None if args.limit is None else int(args.limit),
                "export_layout": "ggpt_extracted",
                "scenes": exported,
                "skipped_existing": skipped_existing,
            },
            f,
            indent=2,
        )

    print(f"[export_precomputed_to_extracted] done: exported={len(exported)} skipped_existing={len(skipped_existing)}")
    print(f"[export_precomputed_to_extracted] out_root={out_root}")
    print(f"[export_precomputed_to_extracted] meta_path={meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
