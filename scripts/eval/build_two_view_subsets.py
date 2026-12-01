#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ggpt_evaluation.dataset_specs import DATASETS
from ggpt_evaluation.utils.gt_overlap import _ensure_intrinsics_3x3, _ensure_w2c_4x4


TARGET_DATASETS = [
    "scannetpp_4",
    "eth3d_4",
    "tandt_4",
    "4ddress",
    "mvdvrk",
]

TARGET_DATASET_TO_OUTPUT_REL = {
    "scannetpp_4": "ind_data/scannetpp/2",
    "eth3d_4": "ind_data/eth3d/2",
    "tandt_4": "ind_data/tandt/2",
    "4ddress": "ood_data/4ddress_2",
    "mvdvrk": "ood_data/mvdvrk_2",
}


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def _load_scene(scene_dir: Path) -> tuple[list[Path], np.ndarray, np.ndarray, list[np.ndarray]]:
    images = sorted((scene_dir / "images").glob("*.jpg"))
    if len(images) == 0:
        raise FileNotFoundError(f"no images found under {scene_dir / 'images'}")
    intrinsics = np.load(scene_dir / "intrinsics.npy")
    extrinsics = np.load(scene_dir / "extrinsics.npy")
    depths = [np.load(scene_dir / "depths" / f"{p.stem}.npy") for p in images]
    if intrinsics.shape[0] != len(images):
        raise AssertionError(
            f"intrinsics/image count mismatch for {scene_dir}: {intrinsics.shape[0]} vs {len(images)}"
        )
    if extrinsics.shape[0] != len(images):
        raise AssertionError(
            f"extrinsics/image count mismatch for {scene_dir}: {extrinsics.shape[0]} vs {len(images)}"
        )
    if len(depths) != len(images):
        raise AssertionError(f"depth/image count mismatch for {scene_dir}")
    return images, intrinsics, extrinsics, depths


def _world_points_from_depth(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics_w2c: torch.Tensor,
) -> torch.Tensor:
    h, w = depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=torch.float32),
        torch.arange(w, device=depth.device, dtype=torch.float32),
        indexing="ij",
    )
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    z = depth
    x = (xs - cx) / fx * z
    y = (ys - cy) / fy * z
    pts_cam = torch.stack([x, y, z], dim=-1)
    w2c = _ensure_w2c_4x4(extrinsics_w2c.unsqueeze(0))[0].to(depth.device)
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    c2w_R = R.t()
    c2w_t = -(c2w_R @ t)
    return torch.einsum("ij,hwj->hwi", c2w_R, pts_cam) + c2w_t


def _downsample_depth_and_intrinsics(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    *,
    max_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if int(max_dim) <= 0:
        raise ValueError(f"max_dim must be > 0, got {max_dim!r}")
    h, w = depth.shape
    cur_max = max(int(h), int(w))
    if cur_max <= int(max_dim):
        return depth, intrinsics
    scale = float(max_dim) / float(cur_max)
    new_h = max(1, int(round(float(h) * scale)))
    new_w = max(1, int(round(float(w) * scale)))
    depth_ds = F.interpolate(
        depth.unsqueeze(0).unsqueeze(0),
        size=(new_h, new_w),
        mode="nearest",
    ).squeeze(0).squeeze(0)
    intr_ds = intrinsics.clone()
    sx = float(new_w) / float(w)
    sy = float(new_h) / float(h)
    intr_ds[0, 0] *= sx
    intr_ds[1, 1] *= sy
    intr_ds[0, 2] *= sx
    intr_ds[1, 2] *= sy
    return depth_ds, intr_ds


def _pair_visible_ratio(
    src_world: torch.Tensor,
    src_valid: torch.Tensor,
    tgt_valid: torch.Tensor,
    tgt_intrinsics: torch.Tensor,
    tgt_extrinsics_w2c: torch.Tensor,
) -> float:
    if not bool(src_valid.any()):
        return 0.0
    h, w = src_valid.shape
    w2c = _ensure_w2c_4x4(tgt_extrinsics_w2c.unsqueeze(0))[0].to(src_world.device)
    cam = torch.einsum("ij,hwj->hwi", w2c[:3, :3], src_world) + w2c[:3, 3]
    z = cam[..., 2]
    proj_ok = torch.isfinite(z) & (z > 1e-6)
    u = tgt_intrinsics[0, 0] * (cam[..., 0] / z) + tgt_intrinsics[0, 2]
    v = tgt_intrinsics[1, 1] * (cam[..., 1] / z) + tgt_intrinsics[1, 2]
    in_bounds = (
        proj_ok
        & torch.isfinite(u)
        & torch.isfinite(v)
        & (u >= 0.0)
        & (u <= float(w - 1))
        & (v >= 0.0)
        & (v <= float(h - 1))
    )
    vis = src_valid & in_bounds
    if not bool(vis.any()):
        return 0.0
    uu = u[vis].round().long().clamp_(0, w - 1)
    vv = v[vis].round().long().clamp_(0, h - 1)
    tgt_support = tgt_valid[vv, uu]
    if tgt_support.numel() == 0:
        return 0.0
    return float(tgt_support.float().mean().item())


def _select_pair(
    scene_dir: Path,
    *,
    min_symmetric_overlap: float,
    overlap_max_dim: int,
) -> dict[str, Any]:
    images, intrinsics_np, extrinsics_np, depths_np = _load_scene(scene_dir)
    intrinsics_full = _ensure_intrinsics_3x3(torch.from_numpy(intrinsics_np).float())
    extrinsics = _ensure_w2c_4x4(torch.from_numpy(extrinsics_np).float())
    depths = [torch.from_numpy(d).float() for d in depths_np]
    intrinsics: list[torch.Tensor] = []
    depth_small: list[torch.Tensor] = []
    for i, depth in enumerate(depths):
        d_small, k_small = _downsample_depth_and_intrinsics(
            depth=depth,
            intrinsics=intrinsics_full[i],
            max_dim=int(overlap_max_dim),
        )
        depth_small.append(d_small)
        intrinsics.append(k_small)
    valids = [d > 1e-5 for d in depth_small]
    worlds = [
        _world_points_from_depth(depth=d, intrinsics=intrinsics[i], extrinsics_w2c=extrinsics[i])
        for i, d in enumerate(depth_small)
    ]

    candidates: list[dict[str, Any]] = []
    view_count = len(images)
    for i in range(view_count):
        for j in range(i + 1, view_count):
            rij = _pair_visible_ratio(
                src_world=worlds[i],
                src_valid=valids[i],
                tgt_valid=valids[j],
                tgt_intrinsics=intrinsics[j],
                tgt_extrinsics_w2c=extrinsics[j],
            )
            rji = _pair_visible_ratio(
                src_world=worlds[j],
                src_valid=valids[j],
                tgt_valid=valids[i],
                tgt_intrinsics=intrinsics[i],
                tgt_extrinsics_w2c=extrinsics[i],
            )
            sym = min(rij, rji)
            candidates.append(
                {
                    "i": int(i),
                    "j": int(j),
                    "src_overlap": float(rij),
                    "tgt_overlap": float(rji),
                    "symmetric_overlap": float(sym),
                    "span": int(j - i),
                    "image_i": images[i].name,
                    "image_j": images[j].name,
                }
            )

    passing = [c for c in candidates if c["symmetric_overlap"] >= float(min_symmetric_overlap)]
    chosen_pool = passing if len(passing) > 0 else candidates
    if len(chosen_pool) == 0:
        raise AssertionError(f"no pair candidates for scene {scene_dir}")
    chosen = max(
        chosen_pool,
        key=lambda c: (
            int(c["span"]),
            float(c["symmetric_overlap"]),
            -int(c["i"]),
        ),
    )
    chosen["below_min_overlap"] = bool(chosen["symmetric_overlap"] < float(min_symmetric_overlap))
    chosen["candidate_count"] = int(len(candidates))
    return chosen


def _write_scene_subset(
    src_scene_dir: Path,
    dst_scene_dir: Path,
    *,
    chosen_i: int,
    chosen_j: int,
    selection_meta: dict[str, Any],
) -> None:
    dst_scene_dir.mkdir()
    (dst_scene_dir / "images").mkdir()
    (dst_scene_dir / "depths").mkdir()

    images, intrinsics_np, extrinsics_np, _depths_np = _load_scene(src_scene_dir)
    selected = [int(chosen_i), int(chosen_j)]
    dst_intrinsics = intrinsics_np[selected].astype(np.float32, copy=True)
    dst_extrinsics = extrinsics_np[selected].astype(np.float32, copy=True)
    np.save(dst_scene_dir / "intrinsics.npy", dst_intrinsics)
    np.save(dst_scene_dir / "extrinsics.npy", dst_extrinsics)

    for dst_idx, src_idx in enumerate(selected):
        src_img = images[src_idx]
        src_depth = src_scene_dir / "depths" / f"{src_img.stem}.npy"
        dst_img = dst_scene_dir / "images" / f"{dst_idx:06d}.jpg"
        dst_depth = dst_scene_dir / "depths" / f"{dst_idx:06d}.npy"
        dst_img.symlink_to(os.path.relpath(src_img, dst_img.parent))
        dst_depth.symlink_to(os.path.relpath(src_depth, dst_depth.parent))

    (dst_scene_dir / "subset_selection.json").write_text(
        json.dumps(selection_meta, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def build_two_view_subsets(
    *,
    root_base: Path,
    datasets: list[str],
    min_symmetric_overlap: float,
    overlap_max_dim: int,
    overwrite: bool,
) -> None:
    if min_symmetric_overlap < 0.0 or min_symmetric_overlap > 1.0:
        raise ValueError(f"min_symmetric_overlap must be in [0,1], got {min_symmetric_overlap!r}")

    for dataset in datasets:
        spec = DATASETS.get(dataset)
        if spec is None:
            raise KeyError(f"unknown dataset: {dataset}")
        out_rel = TARGET_DATASET_TO_OUTPUT_REL.get(dataset)
        if out_rel is None:
            raise KeyError(f"no 2-view output mapping configured for dataset: {dataset}")
        src_root = (root_base / spec.rel_root).resolve()
        dst_root = root_base / out_rel
        if dst_root.is_symlink() or src_root.is_relative_to(dst_root.resolve()) or dst_root.resolve().is_relative_to(src_root):
            raise ValueError(f"Two-view output must be separate from the source and not a symlink: {dst_root}")
        if src_root.is_dir() is False:
            raise FileNotFoundError(f"source dataset root not found: {src_root}")
        if dst_root.exists():
            if overwrite is False:
                raise FileExistsError(f"destination already exists, pass --overwrite: {dst_root}")
            summary_path = dst_root / "_subset_summary.json"
            if not summary_path.is_file() or json.loads(summary_path.read_text()).get("source_dataset") != dataset:
                raise ValueError(f"Refusing to replace a directory without a matching subset summary: {dst_root}")
            shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=False)

        scenes = sorted([p for p in src_root.iterdir() if p.is_dir() and not p.name.startswith(".")])
        summary: dict[str, Any] = {
            "source_dataset": dataset,
            "source_root": str(src_root),
            "output_root": str(dst_root),
            "min_symmetric_overlap": float(min_symmetric_overlap),
            "scene_count": int(len(scenes)),
            "scenes": {},
            "below_min_overlap_count": 0,
        }

        for scene_dir in scenes:
            choice = _select_pair(
                scene_dir,
                min_symmetric_overlap=min_symmetric_overlap,
                overlap_max_dim=int(overlap_max_dim),
            )
            if bool(choice["below_min_overlap"]):
                summary["below_min_overlap_count"] += 1
            selection_meta = {
                "source_scene_dir": str(scene_dir),
                "selected_indices": [int(choice["i"]), int(choice["j"])],
                "selected_image_names": [str(choice["image_i"]), str(choice["image_j"])],
                "symmetric_overlap": float(choice["symmetric_overlap"]),
                "src_overlap": float(choice["src_overlap"]),
                "tgt_overlap": float(choice["tgt_overlap"]),
                "span": int(choice["span"]),
                "below_min_overlap": bool(choice["below_min_overlap"]),
            }
            _write_scene_subset(
                src_scene_dir=scene_dir,
                dst_scene_dir=dst_root / scene_dir.name,
                chosen_i=int(choice["i"]),
                chosen_j=int(choice["j"]),
                selection_meta=selection_meta,
            )
            summary["scenes"][scene_dir.name] = selection_meta

        (dst_root / "_subset_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(
            f"[subset2] {dataset} -> {out_rel} scenes={len(scenes)} "
            f"below_min={summary['below_min_overlap_count']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build extracted GGPT 2-view subset roots by selecting the widest valid-overlap view pair per scene."
    )
    parser.add_argument(
        "--datasets",
        default=",".join(TARGET_DATASETS),
        help="Comma-separated source dataset keys. Default: the 5 main H16 datasets.",
    )
    parser.add_argument(
        "--root_base",
        default="datasets/ggpt_datasets",
        help="Base extracted GGPT dataset root.",
    )
    parser.add_argument(
        "--min_symmetric_overlap",
        type=float,
        default=0.01,
        help="Minimum symmetric pair overlap ratio before falling back to the best available pair.",
    )
    parser.add_argument(
        "--overlap_max_dim",
        type=int,
        default=320,
        help="Downsample each candidate view to this max dimension before computing pair overlap.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing *_2 roots.",
    )
    args = parser.parse_args()

    build_two_view_subsets(
        root_base=(REPO_ROOT / args.root_base).resolve(),
        datasets=_split_csv(args.datasets),
        min_symmetric_overlap=float(args.min_symmetric_overlap),
        overlap_max_dim=int(args.overlap_max_dim),
        overwrite=bool(args.overwrite),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
