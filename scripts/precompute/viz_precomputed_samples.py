#!/usr/bin/env python3
import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch


def _prepend_import_path(path: Path) -> None:
    path_str = os.path.realpath(os.path.abspath(str(path)))
    if not os.path.isdir(path_str):
        return
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)


_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_prepend_import_path(_REPO_ROOT)

import rerun as rr

from dust3r.utils.image import rgb


def _to_numpy(x: Any) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _img_u8_stored(view: Dict[str, Any]) -> np.ndarray:
    img = rgb(view["img"], true_shape=None)
    if img.ndim == 4:
        assert img.shape[0] == 1
        img = img[0]
    assert img.ndim == 3 and img.shape[2] == 3
    return (img * 255.0).round().clip(0, 255).astype(np.uint8)


def _valid_mask_np(view: Dict[str, Any]) -> np.ndarray:
    mask = _to_numpy(view["valid_mask"]).astype(bool)
    assert mask.ndim == 2
    return mask


def _pts3d_np(view: Dict[str, Any]) -> np.ndarray:
    pts = _to_numpy(view["pts3d"]).astype(np.float32)
    assert pts.ndim == 3 and pts.shape[2] == 3
    return pts


def _camera_intrinsics_np(view: Dict[str, Any]) -> np.ndarray:
    K = _to_numpy(view["camera_intrinsics"]).astype(np.float32)
    assert K.shape == (3, 3)
    return K


def _camera_pose_np(view: Dict[str, Any]) -> np.ndarray:
    pose = _to_numpy(view["camera_pose"]).astype(np.float32)
    assert pose.shape == (4, 4)
    return pose


def _subsample_idx(n: int, limit: int, seed: int) -> np.ndarray:
    if limit <= 0 or n <= limit:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=limit, replace=False)
    idx.sort()
    return idx.astype(np.int64)


def _safe_slug(text: str) -> str:
    return (
        str(text)
        .replace("/", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("__", "_")
    )


def _pair_color(i: int, j: int) -> np.ndarray:
    palette = np.array(
        [
            [239, 83, 80],
            [66, 165, 245],
            [102, 187, 106],
            [255, 202, 40],
            [171, 71, 188],
            [255, 112, 67],
            [38, 198, 218],
            [124, 179, 66],
        ],
        dtype=np.uint8,
    )
    return palette[(i * 17 + j * 31) % len(palette)]


def _xy_to_ij(pos_xy: np.ndarray, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert pos_xy.ndim == 2 and pos_xy.shape[1] == 2
    x = np.rint(pos_xy[:, 0]).astype(np.int64)
    y = np.rint(pos_xy[:, 1]).astype(np.int64)
    in_bounds = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return y, x, in_bounds


def _pair_lines3d(
    sample: Dict[str, Any],
    i: int,
    j: int,
    entry: Sequence[Any],
    max_lines: int,
    seed: int,
) -> np.ndarray:
    views = sample["views"]
    pts_i = _pts3d_np(views[i])
    pts_j = _pts3d_np(views[j])
    msk_i = _valid_mask_np(views[i])
    msk_j = _valid_mask_np(views[j])

    pos_i = _to_numpy(entry[0]).astype(np.float32)
    pos_j = _to_numpy(entry[1]).astype(np.float32)
    valid = None
    if len(entry) >= 3:
        valid = _to_numpy(entry[2]).astype(bool).reshape(-1)

    hi, wi = pts_i.shape[:2]
    hj, wj = pts_j.shape[:2]
    yi, xi, in_i = _xy_to_ij(pos_i, hi, wi)
    yj, xj, in_j = _xy_to_ij(pos_j, hj, wj)

    keep = in_i & in_j
    if valid is not None:
        keep &= valid
    keep &= msk_i[yi.clip(0, hi - 1), xi.clip(0, wi - 1)]
    keep &= msk_j[yj.clip(0, hj - 1), xj.clip(0, wj - 1)]
    if not bool(keep.any()):
        return np.zeros((0, 2, 3), dtype=np.float32)

    yi = yi[keep]
    xi = xi[keep]
    yj = yj[keep]
    xj = xj[keep]

    p_i = pts_i[yi, xi]
    p_j = pts_j[yj, xj]
    keep3d = np.isfinite(p_i).all(axis=1) & np.isfinite(p_j).all(axis=1)
    if not bool(keep3d.any()):
        return np.zeros((0, 2, 3), dtype=np.float32)

    p_i = p_i[keep3d]
    p_j = p_j[keep3d]
    idx = _subsample_idx(p_i.shape[0], max_lines, seed)
    return np.stack([p_i[idx], p_j[idx]], axis=1).astype(np.float32)


def _resolve_sample_paths(root: Path | None, sample_paths: Sequence[str], limit: int, seed: int) -> List[Path]:
    if sample_paths:
        return [Path(p).resolve() for p in sample_paths]
    if root is None:
        raise ValueError("provide either --root or --sample-path")
    paths = sorted(root.glob("samples/*.pt"))
    if not paths:
        raise FileNotFoundError(f"no sample files found under {root}/samples")
    if limit > 0 and len(paths) > limit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=limit, replace=False)
        idx.sort()
        paths = [paths[int(i)] for i in idx]
    return [p.resolve() for p in paths]


def _log_sample(
    sample: Dict[str, Any],
    out_rrd: Path,
    *,
    max_points_per_view: int,
    max_lines_per_pair: int,
    point_seed: int,
) -> None:
    sample_id = str(sample["id_str"])
    views = sample["views"]
    pair_corres = sample.get("pair_corres") or {}

    rr.init("precomputed_sample_viz", recording_id=sample_id, spawn=False)
    rr.set_time_seconds("time", time.time())
    rr.log("meta/id", rr.TextDocument(sample_id, media_type="text/plain"))

    for view_idx, view in enumerate(views):
        img_u8 = _img_u8_stored(view)
        H, W = img_u8.shape[:2]
        K = _camera_intrinsics_np(view)
        pose_c2w = _camera_pose_np(view)

        rr.log(f"views/view_{view_idx:02d}/rgb", rr.Image(img_u8))
        rr.log(
            f"views/view_{view_idx:02d}",
            rr.Pinhole(image_from_camera=K, width=W, height=H),
        )
        rr.log(
            f"views/view_{view_idx:02d}",
            rr.Transform3D(translation=pose_c2w[:3, 3], mat3x3=pose_c2w[:3, :3]),
        )

        pts = _pts3d_np(view).reshape(-1, 3)
        msk = _valid_mask_np(view).reshape(-1)
        cols = img_u8.reshape(-1, 3)
        keep = msk & np.isfinite(pts).all(axis=1)
        if bool(keep.any()):
            pts = pts[keep]
            cols = cols[keep]
            idx = _subsample_idx(pts.shape[0], max_points_per_view, point_seed + view_idx)
            rr.log(
                f"gt/geometry/view_{view_idx:02d}",
                rr.Points3D(pts[idx].astype(np.float32), colors=cols[idx].astype(np.uint8)),
            )
        else:
            rr.log(
                f"gt/geometry/view_{view_idx:02d}",
                rr.Points3D(np.zeros((0, 3), dtype=np.float32)),
            )

    for pair_idx, ((i, j), entry) in enumerate(sorted(pair_corres.items())):
        lines = _pair_lines3d(
            sample,
            int(i),
            int(j),
            entry,
            max_lines=max_lines_per_pair,
            seed=point_seed + 10_000 + pair_idx,
        )
        if lines.shape[0] == 0:
            rr.log(
                f"pair_corres/lines/{i:02d}_{j:02d}",
                rr.LineStrips3D(np.zeros((0, 2, 3), dtype=np.float32)),
            )
            continue
        color = _pair_color(int(i), int(j))
        colors = np.repeat(color[None, :], lines.shape[0], axis=0)
        rr.log(
            f"pair_corres/lines/{i:02d}_{j:02d}",
            rr.LineStrips3D(lines, colors=colors),
        )

    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    rr.save(str(out_rrd))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize precomputed stage-1 samples as Rerun .rrd files.")
    parser.add_argument("--root", type=Path, default=None, help="Precomputed root containing samples/*.pt.")
    parser.add_argument("--sample-path", action="append", default=[], help="Explicit sample .pt path. May be repeated.")
    parser.add_argument("--out-root", type=Path, required=True, help="Directory to write .rrd files into.")
    parser.add_argument("--limit", type=int, default=3, help="If using --root, randomly choose up to this many samples.")
    parser.add_argument("--seed", type=int, default=721, help="Sampling seed.")
    parser.add_argument("--max-points-per-view", type=int, default=120000, help="Subsample dense GT clouds per view.")
    parser.add_argument("--max-lines-per-pair", type=int, default=4000, help="Subsample 3D pair-correspondence lines.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_paths = _resolve_sample_paths(args.root, args.sample_path, args.limit, args.seed)
    for sample_path in sample_paths:
        sample = torch.load(sample_path, weights_only=False)
        sample_id = _safe_slug(sample["id_str"])
        out_rrd = args.out_root / f"{sample_id}.rrd"
        _log_sample(
            sample,
            out_rrd,
            max_points_per_view=int(args.max_points_per_view),
            max_lines_per_pair=int(args.max_lines_per_pair),
            point_seed=int(args.seed),
        )
        print(out_rrd)


if __name__ == "__main__":
    main()
