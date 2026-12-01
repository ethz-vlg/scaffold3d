"""Pixel-frame conversions between the repo/OpenCV and Pi3X conventions.

This codebase stores intrinsics with integer pixel centers: the top-left pixel
center is at (0, 0). Pi3X builds rays at half-pixel centers (`u+0.5`, `v+0.5`),
i.e. the top-left pixel center is represented at (0.5, 0.5). All conversions
between the two frames live here and nowhere else.
"""

from __future__ import annotations

import numpy as np
import torch

PATCH_SIZE = 14
TARGET_LONG = 518


def target_hw(height: int, width: int, target_long: int = TARGET_LONG) -> tuple[int, int]:
    """Resize longest side to `target_long` and snap to the Pi3X patch grid."""
    scale = target_long / max(height, width)
    h = max(PATCH_SIZE, round(height * scale / PATCH_SIZE) * PATCH_SIZE)
    w = max(PATCH_SIZE, round(width * scale / PATCH_SIZE) * PATCH_SIZE)
    return int(h), int(w)


def resize_intrinsics(intrinsics: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    """Convert repo/OpenCV intrinsics to Pi3X's resized half-pixel frame.

    The `+0.5` before scaling converts the integer-pixel-center principal point
    into the half-pixel frame; the resulting K must only be used with
    Pi3X-frame images/depths.
    """
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    assert min(src_h, src_w, dst_h, dst_w) > 1
    scale_x = dst_w / src_w
    scale_y = dst_h / src_h
    out = intrinsics.astype(np.float32, copy=True)
    out[:, 0, 0] *= scale_x
    out[:, 0, 2] = (out[:, 0, 2] + 0.5) * scale_x
    out[:, 1, 1] *= scale_y
    out[:, 1, 2] = (out[:, 1, 2] + 0.5) * scale_y
    return out


def pi3x_intrinsics_to_repo_pixel_centers(intrinsics: torch.Tensor) -> torch.Tensor:
    """Convert Pi3X half-pixel K back to the repo's integer-pixel-center K."""
    out = intrinsics.clone()
    out[:, 0, 2] -= 0.5
    out[:, 1, 2] -= 0.5
    return out


def homogenize(points: torch.Tensor) -> torch.Tensor:
    """Append a homogeneous coordinate to a point tensor."""
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)


def depth_to_local_points(depths: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Unproject depth maps with Pi3X-frame intrinsics (half-pixel centers)."""
    num_views, height, width = depths.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=depths.dtype, device=depths.device),
        torch.arange(width, dtype=depths.dtype, device=depths.device),
        indexing="ij",
    )
    x = xx + 0.5
    y = yy + 0.5
    fx = intrinsics[:, 0, 0].view(num_views, 1, 1)
    fy = intrinsics[:, 1, 1].view(num_views, 1, 1)
    cx = intrinsics[:, 0, 2].view(num_views, 1, 1)
    cy = intrinsics[:, 1, 2].view(num_views, 1, 1)
    z = depths
    return torch.stack([(x - cx) * z / fx, (y - cy) * z / fy, z], dim=-1)


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity transform (s, R, t) with dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - s * R @ mu_s
    return s, R, t
