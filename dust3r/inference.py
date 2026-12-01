# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# utilities needed for the inference
# --------------------------------------------------------
import itertools
import html
import os
import time
from collections import defaultdict
from contextlib import contextmanager

import cv2
import math
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from croco.utils.misc import get_rank
from mast3r.losses import apply_log_to_norm, Regr3D, Regr3D_NormGTOnly
from .losses import get_pred_pts3d
from .utils.device import to_cpu, collate_with_cat
from .utils.geometry import assert_centered_principal_point, normalize_pointcloud, geotrf, xy_grid
from .utils.intrinsics_consistency import (
    build_intrinsics_consistency_visuals,
    estimate_camera_pointmap_scale_from_reference,
    estimate_intrinsics_from_camera_pointmap,
    estimate_self_pose_from_pair,
    pointmap_world_to_camera,
    scaled_similarity_transform,
)
from .utils.misc import invalid_to_nans
from .utils.scaffold_scale import scaffold_depth_ratio_map, estimate_scaffold_scale

SFM_BACKENDS = ("none", "gt", "ggptsfm-precomputed")
_BATCHES_WITH_MISSING_SCAFFOLD_CACHE = 0
_SCAFFOLD_PRED_DEPTH_Q = 0.99
_SCAFFOLD_PRED_DEPTH_MULT = 20.0
_SCAFFOLD_SFM_DEPTH_MULT = 50.0


def _interleave_imgs(img1, img2):
    res = {}
    for key, value1 in img1.items():
        value2 = img2[key]
        if isinstance(value1, torch.Tensor):
            value = torch.stack((value1, value2), dim=1).flatten(0, 1)
        else:
            value = [x for pair in zip(value1, value2) for x in pair]
        res[key] = value
    return res


def make_batch_symmetric(batch):
    view1, view2 = batch
    view1, view2 = (_interleave_imgs(view1, view2), _interleave_imgs(view2, view1))
    if "sfm_points_pts3d" in view1 or "sfm_points_pts3d" in view2:
        raise AssertionError("SfM points must be injected after symmetrization.")

    return view1, view2


def _view_image_hw(view, *, context: str):
    img = view.get("img")
    if not torch.is_tensor(img):
        raise AssertionError(f"{context} expects tensor img, got {type(img)!r}")
    if img.ndim == 4:
        return int(img.shape[2]), int(img.shape[3])
    if img.ndim == 3:
        return int(img.shape[1]), int(img.shape[2])
    raise AssertionError(f"{context} bad img shape: {tuple(img.shape)}")


def _assert_view_centered_camera_intrinsics(view, *, context: str, tol_px: float = 1e-3) -> None:
    if "camera_intrinsics" not in view:
        raise AssertionError(f"{context} missing camera_intrinsics")
    H, W = _view_image_hw(view, context=context)
    assert_centered_principal_point(
        view["camera_intrinsics"],
        H,
        W,
        tol_px=float(tol_px),
        name=f"{context} camera_intrinsics",
    )


def _display_oriented_intrinsics_from_view(
        view,
        *,
        intrinsics_key: str,
        b_idx: int,
        valid_key: str | None = None,
):
    intrinsics = view.get(intrinsics_key)
    if intrinsics is None:
        return None
    intrinsics_t = torch.as_tensor(intrinsics)
    if intrinsics_t.ndim == 2:
        intrinsics_t = intrinsics_t.unsqueeze(0)
    if intrinsics_t.ndim != 3 or tuple(intrinsics_t.shape[1:]) != (3, 3):
        raise AssertionError(
            f"{intrinsics_key} must be [B,3,3] or [3,3], got {tuple(intrinsics_t.shape)}"
        )
    if not (0 <= int(b_idx) < int(intrinsics_t.shape[0])):
        raise AssertionError(
            f"{intrinsics_key} batch index {b_idx} out of bounds for shape {tuple(intrinsics_t.shape)}"
        )
    if valid_key is not None and valid_key in view:
        valid = torch.as_tensor(view[valid_key]).bool().reshape(-1)
        if int(valid.shape[0]) != int(intrinsics_t.shape[0]):
            raise AssertionError(
                f"{valid_key} shape mismatch for {intrinsics_key}: "
                f"{tuple(valid.shape)} vs {tuple(intrinsics_t.shape)}"
            )
        if not bool(valid[int(b_idx)].item()):
            return None

    intr_disp = intrinsics_t[int(b_idx)].detach().cpu().numpy().astype(np.float32, copy=False)
    true_shape = torch.as_tensor(view["true_shape"])
    if true_shape.ndim != 2 or int(true_shape.shape[1]) != 2:
        raise AssertionError(f"view true_shape must be [B,2], got {tuple(true_shape.shape)}")
    if int(true_shape[int(b_idx), 0]) > int(true_shape[int(b_idx), 1]):
        intr_disp = intr_disp[[1, 0, 2]]
    return intr_disp
def _get_norm_mode_from_criterion(criterion):
    if criterion is None:
        return None
    visited = set()
    stack = [criterion]
    while stack:
        loss = stack.pop()
        if loss is None or id(loss) in visited:
            continue
        visited.add(id(loss))
        if hasattr(loss, "norm_mode"):
            return loss.norm_mode
        if hasattr(loss, "pixel_loss"):
            stack.append(loss.pixel_loss)
        if hasattr(loss, "_loss2"):
            stack.append(loss._loss2)
    return None


def _prepare_pair_corres(pair_corres, i, j, device, batch_size):
    if pair_corres is None:
        empty = torch.empty((batch_size, 0, 2), device=device, dtype=torch.long)
        valid = torch.empty((batch_size, 0), device=device, dtype=torch.bool)
        return empty, empty, valid

    entry = pair_corres.get((i, j)) if isinstance(pair_corres, dict) else None
    if entry is None:
        empty = torch.empty((batch_size, 0, 2), device=device, dtype=torch.long)
        valid = torch.empty((batch_size, 0), device=device, dtype=torch.bool)
        return empty, empty, valid

    assert isinstance(entry, (list, tuple))
    if len(entry) == 2:
        pos_i, pos_j = entry
        valid = None
    else:
        pos_i, pos_j, valid = entry[:3]

    pos_i = torch.as_tensor(pos_i).to(device=device, dtype=torch.long, non_blocking=True)
    pos_j = torch.as_tensor(pos_j).to(device=device, dtype=torch.long, non_blocking=True)
    if valid is None:
        valid = torch.ones(pos_i.shape[:-1], device=device, dtype=torch.bool)
    else:
        valid = torch.as_tensor(valid).to(device=device, dtype=torch.bool, non_blocking=True)

    return pos_i, pos_j, valid


def _proj_to_landscape(proj, view):
    if proj.numel() == 0:
        return proj
    if "true_shape" not in view:
        return proj
    shape = view["true_shape"]
    if not isinstance(shape, torch.Tensor):
        shape = torch.as_tensor(shape, device=proj.device)
    shape = shape.to(device=proj.device)
    if shape.ndim == 1:
        shape = shape.unsqueeze(0)
    portrait = shape[:, 1] < shape[:, 0]
    if not portrait.any():
        return proj
    out = proj.clone()
    out[portrait] = out[portrait][..., [1, 0]]
    return out


def _to_device_view(view, device, ignore_keys):
    out = {}
    for name, value in view.items():
        if name in ignore_keys:
            out[name] = value
        elif isinstance(value, torch.Tensor):
            out[name] = value.to(device, non_blocking=True)
        else:
            out[name] = value
    return out


def _view_flag_as_batch_tensor(view, key: str, *, batch_size: int, device) -> torch.Tensor:
    if key not in view:
        return torch.zeros((batch_size,), dtype=torch.bool, device=device)
    value = view[key]
    if torch.is_tensor(value):
        out = value.to(device=device, dtype=torch.bool).reshape(-1)
    elif isinstance(value, (list, tuple)):
        out = torch.as_tensor([bool(x) for x in value], dtype=torch.bool, device=device).reshape(-1)
    else:
        out = torch.full((batch_size,), bool(value), dtype=torch.bool, device=device)
    if int(out.numel()) == 1 and int(batch_size) != 1:
        out = out.expand(int(batch_size)).clone()
    if int(out.numel()) != int(batch_size):
        raise AssertionError(
            f"{key} batch flag shape mismatch: got {tuple(out.shape)}, expected [{int(batch_size)}]."
        )
    return out


def _symmetric_original_batch_mask_from_flag(view, key: str) -> torch.Tensor:
    if "img" not in view or not torch.is_tensor(view["img"]):
        raise AssertionError(f"{key} fallback mask requires tensor view['img'].")
    batch_size_sym = int(view["img"].shape[0])
    if batch_size_sym % 2 != 0:
        raise AssertionError(f"{key} fallback mask expects a symmetric even batch, got B={batch_size_sym}.")
    flag_sym = _view_flag_as_batch_tensor(
        view,
        key,
        batch_size=batch_size_sym,
        device=view["img"].device,
    )
    fwd = flag_sym[0::2]
    rev = flag_sym[1::2]
    if not torch.equal(fwd, rev):
        raise AssertionError(
            f"{key} must be constant across the two symmetric directions of each original sample."
        )
    return fwd


def _sample_sfm_points_from_view(pts3d_cam1, valid_mask, n_points, pct):
    B, H, W, _ = pts3d_cam1.shape
    valid_flat = valid_mask.view(B, -1)
    counts = valid_flat.sum(dim=1)

    if n_points > 0:
        n_per = torch.minimum(counts, torch.full_like(counts, int(n_points)))
    else:
        if pct <= 0:
            n_per = torch.zeros_like(counts)
        else:
            n_per = torch.floor(counts.float() * (pct / 100.0)).to(torch.long)
            n_per = torch.where((counts > 0) & (n_per == 0), torch.ones_like(n_per), n_per)
            n_per = torch.minimum(n_per, counts)

    Mmax = int(n_per.max().item()) if n_per.numel() > 0 else 0
    pts_out = pts3d_cam1.new_zeros((B, Mmax, 3))
    proj_out = pts3d_cam1.new_zeros((B, Mmax, 2))
    mask_out = torch.zeros((B, Mmax), dtype=torch.bool, device=pts3d_cam1.device)

    if Mmax == 0:
        return pts_out, proj_out, mask_out

    grid = xy_grid(W, H, device=pts3d_cam1.device, cat_dim=-1).view(-1, 2)
    pts_flat = pts3d_cam1.view(B, -1, 3)

    for b in range(B):
        m = int(n_per[b].item())
        if m == 0:
            continue
        idx = torch.nonzero(valid_flat[b], as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        if idx.numel() < m:
            m = int(idx.numel())
        sel = idx[torch.randperm(idx.numel(), device=idx.device)[:m]]
        pts_out[b, :m] = pts_flat[b, sel]
        proj_out[b, :m] = grid[sel]
        mask_out[b, :m] = True

    return pts_out, proj_out, mask_out


def _sample_sfm_points_from_view_overlap_aware(
        pts3d_cam1,
        valid_mask,
        n_points,
        pct,
        overlap_proj=None,
        overlap_valid=None,
        fallback_to_valid_if_overlap_empty=False,
):
    if overlap_proj is None or overlap_valid is None:
        return _sample_sfm_points_from_view(pts3d_cam1, valid_mask, n_points, pct)

    B, H, W, _ = pts3d_cam1.shape
    if overlap_proj.shape[:2] != overlap_valid.shape:
        raise AssertionError(
            f"overlap shape mismatch: proj={tuple(overlap_proj.shape)} valid={tuple(overlap_valid.shape)}"
        )
    if overlap_proj.shape[0] != B or overlap_proj.ndim != 3 or overlap_proj.shape[-1] != 2:
        raise AssertionError(
            f"overlap_proj must be (B,K,2) with B={B}, got {tuple(overlap_proj.shape)}"
        )
    if overlap_valid.shape[0] != B or overlap_valid.ndim != 2:
        raise AssertionError(f"overlap_valid must be (B,K) with B={B}, got {tuple(overlap_valid.shape)}")

    valid_flat = valid_mask.view(B, -1)
    counts = valid_flat.sum(dim=1)

    if n_points > 0:
        n_per = torch.minimum(counts, torch.full_like(counts, int(n_points)))
    else:
        if pct <= 0:
            n_per = torch.zeros_like(counts)
        else:
            n_per = torch.floor(counts.float() * (pct / 100.0)).to(torch.long)
            n_per = torch.where((counts > 0) & (n_per == 0), torch.ones_like(n_per), n_per)
            n_per = torch.minimum(n_per, counts)

    Mmax = int(n_per.max().item()) if n_per.numel() > 0 else 0
    pts_out = pts3d_cam1.new_zeros((B, Mmax, 3))
    proj_out = pts3d_cam1.new_zeros((B, Mmax, 2))
    mask_out = torch.zeros((B, Mmax), dtype=torch.bool, device=pts3d_cam1.device)
    if Mmax == 0:
        return pts_out, proj_out, mask_out

    pts_flat = pts3d_cam1.view(B, -1, 3)
    grid = xy_grid(W, H, device=pts3d_cam1.device, cat_dim=-1).view(-1, 2)

    for b in range(B):
        m = int(n_per[b].item())
        if m == 0:
            continue

        overlap_lin = torch.empty((0,), dtype=torch.long, device=pts3d_cam1.device)
        valid_seed = overlap_valid[b]
        if valid_seed.any():
            proj_seed = overlap_proj[b][valid_seed]
            x = proj_seed[:, 0]
            y = proj_seed[:, 1]
            in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            if in_bounds.any():
                lin = y[in_bounds] * W + x[in_bounds]
                keep = valid_flat[b, lin]
                if keep.any():
                    overlap_lin = torch.unique(lin[keep])
        if overlap_lin.numel() == 0:
            if bool(fallback_to_valid_if_overlap_empty):
                idx = torch.nonzero(valid_flat[b], as_tuple=False).squeeze(1)
                if idx.numel() > 0:
                    m_final = min(m, int(idx.numel()))
                    perm = torch.randperm(idx.numel(), device=pts3d_cam1.device)
                    sel = idx[perm[:m_final]]
                    pts_out[b, :m_final] = pts_flat[b, sel]
                    proj_out[b, :m_final] = grid[sel]
                    mask_out[b, :m_final] = True
            continue
        m_final = min(m, int(overlap_lin.numel()))
        perm = torch.randperm(overlap_lin.numel(), device=pts3d_cam1.device)
        sel = overlap_lin[perm[:m_final]]
        pts_out[b, :m_final] = pts_flat[b, sel]
        proj_out[b, :m_final] = grid[sel]
        mask_out[b, :m_final] = True

    return pts_out, proj_out, mask_out


def _reproject_view_flat_batched(pts3d_world, target_view):
    if pts3d_world.ndim != 4 or pts3d_world.shape[-1] != 3:
        raise AssertionError(f"pts3d_world must be (B,H,W,3), got {tuple(pts3d_world.shape)}")
    K = target_view["camera_intrinsics"]
    camera_pose = target_view["camera_pose"]
    target_pts3d = target_view["pts3d"]
    if K.ndim != 3 or K.shape[-2:] != (3, 3):
        raise AssertionError(f"target_view camera_intrinsics must be (B,3,3), got {tuple(K.shape)}")
    if camera_pose.ndim != 3 or camera_pose.shape[-2:] != (4, 4):
        raise AssertionError(f"target_view camera_pose must be (B,4,4), got {tuple(camera_pose.shape)}")
    if target_pts3d.ndim != 4 or target_pts3d.shape[-1] != 3:
        raise AssertionError(f"target_view pts3d must be (B,H,W,3), got {tuple(target_pts3d.shape)}")

    B, Hs, Ws, _ = pts3d_world.shape
    Bt, Ht, Wt, _ = target_pts3d.shape
    if Bt != B:
        raise AssertionError(f"batch mismatch in dense overlap reprojection: {B} vs {Bt}")

    world_to_cam = torch.linalg.inv(camera_pose)[:, :3, :]
    pts_cam = geotrf(world_to_cam, pts3d_world, norm=False, ncol=3)
    pos = geotrf(K, pts_cam, norm=1, ncol=2).reshape(B, Hs * Ws, 2)
    z = pts_cam[..., 2].reshape(B, Hs * Ws)

    finite = torch.isfinite(pos).all(dim=-1) & torch.isfinite(z) & (z > 1e-6)
    x = torch.zeros((B, Hs * Ws), device=pts3d_world.device, dtype=torch.long)
    y = torch.zeros((B, Hs * Ws), device=pts3d_world.device, dtype=torch.long)
    if finite.any():
        x[finite] = torch.round(pos[..., 0][finite]).to(torch.long)
        y[finite] = torch.round(pos[..., 1][finite]).to(torch.long)
    in_bounds = finite & (x >= 0) & (x < int(Wt)) & (y >= 0) & (y < int(Ht))
    flat = torch.full((B, Hs * Ws), -1, device=pts3d_world.device, dtype=torch.long)
    flat[in_bounds] = y[in_bounds] * int(Wt) + x[in_bounds]
    return flat


def _reciprocal_mask_batched(forward, backward):
    if forward.ndim != 2 or backward.ndim != 2:
        raise AssertionError(f"forward/backward must be rank-2, got {tuple(forward.shape)} and {tuple(backward.shape)}")
    if forward.shape[0] != backward.shape[0]:
        raise AssertionError(f"forward/backward batch mismatch: {tuple(forward.shape)} vs {tuple(backward.shape)}")

    B, N = forward.shape
    M = int(backward.shape[1])
    if M == 0:
        return torch.zeros((B, N), device=forward.device, dtype=torch.bool)

    idx = torch.arange(N, device=forward.device, dtype=torch.long)[None].expand(B, N)
    valid = (forward >= 0) & (forward < M)
    gathered = torch.gather(backward, 1, forward.clamp(min=0, max=M - 1))
    gathered = torch.where(valid, gathered, torch.full_like(gathered, -1))
    return valid & (gathered == idx)


def _keep_reciprocal_with_valid_depth_batched(is_recip, forward, valid_src, valid_tgt):
    if is_recip.shape != forward.shape:
        raise AssertionError(f"reciprocal/forward shape mismatch: {tuple(is_recip.shape)} vs {tuple(forward.shape)}")
    if is_recip.shape != valid_src.shape:
        raise AssertionError(
            f"reciprocal/src-valid shape mismatch: {tuple(is_recip.shape)} vs {tuple(valid_src.shape)}"
        )
    if valid_tgt.ndim != 2 or valid_tgt.shape[0] != is_recip.shape[0]:
        raise AssertionError(f"invalid target-valid shape: {tuple(valid_tgt.shape)}")

    M = int(valid_tgt.shape[1])
    if M == 0:
        return torch.zeros_like(is_recip)

    valid_forward = (forward >= 0) & (forward < M)
    mapped = forward.clamp(min=0, max=M - 1)
    tgt_ok = torch.gather(valid_tgt, 1, mapped)
    return is_recip & valid_forward & valid_src & tgt_ok


def _build_overlap_cache_from_flat_masks(flat_masks, views, device):
    cache = {}
    for view_idx, flat_mask in flat_masks.items():
        if flat_mask.ndim != 2:
            raise AssertionError(f"flat overlap mask must be (B,HW), got {tuple(flat_mask.shape)}")
        B = int(flat_mask.shape[0])
        H, W = _view_image_hw(views[view_idx], context=f"views[{view_idx}]")
        if int(flat_mask.shape[1]) != H * W:
            raise AssertionError(
                f"flat overlap mask size mismatch for view {view_idx}: {tuple(flat_mask.shape)} vs H*W={H*W}"
            )
        counts = flat_mask.sum(dim=1)
        Mmax = int(counts.max().item()) if counts.numel() > 0 else 0
        proj = torch.zeros((B, Mmax, 2), device=device, dtype=torch.long)
        valid = torch.zeros((B, Mmax), device=device, dtype=torch.bool)
        if Mmax > 0:
            grid = xy_grid(W, H, device=device, cat_dim=-1).view(-1, 2).to(torch.long)
            for b in range(B):
                idx = torch.nonzero(flat_mask[b], as_tuple=False).squeeze(1)
                m = int(idx.numel())
                if m == 0:
                    continue
                proj[b, :m] = grid[idx]
                valid[b, :m] = True
        cache[view_idx] = {"proj": proj, "valid": valid}
    return cache


def _build_multiview_overlap_cache_dense_from_views(views, device):
    if len(views) == 0:
        raise AssertionError("views must be non-empty.")

    num_views = len(views)
    batch_size = int(views[0]["img"].shape[0])
    cache_device = views[0]["pts3d"].device
    flat_masks = {}
    view_pts = {}
    view_valid = {}
    prepared_views = {}
    for view_idx, view in enumerate(views):
        pts3d = torch.as_tensor(view["pts3d"], device=cache_device, dtype=torch.float32)
        valid_mask = torch.as_tensor(view["valid_mask"], device=cache_device, dtype=torch.bool)
        if pts3d.ndim != 4 or pts3d.shape[-1] != 3:
            raise AssertionError(f"views[{view_idx}] pts3d must be (B,H,W,3), got {tuple(pts3d.shape)}")
        if valid_mask.ndim != 3 or valid_mask.shape != pts3d.shape[:3]:
            raise AssertionError(
                f"views[{view_idx}] valid_mask shape mismatch: {tuple(valid_mask.shape)} vs {tuple(pts3d.shape[:3])}"
            )
        if int(pts3d.shape[0]) != batch_size:
            raise AssertionError(
                f"views[{view_idx}] batch mismatch: expected {batch_size}, got {int(pts3d.shape[0])}"
            )
        flat_masks[view_idx] = torch.zeros((batch_size, pts3d.shape[1] * pts3d.shape[2]), device=cache_device, dtype=torch.bool)
        view_pts[view_idx] = pts3d
        view_valid[view_idx] = valid_mask.view(batch_size, -1)
        prepared_views[view_idx] = {
            "camera_intrinsics": torch.as_tensor(view["camera_intrinsics"], device=cache_device, dtype=torch.float32),
            "camera_pose": torch.as_tensor(view["camera_pose"], device=cache_device, dtype=torch.float32),
            "pts3d": pts3d,
        }

    with torch.no_grad():
        for i, j in itertools.combinations(range(num_views), 2):
            forward_ij = _reproject_view_flat_batched(view_pts[i], prepared_views[j])
            forward_ji = _reproject_view_flat_batched(view_pts[j], prepared_views[i])
            recip_i = _reciprocal_mask_batched(forward_ij, forward_ji)
            recip_j = _reciprocal_mask_batched(forward_ji, forward_ij)
            keep_i = _keep_reciprocal_with_valid_depth_batched(
                recip_i,
                forward_ij,
                view_valid[i],
                view_valid[j],
            )
            keep_j = _keep_reciprocal_with_valid_depth_batched(
                recip_j,
                forward_ji,
                view_valid[j],
                view_valid[i],
            )
            flat_masks[i] |= keep_i
            flat_masks[j] |= keep_j

    return _build_overlap_cache_from_flat_masks(flat_masks, views, device=cache_device)


def _build_multiview_overlap_cache(pair_corres, views, device):
    if pair_corres is None:
        return None
    if not isinstance(pair_corres, dict):
        raise AssertionError(f"pair_corres must be dict or None, got {type(pair_corres)}")

    num_views = len(views)
    if num_views == 0:
        raise AssertionError("views must be non-empty.")
    batch_size = int(views[0]["img"].shape[0])

    cache = {}
    for view_idx in range(num_views):
        proj_chunks = []
        valid_chunks = []
        for (i, j), entry in pair_corres.items():
            if i != view_idx and j != view_idx:
                continue
            if not isinstance(entry, (list, tuple)):
                raise AssertionError(f"pair_corres[{(i, j)}] must be tuple/list, got {type(entry)}")
            if len(entry) == 2:
                pos_i, pos_j = entry
                valid = None
            else:
                pos_i, pos_j, valid = entry[:3]

            pos = pos_i if i == view_idx else pos_j
            proj = torch.as_tensor(pos).to(device=device, dtype=torch.long, non_blocking=True)
            if proj.ndim != 3 or proj.shape[-1] != 2:
                raise AssertionError(f"pair_corres[{(i, j)}] proj must be (B,N,2), got {tuple(proj.shape)}")
            if proj.shape[0] != batch_size:
                raise AssertionError(
                    f"pair_corres[{(i, j)}] batch mismatch: expected B={batch_size}, got {proj.shape[0]}"
                )
            if valid is None:
                vmask = torch.ones(proj.shape[:2], device=device, dtype=torch.bool)
            else:
                vmask = torch.as_tensor(valid).to(device=device, dtype=torch.bool, non_blocking=True)
                if vmask.shape != proj.shape[:2]:
                    raise AssertionError(
                        f"pair_corres[{(i, j)}] valid shape mismatch: {tuple(vmask.shape)} vs {tuple(proj.shape[:2])}"
                    )
            proj_chunks.append(proj)
            valid_chunks.append(vmask)

        if len(proj_chunks) == 0:
            cache[view_idx] = {
                "proj": torch.empty((batch_size, 0, 2), device=device, dtype=torch.long),
                "valid": torch.empty((batch_size, 0), device=device, dtype=torch.bool),
            }
            continue

        cache[view_idx] = {
            "proj": torch.cat(proj_chunks, dim=1),
            "valid": torch.cat(valid_chunks, dim=1),
        }

    return cache


def _build_pair_overlap_cache_from_pair_entry(pos_i, pos_j, valid, view_idx_i, view_idx_j, device):
    proj_i = torch.as_tensor(pos_i).to(device=device, dtype=torch.long, non_blocking=True)
    proj_j = torch.as_tensor(pos_j).to(device=device, dtype=torch.long, non_blocking=True)
    if proj_i.ndim != 3 or proj_i.shape[-1] != 2:
        raise AssertionError(f"pair proj_i must be (B,N,2), got {tuple(proj_i.shape)}")
    if proj_j.ndim != 3 or proj_j.shape[-1] != 2:
        raise AssertionError(f"pair proj_j must be (B,N,2), got {tuple(proj_j.shape)}")
    if proj_i.shape[:2] != proj_j.shape[:2]:
        raise AssertionError(f"pair proj shape mismatch: {tuple(proj_i.shape)} vs {tuple(proj_j.shape)}")
    if valid is None:
        vmask = torch.ones(proj_i.shape[:2], device=device, dtype=torch.bool)
    else:
        vmask = torch.as_tensor(valid).to(device=device, dtype=torch.bool, non_blocking=True)
        if vmask.shape != proj_i.shape[:2]:
            raise AssertionError(
                f"pair valid shape mismatch: {tuple(vmask.shape)} vs {tuple(proj_i.shape[:2])}"
            )
    return {
        int(view_idx_i): {"proj": proj_i, "valid": vmask},
        int(view_idx_j): {"proj": proj_j, "valid": vmask.clone()},
    }


def _build_multiview_overlap_cache_from_views(views, device):
    if len(views) == 0:
        raise AssertionError("views must be non-empty.")
    has_proj = all("gt_overlap_proj2d" in v for v in views)
    has_valid = all("gt_overlap_valid" in v for v in views)
    if not has_proj or not has_valid:
        return None

    batch_size = int(views[0]["img"].shape[0])
    cache = {}
    for view_idx, view in enumerate(views):
        proj = torch.as_tensor(view["gt_overlap_proj2d"]).to(device=device, dtype=torch.long, non_blocking=True)
        valid = torch.as_tensor(view["gt_overlap_valid"]).to(device=device, dtype=torch.bool, non_blocking=True)
        if proj.ndim != 3 or proj.shape[-1] != 2:
            raise AssertionError(
                f"views[{view_idx}]['gt_overlap_proj2d'] must be (B,N,2), got {tuple(proj.shape)}"
            )
        if valid.ndim != 2:
            raise AssertionError(f"views[{view_idx}]['gt_overlap_valid'] must be (B,N), got {tuple(valid.shape)}")
        if proj.shape[0] != batch_size:
            raise AssertionError(
                f"views[{view_idx}] overlap batch mismatch: expected B={batch_size}, got {proj.shape[0]}"
            )
        if valid.shape != proj.shape[:2]:
            raise AssertionError(
                f"views[{view_idx}] overlap valid shape mismatch: {tuple(valid.shape)} vs {tuple(proj.shape[:2])}"
            )
        cache[view_idx] = {"proj": proj, "valid": valid}
    return cache


def _interleave_overlap_for_symmetric_pair(overlap_cache, view_idx_fwd, view_idx_rev, Bsym, device):
    if overlap_cache is None:
        return None, None
    if view_idx_fwd not in overlap_cache or view_idx_rev not in overlap_cache:
        raise AssertionError("Missing view index in overlap cache.")

    fwd = overlap_cache[view_idx_fwd]
    rev = overlap_cache[view_idx_rev]
    proj_fwd = torch.as_tensor(fwd["proj"]).to(device=device, dtype=torch.long, non_blocking=True)
    valid_fwd = torch.as_tensor(fwd["valid"]).to(device=device, dtype=torch.bool, non_blocking=True)
    proj_rev = torch.as_tensor(rev["proj"]).to(device=device, dtype=torch.long, non_blocking=True)
    valid_rev = torch.as_tensor(rev["valid"]).to(device=device, dtype=torch.bool, non_blocking=True)
    if proj_fwd.ndim != 3 or proj_rev.ndim != 3:
        raise AssertionError("overlap cache proj must be rank-3.")
    if valid_fwd.ndim != 2 or valid_rev.ndim != 2:
        raise AssertionError("overlap cache valid must be rank-2.")
    if proj_fwd.shape[0] != proj_rev.shape[0]:
        raise AssertionError("overlap cache batch mismatch between pair views.")
    B = int(proj_fwd.shape[0])
    if Bsym != 2 * B:
        raise AssertionError(f"symmetric batch mismatch: Bsym={Bsym}, expected {2 * B}")
    M_fwd = int(proj_fwd.shape[1])
    M_rev = int(proj_rev.shape[1])
    M = max(M_fwd, M_rev)
    if M == 0:
        return None, None

    proj = torch.zeros((Bsym, M, 2), device=device, dtype=torch.long)
    valid = torch.zeros((Bsym, M), device=device, dtype=torch.bool)
    if M_fwd > 0:
        proj[0::2, :M_fwd] = proj_fwd
        valid[0::2, :M_fwd] = valid_fwd
    if M_rev > 0:
        proj[1::2, :M_rev] = proj_rev
        valid[1::2, :M_rev] = valid_rev
    return proj, valid


def _sample_sfm_points_from_cache(cache, n_points, pct, min_score, device):
    if cache is None:
        empty = torch.zeros((1, 0, 3), device=device, dtype=torch.float32)
        proj_empty = torch.zeros((1, 0, 2), device=device, dtype=torch.float32)
        mask_empty = torch.zeros((1, 0), dtype=torch.bool, device=device)
        score_empty = torch.zeros((1, 0), device=device, dtype=torch.float32)
        return empty, proj_empty, mask_empty, score_empty

    if cache["pts3d"].dtype != torch.float32:
        raise AssertionError(f"scaffold cache pts3d must be float32, got {cache['pts3d'].dtype}")
    if cache["proj2d"].dtype != torch.float32:
        raise AssertionError(f"scaffold cache proj2d must be float32, got {cache['proj2d'].dtype}")
    if cache["score"].dtype != torch.float32:
        raise AssertionError(f"scaffold cache score must be float32, got {cache['score'].dtype}")
    pts = cache["pts3d"].to(device=device, dtype=torch.float32)
    proj = cache["proj2d"].to(device=device, dtype=torch.float32)
    M = int(pts.shape[0])
    if M == 0:
        empty = pts.new_zeros((1, 0, 3))
        proj_empty = proj.new_zeros((1, 0, 2))
        mask_empty = torch.zeros((1, 0), dtype=torch.bool, device=device)
        score_empty = pts.new_zeros((1, 0))
        return empty, proj_empty, mask_empty, score_empty

    scores = cache["score"].to(device=device, dtype=torch.float32)
    if min_score > 0:
        keep = scores >= float(min_score)
        if keep.sum().item() == 0:
            empty = pts.new_zeros((1, 0, 3))
            proj_empty = proj.new_zeros((1, 0, 2))
            mask_empty = torch.zeros((1, 0), dtype=torch.bool, device=device)
            score_empty = pts.new_zeros((1, 0))
            return empty, proj_empty, mask_empty, score_empty
        pts = pts[keep]
        proj = proj[keep]
        scores = scores[keep]
    # Break score ties deterministically so equal-score caches do not silently
    # degrade into raster-order sampling bias (for example over-selecting the
    # top of an image when cache points were flattened row-major).
    view_idx = int(cache.get("view_idx", 0))
    tie_seed = torch.arange(scores.shape[0], device=device, dtype=torch.int64)
    tie_key = (tie_seed * 1103515245 + int(view_idx) * 12345) & 0x7FFFFFFF
    tie_order = torch.argsort(tie_key, descending=True, stable=True)
    score_order = torch.argsort(scores[tie_order], descending=True, stable=True)
    order = tie_order[score_order]
    pts = pts[order]
    proj = proj[order]
    scores = scores[order]
    M = int(pts.shape[0])

    if n_points > 0:
        m = min(int(n_points), M)
    elif pct > 0:
        m = int(np.floor(M * (pct / 100.0)))
        if m == 0:
            m = 1
        m = min(m, M)
    else:
        m = M

    idx = torch.arange(M, device=device)[:m]
    # idx = torch.randperm(M, device=device)[:m]

    pts_sel = pts[idx][None]
    proj_sel = proj[idx][None]
    score_sel = scores[idx][None]
    mask = torch.ones((1, m), dtype=torch.bool, device=device)
    return pts_sel, proj_sel, mask, score_sel


def _positive_depth_values(*xyz):
    vals = []
    for pts in xyz:
        z = pts[..., 2].reshape(-1)
        keep = torch.isfinite(z) & (z > 1e-8)
        if bool(keep.any()):
            vals.append(z[keep])
    if len(vals) == 0:
        return None
    return torch.cat(vals, dim=0)


def _pred_depth_cap(*xyz):
    z = _positive_depth_values(*xyz)
    if z is None:
        return None
    q = float(torch.quantile(z, _SCAFFOLD_PRED_DEPTH_Q).item())
    if not np.isfinite(q) or q <= 0:
        return None
    return _SCAFFOLD_PRED_DEPTH_MULT * q


def _trim_far_sfm_mask(xyz: torch.Tensor, mask: torch.Tensor, pred_depth_cap: float | None) -> torch.Tensor:
    z = xyz[:, 2]
    keep = mask & torch.isfinite(xyz).all(dim=-1) & torch.isfinite(z) & (z > 1e-8)
    if pred_depth_cap is not None:
        keep = keep & (z <= float(pred_depth_cap))
    z_keep = z[keep]
    if z_keep.numel() == 0:
        return torch.zeros_like(mask)
    sfm_depth_cap = _SCAFFOLD_SFM_DEPTH_MULT * float(torch.median(z_keep).item())
    if not np.isfinite(sfm_depth_cap) or sfm_depth_cap <= 0:
        return torch.zeros_like(mask)
    return keep & (z <= sfm_depth_cap)


def _rescale_trimmed_sfm_direction(
        *,
        pred1: torch.Tensor,
        proj1: torch.Tensor,
        pts1_cam: torch.Tensor,
        msk1: torch.Tensor,
        pred2: torch.Tensor,
        proj2: torch.Tensor,
        pts2_cam: torch.Tensor,
        msk2: torch.Tensor,
        pred_depth_cap: float | None,
        scale: float,
):
    pts1_scaled = pts1_cam * float(scale)
    pts2_scaled = pts2_cam * float(scale)
    msk1_trim = _trim_far_sfm_mask(pts1_scaled, msk1, pred_depth_cap)
    msk2_trim = _trim_far_sfm_mask(pts2_scaled, msk2, pred_depth_cap)
    trimmed_any = bool((msk1_trim != msk1).any().item() or (msk2_trim != msk2).any().item())
    if trimmed_any:
        refined = estimate_scaffold_scale(pred1, proj1, pts1_cam, msk1_trim, pred2, proj2, pts2_cam, msk2_trim)
        if refined is not None and np.isfinite(refined) and refined > 0:
            scale = float(refined)
            pts1_scaled = pts1_cam * float(scale)
            pts2_scaled = pts2_cam * float(scale)
            msk1_trim = _trim_far_sfm_mask(pts1_scaled, msk1, pred_depth_cap)
            msk2_trim = _trim_far_sfm_mask(pts2_scaled, msk2, pred_depth_cap)
    return float(scale), pts1_scaled, pts2_scaled, msk1_trim, msk2_trim


def _weighted_median(values: torch.Tensor, weights: torch.Tensor):
    keep = torch.isfinite(values) & torch.isfinite(weights) & (weights > 0)
    if not keep.any():
        return None
    values = values[keep]
    weights = weights[keep]
    order = torch.argsort(values)
    values = values[order]
    weights = weights[order]
    cdf = torch.cumsum(weights, dim=0)
    cutoff = 0.5 * cdf[-1]
    idx = torch.searchsorted(cdf, cutoff)
    idx = torch.clamp(idx, 0, values.shape[0] - 1)
    return values[idx]


def _precision_weights(score: torch.Tensor | None, valid: torch.Tensor):
    n = int(valid.sum().item())
    if n == 0:
        return valid.new_zeros((0,), dtype=torch.float32)
    if score is None:
        return torch.ones((n,), device=valid.device, dtype=torch.float32)
    if score.shape != valid.shape:
        raise AssertionError(f"score shape mismatch: {tuple(score.shape)} vs {tuple(valid.shape)}")
    w = torch.clamp(score[valid].float(), min=0.0)
    if w.numel() > 1:
        w_cap = torch.quantile(w, 0.99)
        if torch.isfinite(w_cap) and w_cap > 0:
            w = torch.clamp(w, max=w_cap)
    if (w > 0).any():
        return w
    return torch.ones_like(w)


def _robust_weighted_scale(ratios: torch.Tensor, weights: torch.Tensor):
    scale0 = _weighted_median(ratios, weights)
    if scale0 is None:
        return None
    log_ratios = torch.log(ratios.clamp_min(1e-12))
    center = torch.log(scale0.clamp_min(1e-12))
    abs_dev = torch.abs(log_ratios - center)
    mad = torch.median(abs_dev)
    sigma = torch.clamp(1.4826 * mad, min=1e-6)
    u = abs_dev / (4.685 * sigma)
    robust = torch.square(torch.clamp(1.0 - u * u, min=0.0))
    scale1 = _weighted_median(ratios, weights * robust)
    if scale1 is None:
        scale1 = scale0
    return float(scale1.item())


def _dense_imloc_scale(
        pred1: torch.Tensor,
        proj1: torch.Tensor,
        pts1_cam: torch.Tensor,
        msk1: torch.Tensor,
        pred2: torch.Tensor,
        proj2: torch.Tensor,
        pts2_cam: torch.Tensor,
        msk2: torch.Tensor,
        score1: torch.Tensor | None,
        score2: torch.Tensor | None,
):
    ratios = []
    weights = []
    r1_map, v1 = scaffold_depth_ratio_map(pred1, proj1, pts1_cam, msk1)
    if v1.any():
        ratios.append(r1_map[v1])
        weights.append(_precision_weights(score1, v1))
    r2_map, v2 = scaffold_depth_ratio_map(pred2, proj2, pts2_cam, msk2)
    if v2.any():
        ratios.append(r2_map[v2])
        weights.append(_precision_weights(score2, v2))
    if not ratios:
        return None
    return _robust_weighted_scale(torch.cat(ratios), torch.cat(weights))


def _precomputed_cache_entry_has_any_data(cache_entry):
    if cache_entry is None:
        return False
    if isinstance(cache_entry, dict):
        return True
    if isinstance(cache_entry, (list, tuple)):
        return any(item is not None for item in cache_entry)
    raise AssertionError(f"Unsupported precomputed cache entry type: {type(cache_entry)}")


def _select_precomputed_cache_for_iter(cache_list, iter_idx, view_idx):
    if iter_idx < 1:
        raise AssertionError(f"iter_idx must be >= 1 for precomputed cache selection, got {iter_idx}")
    if not isinstance(cache_list, list):
        raise AssertionError(f"precomputed scaffold_cache for view {view_idx} must be list[B], got {type(cache_list)}")

    selected = []
    for b, entry in enumerate(cache_list):
        if entry is None:
            selected.append(None)
            continue
        if isinstance(entry, dict):
            if iter_idx > 1:
                raise AssertionError(
                    f"precomputed cache for view {view_idx}, batch {b} has only one iteration, "
                    f"but iter_idx={iter_idx} requested."
                )
            selected.append(entry)
            continue
        if isinstance(entry, (list, tuple)):
            if len(entry) == 0:
                selected.append(None)
                continue
            cache_pos = int(iter_idx) - 1
            if cache_pos >= len(entry):
                raise AssertionError(
                    f"precomputed cache for view {view_idx}, batch {b} has {len(entry)} iterations, "
                    f"but iter_idx={iter_idx} requested."
                )
            selected.append(entry[cache_pos])
            continue
        raise AssertionError(
            f"Unsupported precomputed cache entry type for view {view_idx}, batch {b}: {type(entry)}"
        )
    return selected


def _normalize_precomputed_cache_lists(cache_lists, batch_size):
    norm = []
    stats = []
    missing_any = False
    for view_idx, cache_list in enumerate(cache_lists):
        if cache_list is None:
            cache_list = [None] * batch_size
        assert isinstance(cache_list, list) and len(cache_list) == batch_size, "scaffold_cache must be list[B]"
        n_cached = sum(_precomputed_cache_entry_has_any_data(item) for item in cache_list)
        if n_cached != batch_size:
            missing_any = True
        norm.append(cache_list)
        stats.append(f"v{view_idx}:{n_cached}/{batch_size}")
    return norm, missing_any, stats


def _pad_sfm_points(pts, proj, msk, Mmax):
    if pts.shape[1] == Mmax:
        return pts, proj, msk
    B = pts.shape[0]
    pts_out = pts.new_zeros((B, Mmax, 3))
    proj_out = proj.new_zeros((B, Mmax, 2))
    msk_out = torch.zeros((B, Mmax), dtype=torch.bool, device=msk.device)
    if pts.shape[1] > 0:
        pts_out[:, :pts.shape[1]] = pts
        proj_out[:, :proj.shape[1]] = proj
        msk_out[:, :msk.shape[1]] = msk
    return pts_out, proj_out, msk_out


def _pad_sfm_scores(scores, Mmax):
    if scores.shape[1] == Mmax:
        return scores
    B = scores.shape[0]
    out = scores.new_zeros((B, Mmax))
    if scores.shape[1] > 0:
        out[:, :scores.shape[1]] = scores
    return out


def _merge_sparse_sfm_with_gt_fallback(cache_sfm, gt_sfm, fallback_original_mask):
    if not torch.is_tensor(fallback_original_mask) or fallback_original_mask.ndim != 1:
        raise AssertionError(
            f"fallback_original_mask must be a 1D tensor, got {type(fallback_original_mask)!r} "
            f"with shape={getattr(fallback_original_mask, 'shape', None)}."
        )
    B = int(fallback_original_mask.numel())
    row_mask = fallback_original_mask.to(dtype=torch.bool)[:, None].expand(B, 2).reshape(2 * B)
    out = dict(cache_sfm)

    sparse_keys = (
        "sfm_points_pts3d",
        "sfm_points_proj2d",
        "sfm_points_mask",
        "sfm_points_score",
    )
    for key in sparse_keys:
        if key not in cache_sfm or key not in gt_sfm:
            raise AssertionError(f"Cannot merge GT fallback SfM: missing {key!r}.")
        cache_value = cache_sfm[key]
        gt_value = gt_sfm[key]
        if not torch.is_tensor(cache_value) or not torch.is_tensor(gt_value):
            raise AssertionError(f"Cannot merge GT fallback SfM: {key!r} must be tensor-valued.")
        if cache_value.ndim < 2 or gt_value.ndim < 2:
            raise AssertionError(
                f"Cannot merge GT fallback SfM: {key!r} must have shape [B,M,...], "
                f"got {tuple(cache_value.shape)} and {tuple(gt_value.shape)}."
            )
        if int(cache_value.shape[0]) != 2 * B or int(gt_value.shape[0]) != 2 * B:
            raise AssertionError(
                f"Cannot merge GT fallback SfM: {key!r} batch mismatch, "
                f"got {tuple(cache_value.shape)} and {tuple(gt_value.shape)} for original B={B}."
            )
        M = max(int(cache_value.shape[1]), int(gt_value.shape[1]))

        def _pad(value):
            if int(value.shape[1]) == M:
                return value
            padded = value.new_zeros((int(value.shape[0]), M, *value.shape[2:]))
            if int(value.shape[1]) > 0:
                padded[:, : int(value.shape[1])] = value
            return padded

        merged = _pad(cache_value).clone()
        merged[row_mask] = _pad(gt_value)[row_mask]
        out[key] = merged

    # Mixed cache/GT fallback rows are already in the right point coordinate
    # space for model input. Keep GGPT-SfM scale anchoring only for cached rows.
    for key in ("sfm_points_scaffold_norm_factor", "sfm_points_scaffold_gt_norm_factor"):
        value = out.get(key)
        if torch.is_tensor(value):
            value = value.clone()
            if int(value.shape[0]) != 2 * B:
                raise AssertionError(f"{key} batch mismatch during GT fallback merge: {tuple(value.shape)}.")
            value[row_mask] = 0
            out[key] = value

    if "sfm_points_norm_factor" in gt_sfm:
        gt_norm = gt_sfm["sfm_points_norm_factor"]
        if not torch.is_tensor(gt_norm):
            raise AssertionError("Cannot merge GT fallback SfM: sfm_points_norm_factor must be tensor-valued.")
        if int(gt_norm.shape[0]) != 2 * B:
            raise AssertionError(
                "Cannot merge GT fallback SfM: sfm_points_norm_factor batch mismatch, "
                f"got {tuple(gt_norm.shape)} for original B={B}."
            )
        merged_gt_norm = gt_norm.new_zeros(gt_norm.shape)
        merged_gt_norm[row_mask] = gt_norm[row_mask]
        out["sfm_points_gt_fallback_norm_factor"] = merged_gt_norm

    for key in ("sfm_camera_intrinsics_valid", "sfm_camera_pose_valid"):
        value = out.get(key)
        if torch.is_tensor(value):
            value = value.clone()
            if int(value.shape[0]) != 2 * B:
                raise AssertionError(f"{key} batch mismatch during GT fallback merge: {tuple(value.shape)}.")
            value[row_mask] = False
            out[key] = value

    return out


def _original_rows_with_empty_sparse_sfm(sfm1, sfm2):
    masks = []
    for name, sfm in (("view1", sfm1), ("view2", sfm2)):
        if not isinstance(sfm, dict) or "sfm_points_mask" not in sfm:
            raise AssertionError(f"{name} SfM output is missing sfm_points_mask.")
        mask = sfm["sfm_points_mask"]
        if not torch.is_tensor(mask) or mask.ndim != 2:
            raise AssertionError(f"{name}.sfm_points_mask must be [2B,M], got {getattr(mask, 'shape', None)}.")
        masks.append(mask.to(dtype=torch.bool))
    batch_size_sym = int(masks[0].shape[0])
    if batch_size_sym == 0 or batch_size_sym % 2 != 0:
        raise AssertionError(f"Sparse SfM fallback expects non-empty symmetric batch, got B={batch_size_sym}.")
    if int(masks[1].shape[0]) != batch_size_sym:
        raise AssertionError(
            "Sparse SfM fallback mask batch mismatch: "
            f"view1={tuple(masks[0].shape)}, view2={tuple(masks[1].shape)}."
        )
    empty_sym = (masks[0].sum(dim=1) <= 0) | (masks[1].sum(dim=1) <= 0)
    return empty_sym[0::2] | empty_sym[1::2]


def _pow3r_raster_support_rows(sfm, *, image_hw, source_camera_pose=None, target_camera_pose=None):
    for key in ("sfm_points_pts3d", "sfm_points_proj2d", "sfm_points_mask"):
        if key not in sfm:
            raise AssertionError(f"Pow3R raster-support check missing {key!r}.")
    pts3d = sfm["sfm_points_pts3d"]
    proj2d = sfm["sfm_points_proj2d"]
    mask = sfm["sfm_points_mask"]
    if not (torch.is_tensor(pts3d) and torch.is_tensor(proj2d) and torch.is_tensor(mask)):
        raise AssertionError("Pow3R raster-support check expects tensor-valued SfM fields.")
    if pts3d.ndim != 3 or pts3d.shape[-1] != 3:
        raise AssertionError(f"sfm_points_pts3d must be [B,M,3], got {tuple(pts3d.shape)}.")
    if proj2d.shape != pts3d.shape[:2] + (2,):
        raise AssertionError(f"sfm_points_proj2d shape mismatch: {tuple(proj2d.shape)} vs {tuple(pts3d.shape)}.")
    if mask.shape != pts3d.shape[:2]:
        raise AssertionError(f"sfm_points_mask shape mismatch: {tuple(mask.shape)} vs {tuple(pts3d.shape)}.")

    B = int(pts3d.shape[0])
    H, W = int(image_hw[0]), int(image_hw[1])
    pts_check = pts3d.to(dtype=torch.float32)
    rows_with_pose = torch.ones((B,), device=pts3d.device, dtype=torch.bool)
    if source_camera_pose is not None or target_camera_pose is not None:
        if source_camera_pose is None or target_camera_pose is None:
            raise AssertionError("Pow3R raster-support pose transform requires both source and target poses.")
        source_c2w = source_camera_pose.to(device=pts3d.device, dtype=torch.float32)
        target_c2w = target_camera_pose.to(device=pts3d.device, dtype=torch.float32)
        if source_c2w.shape != (B, 4, 4) or target_c2w.shape != (B, 4, 4):
            raise AssertionError(
                "Pow3R raster-support pose shape mismatch: "
                f"source={tuple(source_c2w.shape)} target={tuple(target_c2w.shape)} pts={tuple(pts3d.shape)}."
            )
        source_valid = sfm.get("_pow3r_source_pose_valid")
        target_valid = sfm.get("_pow3r_target_pose_valid")
        if source_valid is not None:
            rows_with_pose &= torch.as_tensor(source_valid, device=pts3d.device, dtype=torch.bool).reshape(-1)
        if target_valid is not None:
            rows_with_pose &= torch.as_tensor(target_valid, device=pts3d.device, dtype=torch.bool).reshape(-1)
        rows_with_pose &= torch.isfinite(source_c2w).flatten(1).all(dim=1)
        rows_with_pose &= torch.isfinite(target_c2w).flatten(1).all(dim=1)

        pts_check = torch.zeros_like(pts_check)
        if bool(rows_with_pose.any().item()):
            row_idx = torch.nonzero(rows_with_pose, as_tuple=False).flatten()
            scale = sfm.get("sfm_points_scaffold_norm_factor")
            if torch.is_tensor(scale):
                scale = scale.to(device=pts3d.device, dtype=torch.float32).reshape(-1)
                if scale.shape != (B,):
                    raise AssertionError(f"sfm_points_scaffold_norm_factor must be [B], got {tuple(scale.shape)}.")
                scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            else:
                scale = torch.ones((B,), device=pts3d.device, dtype=torch.float32)
            source_i = source_c2w[row_idx].clone()
            target_i = target_c2w[row_idx].clone()
            scale_i = scale[row_idx]
            source_i[:, :3, 3] = source_i[:, :3, 3] * scale_i[:, None]
            target_i[:, :3, 3] = target_i[:, :3, 3] * scale_i[:, None]
            target_w2c = torch.linalg.inv(target_i)
            pts_i = pts3d[row_idx].to(dtype=torch.float32)
            points_world = torch.einsum("bij,bmj->bmi", source_i[:, :3, :3], pts_i) + source_i[:, None, :3, 3]
            pts_check[row_idx] = (
                torch.einsum("bij,bmj->bmi", target_w2c[:, :3, :3], points_world)
                + target_w2c[:, None, :3, 3]
            )

    depth = pts_check[..., 2]
    valid = (
        mask.to(dtype=torch.bool)
        & rows_with_pose[:, None]
        & torch.isfinite(pts_check).all(dim=-1)
        & torch.isfinite(proj2d).all(dim=-1)
        & torch.isfinite(depth)
        & (depth > 0.0)
    )
    xy = torch.round(proj2d.to(device=pts3d.device, dtype=torch.float32)).to(torch.long)
    x = xy[..., 0]
    y = xy[..., 1]
    valid &= (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return valid.any(dim=1)


def _original_rows_with_empty_pow3r_raster_support(sfm1, sfm2, view1, view2):
    Bsym = int(view1["img"].shape[0])
    if Bsym == 0 or Bsym % 2 != 0:
        raise AssertionError(f"Pow3R raster fallback expects non-empty symmetric batch, got B={Bsym}.")
    if int(view2["img"].shape[0]) != Bsym:
        raise AssertionError(
            f"Pow3R raster fallback image batch mismatch: {view1['img'].shape[0]} vs {view2['img'].shape[0]}."
        )

    pose1 = sfm1.get("sfm_camera_pose")
    pose2 = sfm2.get("sfm_camera_pose")
    pose1_valid = sfm1.get("sfm_camera_pose_valid")
    pose2_valid = sfm2.get("sfm_camera_pose_valid")
    if pose1 is None or pose2 is None:
        return torch.ones((Bsym // 2,), device=view1["img"].device, dtype=torch.bool)

    sfm2_for_target = dict(sfm2)
    if pose1_valid is not None:
        sfm2_for_target["_pow3r_source_pose_valid"] = pose1_valid
    if pose2_valid is not None:
        sfm2_for_target["_pow3r_target_pose_valid"] = pose2_valid

    view1_support = _pow3r_raster_support_rows(
        sfm1,
        image_hw=view1["img"].shape[-2:],
    )
    view2_support = _pow3r_raster_support_rows(
        sfm2_for_target,
        image_hw=view2["img"].shape[-2:],
        source_camera_pose=pose1,
        target_camera_pose=pose2,
    )
    if view1_support.shape != (Bsym,) or view2_support.shape != (Bsym,):
        raise AssertionError(
            "Pow3R raster fallback support-shape mismatch: "
            f"view1={tuple(view1_support.shape)} view2={tuple(view2_support.shape)} B={Bsym}."
        )
    empty_sym = (~view1_support) | (~view2_support)
    return empty_sym[0::2] | empty_sym[1::2]


def _warn_limited_on_model(model_u, attr_name, message, *, max_warnings=8):
    warn_count = int(getattr(model_u, attr_name, 0))
    if warn_count < int(max_warnings):
        print(f"{message} count={warn_count + 1}", flush=True)
    setattr(model_u, attr_name, warn_count + 1)


def _handle_empty_precomputed_sfm_support(
        *,
        model,
        model_u,
        sfm1,
        sfm2,
        fallback_to_gt,
        empty_original_rows,
):
    """Resolve zero-support precomputed SfM rows without leaking GT at eval time.

    Training is allowed to mark those rows for GT fallback because that is an
    explicit curriculum path. Evaluation is not: standard point-token models get
    empty SfM masks for that pair, while Pow3R-style depth/pointmap conditioning
    runs image-only because an empty rasterized condition is not a meaningful
    Pow3R input.
    """
    if not bool(empty_original_rows.any().item()):
        return sfm1, sfm2, fallback_to_gt

    if bool(getattr(model, "training", False)):
        return (
            sfm1,
            sfm2,
            fallback_to_gt.to(device=empty_original_rows.device, dtype=torch.bool) | empty_original_rows,
        )

    bad_rows = torch.nonzero(empty_original_rows, as_tuple=False).flatten().tolist()
    pow3r_mode = str(getattr(model_u, "pow3r_point_inject_mode", "none"))
    if pow3r_mode != "none":
        _warn_limited_on_model(
            model_u,
            "_eval_unconditioned_fallback_warn_count",
            "WARNING:::pow3r-precomputed eval-unconditioned-fallback "
            f"original_batch_rows={bad_rows}",
        )
        return {}, {}, fallback_to_gt

    _warn_limited_on_model(
        model_u,
        "_eval_empty_sparse_sfm_warn_count",
        "WARNING:::precomputed-sfm eval-empty-pair-support "
        f"original_batch_rows={bad_rows}; passing empty SfM masks for this pair without GT fallback.",
    )
    return sfm1, sfm2, fallback_to_gt


def _build_dense_sfm_maps_from_gt(view1, view2):
    return _build_dense_sfm_maps_from_gt_with_overlap(
        view1=view1,
        view2=view2,
        overlap_proj1=None,
        overlap_valid1=None,
        overlap_proj2=None,
        overlap_valid2=None,
        precision_value=72.0,
    )


def _build_dense_overlap_mask_from_proj(view, proj, valid, H, W):
    if proj is None or valid is None:
        return None
    if proj.ndim != 3 or proj.shape[-1] != 2:
        raise AssertionError(f"dense overlap proj must be [B,N,2], got {tuple(proj.shape)}")
    if valid.ndim != 2 or valid.shape != proj.shape[:2]:
        raise AssertionError(
            f"dense overlap valid shape mismatch: {tuple(valid.shape)} vs {tuple(proj.shape[:2])}"
        )
    B = proj.shape[0]
    proj_l = _proj_to_landscape(proj, view)
    x = proj_l[..., 0]
    y = proj_l[..., 1]
    in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    keep = valid & in_bounds
    out = torch.zeros((B, H, W), device=proj.device, dtype=torch.bool)
    for b in range(B):
        kb = keep[b]
        if not kb.any():
            continue
        xb = x[b][kb].to(torch.long)
        yb = y[b][kb].to(torch.long)
        out[b, yb, xb] = True
    return out


def _build_dense_sfm_maps_from_gt_with_overlap(
        view1,
        view2,
        overlap_proj1,
        overlap_valid1,
        overlap_proj2,
        overlap_valid2,
        precision_value: float,
):
    world_to_cam1 = torch.linalg.inv(view1["camera_pose"])
    gt_pts1 = geotrf(world_to_cam1, view1["pts3d"])
    gt_pts2 = geotrf(world_to_cam1, view2["pts3d"])
    valid1 = view1["valid_mask"].to(torch.bool)
    valid2 = view2["valid_mask"].to(torch.bool)
    finite1 = torch.isfinite(gt_pts1).all(dim=-1)
    finite2 = torch.isfinite(gt_pts2).all(dim=-1)
    valid1 = valid1 & finite1
    valid2 = valid2 & finite2

    B, H, W, _ = gt_pts1.shape
    if gt_pts2.shape != gt_pts1.shape:
        raise AssertionError(
            f"GT dense shape mismatch: view1={tuple(gt_pts1.shape)} view2={tuple(gt_pts2.shape)}"
        )
    if overlap_proj1 is not None or overlap_valid1 is not None:
        if overlap_proj1 is None or overlap_valid1 is None:
            raise AssertionError("overlap_proj1 and overlap_valid1 must be both provided or both None.")
        m1 = _build_dense_overlap_mask_from_proj(view1, overlap_proj1, overlap_valid1, H, W)
        if m1.shape != valid1.shape:
            raise AssertionError(
                f"dense overlap mask1 shape mismatch: {tuple(m1.shape)} vs {tuple(valid1.shape)}"
            )
        valid1 = valid1 & m1
    if overlap_proj2 is not None or overlap_valid2 is not None:
        if overlap_proj2 is None or overlap_valid2 is None:
            raise AssertionError("overlap_proj2 and overlap_valid2 must be both provided or both None.")
        m2 = _build_dense_overlap_mask_from_proj(view2, overlap_proj2, overlap_valid2, H, W)
        if m2.shape != valid2.shape:
            raise AssertionError(
                f"dense overlap mask2 shape mismatch: {tuple(m2.shape)} vs {tuple(valid2.shape)}"
            )
        valid2 = valid2 & m2

    if not np.isfinite(float(precision_value)) or float(precision_value) < 0.0:
        raise AssertionError(f"invalid precision_value for dense GT maps: {precision_value}")
    pval = float(precision_value)

    def _pack(pts, valid):
        depth = pts[..., 2].clone()
        depth[~valid] = 0.0
        precision = torch.zeros((B, H, W), device=pts.device, dtype=torch.float32)
        precision[valid] = pval
        count = valid.to(torch.float32)
        pts_out = torch.zeros_like(pts)
        pts_out[valid] = pts[valid]
        return {
            "dense_sfm_pts3d": pts_out,
            "dense_sfm_depth": depth,
            "dense_sfm_precision": precision,
            "dense_sfm_count": count,
            "dense_sfm_mask": valid,
            "dense_sfm_norm_factor_gt": torch.ones((B,), device=pts.device, dtype=torch.float32),
        }

    return _pack(gt_pts1, valid1), _pack(gt_pts2, valid2)


def _build_dense_sfm_maps_from_pred_pair(pred_pair, device):
    required = ("X11", "X12", "X21", "X22", "C11", "C12", "C21", "C22")
    for key in required:
        if key not in pred_pair:
            raise AssertionError(f"pred_pair missing required key {key!r} for dense pred injection.")

    def _to_map3(key):
        x = pred_pair[key]
        if not torch.is_tensor(x):
            raise AssertionError(f"pred_pair[{key!r}] must be a tensor, got {type(x)}.")
        if x.ndim != 4 or x.shape[-1] != 3:
            raise AssertionError(f"pred_pair[{key!r}] must have shape [B,H,W,3], got {tuple(x.shape)}.")
        return x.to(device=device, dtype=torch.float32)

    def _to_map1(key):
        x = pred_pair[key]
        if not torch.is_tensor(x):
            raise AssertionError(f"pred_pair[{key!r}] must be a tensor, got {type(x)}.")
        if x.ndim == 4 and x.shape[-1] == 1:
            x = x[..., 0]
        if x.ndim != 3:
            raise AssertionError(f"pred_pair[{key!r}] must have shape [B,H,W] or [B,H,W,1], got {tuple(x.shape)}.")
        return x.to(device=device, dtype=torch.float32)

    x11 = _to_map3("X11")
    x12 = _to_map3("X12")
    x21 = _to_map3("X21")
    x22 = _to_map3("X22")
    c11 = _to_map1("C11")
    c12 = _to_map1("C12")
    c21 = _to_map1("C21")
    c22 = _to_map1("C22")

    B, H, W, _ = x11.shape
    if x12.shape != x11.shape or x21.shape != x11.shape or x22.shape != x11.shape:
        raise AssertionError("pred_pair X** tensors must share identical [B,H,W,3] shape.")
    if c11.shape != (B, H, W) or c12.shape != (B, H, W) or c21.shape != (B, H, W) or c22.shape != (B, H, W):
        raise AssertionError("pred_pair C** tensors must share identical [B,H,W] shape.")

    Bsym = 2 * B
    pts1 = torch.zeros((Bsym, H, W, 3), device=device, dtype=torch.float32)
    pts2 = torch.zeros((Bsym, H, W, 3), device=device, dtype=torch.float32)
    prec1 = torch.zeros((Bsym, H, W), device=device, dtype=torch.float32)
    prec2 = torch.zeros((Bsym, H, W), device=device, dtype=torch.float32)

    pts1[0::2] = x11
    pts1[1::2] = x12
    pts2[0::2] = x21
    pts2[1::2] = x22
    prec1[0::2] = c11
    prec1[1::2] = c12
    prec2[0::2] = c21
    prec2[1::2] = c22

    valid1 = torch.isfinite(pts1).all(dim=-1) & torch.isfinite(prec1) & (pts1[..., 2] > 0.0)
    valid2 = torch.isfinite(pts2).all(dim=-1) & torch.isfinite(prec2) & (pts2[..., 2] > 0.0)
    depth1 = pts1[..., 2].clone()
    depth2 = pts2[..., 2].clone()
    depth1[~valid1] = 0.0
    depth2[~valid2] = 0.0
    prec1 = torch.clamp(prec1, min=0.0)
    prec2 = torch.clamp(prec2, min=0.0)
    prec1[~valid1] = 0.0
    prec2[~valid2] = 0.0
    count1 = valid1.to(torch.float32)
    count2 = valid2.to(torch.float32)
    pts1_out = torch.zeros_like(pts1)
    pts2_out = torch.zeros_like(pts2)
    pts1_out[valid1] = pts1[valid1]
    pts2_out[valid2] = pts2[valid2]
    norm = torch.ones((Bsym,), device=device, dtype=torch.float32)

    maps1 = {
        "dense_sfm_pts3d": pts1_out,
        "dense_sfm_depth": depth1,
        "dense_sfm_precision": prec1,
        "dense_sfm_count": count1,
        "dense_sfm_mask": valid1,
        "dense_sfm_norm_factor_pred": norm,
    }
    maps2 = {
        "dense_sfm_pts3d": pts2_out,
        "dense_sfm_depth": depth2,
        "dense_sfm_precision": prec2,
        "dense_sfm_count": count2,
        "dense_sfm_mask": valid2,
        "dense_sfm_norm_factor_pred": norm.clone(),
    }
    return maps1, maps2


def _normalize_dense_maps_with_sparse_gt_norm(view):
    if "dense_sfm_pts3d" not in view:
        return
    if "dense_sfm_depth" not in view or "sfm_points_norm_factor" not in view:
        raise AssertionError("dense GT normalization requires dense_sfm_depth and sfm_points_norm_factor.")
    norm = view["sfm_points_norm_factor"].to(device=view["dense_sfm_pts3d"].device, dtype=torch.float32)
    B = int(view["dense_sfm_pts3d"].shape[0])
    if norm.ndim != 1 or norm.shape[0] != B:
        raise AssertionError(f"sfm_points_norm_factor must be [B]={B}, got {tuple(norm.shape)}")
    if not torch.isfinite(norm).all():
        raise AssertionError("sfm_points_norm_factor must be finite for all batch items.")
    keep = norm > 0
    pts = view["dense_sfm_pts3d"].to(dtype=torch.float32)
    dep = view["dense_sfm_depth"].to(dtype=torch.float32)
    if keep.any():
        pts[keep] = pts[keep] / norm[keep, None, None, None]
        dep[keep] = dep[keep] / norm[keep, None, None]
    view["dense_sfm_pts3d"] = pts
    view["dense_sfm_depth"] = dep
    if "dense_sfm_norm_factor_gt" in view:
        view["dense_sfm_norm_factor_gt"] = norm.clone()


def _build_sfm_points_from_cache(
        view1,
        view2,
        cache1,
        cache2,
        n_points,
        pct,
        min_score,
        pred_pair,
        scale_mode="pred",
        norm_mode=None,
):
    device = view1["img"].device
    Bsym = int(view1["img"].shape[0])
    if Bsym % 2 != 0:
        raise AssertionError("Expected symmetric batch (even B) before injecting scaffold points.")
    B = Bsym // 2
    if scale_mode not in ("pred", "gt", "gt2"):
        raise ValueError(f"Unknown scale_mode={scale_mode!r}; expected 'pred', 'gt' or 'gt2'.")
    if scale_mode in ("gt", "gt2") and not norm_mode:
        raise AssertionError("scale_mode in {'gt','gt2'} requires a non-empty norm_mode from criterion.")

    cache1_list = [cache1] if isinstance(cache1, dict) else cache1
    cache2_list = [cache2] if isinstance(cache2, dict) else cache2
    if len(cache1_list) != B or len(cache2_list) != B:
        raise AssertionError("scaffold cache batch size mismatch.")

    def _portrait_flags(view):
        shape = view["true_shape"]
        assert isinstance(shape, torch.Tensor)
        assert shape.shape == (Bsym, 2)
        shape = shape.to(device=device)
        return shape[:, 1] < shape[:, 0]  # width < height in original coords

    portrait1_flags = _portrait_flags(view1)
    portrait2_flags = _portrait_flags(view2)

    def _name(view, idx):
        return (view["dataset"][idx], view["label"][idx], view["instance"][idx])

    def _gt_norm_factor_for_direction(v1, v2, idx):
        cam_from_world = torch.linalg.inv(v1["camera_pose"][idx:idx + 1].to(device=device))
        gt1 = geotrf(cam_from_world, v1["pts3d"][idx:idx + 1].to(device=device))
        gt2 = geotrf(cam_from_world, v2["pts3d"][idx:idx + 1].to(device=device))
        valid1 = v1["valid_mask"][idx:idx + 1].to(device=device)
        valid2 = v2["valid_mask"][idx:idx + 1].to(device=device)
        _, _, norm_factor = normalize_pointcloud(
            gt1, gt2, norm_mode, valid1, valid2, ret_factor=True
        )
        value = float(norm_factor.squeeze([1, 2, 3])[0].item())
        if not np.isfinite(value) or value <= 0:
            raise AssertionError(f"invalid GT norm factor ({value}) at idx={idx}")
        return value

    def _gt_normed_maps_for_direction(v1, v2, idx, is_portrait_v1, is_portrait_v2):
        cam_from_world = torch.linalg.inv(v1["camera_pose"][idx:idx + 1].to(device=device))
        gt1 = geotrf(cam_from_world, v1["pts3d"][idx:idx + 1].to(device=device))
        gt2 = geotrf(cam_from_world, v2["pts3d"][idx:idx + 1].to(device=device))
        valid1 = v1["valid_mask"][idx:idx + 1].to(device=device)
        valid2 = v2["valid_mask"][idx:idx + 1].to(device=device)
        gt1_norm, gt2_norm, norm_factor = normalize_pointcloud(
            gt1, gt2, norm_mode, valid1, valid2, ret_factor=True
        )
        value = float(norm_factor.squeeze([1, 2, 3])[0].item())
        if not np.isfinite(value) or value <= 0:
            raise AssertionError(f"invalid GT norm factor ({value}) at idx={idx}")
        gt1_map = gt1_norm[0]
        gt2_map = gt2_norm[0]
        if is_portrait_v1:
            gt1_map = gt1_map.swapaxes(0, 1)
        if is_portrait_v2:
            gt2_map = gt2_map.swapaxes(0, 1)
        return gt1_map, gt2_map, value

    for b in range(B):
        name10 = _name(view1, 2 * b)
        name20 = _name(view2, 2 * b)
        name11 = _name(view1, 2 * b + 1)
        name21 = _name(view2, 2 * b + 1)
        if not (name10 == name21 and name20 == name11):
            raise AssertionError("Symmetric batch ordering mismatch: expected (v1,v2) and (v2,v1).")

    v1_fwd_pts = []
    v1_rev_pts = []
    v1_fwd_proj = []
    v1_rev_proj = []
    v1_fwd_msk = []
    v1_rev_msk = []
    v1_fwd_score = []
    v1_rev_score = []
    v2_fwd_pts = []
    v2_rev_pts = []
    v2_fwd_proj = []
    v2_rev_proj = []
    v2_fwd_msk = []
    v2_rev_msk = []
    v2_fwd_score = []
    v2_rev_score = []
    Mmax_list = []
    scale_fwd_list = []
    scale_rev_list = []
    gt_norm_fwd_list = []
    gt_norm_rev_list = []
    sfm_intr1_out = torch.zeros((Bsym, 3, 3), device=device, dtype=torch.float32)
    sfm_intr2_out = torch.zeros((Bsym, 3, 3), device=device, dtype=torch.float32)
    sfm_intr1_valid = torch.zeros((Bsym,), dtype=torch.bool, device=device)
    sfm_intr2_valid = torch.zeros((Bsym,), dtype=torch.bool, device=device)
    sfm_pose1_out = torch.zeros((Bsym, 4, 4), device=device, dtype=torch.float32)
    sfm_pose2_out = torch.zeros((Bsym, 4, 4), device=device, dtype=torch.float32)
    sfm_pose1_valid = torch.zeros((Bsym,), dtype=torch.bool, device=device)
    sfm_pose2_valid = torch.zeros((Bsym,), dtype=torch.bool, device=device)

    def _cache_intrinsics(entry, *, cache_name: str):
        if entry is None:
            return None
        if isinstance(entry, dict) is False:
            raise AssertionError(f"{cache_name} must be dict or None, got {type(entry)!r}")
        if "camera_intrinsics" not in entry:
            raise AssertionError(f"{cache_name} missing camera_intrinsics for intrinsics_sfm analysis.")
        K = torch.as_tensor(entry["camera_intrinsics"], device=device, dtype=torch.float32)
        if K.ndim == 3:
            if int(K.shape[0]) != 1:
                raise AssertionError(
                    f"{cache_name} camera_intrinsics must be [3,3] or [1,3,3], got {tuple(K.shape)}"
                )
            K = K[0]
        if K.ndim != 2 or tuple(K.shape) != (3, 3):
            raise AssertionError(
                f"{cache_name} camera_intrinsics must be [3,3] or [1,3,3], got {tuple(K.shape)}"
            )
        return K.contiguous()

    def _cache_pose(entry, *, cache_name: str):
        if entry is None:
            return None
        if isinstance(entry, dict) is False:
            raise AssertionError(f"{cache_name} must be dict or None, got {type(entry)!r}")
        if "cam_from_world" not in entry:
            raise AssertionError(f"{cache_name} missing cam_from_world for sfm pose injection.")
        w2c = torch.as_tensor(entry["cam_from_world"], device=device, dtype=torch.float32)
        if w2c.ndim == 3:
            if int(w2c.shape[0]) != 1:
                raise AssertionError(f"{cache_name} cam_from_world must be [4,4] or [1,4,4], got {tuple(w2c.shape)}")
            w2c = w2c[0]
        if w2c.ndim != 2 or tuple(w2c.shape) != (4, 4):
            raise AssertionError(f"{cache_name} cam_from_world must be [4,4] or [1,4,4], got {tuple(w2c.shape)}")
        return torch.linalg.inv(w2c).contiguous()

    for b in range(B):
        sfm1_pts, sfm1_proj, sfm1_msk, sfm1_score = _sample_sfm_points_from_cache(
            cache1_list[b], n_points, pct, min_score, device
        )
        sfm2_pts, sfm2_proj, sfm2_msk, sfm2_score = _sample_sfm_points_from_cache(
            cache2_list[b], n_points, pct, min_score, device
        )

        Mmax_b = max(sfm1_pts.shape[1], sfm2_pts.shape[1])
        Mmax_list.append(int(Mmax_b))
        idx_f = 2 * b
        idx_r = 2 * b + 1
        cache1_intr = _cache_intrinsics(cache1_list[b], cache_name=f"cache1[{b}]")
        cache2_intr = _cache_intrinsics(cache2_list[b], cache_name=f"cache2[{b}]")
        cache1_pose = _cache_pose(cache1_list[b], cache_name=f"cache1[{b}]")
        cache2_pose = _cache_pose(cache2_list[b], cache_name=f"cache2[{b}]")
        if cache1_intr is not None:
            sfm_intr1_out[idx_f] = cache1_intr
            sfm_intr2_out[idx_r] = cache1_intr
            sfm_intr1_valid[idx_f] = True
            sfm_intr2_valid[idx_r] = True
        if cache2_intr is not None:
            sfm_intr2_out[idx_f] = cache2_intr
            sfm_intr1_out[idx_r] = cache2_intr
            sfm_intr2_valid[idx_f] = True
            sfm_intr1_valid[idx_r] = True
        if cache1_pose is not None:
            sfm_pose1_out[idx_f] = cache1_pose
            sfm_pose2_out[idx_r] = cache1_pose
            sfm_pose1_valid[idx_f] = True
            sfm_pose2_valid[idx_r] = True
        if cache2_pose is not None:
            sfm_pose2_out[idx_f] = cache2_pose
            sfm_pose1_out[idx_r] = cache2_pose
            sfm_pose2_valid[idx_f] = True
            sfm_pose1_valid[idx_r] = True
        if Mmax_b == 0:
            empty_pts = sfm1_pts.new_zeros((0, 3))
            empty_proj = sfm1_proj.new_zeros((0, 2))
            empty_msk = torch.zeros((0,), dtype=torch.bool, device=device)
            empty_score = sfm1_score.new_zeros((0,))
            v1_fwd_pts.append(empty_pts)
            v1_rev_pts.append(empty_pts.clone())
            v1_fwd_proj.append(empty_proj)
            v1_rev_proj.append(empty_proj.clone())
            v1_fwd_msk.append(empty_msk)
            v1_rev_msk.append(empty_msk.clone())
            v1_fwd_score.append(empty_score)
            v1_rev_score.append(empty_score.clone())
            v2_fwd_pts.append(empty_pts.clone())
            v2_rev_pts.append(empty_pts.clone())
            v2_fwd_proj.append(empty_proj.clone())
            v2_rev_proj.append(empty_proj.clone())
            v2_fwd_msk.append(empty_msk.clone())
            v2_rev_msk.append(empty_msk.clone())
            v2_fwd_score.append(empty_score.clone())
            v2_rev_score.append(empty_score.clone())
            scale_fwd_list.append(0.0)
            scale_rev_list.append(0.0)
            gt_norm_fwd_list.append(0.0)
            gt_norm_rev_list.append(0.0)
            continue

        sfm1_pts, sfm1_proj, sfm1_msk = _pad_sfm_points(sfm1_pts, sfm1_proj, sfm1_msk, Mmax_b)
        sfm2_pts, sfm2_proj, sfm2_msk = _pad_sfm_points(sfm2_pts, sfm2_proj, sfm2_msk, Mmax_b)
        sfm1_score = _pad_sfm_scores(sfm1_score, Mmax_b)
        sfm2_score = _pad_sfm_scores(sfm2_score, Mmax_b)

        if cache1_list[b]["cam_from_world"].dtype != torch.float32:
            raise AssertionError(
                f"scaffold cache cam_from_world must be float32, got {cache1_list[b]['cam_from_world'].dtype}"
            )
        if cache2_list[b]["cam_from_world"].dtype != torch.float32:
            raise AssertionError(
                f"scaffold cache cam_from_world must be float32, got {cache2_list[b]['cam_from_world'].dtype}"
            )
        cam1_from_world = cache1_list[b]["cam_from_world"].to(device=device, dtype=torch.float32).unsqueeze(0)
        cam2_from_world = cache2_list[b]["cam_from_world"].to(device=device, dtype=torch.float32).unsqueeze(0)

        sfm1_cam1 = geotrf(cam1_from_world, sfm1_pts)
        sfm1_cam2 = geotrf(cam2_from_world, sfm1_pts)
        sfm2_cam1 = geotrf(cam1_from_world, sfm2_pts)
        sfm2_cam2 = geotrf(cam2_from_world, sfm2_pts)

        X11 = pred_pair["X11"][b].to(device=device)
        X21 = pred_pair["X21"][b].to(device=device)
        X22 = pred_pair["X22"][b].to(device=device)
        X12 = pred_pair["X12"][b].to(device=device)

        # Legacy portrait path: only swap when the sample still carries portrait true_shape.
        is_portrait1 = bool(portrait1_flags[2 * b].item())
        is_portrait2 = bool(portrait2_flags[2 * b].item())
        if is_portrait1:
            X11 = X11.swapaxes(0, 1)
            X12 = X12.swapaxes(0, 1)
        if is_portrait2:
            X21 = X21.swapaxes(0, 1)
            X22 = X22.swapaxes(0, 1)

        gt_norm_fwd = 0.0
        gt_norm_rev = 0.0
        if scale_mode == "pred":
            scale_fwd = estimate_scaffold_scale(
                X11, sfm1_proj[0], sfm1_cam1[0], sfm1_msk[0],
                X21, sfm2_proj[0], sfm2_cam1[0], sfm2_msk[0],
            )
            scale_rev = estimate_scaffold_scale(
                X22, sfm2_proj[0], sfm2_cam2[0], sfm2_msk[0],
                X12, sfm1_proj[0], sfm1_cam2[0], sfm1_msk[0],
            )
            if scale_fwd is None and scale_rev is None:
                # No valid scale from either direction; drop SfM points for this pair.
                sfm1_msk = torch.zeros_like(sfm1_msk)
                sfm2_msk = torch.zeros_like(sfm2_msk)
                scale_fwd = 0.0
                scale_rev = 0.0
            elif scale_fwd is None:
                scale_fwd = scale_rev
            elif scale_rev is None:
                scale_rev = scale_fwd
        elif scale_mode == "gt":
            gt_norm_fwd = _gt_norm_factor_for_direction(view1, view2, 2 * b)
            gt_norm_rev = _gt_norm_factor_for_direction(view1, view2, 2 * b + 1)
            scale_fwd = 1.0 / gt_norm_fwd
            scale_rev = 1.0 / gt_norm_rev
        elif scale_mode == "gt2":
            is_portrait1_rev = bool(portrait1_flags[2 * b + 1].item())
            is_portrait2_rev = bool(portrait2_flags[2 * b + 1].item())
            gt11, gt21, gt_norm_fwd = _gt_normed_maps_for_direction(
                view1, view2, 2 * b, is_portrait1, is_portrait2
            )
            gt22, gt12, gt_norm_rev = _gt_normed_maps_for_direction(
                view1, view2, 2 * b + 1, is_portrait1_rev, is_portrait2_rev
            )
            scale_fwd = estimate_scaffold_scale(
                gt11, sfm1_proj[0], sfm1_cam1[0], sfm1_msk[0],
                gt21, sfm2_proj[0], sfm2_cam1[0], sfm2_msk[0],
            )
            scale_rev = estimate_scaffold_scale(
                gt22, sfm2_proj[0], sfm2_cam2[0], sfm2_msk[0],
                gt12, sfm1_proj[0], sfm1_cam2[0], sfm1_msk[0],
            )
            if scale_fwd is None and scale_rev is None:
                sfm1_msk = torch.zeros_like(sfm1_msk)
                sfm2_msk = torch.zeros_like(sfm2_msk)
                scale_fwd = 0.0
                scale_rev = 0.0
            elif scale_fwd is None:
                scale_fwd = scale_rev
            elif scale_rev is None:
                scale_rev = scale_fwd
        else:
            raise ValueError()

        pred_cap_fwd = _pred_depth_cap(X11, X21)
        pred_cap_rev = _pred_depth_cap(X22, X12)
        scale_fwd, sfm1_fwd_pts, sfm2_fwd_pts, sfm1_fwd_msk, sfm2_fwd_msk = _rescale_trimmed_sfm_direction(
            pred1=X11,
            proj1=sfm1_proj[0],
            pts1_cam=sfm1_cam1[0],
            msk1=sfm1_msk[0],
            pred2=X21,
            proj2=sfm2_proj[0],
            pts2_cam=sfm2_cam1[0],
            msk2=sfm2_msk[0],
            pred_depth_cap=pred_cap_fwd,
            scale=scale_fwd,
        )
        scale_rev, sfm2_rev_pts, sfm1_rev_pts, sfm2_rev_msk, sfm1_rev_msk = _rescale_trimmed_sfm_direction(
            pred1=X22,
            proj1=sfm2_proj[0],
            pts1_cam=sfm2_cam2[0],
            msk1=sfm2_msk[0],
            pred2=X12,
            proj2=sfm1_proj[0],
            pts2_cam=sfm1_cam2[0],
            msk2=sfm1_msk[0],
            pred_depth_cap=pred_cap_rev,
            scale=scale_rev,
        )

        sfm1_fwd_score = sfm1_score[0].masked_fill(~sfm1_fwd_msk, 0.0)
        sfm2_fwd_score = sfm2_score[0].masked_fill(~sfm2_fwd_msk, 0.0)
        sfm2_rev_score = sfm2_score[0].masked_fill(~sfm2_rev_msk, 0.0)
        sfm1_rev_score = sfm1_score[0].masked_fill(~sfm1_rev_msk, 0.0)

        v1_fwd_pts.append(sfm1_fwd_pts)
        v1_rev_pts.append(sfm2_rev_pts)
        v1_fwd_proj.append(sfm1_proj[0])
        v1_rev_proj.append(sfm2_proj[0])
        v1_fwd_msk.append(sfm1_fwd_msk)
        v1_rev_msk.append(sfm2_rev_msk)
        v1_fwd_score.append(sfm1_fwd_score)
        v1_rev_score.append(sfm2_rev_score)

        v2_fwd_pts.append(sfm2_fwd_pts)
        v2_rev_pts.append(sfm1_rev_pts)
        v2_fwd_proj.append(sfm2_proj[0])
        v2_rev_proj.append(sfm1_proj[0])
        v2_fwd_msk.append(sfm2_fwd_msk)
        v2_rev_msk.append(sfm1_rev_msk)
        v2_fwd_score.append(sfm2_fwd_score)
        v2_rev_score.append(sfm1_rev_score)

        scale_fwd_list.append(scale_fwd)
        scale_rev_list.append(scale_rev)
        gt_norm_fwd_list.append(gt_norm_fwd)
        gt_norm_rev_list.append(gt_norm_rev)

    Mmax_global = max(Mmax_list) if Mmax_list else 0
    if Mmax_global == 0:
        empty_pts = torch.zeros((Bsym, 0, 3), device=device)
        empty_proj = torch.zeros((Bsym, 0, 2), device=device)
        empty_msk = torch.zeros((Bsym, 0), dtype=torch.bool, device=device)
        empty_scale = torch.zeros((Bsym,), device=device)
        empty_gt_norm = torch.zeros((Bsym,), device=device)
        empty_score = torch.zeros((Bsym, 0), device=device)
        sfm1 = {
            "sfm_points_pts3d": empty_pts,
            "sfm_points_proj2d": empty_proj,
            "sfm_points_mask": empty_msk,
            "sfm_points_score": empty_score,
            "sfm_camera_intrinsics": sfm_intr1_out,
            "sfm_camera_intrinsics_valid": sfm_intr1_valid,
            "sfm_camera_pose": sfm_pose1_out,
            "sfm_camera_pose_valid": sfm_pose1_valid,
            "sfm_points_scaffold_norm_factor": empty_scale,
            "sfm_points_scaffold_gt_norm_factor": empty_gt_norm,
            "sfm_points_scaffold_scale_mode": scale_mode,
        }
        sfm2 = {
            "sfm_points_pts3d": empty_pts.clone(),
            "sfm_points_proj2d": empty_proj.clone(),
            "sfm_points_mask": empty_msk.clone(),
            "sfm_points_score": empty_score.clone(),
            "sfm_camera_intrinsics": sfm_intr2_out.clone(),
            "sfm_camera_intrinsics_valid": sfm_intr2_valid.clone(),
            "sfm_camera_pose": sfm_pose2_out.clone(),
            "sfm_camera_pose_valid": sfm_pose2_valid.clone(),
            "sfm_points_scaffold_norm_factor": empty_scale.clone(),
            "sfm_points_scaffold_gt_norm_factor": empty_gt_norm.clone(),
            "sfm_points_scaffold_scale_mode": scale_mode,
        }
        return sfm1, sfm2

    pts1_out = torch.zeros((Bsym, Mmax_global, 3), device=device)
    proj1_out = torch.zeros((Bsym, Mmax_global, 2), device=device)
    msk1_out = torch.zeros((Bsym, Mmax_global), dtype=torch.bool, device=device)
    score1_out = torch.zeros((Bsym, Mmax_global), device=device)
    pts2_out = torch.zeros((Bsym, Mmax_global, 3), device=device)
    proj2_out = torch.zeros((Bsym, Mmax_global, 2), device=device)
    msk2_out = torch.zeros((Bsym, Mmax_global), dtype=torch.bool, device=device)
    score2_out = torch.zeros((Bsym, Mmax_global), device=device)
    scale_out = torch.zeros((Bsym,), device=device)
    gt_norm_out = torch.zeros((Bsym,), device=device)

    for b in range(B):
        M = int(Mmax_list[b])
        if M == 0:
            continue
        idx_f = 2 * b
        idx_r = 2 * b + 1
        pts1_out[idx_f, :M] = v1_fwd_pts[b]
        proj1_out[idx_f, :M] = v1_fwd_proj[b]
        msk1_out[idx_f, :M] = v1_fwd_msk[b]
        score1_out[idx_f, :M] = v1_fwd_score[b]
        pts1_out[idx_r, :M] = v1_rev_pts[b]
        proj1_out[idx_r, :M] = v1_rev_proj[b]
        msk1_out[idx_r, :M] = v1_rev_msk[b]
        score1_out[idx_r, :M] = v1_rev_score[b]

        pts2_out[idx_f, :M] = v2_fwd_pts[b]
        proj2_out[idx_f, :M] = v2_fwd_proj[b]
        msk2_out[idx_f, :M] = v2_fwd_msk[b]
        score2_out[idx_f, :M] = v2_fwd_score[b]
        pts2_out[idx_r, :M] = v2_rev_pts[b]
        proj2_out[idx_r, :M] = v2_rev_proj[b]
        msk2_out[idx_r, :M] = v2_rev_msk[b]
        score2_out[idx_r, :M] = v2_rev_score[b]

        scale_out[idx_f] = scale_fwd_list[b]
        scale_out[idx_r] = scale_rev_list[b]
        if scale_mode in ("gt", "gt2"):
            gt_norm_out[idx_f] = gt_norm_fwd_list[b]
            gt_norm_out[idx_r] = gt_norm_rev_list[b]

    sfm1 = {
        "sfm_points_pts3d": pts1_out,
        "sfm_points_proj2d": proj1_out,
        "sfm_points_mask": msk1_out,
        "sfm_points_score": score1_out,
        "sfm_camera_intrinsics": sfm_intr1_out,
        "sfm_camera_intrinsics_valid": sfm_intr1_valid,
        "sfm_camera_pose": sfm_pose1_out,
        "sfm_camera_pose_valid": sfm_pose1_valid,
        "sfm_points_scaffold_norm_factor": scale_out,
        "sfm_points_scaffold_gt_norm_factor": gt_norm_out,
        "sfm_points_scaffold_scale_mode": scale_mode,
    }
    sfm2 = {
        "sfm_points_pts3d": pts2_out,
        "sfm_points_proj2d": proj2_out,
        "sfm_points_mask": msk2_out,
        "sfm_points_score": score2_out,
        "sfm_camera_intrinsics": sfm_intr2_out.clone(),
        "sfm_camera_intrinsics_valid": sfm_intr2_valid.clone(),
        "sfm_camera_pose": sfm_pose2_out.clone(),
        "sfm_camera_pose_valid": sfm_pose2_valid.clone(),
        "sfm_points_scaffold_norm_factor": scale_out.clone(),
        "sfm_points_scaffold_gt_norm_factor": gt_norm_out.clone(),
        "sfm_points_scaffold_scale_mode": scale_mode,
    }

    return sfm1, sfm2


def _build_sfm_points_from_gt(
        view1,
        view2,
        norm_mode,
        n_points,
        pct,
        overlap_cache=None,
        view_idx1=None,
        view_idx2=None,
        fallback_to_valid_if_overlap_empty=False,
):
    wants_sparse = (int(n_points) > 0) or (float(pct) > 0.0)
    if wants_sparse and overlap_cache is None and os.getenv("SFM_GT_ALLOW_NO_OVERLAP", "0") != "1":
        raise AssertionError(
            "GT sparse SfM sampling requires overlap seeds; got overlap_cache=None. "
            "Pass pair_corres/gt_overlap_* so sparse points are overlap-aware."
        )

    world_to_cam1 = torch.linalg.inv(view1["camera_pose"])
    gt_pts1 = geotrf(world_to_cam1, view1["pts3d"])
    gt_pts2 = geotrf(world_to_cam1, view2["pts3d"])
    valid1 = view1["valid_mask"].clone()
    valid2 = view2["valid_mask"].clone()
    assert torch.isfinite(gt_pts1).all() and torch.isfinite(gt_pts2).all(), "non-finite gt_pts3d"

    if norm_mode:
        _, _, norm_factor = normalize_pointcloud(gt_pts1, gt_pts2, norm_mode, valid1, valid2, ret_factor=True)
        norm_factor = norm_factor.squeeze([1, 2, 3])
    else:
        norm_factor = gt_pts1.new_zeros((gt_pts1.shape[0],))
    assert torch.isfinite(norm_factor).all(), "non-finite norm_factor"

    Bsym = int(gt_pts1.shape[0])
    overlap1_proj = None
    overlap1_valid = None
    overlap2_proj = None
    overlap2_valid = None
    if overlap_cache is not None:
        if view_idx1 is None or view_idx2 is None:
            raise AssertionError("overlap_cache requires view_idx1/view_idx2.")
        overlap1_proj, overlap1_valid = _interleave_overlap_for_symmetric_pair(
            overlap_cache=overlap_cache,
            view_idx_fwd=int(view_idx1),
            view_idx_rev=int(view_idx2),
            Bsym=Bsym,
            device=gt_pts1.device,
        )
        overlap2_proj, overlap2_valid = _interleave_overlap_for_symmetric_pair(
            overlap_cache=overlap_cache,
            view_idx_fwd=int(view_idx2),
            view_idx_rev=int(view_idx1),
            Bsym=Bsym,
            device=gt_pts2.device,
        )

    pts1, proj1, msk1 = _sample_sfm_points_from_view_overlap_aware(
        gt_pts1,
        valid1,
        n_points,
        pct,
        overlap_proj=overlap1_proj,
        overlap_valid=overlap1_valid,
        fallback_to_valid_if_overlap_empty=fallback_to_valid_if_overlap_empty,
    )
    pts2, proj2, msk2 = _sample_sfm_points_from_view_overlap_aware(
        gt_pts2,
        valid2,
        n_points,
        pct,
        overlap_proj=overlap2_proj,
        overlap_valid=overlap2_valid,
        fallback_to_valid_if_overlap_empty=fallback_to_valid_if_overlap_empty,
    )

    def _maybe_untranspose_proj(proj, view):
        if "true_shape" not in view or proj.shape[1] == 0:
            return proj
        shape = view["true_shape"]
        if not isinstance(shape, torch.Tensor):
            shape = torch.as_tensor(shape, device=proj.device)
        shape = shape.to(device=proj.device)
        if shape.ndim == 1:
            shape = shape.unsqueeze(0)
        portrait = shape[:, 1] < shape[:, 0]  # width < height => portrait in original coords
        if portrait.any():
            proj = proj.clone()
            proj[portrait] = proj[portrait][..., [1, 0]]
        return proj

    proj1 = _maybe_untranspose_proj(proj1, view1)
    proj2 = _maybe_untranspose_proj(proj2, view2)

    Mmax = max(pts1.shape[1], pts2.shape[1])
    pts1, proj1, msk1 = _pad_sfm_points(pts1, proj1, msk1, Mmax)
    pts2, proj2, msk2 = _pad_sfm_points(pts2, proj2, msk2, Mmax)
    score1 = torch.zeros(msk1.shape, device=msk1.device, dtype=torch.float32)
    score2 = torch.zeros(msk2.shape, device=msk2.device, dtype=torch.float32)

    if norm_mode:
        denom = norm_factor.clone()
        denom[denom == 0] = 1
        pts1 = pts1 / denom[:, None, None]
        pts2 = pts2 / denom[:, None, None]

    norm1 = norm_factor.clone()
    norm2 = norm_factor.clone()
    if msk1.numel() > 0:
        norm1[msk1.sum(dim=1) == 0] = 0
    if msk2.numel() > 0:
        norm2[msk2.sum(dim=1) == 0] = 0

    sfm1 = {
        "sfm_points_pts3d": pts1,
        "sfm_points_proj2d": proj1,
        "sfm_points_mask": msk1,
        "sfm_points_score": score1,
        "sfm_points_norm_factor": norm1,
    }
    sfm2 = {
        "sfm_points_pts3d": pts2,
        "sfm_points_proj2d": proj2,
        "sfm_points_mask": msk2,
        "sfm_points_score": score2,
        "sfm_points_norm_factor": norm2,
    }
    assert torch.isfinite(pts1).all() and torch.isfinite(pts2).all(), "non-finite sfm_points_pts3d"
    assert torch.isfinite(proj1).all() and torch.isfinite(proj2).all(), "non-finite sfm_points_proj2d"
    assert torch.isfinite(norm1).all() and torch.isfinite(norm2).all(), "non-finite sfm_points_norm_factor"
    return sfm1, sfm2


def _build_sparse_gt_sfm_for_pair(
        *,
        v1,
        v2,
        norm_mode,
        sfm_points_n,
        sfm_points_pct,
        gt_overlap_cache,
        sfm_gt_overlap_mode,
        pos_i,
        pos_j,
        valid,
        view_idx_i,
        view_idx_j,
        device,
):
    overlap_cache_i = gt_overlap_cache
    if sfm_gt_overlap_mode == "pair_only":
        overlap_cache_i = _build_pair_overlap_cache_from_pair_entry(
            pos_i=pos_i,
            pos_j=pos_j,
            valid=valid,
            view_idx_i=view_idx_i,
            view_idx_j=view_idx_j,
            device=device,
        )
    return _build_sfm_points_from_gt(
        v1,
        v2,
        norm_mode,
        sfm_points_n,
        sfm_points_pct,
        overlap_cache=overlap_cache_i,
        view_idx1=view_idx_i,
        view_idx2=view_idx_j,
        fallback_to_valid_if_overlap_empty=(sfm_gt_overlap_mode == "all_views_dense"),
    )


def _sfm_input_reg_loss(view1, view2, pred1, pred2, *, norm_mode="", eps=1e-8):
    if "sfm_points_pts3d" not in view1 or "sfm_points_pts3d" not in view2:
        return None
    if "sfm_points_proj2d" not in view1 or "sfm_points_proj2d" not in view2:
        return None
    if "sfm_points_mask" not in view1 or "sfm_points_mask" not in view2:
        return None

    pts1 = view1["sfm_points_pts3d"]
    pts2 = view2["sfm_points_pts3d"]
    proj1 = view1["sfm_points_proj2d"]
    proj2 = view2["sfm_points_proj2d"]
    msk1 = view1["sfm_points_mask"]
    msk2 = view2["sfm_points_mask"]
    if pts1.numel() == 0 and pts2.numel() == 0:
        return None

    pred_pts1 = get_pred_pts3d(view1, pred1, use_pose=False).float()
    pred_pts2 = get_pred_pts3d(view2, pred2, use_pose=True).float()
    pts1 = pts1.float()
    pts2 = pts2.float()

    def _proj_to_landscape(view, proj):
        if "true_shape" not in view or proj.numel() == 0:
            return proj
        shape = view["true_shape"]
        if not isinstance(shape, torch.Tensor):
            shape = torch.as_tensor(shape, device=proj.device)
        shape = shape.to(device=proj.device)
        if shape.ndim == 1:
            shape = shape.unsqueeze(0)
        portrait = shape[:, 1] < shape[:, 0]  # width < height
        if not portrait.any():
            return proj
        proj = proj.clone()
        proj[portrait] = proj[portrait][..., [1, 0]]
        return proj

    pred_scale = pred_pts1.new_ones((pred_pts1.shape[0],), dtype=pred_pts1.dtype)
    if norm_mode:
        valid1 = torch.as_tensor(view1["valid_mask"], device=pred_pts1.device).bool()
        valid2 = torch.as_tensor(view2["valid_mask"], device=pred_pts2.device).bool()
        _, _, pred_norm_factor = normalize_pointcloud(
            pred_pts1.clone(), pred_pts2.clone(), norm_mode, valid1, valid2, ret_factor=True
        )
        pred_scale = pred_norm_factor.reshape(-1)
        pred_scale = torch.where(
            torch.isfinite(pred_scale) & (pred_scale > float(eps)),
            pred_scale,
            torch.ones_like(pred_scale),
        )

    def _gather(pred_pts, proj, mask):
        if mask.numel() == 0 or not mask.any():
            return None, None, 0
        B, H, W, _ = pred_pts.shape
        proj_xy = proj.round().long()
        x = proj_xy[..., 0]
        y = proj_xy[..., 1]
        invalid = (x < 0) | (x >= W) | (y < 0) | (y >= H)
        if (invalid & mask).any():
            bad = int((invalid & mask).sum().item())
            total = int(mask.sum().item())
            raise AssertionError(f"SfM proj2d out of bounds: {bad} / {total} invalid coords.")
        lin = y * W + x
        pred_flat = pred_pts.reshape(B, -1, 3)
        pred_sel = pred_flat.gather(1, lin.unsqueeze(-1).expand(-1, -1, 3))
        batchid = torch.arange(B, device=pred_pts.device)[:, None].expand_as(mask)
        return pred_sel[mask], batchid[mask], int(mask.sum().item())

    proj1_land = _proj_to_landscape(view1, proj1)
    proj2_land = _proj_to_landscape(view2, proj2)
    pred1_sel, batch1_sel, count1 = _gather(pred_pts1, proj1_land, msk1)
    pred2_sel, batch2_sel, count2 = _gather(pred_pts2, proj2_land, msk2)
    if count1 == 0 and count2 == 0:
        return None

    total = pred_pts1.new_zeros(())
    denom = 0
    if count1:
        total = total + (torch.norm(pred1_sel - pts1[msk1], dim=-1) / pred_scale[batch1_sel].clamp(min=float(eps))).sum()
        denom += count1
    if count2:
        total = total + (torch.norm(pred2_sel - pts2[msk2], dim=-1) / pred_scale[batch2_sel].clamp(min=float(eps))).sum()
        denom += count2
    if denom == 0:
        return None
    return total / float(denom)


def _unwrap_model_for_iter_controls(model):
    if hasattr(model, "module"):
        return model.module
    return model


def _model_skip_loss_for_iter(model, iter_idx):
    model_u = _unwrap_model_for_iter_controls(model)
    fn = getattr(model_u, "skip_loss_for_iter", None)
    if callable(fn):
        return bool(fn(iter_idx))
    return False


def _pointmap_pairs(V, pair_corres, *, photo_graph=False):
    if pair_corres is None:
        pair_keys = list(itertools.combinations(range(V), 2))
    else:
        pair_keys = sorted(pair_corres.keys())
    if photo_graph:
        # The paper uses input-order neighbors and two hubs above 16 views.
        sparse_window = 1 if V > 16 else 0
        sparse_style = "window_hub"
    else:
        sparse_window = os.environ.get("GGPT_SPARSE_PAIR_WINDOW", "").strip()
        sparse_style = os.environ.get("GGPT_SPARSE_PAIR_STYLE", "window_hub").strip()
    if sparse_window:
        window = int(sparse_window)
        if window < 1:
            raise ValueError(f"GGPT_SPARSE_PAIR_WINDOW must be >= 1, got {window}")
        if sparse_style == "window_hub":
            hub_views = {0, V // 2} if V > 2 else set()
            pair_keys = sorted(
                {
                    (i, j)
                    for i, j in pair_keys
                    if (j - i) <= window or i in hub_views or j in hub_views
                }
            )
        elif sparse_style == "mast3r_logwin":
            # Reuse MASt3R-SfM's own scene-graph construction (mast3r/image_pairs.py)
            # instead of the hand-rolled window+hub heuristic above. logwin-K
            # connects each view to log-spaced neighbors (i +/- 1, 2, 4, ...,
            # 2^(K-1)); "noncyclic" matches this pipeline's non-looping capture.
            from mast3r.image_pairs import make_pairs as _mast3r_make_pairs

            logwin_pairs = _mast3r_make_pairs(
                list(range(V)),
                scene_graph=f"logwin-{window}-noncyclic",
                prefilter=None,
                symmetrize=False,
            )
            candidate_keys = {(i, j) if i < j else (j, i) for i, j in logwin_pairs}
            pair_keys = sorted(set(pair_keys) & candidate_keys)
        else:
            raise ValueError(f"Unknown GGPT_SPARSE_PAIR_STYLE={sparse_style!r}")
        if os.environ.get("GGPT_SPARSE_PAIR_DEBUG_PRINT", ""):
            print(f"[GGPT_SPARSE_PAIR style={sparse_style} window={window}] V={V} pair_keys={len(pair_keys)}", flush=True)
    if len(pair_keys) == 0:
        raise ValueError("No view pairs found for multi-view batch.")
    return pair_keys


def loss_of_one_batch(
        batch,
        model,
        criterion,
        device,
        symmetrize_batch=False,
        use_amp=False,
        ret=None,
        log_to_rerun=False,
        rerun_save_path=None,
        rerun_verbose_logging=True,
        stream_to_rerun=False,
        rerun_radii=-2.45,
        sfm_iters=1,
        iter_loss_weights=None,
        sfm_points_n=0,
        sfm_points_pct=0.0,
        sfm_backend="gt",
        sfm_gt_overlap_mode="all_views",
        sfm_min_point_score=0.0,
        sfm_scale_mode="pred",
        sfm_input_reg_weight=0.0,
        sfm_input_reg_norm_mode="",
        sfm_dense_input_source="none",
        sfm_dense_train_gt_prob=0.0,
        sfm_dense_train_gt_source="gt",
        sfm_callback=None,
        iteration_idx=None,
        iter_start_idx=0,
        initial_pred_cache=None,
        photo_graph=False,
):
    if sfm_backend not in SFM_BACKENDS:
        raise ValueError(f"Unknown sfm_backend={sfm_backend!r}; expected one of {SFM_BACKENDS}.")
    # ret:
    #   None -> dict(loss=..., loss_details=...)
    #   'loss' -> (loss, loss_details)
    #   'losses' -> (iterator over scaled loss terms, n_terms)
    ignore_keys = {'depthmap', 'dataset', 'label', 'instance', 'idx', 'true_shape', 'rng', 'scaffold_cache'}

    assert isinstance(batch, (list, tuple))
    assert len(batch) == 2
    assert isinstance(batch[0], (list, tuple))
    assert len(batch[0]) > 0
    assert isinstance(batch[0][0], dict)

    views, pair_corres = batch
    for view_idx, view in enumerate(views):
        _assert_view_centered_camera_intrinsics(
            view,
            context=f"loss_of_one_batch view[{view_idx}]",
            tol_px=1e-3,
        )
    V = len(views)
    pair_keys = _pointmap_pairs(V, pair_corres, photo_graph=photo_graph)

    iter_start_idx = int(iter_start_idx)
    if iter_start_idx < 0:
        raise ValueError(f"iter_start_idx must be >= 0, got {iter_start_idx}.")
    if initial_pred_cache is not None and not isinstance(initial_pred_cache, dict):
        raise TypeError(f"initial_pred_cache must be a dict or None, got {type(initial_pred_cache)!r}")
    norm_mode = _get_norm_mode_from_criterion(criterion)
    sfm_iters = max(1, int(sfm_iters))
    if sfm_dense_input_source == "pred" and sfm_iters < 2:
        raise ValueError("sfm_dense_input_source='pred' requires sfm_iters >= 2.")
    if iter_loss_weights is None:
        iter_loss_weights = [1.0] * sfm_iters
    else:
        if not isinstance(iter_loss_weights, (list, tuple)):
            raise ValueError(
                f"iter_loss_weights must be list/tuple (or None), got {type(iter_loss_weights)}"
            )
        if len(iter_loss_weights) != sfm_iters:
            raise ValueError(
                f"iter_loss_weights length mismatch: expected {sfm_iters}, got {len(iter_loss_weights)}"
            )
        iter_loss_weights = [float(x) for x in iter_loss_weights]
        for i, w in enumerate(iter_loss_weights):
            if not np.isfinite(w):
                raise ValueError(f"iter_loss_weights[{i}] is not finite: {w}")
            if w < 0.0:
                raise ValueError(f"iter_loss_weights[{i}] must be >= 0, got {w}")
    if sfm_dense_input_source not in ("none", "pred", "gt", "gt_overlap"):
        raise ValueError(
            f"Unknown sfm_dense_input_source={sfm_dense_input_source!r}; expected one of "
            "{'none','pred','gt','gt_overlap'}."
        )
    sfm_dense_train_gt_prob = float(sfm_dense_train_gt_prob)
    if sfm_dense_train_gt_prob < 0.0 or sfm_dense_train_gt_prob > 1.0:
        raise ValueError(
            f"sfm_dense_train_gt_prob must be in [0,1], got {sfm_dense_train_gt_prob}."
        )
    sfm_dense_train_gt_source = str(sfm_dense_train_gt_source)
    if sfm_dense_train_gt_source not in ("gt", "gt_overlap"):
        raise ValueError(
            f"Unknown sfm_dense_train_gt_source={sfm_dense_train_gt_source!r}; "
            "expected one of {'gt','gt_overlap'}."
        )
    if sfm_dense_train_gt_prob > 0.0 and sfm_dense_input_source != "pred":
        raise ValueError(
            "sfm_dense_train_gt_prob > 0 requires sfm_dense_input_source='pred'. "
            f"Got sfm_dense_input_source={sfm_dense_input_source!r}."
        )
    sfm_gt_overlap_mode = str(sfm_gt_overlap_mode)
    if sfm_gt_overlap_mode not in ("all_views", "all_views_dense", "pair_only"):
        raise ValueError(
            f"Unknown sfm_gt_overlap_mode={sfm_gt_overlap_mode!r}; expected one of "
            "{'all_views','all_views_dense','pair_only'}."
        )
    inject_sfm_points = (
            (sfm_points_n > 0)
            or (sfm_points_pct > 0)
            or (sfm_dense_input_source != "none")
    )
    if sfm_backend == "none":
        inject_sfm_points = False
    if sfm_scale_mode not in ("pred", "gt", "gt2"):
        raise ValueError(
            f"Unknown sfm_scale_mode={sfm_scale_mode!r}; expected 'pred', 'gt' or 'gt2'."
        )
    sfm_cache = None
    pred_cache_prev = initial_pred_cache
    collect_pred_cache = (ret == "pred_cache") or (sfm_dense_input_source == "pred")
    if sfm_backend == "ggptsfm-precomputed":
        collect_pred_cache = True
        if not symmetrize_batch:
            raise ValueError("ggptsfm-precomputed requires symmetrize_batch=True to cache per-view predictions.")
        cache_lists = [v.get("scaffold_cache") for v in views]
        B = int(views[0]["img"].shape[0])
        sfm_cache, missing_any, cache_stats = _normalize_precomputed_cache_lists(cache_lists, B)

        global _BATCHES_WITH_MISSING_SCAFFOLD_CACHE
        if missing_any:
            _BATCHES_WITH_MISSING_SCAFFOLD_CACHE += 1
            if os.environ.get("SCAFFOLD3D_WARN_MISSING_CACHE", "1") == "1":
                import builtins
                print_original = getattr(builtins, "print_original", print)
                print_original(
                    f"Warning: missing GGPT-SfM scaffold cache on rank={get_rank()} "
                    f"batches_with_missing_cache={_BATCHES_WITH_MISSING_SCAFFOLD_CACHE} "
                    f"iteration_idx={iteration_idx} cache_stats={' '.join(cache_stats)}"
                )

    if not inject_sfm_points and sfm_iters > 1:
        sfm_iters = 1
    iter_indices = [int(iter_start_idx) + i for i in range(sfm_iters)]
    skip_loss_by_iter = []
    n_loss_iters = 0
    for iter_idx in iter_indices:
        skip_i = _model_skip_loss_for_iter(model, iter_idx)
        skip_loss_by_iter.append(skip_i)
        if skip_i:
            continue
        n_loss_iters += 1
    iter_loss_weights_eff = [float(w) for w in iter_loss_weights]
    if n_loss_iters > 0:
        sum_active_w = 0.0
        for i in range(sfm_iters):
            if skip_loss_by_iter[i]:
                continue
            sum_active_w += float(iter_loss_weights_eff[i])
        if not np.isfinite(sum_active_w) or sum_active_w <= 0.0:
            raise ValueError(
                f"Active iter loss weights must sum to >0 and be finite, got {sum_active_w} "
                f"for n_loss_iters={n_loss_iters}."
            )
        scale = float(n_loss_iters) / float(sum_active_w)
        for i in range(sfm_iters):
            if skip_loss_by_iter[i]:
                continue
            iter_loss_weights_eff[i] = float(iter_loss_weights_eff[i]) * scale
    n_terms = n_loss_iters * len(pair_keys)

    profile_iterations = log_to_rerun or (rerun_save_path is not None and os.getenv("PROFILE_ITERATIONS", "0") == "1")

    @contextmanager
    def _iter_profiler_ctx():
        if not profile_iterations:
            yield
            return
        assert rerun_save_path is not None
        base_dir = os.path.dirname(rerun_save_path)
        os.makedirs(base_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(rerun_save_path))[0]
        profile_path = os.path.join(base_dir, f"{stem}_r{get_rank():02d}_iter_profile.html")
        from pyinstrument import Profiler
        profiler = Profiler(async_mode="enabled")
        profiler.start()
        try:
            yield
        finally:
            profiler.stop()
            with open(profile_path, "w", encoding="utf-8") as f:
                f.write(profiler.output_html())
            print(f">> saved iteration profile to {profile_path}")

    def _iter_pair_losses(require_loss):
        nonlocal pred_cache_prev
        gt_overlap_cache = None
        if inject_sfm_points and sfm_gt_overlap_mode in ("all_views", "all_views_dense") and (
                sfm_backend == "gt" or sfm_backend == "ggptsfm-precomputed"
        ):
            if sfm_gt_overlap_mode == "all_views_dense":
                gt_overlap_cache = _build_multiview_overlap_cache_dense_from_views(views, device)
            else:
                gt_overlap_cache = _build_multiview_overlap_cache(pair_corres, views, device)
                if gt_overlap_cache is None:
                    gt_overlap_cache = _build_multiview_overlap_cache_from_views(views, device)
        point_force_add_only_sequence = None
        model_u = _unwrap_model_for_iter_controls(model)
        if (
                bool(getattr(model_u, "training", False))
                and getattr(model_u, "point_force_mode", None) == "add_or_replace_with_points"
        ):
            add_only_prob = float(getattr(model_u, "point_force_add_only_probability", 0.0))
            if add_only_prob < 0.0 or add_only_prob > 1.0:
                raise ValueError(
                    f"point_force_add_only_probability must be in [0,1], got {add_only_prob}."
                )
            batch_size = int(views[0]["img"].shape[0])
            point_force_add_only_sequence = (
                torch.rand((batch_size,), device=device) < add_only_prob
            )
        for iter_offset, iter_idx in enumerate(iter_indices):
            pred_cache_iter = None
            if collect_pred_cache:
                pred_cache_iter = {}
            inject_points = inject_sfm_points and (iter_idx > 0)
            for pair_idx, (i, j) in enumerate(pair_keys):
                v1 = _to_device_view(views[i], device, ignore_keys)
                v2 = _to_device_view(views[j], device, ignore_keys)
                if point_force_add_only_sequence is not None:
                    v1["point_force_add_only_sequence"] = point_force_add_only_sequence
                    v2["point_force_add_only_sequence"] = point_force_add_only_sequence

                # Attach correspondences for matching loss (or empty fallbacks).
                B = v1["img"].shape[0]
                pos_i, pos_j, valid = _prepare_pair_corres(pair_corres, i, j, device, B)
                v1["corres"] = pos_i
                v2["corres"] = pos_j
                v1["valid_corres"] = valid
                v2["valid_corres"] = valid

                if symmetrize_batch:
                    v1, v2 = make_batch_symmetric((v1, v2))
                iter_idx_t = torch.full(
                    (v1["img"].shape[0],), int(iter_idx), device=device, dtype=torch.long
                )
                v1["sfm_iter_idx"] = iter_idx_t
                v2["sfm_iter_idx"] = iter_idx_t

                # Optionally add SfM points (iteration > 0).
                if inject_points:
                    if sfm_backend == "none":
                        pass
                    elif sfm_backend == "gt":
                        sfm1, sfm2 = _build_sparse_gt_sfm_for_pair(
                            v1=v1,
                            v2=v2,
                            norm_mode=norm_mode,
                            sfm_points_n=sfm_points_n,
                            sfm_points_pct=sfm_points_pct,
                            gt_overlap_cache=gt_overlap_cache,
                            sfm_gt_overlap_mode=sfm_gt_overlap_mode,
                            pos_i=pos_i,
                            pos_j=pos_j,
                            valid=valid,
                            view_idx_i=i,
                            view_idx_j=j,
                            device=device,
                        )
                        v1.update(sfm1)
                        v2.update(sfm2)
                    elif sfm_backend == "ggptsfm-precomputed":
                        fallback_to_gt = _symmetric_original_batch_mask_from_flag(v1, "scaffold_fallback_to_gt")
                        if bool(fallback_to_gt.any().item()) and not model.training:
                            bad_rows = torch.nonzero(fallback_to_gt, as_tuple=False).flatten().tolist()
                            raise AssertionError(
                                "Precomputed-SfM GT fallback is training-only. Refusing eval fallback "
                                f"for original batch rows {bad_rows}, because this would leak GT scaffold "
                                "geometry into reported metrics."
                            )
                        if bool(fallback_to_gt.all().item()):
                            sfm1, sfm2 = _build_sparse_gt_sfm_for_pair(
                                v1=v1,
                                v2=v2,
                                norm_mode=norm_mode,
                                sfm_points_n=sfm_points_n,
                                sfm_points_pct=sfm_points_pct,
                                gt_overlap_cache=gt_overlap_cache,
                                sfm_gt_overlap_mode=sfm_gt_overlap_mode,
                                pos_i=pos_i,
                                pos_j=pos_j,
                                valid=valid,
                                view_idx_i=i,
                                view_idx_j=j,
                                device=device,
                            )
                        else:
                            pred_pair = pred_cache_prev[(i, j)]
                            cache_i_iter = _select_precomputed_cache_for_iter(
                                sfm_cache[i], iter_idx=iter_idx, view_idx=i
                            )
                            cache_j_iter = _select_precomputed_cache_for_iter(
                                sfm_cache[j], iter_idx=iter_idx, view_idx=j
                            )
                            sfm1, sfm2 = _build_sfm_points_from_cache(
                                v1, v2, cache_i_iter, cache_j_iter,
                                sfm_points_n, sfm_points_pct, sfm_min_point_score, pred_pair,
                                scale_mode=sfm_scale_mode,
                                norm_mode=norm_mode,
                            )
                            empty_cache_rows = _original_rows_with_empty_sparse_sfm(sfm1, sfm2)
                            model_u = _unwrap_model_for_iter_controls(model)
                            if getattr(model_u, "pow3r_point_inject_mode", "none") != "none":
                                empty_cache_rows = empty_cache_rows | _original_rows_with_empty_pow3r_raster_support(
                                    sfm1,
                                    sfm2,
                                    v1,
                                    v2,
                                )
                            sfm1, sfm2, fallback_to_gt = _handle_empty_precomputed_sfm_support(
                                model=model,
                                model_u=model_u,
                                sfm1=sfm1,
                                sfm2=sfm2,
                                fallback_to_gt=fallback_to_gt,
                                empty_original_rows=empty_cache_rows,
                            )
                            if bool(fallback_to_gt.any().item()):
                                if not model.training:
                                    bad_rows = torch.nonzero(
                                        fallback_to_gt.to(device=device, dtype=torch.bool),
                                        as_tuple=False,
                                    ).flatten().tolist()
                                    raise AssertionError(
                                        "Precomputed-SfM GT fallback is training-only. Refusing eval fallback "
                                        f"for original batch rows {bad_rows}, because this would leak GT scaffold "
                                        "geometry into reported metrics."
                                    )
                                gt_sfm1, gt_sfm2 = _build_sparse_gt_sfm_for_pair(
                                    v1=v1,
                                    v2=v2,
                                    norm_mode=norm_mode,
                                    sfm_points_n=sfm_points_n,
                                    sfm_points_pct=sfm_points_pct,
                                    gt_overlap_cache=gt_overlap_cache,
                                    sfm_gt_overlap_mode=sfm_gt_overlap_mode,
                                    pos_i=pos_i,
                                    pos_j=pos_j,
                                    valid=valid,
                                    view_idx_i=i,
                                    view_idx_j=j,
                                    device=device,
                                )
                                sfm1 = _merge_sparse_sfm_with_gt_fallback(sfm1, gt_sfm1, fallback_to_gt)
                                sfm2 = _merge_sparse_sfm_with_gt_fallback(sfm2, gt_sfm2, fallback_to_gt)
                        v1.update(sfm1)
                        v2.update(sfm2)
                    else:
                        raise ValueError(f"Unknown sfm_backend: {sfm_backend}")

                    dense_source_i = sfm_dense_input_source
                    if (
                        dense_source_i == "pred"
                        and sfm_dense_train_gt_prob > 0.0
                        and model.training
                        and sfm_backend == "gt"
                    ):
                        if float(torch.rand((), device=device).item()) < sfm_dense_train_gt_prob:
                            dense_source_i = sfm_dense_train_gt_source

                    if dense_source_i == "pred":
                        if pred_cache_prev is None:
                            raise AssertionError(
                                "sfm_dense_input_source='pred' requires pred_cache_prev at iter>0."
                            )
                        if (i, j) not in pred_cache_prev:
                            raise AssertionError(
                                f"sfm_dense_input_source='pred' missing pair {(i, j)} in pred_cache_prev."
                            )
                        dense1, dense2 = _build_dense_sfm_maps_from_pred_pair(
                            pred_cache_prev[(i, j)],
                            device=device,
                        )
                        v1.update(dense1)
                        v2.update(dense2)
                    if dense_source_i == "gt":
                        dense1, dense2 = _build_dense_sfm_maps_from_gt_with_overlap(
                            view1=v1,
                            view2=v2,
                            overlap_proj1=None,
                            overlap_valid1=None,
                            overlap_proj2=None,
                            overlap_valid2=None,
                            precision_value=72.0,
                        )
                        v1.update(dense1)
                        v2.update(dense2)
                    if dense_source_i == "gt_overlap":
                        dense1, dense2 = _build_dense_sfm_maps_from_gt_with_overlap(
                            view1=v1,
                            view2=v2,
                            overlap_proj1=v1.get("corres"),
                            overlap_valid1=v1.get("valid_corres"),
                            overlap_proj2=v2.get("corres"),
                            overlap_valid2=v2.get("valid_corres"),
                            precision_value=72.0,
                        )
                        v1.update(dense1)
                        v2.update(dense2)

                    if dense_source_i in ("gt", "gt_overlap"):
                        _normalize_dense_maps_with_sparse_gt_norm(v1)
                        _normalize_dense_maps_with_sparse_gt_norm(v2)

                skip_loss_for_iter = skip_loss_by_iter[iter_offset]

                with torch.amp.autocast('cuda', enabled=bool(use_amp)):
                    pred1, pred2 = model(v1, v2)
                    with torch.amp.autocast('cuda', enabled=False):
                        if skip_loss_for_iter:
                            loss_out = None
                        else:
                            loss_out = criterion(v1, v2, pred1, pred2) if criterion is not None else None

                if collect_pred_cache and pred_cache_iter is not None and iter_idx >= 0:
                    assert symmetrize_batch
                    assert (i, j) not in pred_cache_iter
                    pair_cpu = {
                        # Keep pairwise predictions on the CPU between iterations.
                        "X11": pred1["pts3d"][0::2].detach().cpu(),
                        "X21": pred2["pts3d_in_other_view"][0::2].detach().cpu(),
                        "X22": pred1["pts3d"][1::2].detach().cpu(),
                        "X12": pred2["pts3d_in_other_view"][1::2].detach().cpu(),

                        "C11": pred1["conf"][0::2].detach().cpu(),
                        "C21": pred2["conf"][0::2].detach().cpu(),
                        "C22": pred1["conf"][1::2].detach().cpu(),
                        "C12": pred2["conf"][1::2].detach().cpu(),
                    }
                    has_desc_cache = (
                        "desc" in pred1 and "desc" in pred2
                        and "desc_conf" in pred1 and "desc_conf" in pred2
                    )
                    if has_desc_cache:
                        pair_cpu.update({
                            "desc11": pred1["desc"][0::2].detach().cpu(),
                            "desc21": pred2["desc"][0::2].detach().cpu(),
                            "desc22": pred1["desc"][1::2].detach().cpu(),
                            "desc12": pred2["desc"][1::2].detach().cpu(),

                            "qonfs11": pred1["desc_conf"][0::2].detach().cpu(),
                            "qonfs21": pred2["desc_conf"][0::2].detach().cpu(),
                            "qonfs22": pred1["desc_conf"][1::2].detach().cpu(),
                            "qonfs12": pred2["desc_conf"][1::2].detach().cpu(),
                        })
                    pred_cache_iter[(i, j)] = pair_cpu

                if sfm_callback is not None:
                    # Caller is responsible for detaching/moving data to CPU to avoid GPU OOM.
                    sfm_callback(
                        iter_idx=iter_idx,
                        pair_key=(i, j),
                        view1=v1,
                        view2=v2,
                        pred1=pred1,
                        pred2=pred2,
                        loss_out=loss_out,
                    )

                if log_to_rerun and pair_idx == 0:
                    rerun_save_path_i = rerun_save_path.replace(
                        ".rrd", f"_sfmiter{iter_idx:02d}_fwdpair{pair_idx:02d}.rrd")
                    rerun_time_i = time.time()
                    log_batch_to_rerun(v1, v2, pred1, pred2, criterion, loss_out, rerun_radii,
                                       rerun_save_path_i, rerun_time_i, rerun_verbose_logging, stream_to_rerun)

                if loss_out is None:
                    loss_val, details = None, {}
                elif isinstance(loss_out, (tuple, list)):
                    loss_val, details = loss_out
                else:
                    loss_val, details = loss_out, {}

                if inject_points and loss_val is not None and sfm_input_reg_weight > 0:
                    with torch.amp.autocast('cuda', enabled=False):
                        reg_loss = _sfm_input_reg_loss(
                            v1,
                            v2,
                            pred1,
                            pred2,
                            norm_mode=sfm_input_reg_norm_mode,
                        )
                    if reg_loss is not None:
                        loss_val = loss_val + sfm_input_reg_weight * reg_loss
                        if details is None or not isinstance(details, dict):
                            details = {}
                        details["sfm_input_reg"] = float(reg_loss.detach())
                        details["sfm_input_reg_weighted"] = float((sfm_input_reg_weight * reg_loss).detach())

                if require_loss and loss_val is None and not skip_loss_for_iter:
                    raise ValueError("No loss computed for multi-view batch.")

                if not isinstance(details, dict):
                    details = {}
                else:
                    details = {k: float(v) for k, v in details.items()}

                if inject_points and "sfm_points_mask" in v1 and "sfm_points_mask" in v2:
                    m1 = v1["sfm_points_mask"]
                    m2 = v2["sfm_points_mask"]
                    if m1.ndim == 2 and m2.ndim == 2:
                        c1 = m1.to(torch.bool).sum(dim=1).to(dtype=torch.float32)
                        c2 = m2.to(torch.bool).sum(dim=1).to(dtype=torch.float32)
                        c = torch.cat([c1, c2], dim=0)
                        if c.numel() > 0:
                            details["sfm_points_count"] = float(c.mean().item())
                            details["sfm_points_count_median"] = float(c.median().item())

                status_tensors = []
                for view_i, pred_i in ((v1, pred1), (v2, pred2)):
                    st = pred_i.get("point_force_status_tok") if isinstance(pred_i, dict) else None
                    if not torch.is_tensor(st):
                        st = view_i.get("point_force_status_tok") if isinstance(view_i, dict) else None
                    if torch.is_tensor(st):
                        status_tensors.append(st.detach().reshape(-1).to(torch.int64))
                if status_tensors:
                    st_all = torch.cat(status_tensors, dim=0)
                    n_replace = (st_all == 2).sum().to(torch.float32)
                    n_add = (st_all == 3).sum().to(torch.float32)
                    n_mask = (st_all == 1).sum().to(torch.float32)
                    n_gate = (st_all == 4).sum().to(torch.float32)
                    n_selected = n_replace + n_add + n_mask + n_gate
                    details["point_force_replace_count"] = float(n_replace.item())
                    details["point_force_add_count"] = float(n_add.item())
                    details["point_force_selected_count"] = float(n_selected.item())
                    details["point_force_replace_frac"] = float(
                        (n_replace / n_selected.clamp(min=1.0)).item()
                    )

                if loss_val is not None:
                    iter_weight = float(iter_loss_weights_eff[iter_offset])
                    loss_val_raw = loss_val
                    if iter_weight != 1.0:
                        loss_val = loss_val_raw * iter_weight
                    iter_prefix = f"iter{iter_idx:02d}/"
                    iter_details = {f"{iter_prefix}{k}": v for k, v in details.items()}
                    iter_details[f"{iter_prefix}loss_weight"] = iter_weight
                    iter_details[f"{iter_prefix}loss_total_raw"] = float(loss_val_raw.detach())
                    iter_details[f"{iter_prefix}loss_total"] = float(loss_val.detach())
                    details.update(iter_details)

                yield loss_val, details

                del loss_val, details, pred1, pred2, v1, v2, loss_out

            if collect_pred_cache and pred_cache_iter is not None:
                pred_cache_prev = pred_cache_iter

    if ret == 'pred_cache':
        with _iter_profiler_ctx():
            for _loss_val, _details in _iter_pair_losses(require_loss=False):
                pass
        if pred_cache_prev is None:
            raise ValueError("No predictions cached for multi-view batch.")
        return {
            "pred_cache": pred_cache_prev,
            "sfm_cache": sfm_cache,
        }

    if ret == 'losses':
        if criterion is None:
            raise ValueError("ret='losses' requires a non-None criterion.")
        if n_terms <= 0:
            raise ValueError(
                "ret='losses' has no active loss terms. "
                "This usually means model.skip_loss_for_iter(...) is True for all iterations."
            )

        def _loss_iter():
            with _iter_profiler_ctx():
                for loss_val, details in _iter_pair_losses(require_loss=True):
                    if loss_val is None:
                        continue
                    yield loss_val / float(n_terms), details

        return _loss_iter(), n_terms

    total_loss = None
    total_details = defaultdict(float)
    detail_counts = defaultdict(int)
    n_terms_actual = 0
    with _iter_profiler_ctx():
        for loss_val, details in _iter_pair_losses(require_loss=False):
            if loss_val is None:
                continue
            total_loss = loss_val if total_loss is None else total_loss + loss_val
            n_terms_actual += 1
            if isinstance(details, dict):
                for k, v in details.items():
                    total_details[k] += float(v)
                    detail_counts[k] += 1

    if total_loss is None:
        raise ValueError("No loss computed for multi-view batch.")

    denom = float(n_terms_actual) if n_terms_actual > 0 else 1.0
    total_loss = total_loss / denom
    for k in list(total_details.keys()):
        count = detail_counts.get(k, 0) or n_terms_actual
        total_details[k] = total_details[k] / float(count)

    if ret == 'loss':
        return total_loss, dict(total_details)
    if ret is None:
        return dict(loss=total_loss, loss_details=dict(total_details))
    raise NotImplementedError("Multi-view loss_of_one_batch supports ret=None, ret='loss', or ret='losses'.")


def log_batch_to_rerun(view1, view2, pred1, pred2, criterion, loss,
                       rerun_radii, rerun_save_path, rerun_time, rerun_verbose_logging, stream_to_rerun,
                       max_datapoints_to_log=8, also_log_quick_pics=True, ):
    t_rerun0 = time.time()

    import matplotlib.pyplot as plt
    import rerun as rr
    from ggpt_evaluation.utils.scene_alignment import transform_scene
    rr.init("mast3r", recording_id="v0.16")
    # stream_to_rerun = True
    if stream_to_rerun:
        rr.connect_tcp()

    if any([isinstance(criterion, i) for i in [Regr3D, Regr3D_NormGTOnly]]):
        pixel_loss = criterion
    elif hasattr(criterion, "pixel_loss") and any(
            [isinstance(criterion.pixel_loss, i) for i in [Regr3D, Regr3D_NormGTOnly]]):
        pixel_loss = criterion.pixel_loss
    else:
        raise ValueError("cannot log to rerun if no Regr3D or Regr3D_NormGTOnly loss is used")

    (gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, sky1, sky2, monitoring, gt_norm_factor,
     pred_norm_factor) = pixel_loss.get_all_pts3d(view1, view2, pred1, pred2, return_norm_factor=True)
    if pixel_loss.sky_loss_value > 0:
        assert pixel_loss.criterion.reduction == 'none', 'sky_loss_value should be 0 if no conf loss'
        # add the sky pixel as "valid" pixels...
        mask1 = mask1 | sky1
        mask2 = mask2 | sky2
    pred_pts1_masked = pred_pts1[mask1]
    gt_pts1_masked = gt_pts1[mask1]
    pred_pts2_masked = pred_pts2[mask2]
    gt_pts2_masked = gt_pts2[mask2]
    if pixel_loss.loss_in_log and pixel_loss.loss_in_log != 'before':
        pred_pts1_masked = apply_log_to_norm(pred_pts1_masked)
        pred_pts2_masked = apply_log_to_norm(pred_pts2_masked)
        gt_pts1_masked = apply_log_to_norm(gt_pts1_masked)
        gt_pts2_masked = apply_log_to_norm(gt_pts2_masked)

    pixel_loss_for_vis = pixel_loss
    if pixel_loss_for_vis.criterion.reduction != 'none':
        pixel_loss_for_vis = pixel_loss.with_reduction('none')
    l1 = pixel_loss_for_vis.criterion(pred_pts1_masked, gt_pts1_masked).detach()
    l2 = pixel_loss_for_vis.criterion(pred_pts2_masked, gt_pts2_masked).detach()
    l1_for_metrics = l1
    l2_for_metrics = l2
    assert l1.shape == (mask1.sum().item(),)
    assert l2.shape == (mask2.sum().item(),)
    if loss is None:
        loss_details = {}
        loss_dump = {}
    else:
        loss_details = loss[1]
        loss_keys = sorted(loss_details.keys())
        loss_dump = {k: float(loss_details[k]) for k in loss_keys}
    mask1_flat = mask1.view(mask1.shape[0], -1)
    mask2_flat = mask2.view(mask2.shape[0], -1)
    l1_full = l1_for_metrics.new_zeros((mask1_flat.shape[0], mask1_flat.shape[1]))
    l2_full = l2_for_metrics.new_zeros((mask2_flat.shape[0], mask2_flat.shape[1]))
    l1_full[mask1_flat] = l1_for_metrics
    l2_full[mask2_flat] = l2_for_metrics
    l1_counts = mask1_flat.sum(dim=1).clamp(min=1)
    l2_counts = mask2_flat.sum(dim=1).clamp(min=1)
    l1_per = (l1_full.sum(dim=1) / l1_counts).detach()
    l2_per = (l2_full.sum(dim=1) / l2_counts).detach()
    l1_per_list = [round(x, 3) for x in l1_per.detach().cpu().tolist()]
    l2_per_list = [round(x, 3) for x in l2_per.detach().cpu().tolist()]
    print(
        f">>> Rerun: loss_details={loss_dump} "
        f"per_sample_pts3d_1={l1_per_list} "
        f"per_sample_pts3d_2={l2_per_list} "
        f"(mean pts3d_1={l1_for_metrics.mean().item():.6f}, "
        f"pts3d_2={l2_for_metrics.mean().item():.6f})"
    )
    l1_for_err = l1_for_metrics
    l2_for_err = l2_for_metrics
    if pixel_loss_for_vis.sky_loss_value > 0:
        assert pixel_loss_for_vis.criterion.reduction == 'none', 'sky_loss_value should be 0 if no conf loss'
        # ... but force the loss to be high there
        l1_for_err = torch.where(sky1[mask1], pixel_loss_for_vis.sky_loss_value, l1_for_err)
        l2_for_err = torch.where(sky2[mask2], pixel_loss_for_vis.sky_loss_value, l2_for_err)
    if loss is not None:
        assert math.isclose(
            l1_for_metrics.mean().item(),
            loss[1][f"{type(pixel_loss).__name__}_pts3d_1"],
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        assert math.isclose(
            l2_for_metrics.mean().item(),
            loss[1][f"{type(pixel_loss).__name__}_pts3d_2"],
            rel_tol=1e-5,
            abs_tol=1e-6,
        )

    views = [view1, view2]

    rgbs = torch.stack([v["img"].cpu() for v in views], dim=0)
    rgbs = ((rgbs + 1.0) * 0.5 * 255.0).to(torch.uint8).permute(0, 1, 3, 4, 2).numpy()
    mask = torch.stack([mask1.cpu(), mask2.cpu()], dim=0).numpy()
    V, B, H, W, _ = rgbs.shape

    def _self_points_for_logged_view(v_idx: int, b_idx: int):
        if "pts3d" not in pred1:
            return None
        if v_idx == 0:
            return pred1["pts3d"][b_idx]
        paired_idx = b_idx ^ 1
        if paired_idx < 0 or paired_idx >= pred1["pts3d"].shape[0]:
            return None
        return pred1["pts3d"][paired_idx]

    gt_intrs = torch.stack([v["camera_intrinsics"].cpu() for v in views], dim=0).numpy()
    gt_poses = torch.stack([v["camera_pose"].cpu() for v in views], dim=0).numpy()
    gt_extrs = np.linalg.inv(gt_poses)  # pose is cam->world, extr is world->cam
    gt_pts3d = torch.stack([gt_pts1.cpu(), gt_pts2.cpu()], dim=0).numpy()

    pred_pts3d = torch.stack([pred_pts1.cpu(), pred_pts2.cpu()], dim=0).detach().numpy()
    pred_confs = torch.stack([pred1['conf'].cpu(), pred2['conf'].cpu()], dim=0).detach().numpy()
    pred_errors = np.zeros_like(pred_confs, dtype=np.float32)
    pred_errors[0][mask1.cpu().numpy()] = l1_for_err.cpu().numpy()
    pred_errors[1][mask2.cpu().numpy()] = l2_for_err.cpu().numpy()

    sfm_points = [[None for b in range(B)] for v in range(V)]
    sfm_scores = [[None for b in range(B)] for v in range(V)]
    sfm_proj2d = [[None for b in range(B)] for v in range(V)]
    imloc_points = [[None for b in range(B)] for v in range(V)]
    imloc_rgb = [[None for b in range(B)] for v in range(V)]
    imloc_precision = [[None for b in range(B)] for v in range(V)]
    imloc_count = [[None for b in range(B)] for v in range(V)]
    imloc_overlap_ratio = np.zeros((V, B), dtype=np.float32)
    for v in range(V):
        if not "sfm_points_pts3d" in views[v]:
            pass
        else:
            for b in range(B):
                pts = views[v]["sfm_points_pts3d"][b].detach().cpu().numpy()  # (Mmax,3)
                msk = views[v]["sfm_points_mask"][b].detach().cpu().numpy()  # (Mmax,)
                if msk.any():
                    sfm_points[v][b] = pts[msk]
                    proj = views[v]["sfm_points_proj2d"][b].detach().cpu().numpy()
                    sfm_proj2d[v][b] = proj[msk].astype(np.float32)
                    scores = views[v]["sfm_points_score"][b].detach().cpu().numpy()
                    sfm_scores[v][b] = scores[msk]

        if "dense_sfm_pts3d" not in views[v] or "dense_sfm_precision" not in views[v]:
            continue
        for b in range(B):
            pts_map = views[v]["dense_sfm_pts3d"][b].detach().cpu().numpy().astype(np.float32)
            precision = views[v]["dense_sfm_precision"][b].detach().cpu().numpy().astype(np.float32)
            if "dense_sfm_count" in views[v]:
                count_map = views[v]["dense_sfm_count"][b].detach().cpu().numpy().astype(np.float32)
            else:
                count_map = np.ones_like(precision, dtype=np.float32)
            assert pts_map.ndim == 3 and pts_map.shape[-1] == 3
            assert precision.ndim == 2 and pts_map.shape[:2] == precision.shape
            assert count_map.shape == precision.shape

            if "dense_sfm_mask" in views[v]:
                valid = views[v]["dense_sfm_mask"][b].detach().cpu().numpy().astype(bool)
            else:
                valid = np.isfinite(pts_map).all(axis=-1)
            valid = valid & np.isfinite(precision) & np.isfinite(count_map)
            valid = valid & (precision >= 0.0) & (count_map >= 0.0)
            if not valid.any():
                continue
            imloc_overlap_ratio[v, b] = float(valid.mean())
            pts = pts_map[valid]
            finite = np.isfinite(pts).all(axis=1)
            if not finite.any():
                continue
            imloc_points[v][b] = pts[finite].astype(np.float32)
            imloc_rgb[v][b] = rgbs[v, b][valid][finite].reshape(-1, 3)
            imloc_precision[v][b] = precision[valid][finite].astype(np.float32)
            imloc_count[v][b] = count_map[valid][finite].astype(np.float32)

    def _score_to_color(scores, base_color):
        if scores is None or scores.size == 0:
            return None
        scores = scores.astype(np.float32)
        if not np.isfinite(scores).any():
            return None
        smin = float(np.nanmin(scores))
        smax = float(np.nanmax(scores))
        if not np.isfinite(smin) or not np.isfinite(smax) or smax <= smin:
            norm = np.ones_like(scores, dtype=np.float32)
        else:
            norm = (scores - smin) / (smax - smin)
            norm = np.clip(norm, 0.0, 1.0)
        brightness = 0.25 + 0.75 * norm
        colors = base_color.astype(np.float32)[None, :] * brightness[:, None]
        return np.clip(colors, 0.0, 255.0).astype(np.uint8)

    def _scalar_to_colormap(values, log_scale=False):
        if values is None or values.size == 0:
            return None
        x = values.astype(np.float32)
        finite = np.isfinite(x)
        if not finite.any():
            return None
        if log_scale:
            x = np.log1p(np.clip(x, 0.0, None))
        lo = float(np.percentile(x[finite], 1.0))
        hi = float(np.percentile(x[finite], 99.0))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            u8 = np.zeros((x.shape[0],), dtype=np.uint8)
        else:
            u8 = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
            u8 = (u8 * 255.0).astype(np.uint8)
        cmap_bgr = cv2.applyColorMap(u8[:, None], cv2.COLORMAP_JET)
        cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
        return cmap_rgb.reshape(-1, 3)

    def _sfm_base_color(view_idx):
        palette = [
            np.array([46, 204, 113], dtype=np.uint8),
            np.array([241, 196, 15], dtype=np.uint8),
            np.array([52, 152, 219], dtype=np.uint8),
            np.array([231, 76, 60], dtype=np.uint8),
        ]
        return palette[int(view_idx) % len(palette)]

    sfm_colors = [[None for b in range(B)] for v in range(V)]
    for v in range(V):
        base_color = _sfm_base_color(v)
        for b in range(B):
            if sfm_points[v][b] is None:
                continue
            colors = _score_to_color(sfm_scores[v][b], base_color)
            if colors is None:
                colors = np.repeat(base_color[None, :], sfm_points[v][b].shape[0], axis=0)
            sfm_colors[v][b] = colors

    def _swap_hw(x):
        if x.ndim == 2:
            return x.swapaxes(0, 1)
        if x.ndim == 3:
            return x.swapaxes(0, 1)
        raise AssertionError(f"Expected 2D/3D array, got shape={x.shape}")

    def _filter_points2d(xy, width, height):
        if xy is None:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        xy = np.asarray(xy, dtype=np.float32)
        if xy.size == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise AssertionError(f"Expected 2D points (N,2), got {tuple(xy.shape)}")
        keep = np.isfinite(xy).all(axis=1)
        keep = keep & (xy[:, 0] >= 0.0) & (xy[:, 0] < float(width))
        keep = keep & (xy[:, 1] >= 0.0) & (xy[:, 1] < float(height))
        idx = np.flatnonzero(keep)
        return xy[keep].astype(np.float32), idx

    def _project_points_to_image(points_xyz, extr, intr, width, height):
        if points_xyz is None:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        pts = np.asarray(points_xyz, dtype=np.float32)
        if pts.size == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise AssertionError(f"Expected 3D points (N,3), got {tuple(pts.shape)}")
        cam = pts @ np.asarray(extr[:3, :3], dtype=np.float32).T + np.asarray(extr[:3, 3], dtype=np.float32)[None, :]
        keep_cam = np.isfinite(cam).all(axis=1) & (cam[:, 2] > 1e-8)
        if not keep_cam.any():
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        idx = np.flatnonzero(keep_cam)
        cam = cam[keep_cam]
        uvw = cam @ np.asarray(intr, dtype=np.float32).T
        keep_proj = np.isfinite(uvw).all(axis=1) & (np.abs(uvw[:, 2]) > 1e-8)
        if not keep_proj.any():
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        idx = idx[keep_proj]
        uv = uvw[keep_proj, :2] / uvw[keep_proj, 2:3]
        uv, keep_img = _filter_points2d(uv, width, height)
        return uv, idx[keep_img]

    def _overlay_points_on_image(img_u8, xy, colors, radius):
        out = np.ascontiguousarray(img_u8.copy())
        if xy is None or colors is None:
            return out
        xy = np.asarray(xy, dtype=np.float32)
        colors = np.asarray(colors, dtype=np.uint8)
        if xy.shape[0] == 0:
            return out
        if colors.shape[0] != xy.shape[0]:
            raise AssertionError(f"overlay color count mismatch: {colors.shape[0]} vs {xy.shape[0]}")
        for (x, y), c in zip(np.round(xy).astype(np.int32), colors):
            cv2.circle(out, (int(x), int(y)), int(radius) + 1, (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(
                out,
                (int(x), int(y)),
                int(radius),
                (int(c[2]), int(c[1]), int(c[0])),
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
        return out

    def to_heatmap(x_vbhw: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
        V_, B_, H_, W_ = x_vbhw.shape
        x = np.clip(x_vbhw, min_val, max_val)
        x = (x - min_val) / (max_val - min_val)
        x_u8 = (x * 255.0).astype(np.uint8)  # (V,B,H,W)
        out = np.empty((V_, B_, H_, W_, 3), dtype=np.uint8)
        for vv in range(V_):
            for bb in range(B_):
                hm_bgr = cv2.applyColorMap(x_u8[vv, bb], cv2.COLORMAP_JET)  # (H,W,3) uint8
                out[vv, bb] = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)  # OpenCV returns BGR
        return out

    pred_errors_rgb = to_heatmap(pred_errors, min_val=0.0, max_val=0.125)
    pred_confs_rgb = to_heatmap(pred_confs, min_val=1.0, max_val=30.0)

    def _build_force_status_pixels(view, pred, H_view, W_view):
        status_source = view
        if "point_force_status_tok" not in status_source and isinstance(pred, dict):
            status_source = pred
        if "point_force_status_tok" not in status_source:
            return None
        if "point_force_status_pos" not in status_source:
            raise AssertionError("point_force_status_tok is present but point_force_status_pos is missing.")

        status_tok = status_source["point_force_status_tok"].detach().cpu()
        status_pos = status_source["point_force_status_pos"].detach().cpu()
        if status_tok.ndim != 2:
            raise AssertionError(f"point_force_status_tok must be (B,S), got {tuple(status_tok.shape)}")
        if status_pos.ndim != 3 or status_pos.shape[-1] != 2:
            raise AssertionError(f"point_force_status_pos must be (B,S,2), got {tuple(status_pos.shape)}")
        if status_pos.shape[:2] != status_tok.shape:
            raise AssertionError(
                f"point_force status shape mismatch: tok={tuple(status_tok.shape)} pos={tuple(status_pos.shape)}"
            )

        out = []
        B_view, S = status_tok.shape
        if B_view != B:
            raise AssertionError(f"point_force_status batch mismatch: status B={B_view}, rerun B={B}")
        for b_idx in range(B_view):
            st = status_tok[b_idx].to(torch.int64).numpy()
            pos = status_pos[b_idx].to(torch.int64).numpy()
            if not np.isin(st, [0, 1, 2, 3, 4]).all():
                bad = np.unique(st[~np.isin(st, [0, 1, 2, 3, 4])]).tolist()
                raise AssertionError(f"point_force_status_tok contains unsupported values: {bad}")

            y = pos[:, 0]
            x = pos[:, 1]
            if (y < 0).any() or (x < 0).any():
                raise AssertionError("point_force_status_pos has negative coordinates.")
            Htok = int(y.max()) + 1
            Wtok = int(x.max()) + 1
            if Htok * Wtok != int(S):
                raise AssertionError(f"point_force token grid mismatch: Htok={Htok}, Wtok={Wtok}, S={S}")
            lin = y * Wtok + x
            if np.unique(lin).size != int(S):
                raise AssertionError("point_force_status_pos has duplicate/missing token coordinates.")

            tok_map = np.zeros((Htok, Wtok), dtype=np.uint8)
            tok_map[y, x] = st.astype(np.uint8)

            if (H_view % Htok == 0) and (W_view % Wtok == 0):
                grid = tok_map
                patch_h = H_view // Htok
                patch_w = W_view // Wtok
            elif (H_view % Wtok == 0) and (W_view % Htok == 0):
                grid = tok_map.T
                patch_h = H_view // Wtok
                patch_w = W_view // Htok
            else:
                raise AssertionError(
                    f"Cannot align point_force token grid ({Htok},{Wtok}) with image ({H_view},{W_view})."
                )
            if patch_h <= 0 or patch_w <= 0:
                raise AssertionError(f"Invalid patch size from point_force status: ({patch_h},{patch_w})")
            px_map = np.repeat(np.repeat(grid, patch_h, axis=0), patch_w, axis=1)
            if px_map.shape != (H_view, W_view):
                raise AssertionError(
                    f"point_force pixel map shape mismatch: got {px_map.shape}, expected {(H_view, W_view)}"
                )
            out.append(px_map)
        return out

    point_force_status = [None for _ in range(V)]
    for v, pred in enumerate((pred1, pred2)):
        point_force_status[v] = _build_force_status_pixels(views[v], pred, H, W)

    # pixel_loss.get_all_pts3d will return points in the first camera coordinate system
    for b in range(B):
        rot = torch.from_numpy(gt_extrs[0, b, :3, :3]).clone()
        translation = torch.from_numpy(gt_extrs[0, b, :3, 3]).clone()
        gt_extrs[:, b:b + 1, :3, :] = transform_scene(
            transformation_rotation=rot,
            transformation_translation=translation,
            extrs=torch.from_numpy(gt_extrs[:, b:b + 1, :3, :]),
        )[1].numpy()

    # apply gt_norm_factor correctly to extrs
    gt_norm_factor = gt_norm_factor.squeeze([1, 2, 3])
    pred_norm_factor = pred_norm_factor.squeeze([1, 2, 3])
    for b in range(B):
        if math.isclose(gt_norm_factor[b].item(), 1.0):
            continue
        gt_extrs[:, b:b + 1, :3] = transform_scene(
            transformation_scale=1 / gt_norm_factor[b].item(),
            extrs=torch.from_numpy(gt_extrs[:, b:b + 1, :3])
        )[1].numpy()

    for b in range(B):
        for v in range(V):
            if sfm_points[v][b] is not None:
                if "sfm_points_norm_factor" in views[v]:
                    if views[v]["sfm_points_norm_factor"][b].item() > 0:
                        # sfm points were already normalized, but let's assert it was the same normalization factor
                        if not torch.allclose(gt_norm_factor[b], views[v]["sfm_points_norm_factor"][b], atol=1):
                            from builtins import print_original
                            print_original(f"Warning: sfm points norm factor differs from computed one (b={b}, v={v}): "
                                           f"{views[v]['sfm_points_norm_factor'][b].item()} vs {gt_norm_factor[b].item()}. "
                                           f"Using the sfm one. The rest of the batch: "
                                           f"{views[v]['sfm_points_norm_factor']} vs {gt_norm_factor}.")
                        assert torch.allclose(gt_norm_factor[b], views[v]["sfm_points_norm_factor"][b], atol=1)
                    else:
                        # otherwise normalize using the computed normalization factor
                        sfm_points[v][b] = sfm_points[v][b] / gt_norm_factor[b].item()
                elif "sfm_points_scaffold_norm_factor" in views[v]:
                    # TODO: this branch got very complicated and is not well tested
                    sfm_scale_mode = views[v].get("sfm_points_scaffold_scale_mode", "pred")
                    if sfm_scale_mode not in ("pred", "gt", "gt2"):
                        raise AssertionError(
                            f"Unsupported sfm_points_scaffold_scale_mode={sfm_scale_mode!r}; expected 'pred', 'gt' or 'gt2'."
                        )
                    sfm_scale_factor = float(views[v]["sfm_points_scaffold_norm_factor"][b].item())
                    if sfm_scale_mode == "pred":
                        # scaffold points are in prediction space; normalize using pred_norm_factor for visualization
                        if sfm_scale_factor > 0 and pred_norm_factor[b].item() > 0:
                            sfm_points[v][b] = sfm_points[v][b] / pred_norm_factor[b].item()
                    else:
                        # gt/gt2 mode: points were already scaled to GT-normalized space during injection.
                        if sfm_scale_factor > 0:
                            if "sfm_points_scaffold_gt_norm_factor" not in views[v]:
                                raise AssertionError(
                                    "Missing sfm_points_scaffold_gt_norm_factor for gt/gt2-scaled scaffold points."
                                )
                            gt_norm_used = float(views[v]["sfm_points_scaffold_gt_norm_factor"][b].item())
                            if not np.isfinite(gt_norm_used) or gt_norm_used <= 0:
                                raise AssertionError(
                                    f"invalid sfm_points_scaffold_gt_norm_factor in rerun path: {gt_norm_used} (b={b}, v={v})"
                                )

            if imloc_points[v][b] is not None:
                if "dense_sfm_norm_factor_gt" in views[v]:
                    if "sfm_points_norm_factor" not in views[v]:
                        raise AssertionError(
                            "dense_sfm_norm_factor_gt present but sfm_points_norm_factor missing in rerun path."
                        )
                    dense_gt_norm = float(views[v]["dense_sfm_norm_factor_gt"][b].item())
                    sparse_gt_norm = float(views[v]["sfm_points_norm_factor"][b].item())
                    if not np.isfinite(dense_gt_norm):
                        raise AssertionError(
                            f"invalid dense_sfm_norm_factor_gt in rerun path: {dense_gt_norm} (b={b}, v={v})"
                        )
                    if not np.isfinite(sparse_gt_norm):
                        raise AssertionError(
                            f"invalid sfm_points_norm_factor in rerun path: {sparse_gt_norm} (b={b}, v={v})"
                        )
                    if dense_gt_norm <= 0 or sparse_gt_norm <= 0:
                        continue
                    if not math.isclose(dense_gt_norm, sparse_gt_norm, rel_tol=0.05, abs_tol=1e-6):
                        raise AssertionError(
                            "dense/sparse GT norm mismatch in rerun path: "
                            f"dense={dense_gt_norm}, sparse={sparse_gt_norm}, b={b}, v={v}"
                        )
                    # Dense GT inputs are already normalized to criterion space; do not renormalize.
                elif pred_norm_factor[b].item() > 0:
                    imloc_points[v][b] = imloc_points[v][b] / pred_norm_factor[b].item()

    # rotate the scene so that the first camera is looking toward +x
    from scipy.spatial.transform import Rotation as R
    for b in range(B):
        rot = torch.from_numpy(R.from_euler('x', 270, degrees=True).as_matrix())
        translation = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)

        gt_extrs[:, b:b + 1, :3, :] = transform_scene(
            transformation_rotation=rot,
            transformation_translation=translation,
            extrs=torch.from_numpy(gt_extrs[:, b:b + 1, :3, :]),
        )[1].numpy()
        gt_pts3d[:, b] = transform_scene(
            transformation_rotation=rot,
            transformation_translation=translation,
            points=torch.from_numpy(gt_pts3d[:, b].reshape(V, -1, 3)),
        )[2].reshape(V, H, W, 3)
        pred_pts3d[:, b] = transform_scene(
            transformation_rotation=rot,
            transformation_translation=translation,
            points=torch.from_numpy(pred_pts3d[:, b].reshape(V, -1, 3)),
        )[2].reshape(V, H, W, 3)
        for v in range(V):
            if sfm_points[v][b] is not None:
                sfm_points[v][b] = transform_scene(
                    transformation_rotation=rot,
                    transformation_translation=translation,
                    points=torch.from_numpy(sfm_points[v][b][None]),
                )[2].squeeze(0).numpy()
            if imloc_points[v][b] is not None:
                imloc_points[v][b] = transform_scene(
                    transformation_rotation=rot,
                    transformation_translation=translation,
                    points=torch.from_numpy(imloc_points[v][b][None]),
                )[2].squeeze(0).numpy()

    if loss is None:
        meta = {}
    else:
        meta = {k: float(v) for k, v in loss[1].items()}
        meta["total_loss"] = float(loss[0].detach().item())
    for idx_in_batch in range(view1['img'].shape[0]):
        meta[f"dataset__b{idx_in_batch}"] = view1["dataset"][idx_in_batch]

    gt_poses = np.linalg.inv(gt_extrs)

    assert rgbs.shape == (V, B, H, W, 3)
    assert pred_errors_rgb.shape == (V, B, H, W, 3)
    assert pred_confs_rgb.shape == (V, B, H, W, 3)

    assert mask.shape == (V, B, H, W)
    assert gt_intrs.shape == (V, B, 3, 3)
    assert gt_extrs.shape == (V, B, 4, 4)
    assert gt_poses.shape == (V, B, 4, 4)
    assert gt_pts3d.shape == (V, B, H, W, 3)
    assert pred_pts3d.shape == (V, B, H, W, 3)
    assert pred_confs.shape == (V, B, H, W)
    assert pred_errors.shape == (V, B, H, W)

    display_rgbs = [[None for b in range(B)] for v in range(V)]
    display_intrs = [[None for b in range(B)] for v in range(V)]
    sfm_proj_native_disp = [[np.zeros((0, 2), dtype=np.float32) for b in range(B)] for v in range(V)]
    sfm_proj_native_colors = [[np.zeros((0, 3), dtype=np.uint8) for b in range(B)] for v in range(V)]
    sfm_proj_all_disp = [[np.zeros((0, 2), dtype=np.float32) for b in range(B)] for v in range(V)]
    sfm_proj_all_colors = [[np.zeros((0, 3), dtype=np.uint8) for b in range(B)] for v in range(V)]
    gt_match_points = [[np.zeros((0, 3), dtype=np.float32) for b in range(B)] for v in range(V)]
    for v in range(V):
        for b in range(B):
            rgb_disp = rgbs[v, b]
            intr_disp = gt_intrs[v, b]
            if (views[v]["true_shape"][b][0] > views[v]["true_shape"][b][1]).item():
                rgb_disp = _swap_hw(rgb_disp)
                intr_disp = intr_disp[[1, 0, 2]]
            display_rgbs[v][b] = rgb_disp
            display_intrs[v][b] = intr_disp

    for b in range(B):
        for v in range(V):
            rgb_disp = display_rgbs[v][b]
            intr_disp = display_intrs[v][b]
            width = int(rgb_disp.shape[1])
            height = int(rgb_disp.shape[0])

            native_xy = np.zeros((0, 2), dtype=np.float32)
            native_colors = np.zeros((0, 3), dtype=np.uint8)
            if sfm_proj2d[v][b] is not None and sfm_colors[v][b] is not None:
                native_xy, keep_native = _filter_points2d(sfm_proj2d[v][b], width, height)
                if keep_native.size > 0:
                    native_colors = sfm_colors[v][b][keep_native]

            all_xy_parts = []
            all_color_parts = []
            if native_xy.shape[0] > 0:
                all_xy_parts.append(native_xy)
                all_color_parts.append(native_colors)
            for src in range(V):
                if src == v:
                    continue
                if sfm_points[src][b] is None or sfm_colors[src][b] is None:
                    continue
                proj_xy, keep_src = _project_points_to_image(
                    sfm_points[src][b],
                    gt_extrs[v, b],
                    intr_disp,
                    width,
                    height,
                )
                if keep_src.size == 0:
                    continue
                all_xy_parts.append(proj_xy)
                all_color_parts.append(sfm_colors[src][b][keep_src])

            sfm_proj_native_disp[v][b] = native_xy
            sfm_proj_native_colors[v][b] = native_colors
            if all_xy_parts:
                sfm_proj_all_disp[v][b] = np.concatenate(all_xy_parts, axis=0).astype(np.float32)
                sfm_proj_all_colors[v][b] = np.concatenate(all_color_parts, axis=0).astype(np.uint8)

    def _gather_gt_match_points(b_idx):
        empty = (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
        if V < 2:
            return empty
        if ("corres" not in views[0]) or ("corres" not in views[1]):
            return empty
        c0 = views[0]["corres"][b_idx]
        c1 = views[1]["corres"][b_idx]
        if c0.numel() == 0 or c1.numel() == 0:
            return empty
        valid = views[0].get("valid_corres", None)
        if valid is not None:
            valid = valid[b_idx].bool()
        else:
            valid = torch.isfinite(c0).all(dim=-1) & torch.isfinite(c1).all(dim=-1)
        x0 = torch.round(c0[:, 0]).long()
        y0 = torch.round(c0[:, 1]).long()
        x1 = torch.round(c1[:, 0]).long()
        y1 = torch.round(c1[:, 1]).long()
        valid = (
            valid
            & torch.isfinite(c0).all(dim=-1)
            & torch.isfinite(c1).all(dim=-1)
            & (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H)
            & (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H)
        )
        if int(valid.sum().item()) == 0:
            return empty
        x0 = x0[valid].detach().cpu().numpy()
        y0 = y0[valid].detach().cpu().numpy()
        x1 = x1[valid].detach().cpu().numpy()
        y1 = y1[valid].detach().cpu().numpy()
        pts0 = gt_pts3d[0, b_idx][y0, x0]
        pts1 = gt_pts3d[1, b_idx][y1, x1]
        finite = np.isfinite(pts0).all(axis=-1) & np.isfinite(pts1).all(axis=-1)
        if not finite.any():
            return empty
        return pts0[finite].astype(np.float32), pts1[finite].astype(np.float32)

    for b in range(B):
        gt_match_points[0][b], gt_match_points[1][b] = _gather_gt_match_points(b)

    for b in range(min(max_datapoints_to_log, B)):
        prefix = f"idx-{b}/"
        rr.set_time_seconds("frame", rerun_time)
        rr.log(prefix + "loss/pts3d_1_mean", rr.Scalar(l1_per[b].item()))
        rr.log(prefix + "loss/pts3d_2_mean", rr.Scalar(l2_per[b].item()))
        for v in range(V):
            rgb = display_rgbs[v][b]
            intr = display_intrs[v][b]
            portrait_v = bool((views[v]["true_shape"][b][0] > views[v]["true_shape"][b][1]).item())
            valid_hw = views[v]["valid_mask"][b].detach().cpu().numpy().astype(bool)
            if portrait_v:
                valid_hw = _swap_hw(valid_hw)
            valid_mask_rgb = np.repeat((valid_hw.astype(np.uint8) * 255)[..., None], 3, axis=-1)
            valid_overlay = rgb.astype(np.float32).copy()
            valid_overlay[valid_hw] = 0.65 * valid_overlay[valid_hw] + 0.35 * np.array([0.0, 255.0, 0.0], dtype=np.float32)
            valid_overlay[~valid_hw] = 0.25 * valid_overlay[~valid_hw] + 0.75 * np.array([255.0, 0.0, 0.0], dtype=np.float32)
            valid_overlay = np.clip(valid_overlay, 0.0, 255.0).astype(np.uint8)
            intrinsics_viz_sets = None
            self_pts_t = _self_points_for_logged_view(v, b)
            if self_pts_t is not None:
                self_pts = self_pts_t.detach().cpu().numpy().astype(np.float32)
                support_hw = None
                if "dense_sfm_count" in views[v]:
                    support_hw = views[v]["dense_sfm_count"][b].detach().cpu().numpy().astype(np.float32) > 0.0
                elif "dense_sfm_depth" in views[v]:
                    support_hw = views[v]["dense_sfm_depth"][b].detach().cpu().numpy().astype(np.float32) > 0.0
                if portrait_v:
                    self_pts = _swap_hw(self_pts)
                    if support_hw is not None:
                        support_hw = _swap_hw(support_hw)
                intrinsics_gt = build_intrinsics_consistency_visuals(
                    points_cam=self_pts,
                    intrinsics=intr,
                    rgb_u8=rgb,
                    support_mask=support_hw,
                    valid_mask=valid_hw,
                    vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
                )
                intr_estfxy = estimate_intrinsics_from_camera_pointmap(self_pts, intr, valid_mask=valid_hw)
                intrinsics_estfxy = build_intrinsics_consistency_visuals(
                    points_cam=self_pts,
                    intrinsics=intr_estfxy,
                    rgb_u8=rgb,
                    support_mask=support_hw,
                    valid_mask=valid_hw,
                    vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
                )
                intrinsics_viz_sets = {
                    "intrinsics_gt": intrinsics_gt,
                    "intrinsics_estfxy": intrinsics_estfxy,
                }
                intr_sfm = _display_oriented_intrinsics_from_view(
                    views[v],
                    intrinsics_key="sfm_camera_intrinsics",
                    valid_key="sfm_camera_intrinsics_valid",
                    b_idx=b,
                )
                if intr_sfm is not None:
                    intrinsics_viz_sets["intrinsics_sfm"] = build_intrinsics_consistency_visuals(
                        points_cam=self_pts,
                        intrinsics=intr_sfm,
                        rgb_u8=rgb,
                        support_mask=support_hw,
                        valid_mask=valid_hw,
                        vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
                    )

            # Log RGB image
            rr.log(prefix + f"image/view-{v}/rgb", rr.Image(rgb))
            rr.log(prefix + f"image/view-{v}/valid_mask_gt", rr.Image(valid_mask_rgb))
            rr.log(prefix + f"image/view-{v}/valid_mask_gt_overlay", rr.Image(valid_overlay))
            for ref_name in ("intrinsics_gt", "intrinsics_estfxy", "intrinsics_sfm"):
                rr.log(prefix + f"image/view-{v}/{ref_name}", rr.Clear(recursive=True))
                if intrinsics_viz_sets is None:
                    continue
                intrinsics_viz = intrinsics_viz_sets.get(ref_name)
                if intrinsics_viz is None:
                    continue
                for key, value in intrinsics_viz.items():
                    if "_overlay" not in key:
                        continue
                    if not isinstance(value, np.ndarray) or value.ndim != 3 or value.shape[-1] != 3:
                        continue
                    rr.log(prefix + f"image/view-{v}/{ref_name}/{key}", rr.Image(value))
            rr.log(
                prefix + f"image/view-{v}/rgb/sfm-proj-native",
                rr.Points2D(
                    sfm_proj_native_disp[v][b],
                    colors=sfm_proj_native_colors[v][b],
                    radii=np.full((sfm_proj_native_disp[v][b].shape[0],), 3.0, dtype=np.float32),
                )
            )
            rr.log(
                prefix + f"image/view-{v}/rgb/sfm-proj-all",
                rr.Points2D(
                    sfm_proj_all_disp[v][b],
                    colors=sfm_proj_all_colors[v][b],
                    radii=np.full((sfm_proj_all_disp[v][b].shape[0],), 3.0, dtype=np.float32),
                )
            )

            # Log Camera
            rr.log(prefix + f"image/view-{v}",
                   rr.Pinhole(image_from_camera=intr, width=rgb.shape[1], height=rgb.shape[0]))
            rr.log(prefix + f"image/view-{v}",
                   rr.Transform3D(translation=gt_poses[v, b, :3, 3], mat3x3=gt_poses[v, b, :3, :3]))

            # Log point clouds
            #   Default: pc/gt-valid, pc/pred-valid-errorbar
            #   Verbose: pc-verbose/pred, pc-verbose/pred-confbar, pc-verbose/pred-valid, pc-verbose/pred-valid-confbar
            gt_valid_colors = rgbs[v, b][mask[v, b]].reshape(-1, 3)
            if point_force_status[v] is not None:
                st_valid = point_force_status[v][b][mask[v, b]].reshape(-1)
                gt_valid_colors = np.zeros((st_valid.shape[0], 3), dtype=np.uint8)
                gt_valid_colors[st_valid == 1] = np.array([255, 255, 255], dtype=np.uint8)
                gt_valid_colors[st_valid == 2] = np.array([0, 255, 0], dtype=np.uint8)
                gt_valid_colors[st_valid == 3] = np.array([255, 0, 255], dtype=np.uint8)
                gt_valid_colors[st_valid == 4] = np.array([0, 255, 255], dtype=np.uint8)
            rr.log(
                prefix + f"pc/gt-valid/view-{v}",
                rr.Points3D(
                    gt_pts3d[v, b][mask[v, b]],
                    colors=gt_valid_colors,
                    radii=rerun_radii,
                )
            )
            rr.log(
                prefix + f"pc/pred-valid-errorbar/view-{v}",
                rr.Points3D(
                    pred_pts3d[v, b][mask[v, b]],
                    colors=pred_errors_rgb[v, b][mask[v, b]].reshape(-1, 3),
                    radii=rerun_radii,
                )
            )
            if rerun_verbose_logging:
                rr.log(
                    prefix + f"pc-verbose/pred-valid/view-{v}",
                    rr.Points3D(
                        pred_pts3d[v, b][mask[v, b]],
                        colors=rgbs[v, b][mask[v, b]].reshape(-1, 3),
                        radii=rerun_radii,
                    )
                )
                rr.log(
                    prefix + f"pc-verbose/pred-valid-confbar/view-{v}",
                    rr.Points3D(
                        pred_pts3d[v, b][mask[v, b]],
                        colors=pred_confs_rgb[v, b][mask[v, b]].reshape(-1, 3),
                        radii=rerun_radii,
                    )
                )
                rr.log(
                    prefix + f"pc-verbose/pred-confbar/view-{v}",
                    rr.Points3D(
                        pred_pts3d[v, b].reshape(-1, 3),
                        colors=pred_confs_rgb[v, b].reshape(-1, 3),
                        radii=rerun_radii,
                    )
                )
                rr.log(
                    prefix + f"pc-verbose/pred/view-{v}",
                    rr.Points3D(
                        pred_pts3d[v, b].reshape(-1, 3),
                        colors=rgbs[v, b].reshape(-1, 3),
                        radii=rerun_radii,
                    )
                )
                gt_match_color = (
                    np.array([192, 57, 43], dtype=np.uint8)
                    if v == 0
                    else np.array([44, 62, 80], dtype=np.uint8)
                )
                gt_match_pts = gt_match_points[v][b]
                gt_match_cols = np.tile(gt_match_color[None], (gt_match_pts.shape[0], 1))
                rr.log(
                    prefix + f"pc-verbose/gt-matches/view-{v}",
                    rr.Points3D(
                        gt_match_pts,
                        colors=gt_match_cols,
                        radii=rerun_radii * 4.0,
                    )
                )

            # Log SfM points if available
            if sfm_points[v][b] is not None:
                rr.log(
                    prefix + f"pc/sfm-points/view-{v}",
                    rr.Points3D(
                        sfm_points[v][b],
                        colors=sfm_colors[v][b],
                        radii=rerun_radii * 4.0,  # sparse → clearly visible
                    )
                )
            else:
                rr.log(
                    prefix + f"pc/sfm-points/view-{v}",
                    rr.Points3D(np.zeros((0, 3), dtype=np.float32)),
                )

            rr.log(prefix + f"imloc/overlap_ratio/view-{v}", rr.Scalar(float(imloc_overlap_ratio[v, b])))
            if imloc_points[v][b] is not None:
                precision_colors = _scalar_to_colormap(imloc_precision[v][b], log_scale=True)
                count_colors = _scalar_to_colormap(imloc_count[v][b], log_scale=True)
                if precision_colors is None:
                    precision_colors = np.repeat(np.array([[0, 255, 0]], dtype=np.uint8), imloc_points[v][b].shape[0], axis=0)
                if count_colors is None:
                    count_colors = np.repeat(np.array([[255, 255, 0]], dtype=np.uint8), imloc_points[v][b].shape[0], axis=0)
                rr.log(
                    prefix + f"pc/imloc-dense-geometry/view-{v}",
                    rr.Points3D(imloc_points[v][b], colors=imloc_rgb[v][b], radii=rerun_radii),
                )
                rr.log(
                    prefix + f"pc/imloc-dense-precision/view-{v}",
                    rr.Points3D(imloc_points[v][b], colors=precision_colors, radii=rerun_radii),
                )
                rr.log(
                    prefix + f"pc/imloc-dense-count/view-{v}",
                    rr.Points3D(imloc_points[v][b], colors=count_colors, radii=rerun_radii),
                )
            else:
                empty = np.zeros((0, 3), dtype=np.float32)
                rr.log(prefix + f"pc/imloc-dense-geometry/view-{v}", rr.Points3D(empty))
                rr.log(prefix + f"pc/imloc-dense-precision/view-{v}", rr.Points3D(empty))
                rr.log(prefix + f"pc/imloc-dense-count/view-{v}", rr.Points3D(empty))

    t_rerun = time.time() - t_rerun0

    t_q0 = time.time()
    if also_log_quick_pics:
        base_dir = os.path.dirname(rerun_save_path)
        stem = os.path.splitext(os.path.basename(rerun_save_path))[0]
        quick_dir = os.path.join(base_dir, f"quick_pics__{stem}")
        os.makedirs(quick_dir, exist_ok=True)
        _img_i = 0

        def _write_quick_index():
            pngs = sorted(x for x in os.listdir(quick_dir) if x.lower().endswith(".png"))
            title = f"Quick Pics: {stem}"
            rows = []
            for name in pngs:
                esc = html.escape(name)
                rows.append(
                    "<a class='tile' href='{0}'>"
                    "<img loading='lazy' src='{0}' alt='{1}' />"
                    "<div class='cap'>{1}</div>"
                    "</a>".format(esc, esc)
                )
            body = "\n".join(rows)
            page = (
                "<!doctype html>\n"
                "<html><head><meta charset='utf-8'>"
                f"<title>{html.escape(title)}</title>"
                "<style>"
                "body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee;}"
                "h1{font-size:18px;margin:0 0 6px 0;}p{margin:0 0 16px 0;color:#aaa;}"
                ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px;}"
                ".tile{display:block;background:#1a1a1a;border:1px solid #2a2a2a;border-radius:8px;"
                "padding:8px;text-decoration:none;color:#ddd;}"
                ".tile:hover{border-color:#4a4a4a;}"
                ".tile img{width:100%;height:auto;display:block;border-radius:6px;background:#000;}"
                ".cap{font-size:12px;line-height:1.3;margin-top:6px;word-break:break-all;}"
                "</style></head><body>"
                f"<h1>{html.escape(title)}</h1>"
                f"<p>{len(pngs)} images</p>"
                f"<div class='grid'>{body}</div>"
                "</body></html>\n"
            )
            with open(os.path.join(quick_dir, "index.html"), "w", encoding="utf-8") as f:
                f.write(page)

        def _save_fig(fig, stem, dpi=200):
            nonlocal _img_i
            _img_i += 1
            safe_stem = stem.replace(" ", "_")
            path = os.path.join(quick_dir, f"viz{_img_i:02d}__{safe_stem}.png")
            fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
            plt.close(fig)

        def _save_u8(img_u8, stem, dpi=200):
            fig = plt.figure(figsize=(img_u8.shape[1] / dpi, img_u8.shape[0] / dpi), dpi=dpi)
            ax = plt.axes([0, 0, 1, 1])
            ax.imshow(img_u8)
            ax.set_axis_off()
            ax.set_position([0, 0, 1, 1])
            _save_fig(fig, stem, dpi=dpi)

        def show_patch_grid(img, patch=16, line_px=2, dpi=200, stem="patch_grid"):
            """
            img: H x W x 3
            patch: patch size (int or float)
            line_px: thickness of white gaps between patches
            """
            H, W, C = img.shape
            assert C == 3

            if img.dtype != np.uint8:
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

            # number of patches (rounded so float patch sizes behave well)
            n_py = int(np.round(H / patch))
            n_px = int(np.round(W / patch))

            # recompute exact patch size so everything fits cleanly
            py = H / n_py
            px = W / n_px

            out_H = H + (n_py - 1) * line_px
            out_W = W + (n_px - 1) * line_px
            out = np.ones((out_H, out_W, 3), dtype=np.uint8) * 255

            oy = 0
            for iy in range(n_py):
                y0 = int(round(iy * py))
                y1 = int(round((iy + 1) * py))
                ox = 0
                for ix in range(n_px):
                    x0 = int(round(ix * px))
                    x1 = int(round((ix + 1) * px))
                    out[oy:oy + (y1 - y0), ox:ox + (x1 - x0)] = img[y0:y1, x0:x1]
                    ox += (x1 - x0) + line_px
                oy += (y1 - y0) + line_px

            fig = plt.figure(figsize=(out_W / dpi, out_H / dpi), dpi=dpi)
            ax = plt.axes([0, 0, 1, 1])
            ax.imshow(out)
            ax.axis("off")
            _save_fig(fig, stem, dpi=dpi)

        # Legacy portrait path: only undo the transpose when the sample still carries portrait true_shape.
        def _is_portrait_source(view_idx, b_idx=0):
            true_h = int(views[view_idx]["true_shape"][b_idx][0].item())
            true_w = int(views[view_idx]["true_shape"][b_idx][1].item())
            return true_h > true_w

        portrait0 = _is_portrait_source(0, 0)
        portrait1 = _is_portrait_source(1, 0)
        img0 = display_rgbs[0][0]
        img1 = display_rgbs[1][0]
        show_patch_grid(img0, patch=384 / 4, line_px=0, dpi=200, stem="rgb0")
        show_patch_grid(img1, patch=384 / 4, line_px=0, dpi=200, stem="rgb1")

        # RGBs with patch grid
        show_patch_grid(img0, patch=384 / 4, line_px=6, dpi=200, stem="rgb0_patchgrid")
        show_patch_grid(img1, patch=384 / 4, line_px=6, dpi=200, stem="rgb1_patchgrid")

        for v in range(V):
            rgb_v = display_rgbs[v][0]
            native_xy = sfm_proj_native_disp[v][0]
            native_colors = sfm_proj_native_colors[v][0]
            all_xy = sfm_proj_all_disp[v][0]
            all_colors = sfm_proj_all_colors[v][0]
            _save_u8(
                _overlay_points_on_image(rgb_v, native_xy, native_colors, radius=3),
                f"sfm_proj_native_view{v}",
                dpi=200,
            )
            _save_u8(
                _overlay_points_on_image(rgb_v, all_xy, all_colors, radius=3),
                f"sfm_proj_all_view{v}",
                dpi=200,
            )

        # --- helpers for paper figures (no margins/titles) ---
        def _show_img(ax, img_u8):
            ax.imshow(img_u8)
            ax.set_axis_off()
            ax.set_position([0, 0, 1, 1])

        def _depth_to_vis(depth_hw, mask_hw=None, cmap="magma", q=(0.02, 0.98), lo=None, hi=None):
            d = depth_hw.astype(np.float32)
            if mask_hw is not None:
                d = np.where(mask_hw, d, np.nan)
            if lo is None:
                lo = np.nanquantile(d, q[0])
            if hi is None:
                hi = np.nanquantile(d, q[1])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = 0.0, 1.0
            dn = (np.clip(d, lo, hi) - lo) / (hi - lo + 1e-12)
            rgba = plt.get_cmap(cmap)(np.nan_to_num(dn, nan=0.0))
            rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
            # make invalid pixels black (or keep as-is if you prefer)
            if mask_hw is not None:
                rgb[~mask_hw] = 0
            return rgb

        def _draw_matches(ax, img0_u8, img1_u8, xy0, xy1):
            # img0/img1: HxWx3 uint8; xy*: (N,2) in (x,y) pixel coords
            H0, W0 = img0_u8.shape[:2]
            H1, W1 = img1_u8.shape[:2]
            H = max(H0, H1)
            canvas = np.zeros((H, W0 + W1, 3), dtype=np.uint8)
            canvas[:H0, :W0] = img0_u8
            canvas[:H1, W0:W0 + W1] = img1_u8

            ax.imshow(canvas)
            ax.set_axis_off()
            ax.set_position([0, 0, 1, 1])

            n = xy0.shape[0]
            cmap = plt.get_cmap("hsv")  # vivid rainbow
            for i in range(n):
                c = cmap(i / max(n - 1, 1))
                x0, y0 = float(xy0[i, 0]), float(xy0[i, 1])
                x1, y1 = float(xy1[i, 0]) + W0, float(xy1[i, 1])
                ax.plot([x0, x1], [y0, y1], "-", linewidth=1.25, color=c)
                ax.plot([x0], [y0], marker="+", markersize=7, markeredgewidth=1.5, color=c)
                ax.plot([x1], [y1], marker="+", markersize=7, markeredgewidth=1.5, color=c)

        def _maybe_get_matches(v1, v2, b=0, n=20, seed=0):
            # Prefer GT correspondences if available: (x,y) pixel coords
            if ("corres" in v1) and ("corres" in v2):
                c1 = v1["corres"]
                c2 = v2["corres"]
                if isinstance(c1, torch.Tensor):
                    c1 = c1.detach().cpu().numpy()
                if isinstance(c2, torch.Tensor):
                    c2 = c2.detach().cpu().numpy()

                # pick batch element FIRST (B,N,2) -> (N,2)
                if c1.ndim == 3:
                    c1 = c1[b]
                if c2.ndim == 3:
                    c2 = c2[b]

                if "valid_corres" in v1:
                    m = v1["valid_corres"]
                    if isinstance(m, torch.Tensor):
                        m = m.detach().cpu().numpy().astype(bool)
                    else:
                        m = m.astype(bool)
                    if m.ndim == 2:
                        m = m[b]
                else:
                    m = np.isfinite(c1).all(-1) & np.isfinite(c2).all(-1)

                c1 = c1[m]
                c2 = c2[m]
                if c1.shape[0] == 0:
                    return None

                rng = np.random.default_rng(seed)
                k = min(n, c1.shape[0])
                sel = rng.choice(c1.shape[0], size=k, replace=False)
                return c1[sel], c2[sel]

            return None

        # --- predicted depth + predicted matches (paper figs) ---
        def _pred_depth_from_pred(pred, fallback=None):
            # Prefer MASt3R keys
            if isinstance(pred, dict):
                if "pts3d" in pred:
                    pts = pred["pts3d"]
                elif "pts3d_in_other_view" in pred:
                    pts = pred["pts3d_in_other_view"]
                else:
                    pts = fallback
            else:
                pts = fallback
            if pts is None:
                return None
            if isinstance(pts, torch.Tensor):
                pts = pts.detach().cpu().numpy()
            # pts: (B,H,W,3) or (H,W,3)
            if pts.ndim == 4:
                pts = pts[0]
            return pts[..., 2]  # z as "depth-like"

        def _ensure_u8(img):
            if img.dtype == np.uint8:
                return img
            return (np.clip(img, 0, 1) * 255).astype(np.uint8)

        # 1) Predicted depth (z) for each view
        # NOTE: view2 "depth" here is z of pts3d expressed in cam1 coords if using pts3d_in_other_view.
        d0p = _pred_depth_from_pred(pred1)
        d1p = _pred_depth_from_pred(pred2)
        lo, hi = None, None
        if d0p is not None and d1p is not None:
            combined = np.concatenate([d0p.flatten(), d1p.flatten()])
            lo = np.nanquantile(combined, 0.02)
            hi = np.nanquantile(combined, 0.98)
        if d0p is not None:
            if portrait0:
                d0p = _swap_hw(d0p)
            m0p = np.isfinite(d0p)
            d0p_vis = _depth_to_vis(d0p, m0p, cmap="Spectral", lo=lo, hi=hi)
            fig = plt.figure(figsize=(d0p_vis.shape[1] / 200, d0p_vis.shape[0] / 200), dpi=200)
            ax = plt.axes([0, 0, 1, 1]);
            _show_img(ax, d0p_vis);
            _save_fig(fig, "pred_depth0", dpi=200)
        if d1p is not None:
            if portrait1:
                d1p = _swap_hw(d1p)
            m1p = np.isfinite(d1p)
            d1p_vis = _depth_to_vis(d1p, m1p, cmap="Spectral", lo=lo, hi=hi)
            fig = plt.figure(figsize=(d1p_vis.shape[1] / 200, d1p_vis.shape[0] / 200), dpi=200)
            ax = plt.axes([0, 0, 1, 1]);
            _show_img(ax, d1p_vis);
            _save_fig(fig, "pred_depth1", dpi=200)

        # 2) Predicted matches from descriptors (fast random-subset reciprocal NN)
        def _pred_matches_from_desc(pred1, pred2, b=0, n_draw=20, n_sub=6000, seed=0):
            if ("desc" not in pred1) or ("desc" not in pred2):
                return None
            d1 = pred1["desc"][b]  # (H,W,D)
            d2 = pred2["desc"][b]
            H1, W1, D = d1.shape
            H2, W2, D2 = d2.shape
            assert D == D2

            d1 = d1.reshape(-1, D)
            d2 = d2.reshape(-1, D)

            # avoid NaNs
            ok1 = torch.isfinite(d1).all(-1)
            ok2 = torch.isfinite(d2).all(-1)
            idx1_all = ok1.nonzero(as_tuple=False).squeeze(1)
            idx2_all = ok2.nonzero(as_tuple=False).squeeze(1)
            if idx1_all.numel() == 0 or idx2_all.numel() == 0:
                return None

            g = torch.Generator(device=d1.device)
            g.manual_seed(seed)

            k1 = min(int(n_sub), int(idx1_all.numel()))
            k2 = min(int(n_sub), int(idx2_all.numel()))
            idx1 = idx1_all[torch.randperm(idx1_all.numel(), generator=g, device=d1.device)[:k1]]
            idx2 = idx2_all[torch.randperm(idx2_all.numel(), generator=g, device=d2.device)[:k2]]

            sub1 = d1[idx1]  # (k1,D)
            sub2 = d2[idx2]  # (k2,D)

            # cosine sim if descs are unit-norm (they usually are); otherwise still works as dot sim
            sim = sub1 @ sub2.t()  # (k1,k2)
            nn12 = sim.argmax(dim=1)  # (k1,) indices into idx2
            nn21 = sim.argmax(dim=0)  # (k2,) indices into idx1

            # reciprocal: i -> j and j -> i
            ar = torch.arange(k1, device=sim.device)
            recip = (nn21[nn12] == ar)
            if recip.sum().item() == 0:
                return None

            i_sub = ar[recip]
            j_sub = nn12[recip]
            # pick a few
            k = min(int(n_draw), int(i_sub.numel()))
            pick = torch.randperm(i_sub.numel(), generator=g, device=sim.device)[:k]
            i_sub = i_sub[pick]
            j_sub = j_sub[pick]

            i_full = idx1[i_sub].detach().cpu().numpy()
            j_full = idx2[j_sub].detach().cpu().numpy()

            # convert flat -> (x,y)
            y1 = (i_full // W1).astype(np.float32)
            x1 = (i_full % W1).astype(np.float32)
            y2 = (j_full // W2).astype(np.float32)
            x2 = (j_full % W2).astype(np.float32)
            xy1 = np.stack([x1, y1], axis=1)
            xy2 = np.stack([x2, y2], axis=1)
            return xy1, xy2

        pm = None
        if os.getenv("GGPT_ENABLE_PRED_MATCHES_DESC_QUICKVIZ", "0") == "1":
            pm = _pred_matches_from_desc(pred1, pred2, b=0, n_draw=20, n_sub=6000, seed=0)
        if pm is not None:
            xy0, xy1 = pm
            if portrait0:
                xy0 = xy0[:, [1, 0]]
            if portrait1:
                xy1 = xy1[:, [1, 0]]
            fig = plt.figure(
                figsize=((img0.shape[1] + img1.shape[1]) / 200, max(img0.shape[0], img1.shape[0]) / 200),
                dpi=200
            )
            ax = plt.axes([0, 0, 1, 1])
            _draw_matches(ax, _ensure_u8(img0), _ensure_u8(img1), xy0, xy1)
            _save_fig(fig, "pred_matches_desc", dpi=200)

        # --- depthmaps (if present) ---
        if "depthmap" in view1 and "depthmap" in view2:
            d0 = view1["depthmap"][0].detach().cpu().numpy() * gt_norm_factor[0].item()
            d1 = view2["depthmap"][0].detach().cpu().numpy() * gt_norm_factor[0].item()
            if portrait0:
                d0 = _swap_hw(d0)
            if portrait1:
                d1 = _swap_hw(d1)
            # valid where depth > 0 and finite (adjust if your convention differs)
            m0 = np.isfinite(d0) & (d0 > 0)
            m1 = np.isfinite(d1) & (d1 > 0)
            d0_vis = _depth_to_vis(d0, m0, cmap="Spectral", lo=lo, hi=hi)
            d1_vis = _depth_to_vis(d1, m1, cmap="Spectral", lo=lo, hi=hi)

            fig = plt.figure(figsize=(d0_vis.shape[1] / 200, d0_vis.shape[0] / 200), dpi=200)
            ax = plt.axes([0, 0, 1, 1])
            _show_img(ax, d0_vis)
            _save_fig(fig, "gt_depth0", dpi=200)

            fig = plt.figure(figsize=(d1_vis.shape[1] / 200, d1_vis.shape[0] / 200), dpi=200)
            ax = plt.axes([0, 0, 1, 1])
            _show_img(ax, d1_vis)
            _save_fig(fig, "gt_depth1", dpi=200)

        # --- dense SfM maps (if present) ---
        if "dense_sfm_depth" in view1 and "dense_sfm_precision" in view1:
            dense_d0 = view1["dense_sfm_depth"][0].detach().cpu().numpy().astype(np.float32)
            dense_p0 = view1["dense_sfm_precision"][0].detach().cpu().numpy().astype(np.float32)
            if "dense_sfm_count" in view1:
                dense_c0 = view1["dense_sfm_count"][0].detach().cpu().numpy().astype(np.float32)
            else:
                dense_c0 = (dense_d0 > 0.0).astype(np.float32)
            if portrait0:
                dense_d0 = _swap_hw(dense_d0)
                dense_p0 = _swap_hw(dense_p0)
                dense_c0 = _swap_hw(dense_c0)
            dense_m0 = (
                np.isfinite(dense_d0)
                & np.isfinite(dense_p0)
                & np.isfinite(dense_c0)
                & (dense_d0 > 0.0)
                & (dense_p0 >= 0.0)
                & (dense_c0 >= 0.0)
            )
            if dense_m0.any():
                dense_d0_vis = _depth_to_vis(dense_d0, dense_m0, cmap="Spectral")
                dense_p0_vis = _depth_to_vis(np.log1p(np.clip(dense_p0, 0.0, None)), dense_m0, cmap="turbo")
                dense_c0_vis = _depth_to_vis(np.log1p(np.clip(dense_c0, 0.0, None)), dense_m0, cmap="viridis")
                _save_u8(dense_d0_vis, "dense_sfm_depth0", dpi=200)
                _save_u8(dense_p0_vis, "dense_sfm_precision0", dpi=200)
                _save_u8(dense_c0_vis, "dense_sfm_count0", dpi=200)

        if "dense_sfm_depth" in view2 and "dense_sfm_precision" in view2:
            dense_d1 = view2["dense_sfm_depth"][0].detach().cpu().numpy().astype(np.float32)
            dense_p1 = view2["dense_sfm_precision"][0].detach().cpu().numpy().astype(np.float32)
            if "dense_sfm_count" in view2:
                dense_c1 = view2["dense_sfm_count"][0].detach().cpu().numpy().astype(np.float32)
            else:
                dense_c1 = (dense_d1 > 0.0).astype(np.float32)
            if portrait1:
                dense_d1 = _swap_hw(dense_d1)
                dense_p1 = _swap_hw(dense_p1)
                dense_c1 = _swap_hw(dense_c1)
            dense_m1 = (
                np.isfinite(dense_d1)
                & np.isfinite(dense_p1)
                & np.isfinite(dense_c1)
                & (dense_d1 > 0.0)
                & (dense_p1 >= 0.0)
                & (dense_c1 >= 0.0)
            )
            if dense_m1.any():
                dense_d1_vis = _depth_to_vis(dense_d1, dense_m1, cmap="Spectral")
                dense_p1_vis = _depth_to_vis(np.log1p(np.clip(dense_p1, 0.0, None)), dense_m1, cmap="turbo")
                dense_c1_vis = _depth_to_vis(np.log1p(np.clip(dense_c1, 0.0, None)), dense_m1, cmap="viridis")
                _save_u8(dense_d1_vis, "dense_sfm_depth1", dpi=200)
                _save_u8(dense_p1_vis, "dense_sfm_precision1", dpi=200)
                _save_u8(dense_c1_vis, "dense_sfm_count1", dpi=200)

        # --- match viz (20 lines) ---
        m = _maybe_get_matches(view1, view2, b=0, n=5, seed=0)
        if m is not None:
            if portrait0:
                m = (m[0][:, [1, 0]], m[1])
            if portrait1:
                m = (m[0], m[1][:, [1, 0]])
        if m is not None:
            xy0, xy1 = m  # (N,2) (x,y)
            fig = plt.figure(figsize=((img0.shape[1] + img1.shape[1]) / 200, max(img0.shape[0], img1.shape[0]) / 200),
                             dpi=200)
            ax = plt.axes([0, 0, 1, 1])
            _draw_matches(ax, img0, img1, xy0, xy1)
            _save_fig(fig, "gt_matches_5", dpi=200)

        m = _maybe_get_matches(view1, view2, b=0, n=20, seed=0)
        if m is not None:
            if portrait0:
                m = (m[0][:, [1, 0]], m[1])
            if portrait1:
                m = (m[0], m[1][:, [1, 0]])
        if m is not None:
            xy0, xy1 = m  # (N,2) (x,y)
            fig = plt.figure(figsize=((img0.shape[1] + img1.shape[1]) / 200, max(img0.shape[0], img1.shape[0]) / 200),
                             dpi=200)
            ax = plt.axes([0, 0, 1, 1])
            _draw_matches(ax, img0, img1, xy0, xy1)
            _save_fig(fig, "gt_matches_20", dpi=200)

        m = _maybe_get_matches(view1, view2, b=0, n=100, seed=0)
        if m is not None:
            if portrait0:
                m = (m[0][:, [1, 0]], m[1])
            if portrait1:
                m = (m[0], m[1][:, [1, 0]])
        if m is not None:
            xy0, xy1 = m  # (N,2) (x,y)
            fig = plt.figure(figsize=((img0.shape[1] + img1.shape[1]) / 200, max(img0.shape[0], img1.shape[0]) / 200),
                             dpi=200)
            ax = plt.axes([0, 0, 1, 1])
            _draw_matches(ax, img0, img1, xy0, xy1)
            _save_fig(fig, "gt_matches_100", dpi=200)

        # --- PCA-colored descriptor visualization (24D -> RGB) ---
        def _desc_pca_to_rgb_pair(pred1, pred2, b=0, m0_hw=None, m1_hw=None, swap0=False, swap1=False, seed=0):
            """
            pred1/pred2: dicts containing 'desc' of shape (B,H,W,D)
            m0_hw/m1_hw: optional numpy/torch bool masks (H,W) selecting pixels used BOTH for fitting and for display.
                         If None: uses finite() mask only.
            Returns: (rgb0_u8, rgb1_u8) HxWx3 uint8, plus (pca, zmin, zmax) if you want to reuse.
            """
            if "desc" not in pred1 or "desc" not in pred2:
                return None
            d0 = pred1["desc"][b]  # (H,W,D)
            d1 = pred2["desc"][b]
            assert d0.ndim == 3 and d1.ndim == 3
            H0, W0, D = d0.shape
            H1, W1, D1 = d1.shape
            assert D == D1, (D, D1)

            # Base validity: finite desc
            v0 = torch.isfinite(d0).all(dim=-1)
            v1 = torch.isfinite(d1).all(dim=-1)

            # Optional extra masks
            def _to_torch_mask(m, H, W, device):
                if m is None:
                    return None
                if isinstance(m, np.ndarray):
                    mt = torch.from_numpy(m)
                else:
                    mt = m
                assert mt.shape == (H, W), (mt.shape, (H, W))
                return mt.to(device=device).bool()

            m0 = _to_torch_mask(m0_hw, H0, W0, v0.device)
            m1 = _to_torch_mask(m1_hw, H1, W1, v1.device)

            if m0 is not None:
                v0 = v0 & m0
            if m1 is not None:
                v1 = v1 & m1

            f0 = d0[v0]  # (N0,D)
            f1 = d1[v1]  # (N1,D)
            if f0.numel() == 0 or f1.numel() == 0:
                return None

            X = torch.cat([f0, f1], dim=0).float().detach().cpu().numpy()

            from sklearn.decomposition import PCA
            pca = PCA(n_components=3, svd_solver="full", random_state=seed)
            pca.fit(X)

            Z = pca.transform(X)
            print(X.shape)
            zmin = Z.min(axis=0)
            zmax = Z.max(axis=0)
            denom = np.maximum(zmax - zmin, 1e-12)

            def _apply(feat_hw_d: torch.Tensor, valid_hw: torch.Tensor) -> np.ndarray:
                feat = feat_hw_d.reshape(-1, D)
                ok = valid_hw.reshape(-1)
                out = np.zeros((feat.shape[0], 3), dtype=np.float32)

                if ok.any():
                    Zp = pca.transform(feat[ok].float().detach().cpu().numpy())
                    Zp = np.clip(Zp, zmin[None, :], zmax[None, :])
                    Zp = (Zp - zmin[None, :]) / denom[None, :]
                    out[ok.detach().cpu().numpy()] = Zp

                out = (out.reshape(feat_hw_d.shape[0], feat_hw_d.shape[1], 3) * 255.0).astype(np.uint8)
                return out

            def _apply_all(feat_hw_d: torch.Tensor) -> np.ndarray:
                feat = feat_hw_d.reshape(-1, D)
                out = np.zeros((feat.shape[0], 3), dtype=np.float32)
                Zp = pca.transform(feat.float().detach().cpu().numpy())
                Zp = np.clip(Zp, zmin[None, :], zmax[None, :])
                Zp = (Zp - zmin[None, :]) / denom[None, :]
                out = Zp
                out = (out.reshape(feat_hw_d.shape[0], feat_hw_d.shape[1], 3) * 255.0).astype(np.uint8)
                return out

            rgb0 = _apply(d0, v0)
            rgb1 = _apply(d1, v1)

            rgb0_all = _apply_all(d0)
            rgb1_all = _apply_all(d1)

            if swap0:
                rgb0 = _swap_hw(rgb0)
                rgb0_all = _swap_hw(rgb0_all)
            if swap1:
                rgb1 = _swap_hw(rgb1)
                rgb1_all = _swap_hw(rgb1_all)

            return rgb0, rgb1, rgb0_all, rgb1_all, (pca, zmin, zmax)

        def _show_u8(img_u8, stem, dpi=200):
            _save_u8(img_u8, stem, dpi=dpi)

        # 1) PCA coloring WITHOUT any GT mask (finite-only)
        desc_rgb_all = _desc_pca_to_rgb_pair(
            pred1, pred2, b=0, m0_hw=None, m1_hw=None, swap0=portrait0, swap1=portrait1, seed=0
        )
        if desc_rgb_all is not None:
            desc0_all_u8, desc1_all_u8, _, _, _ = desc_rgb_all
            _show_u8(desc0_all_u8, "desc_pca0_all", dpi=200)
            _show_u8(desc1_all_u8, "desc_pca1_all", dpi=200)

        # 2) PCA coloring WITH GT-valid mask (use mask1/mask2 from get_all_pts3d)
        # mask1/mask2 are torch bool of shape (B,H,W) in the *current* view tensor layout.
        m0_gt = mask1[0].detach().cpu().numpy()
        m1_gt = mask2[0].detach().cpu().numpy()

        desc_rgb_gt = _desc_pca_to_rgb_pair(
            pred1, pred2, b=0, m0_hw=m0_gt, m1_hw=m1_gt, swap0=portrait0, swap1=portrait1, seed=0
        )
        if desc_rgb_gt is not None:
            desc0_gt_u8, desc1_gt_u8, desc0_gt_u8_all, desc1_gt_u8_all, _ = desc_rgb_gt
            _show_u8(desc0_gt_u8, "desc_pca0_gt", dpi=200)
            _show_u8(desc1_gt_u8, "desc_pca1_gt", dpi=200)
            _show_u8(desc0_gt_u8_all, "desc_pca0_gt_all", dpi=200)
            _show_u8(desc1_gt_u8_all, "desc_pca1_gt_all", dpi=200)

        # --- confidence visualizations (pts conf + desc conf) ---
        def _to_hw_np(x):
            if x is None:
                return None
            if isinstance(x, torch.Tensor):
                x = x.detach().cpu().numpy()
            if x.ndim == 3:  # (B,H,W)
                x = x[0]
            return x

        def _conf_to_vis(conf_hw, mask_hw=None, cmap="turbo", q=(0.02, 0.98), lo=None, hi=None):
            c = conf_hw.astype(np.float32)
            if mask_hw is not None:
                c = np.where(mask_hw, c, np.nan)
            if lo is None:
                lo = np.nanquantile(c, q[0])
            if hi is None:
                hi = np.nanquantile(c, q[1])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = 0.0, 1.0
            cn = (np.clip(c, lo, hi) - lo) / (hi - lo + 1e-12)
            rgb = (plt.get_cmap(cmap)(np.nan_to_num(cn, nan=0.0))[..., :3] * 255.0).astype(np.uint8)
            if mask_hw is not None:
                rgb[~mask_hw] = 0
            return rgb

        # pt confidence
        conf0 = _to_hw_np(pred1.get("conf", None)) if isinstance(pred1, dict) else None
        conf1 = _to_hw_np(pred2.get("conf", None)) if isinstance(pred2, dict) else None

        # desc confidence (if present)
        dconf0 = _to_hw_np(pred1.get("desc_conf", None)) if isinstance(pred1, dict) else None
        dconf1 = _to_hw_np(pred2.get("desc_conf", None)) if isinstance(pred2, dict) else None

        # masks for viz (use gt validity if available; otherwise none)
        m0 = mask1[0].detach().cpu().numpy() if "mask1" in locals() else None
        m1 = mask2[0].detach().cpu().numpy() if "mask2" in locals() else None

        conf01 = np.stack([conf0, conf1])
        lo = np.nanquantile(conf01, 0.02)
        hi = np.nanquantile(conf01, 0.98)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = 0.0, 1.0

        dlo, dhi = 0.0, 1.0
        if dconf0 is not None and dconf1 is not None:
            dconf01 = np.stack([dconf0, dconf1])
            dlo = np.nanquantile(dconf01, 0.02)
            dhi = np.nanquantile(dconf01, 0.98)
            if not np.isfinite(dlo) or not np.isfinite(dhi) or dhi <= dlo:
                dlo, dhi = 0.0, 1.0

        if conf0 is not None:
            if portrait0:
                conf0 = conf0.T
                m0 = m0.T if m0 is not None else None
            # _show_u8(_conf_to_vis(conf0, cmap="turbo"), dpi=200)
            _show_u8(_conf_to_vis(conf0, lo=lo, hi=hi, cmap="turbo"), "conf0", dpi=200)
            # _show_u8(_conf_to_vis(conf0, lo=lo, hi=hi, mask_hw=m0, cmap="turbo"), dpi=200)

        if conf1 is not None:
            if portrait1:
                conf1 = conf1.T
                m1 = m1.T if m1 is not None else None
            # _show_u8(_conf_to_vis(conf1, cmap="turbo"), dpi=200)
            _show_u8(_conf_to_vis(conf1, lo=lo, hi=hi, cmap="turbo"), "conf1", dpi=200)
            # _show_u8(_conf_to_vis(conf1, lo=lo, hi=hi, mask_hw=m1, cmap="turbo"), dpi=200)

        if dconf0 is not None:
            m0d = m0  # reuse same mask
            if portrait0:
                dconf0 = dconf0.T
            # _show_u8(_conf_to_vis(dconf0, cmap="turbo"), dpi=200)
            _show_u8(_conf_to_vis(dconf0, lo=dlo, hi=dhi, cmap="turbo"), "desc_conf0", dpi=200)
            # _show_u8(_conf_to_vis(dconf0, lo=dlo, hi=dhi, mask_hw=m0d, cmap="turbo"), dpi=200)

        if dconf1 is not None:
            m1d = m1
            if portrait1:
                dconf1 = dconf1.T
            # _show_u8(_conf_to_vis(dconf1, cmap="turbo"), dpi=200)
            _show_u8(_conf_to_vis(dconf1, lo=dlo, hi=dhi, cmap="turbo"), "desc_conf1", dpi=200)
            # _show_u8(_conf_to_vis(dconf1, lo=dlo, hi=dhi, mask_hw=m1d, cmap="turbo"), dpi=200)

        self_pts0_t = _self_points_for_logged_view(0, 0)
        self_pts1_t = _self_points_for_logged_view(1, 0)
        if self_pts0_t is not None and self_pts1_t is not None:
            self_pts0 = self_pts0_t.detach().cpu().numpy().astype(np.float32)
            self_pts1 = self_pts1_t.detach().cpu().numpy().astype(np.float32)
            support0 = None
            support1 = None
            valid0 = view1["valid_mask"][0].detach().cpu().numpy().astype(bool)
            valid1 = view2["valid_mask"][0].detach().cpu().numpy().astype(bool)
            if "dense_sfm_count" in view1:
                support0 = view1["dense_sfm_count"][0].detach().cpu().numpy().astype(np.float32) > 0.0
            elif "dense_sfm_depth" in view1:
                support0 = view1["dense_sfm_depth"][0].detach().cpu().numpy().astype(np.float32) > 0.0
            if "dense_sfm_count" in view2:
                support1 = view2["dense_sfm_count"][0].detach().cpu().numpy().astype(np.float32) > 0.0
            elif "dense_sfm_depth" in view2:
                support1 = view2["dense_sfm_depth"][0].detach().cpu().numpy().astype(np.float32) > 0.0
            if portrait0:
                self_pts0 = _swap_hw(self_pts0)
                valid0 = _swap_hw(valid0)
                if support0 is not None:
                    support0 = _swap_hw(support0)
            if portrait1:
                self_pts1 = _swap_hw(self_pts1)
                valid1 = _swap_hw(valid1)
                if support1 is not None:
                    support1 = _swap_hw(support1)
            intr_viz0_gt = build_intrinsics_consistency_visuals(
                points_cam=self_pts0,
                intrinsics=display_intrs[0][0],
                rgb_u8=img0,
                support_mask=support0,
                valid_mask=valid0,
                vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
            )
            intr_viz1_gt = build_intrinsics_consistency_visuals(
                points_cam=self_pts1,
                intrinsics=display_intrs[1][0],
                rgb_u8=img1,
                support_mask=support1,
                valid_mask=valid1,
                vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
            )
            intr0_estfxy = estimate_intrinsics_from_camera_pointmap(self_pts0, display_intrs[0][0], valid_mask=valid0)
            intr1_estfxy = estimate_intrinsics_from_camera_pointmap(self_pts1, display_intrs[1][0], valid_mask=valid1)
            intr_viz0_estfxy = build_intrinsics_consistency_visuals(
                points_cam=self_pts0,
                intrinsics=intr0_estfxy,
                rgb_u8=img0,
                support_mask=support0,
                valid_mask=valid0,
                vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
            )
            intr_viz1_estfxy = build_intrinsics_consistency_visuals(
                points_cam=self_pts1,
                intrinsics=intr1_estfxy,
                rgb_u8=img1,
                support_mask=support1,
                valid_mask=valid1,
                vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
            )
            intr_viz0_sets = [
                ("intrinsics_gt", intr_viz0_gt),
                ("intrinsics_estfxy", intr_viz0_estfxy),
            ]
            intr_viz1_sets = [
                ("intrinsics_gt", intr_viz1_gt),
                ("intrinsics_estfxy", intr_viz1_estfxy),
            ]
            intr0_sfm = _display_oriented_intrinsics_from_view(
                view1,
                intrinsics_key="sfm_camera_intrinsics",
                valid_key="sfm_camera_intrinsics_valid",
                b_idx=0,
            )
            intr1_sfm = _display_oriented_intrinsics_from_view(
                view2,
                intrinsics_key="sfm_camera_intrinsics",
                valid_key="sfm_camera_intrinsics_valid",
                b_idx=0,
            )
            if intr0_sfm is not None:
                intr_viz0_sets.append((
                    "intrinsics_sfm",
                    build_intrinsics_consistency_visuals(
                        points_cam=self_pts0,
                        intrinsics=intr0_sfm,
                        rgb_u8=img0,
                        support_mask=support0,
                        valid_mask=valid0,
                        vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
                    ),
                ))
            if intr1_sfm is not None:
                intr_viz1_sets.append((
                    "intrinsics_sfm",
                    build_intrinsics_consistency_visuals(
                        points_cam=self_pts1,
                        intrinsics=intr1_sfm,
                        rgb_u8=img1,
                        support_mask=support1,
                        valid_mask=valid1,
                        vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
                    ),
                ))
            for prefix_name, intr_viz in intr_viz0_sets:
                for key, value in intr_viz.items():
                    if "_overlay" in key and isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[-1] == 3:
                        _show_u8(value, f"{prefix_name}_{key}0", dpi=200)
            for prefix_name, intr_viz in intr_viz1_sets:
                for key, value in intr_viz.items():
                    if "_overlay" in key and isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[-1] == 3:
                        _show_u8(value, f"{prefix_name}_{key}1", dpi=200)

            def _cross_view_viz(cross_pts_src, *, target_from_source, target_intr, target_rgb, target_support, target_valid):
                pts_target = geotrf(torch.from_numpy(target_from_source), torch.from_numpy(cross_pts_src)).detach().cpu().numpy().astype(np.float32)
                return build_intrinsics_consistency_visuals(
                    points_cam=pts_target,
                    intrinsics=target_intr,
                    rgb_u8=target_rgb,
                    support_mask=target_support,
                    valid_mask=target_valid,
                    vote_offset_min_px=float(os.environ.get("GGPT_INTRINSICS_VOTE_OFFSET_MIN_PX", "4.0")),
                )

            cross_pts21 = pred2["pts3d_in_other_view"][0].detach().cpu().numpy().astype(np.float32)
            cross_pts12 = pred2["pts3d_in_other_view"][1].detach().cpu().numpy().astype(np.float32)
            cross_conf21 = pred2["conf"][0].detach().cpu().numpy().astype(np.float32)
            cross_conf12 = pred2["conf"][1].detach().cpu().numpy().astype(np.float32)
            self_conf0 = pred1["conf"][0].detach().cpu().numpy().astype(np.float32)
            self_conf1 = pred1["conf"][1].detach().cpu().numpy().astype(np.float32)
            if portrait0:
                cross_pts12 = _swap_hw(cross_pts12)
                cross_conf12 = cross_conf12.T
                self_conf0 = self_conf0.T
            if portrait1:
                cross_pts21 = _swap_hw(cross_pts21)
                cross_conf21 = cross_conf21.T
                self_conf1 = self_conf1.T

            gt_self0 = pointmap_world_to_camera(
                view1["pts3d"][0].detach().cpu(),
                torch.linalg.inv(view1["camera_pose"][0].detach().cpu()),
            ).detach().cpu().numpy().astype(np.float32)
            gt_self1 = pointmap_world_to_camera(
                view2["pts3d"][0].detach().cpu(),
                torch.linalg.inv(view2["camera_pose"][0].detach().cpu()),
            ).detach().cpu().numpy().astype(np.float32)
            if portrait0:
                gt_self0 = _swap_hw(gt_self0)
            if portrait1:
                gt_self1 = _swap_hw(gt_self1)

            scale_v1 = estimate_camera_pointmap_scale_from_reference(self_pts0, gt_self0, valid_mask=valid0)
            scale_v2 = estimate_camera_pointmap_scale_from_reference(self_pts1, gt_self1, valid_mask=valid1)

            gt_c2w0 = view1["camera_pose"][0].detach().cpu().numpy().astype(np.float32)
            gt_c2w1 = view2["camera_pose"][0].detach().cpu().numpy().astype(np.float32)
            # TODO(future): the GT/SfM pose audit below is still heuristic/untrusted.
            # Keep treating the self-pose audit as the primary reference until the remaining
            # convention/scale issues in these GT/SfM image overlays are resolved.
            gt_v2_from_v1 = scaled_similarity_transform(
                np.linalg.inv(gt_c2w1) @ gt_c2w0,
                source_scale=scale_v1,
                target_scale=scale_v2,
            ).detach().cpu().numpy().astype(np.float32)
            gt_v1_from_v2 = scaled_similarity_transform(
                np.linalg.inv(gt_c2w0) @ gt_c2w1,
                source_scale=scale_v2,
                target_scale=scale_v1,
            ).detach().cpu().numpy().astype(np.float32)

            sfm_pose0 = view1.get("sfm_camera_pose")
            sfm_pose1 = view2.get("sfm_camera_pose")
            sfm_pose0_valid = bool(torch.as_tensor(view1.get("sfm_camera_pose_valid", torch.tensor([False]))).reshape(-1)[0].item()) if sfm_pose0 is not None else False
            sfm_pose1_valid = bool(torch.as_tensor(view2.get("sfm_camera_pose_valid", torch.tensor([False]))).reshape(-1)[0].item()) if sfm_pose1 is not None else False
            sfm_v2_from_v1 = None
            sfm_v1_from_v2 = None
            if sfm_pose0_valid and sfm_pose1_valid:
                sfm_c2w0 = torch.as_tensor(sfm_pose0)[0].detach().cpu().numpy().astype(np.float32)
                sfm_c2w1 = torch.as_tensor(sfm_pose1)[0].detach().cpu().numpy().astype(np.float32)
                sfm_v2_from_v1 = scaled_similarity_transform(
                    np.linalg.inv(sfm_c2w1) @ sfm_c2w0,
                    source_scale=scale_v1,
                    target_scale=scale_v2,
                ).detach().cpu().numpy().astype(np.float32)
                sfm_v1_from_v2 = scaled_similarity_transform(
                    np.linalg.inv(sfm_c2w0) @ sfm_c2w1,
                    source_scale=scale_v2,
                    target_scale=scale_v1,
                ).detach().cpu().numpy().astype(np.float32)

            self_v2_from_v1_t = estimate_self_pose_from_pair(cross_pts21, self_pts1, cross_conf21, self_conf1)
            self_v1_from_v2_t = estimate_self_pose_from_pair(cross_pts12, self_pts0, cross_conf12, self_conf0)
            self_v2_from_v1 = None if self_v2_from_v1_t is None else self_v2_from_v1_t.detach().cpu().numpy().astype(np.float32)
            self_v1_from_v2 = None if self_v1_from_v2_t is None else self_v1_from_v2_t.detach().cpu().numpy().astype(np.float32)

            audit_fig, audit_axes = plt.subplots(4, 4, figsize=(15, 12))
            for ax in audit_axes.reshape(-1):
                ax.axis("off")

            def _audit_show(ax, img_u8, title):
                ax.imshow(img_u8)
                ax.set_title(title, fontsize=8)
                ax.axis("off")

            def _stat_median(viz_dict):
                return float(viz_dict["stats"]["all/reproj_px/median"])

            def _overlay(viz_dict, clip_px):
                key = f"reproj_overlay_{int(clip_px)}px" if float(clip_px).is_integer() else f"reproj_overlay_{clip_px:g}px"
                return viz_dict[key]

            _audit_show(audit_axes[0, 0], img0, "view1 RGB")
            _audit_show(audit_axes[0, 1], _overlay(intr_viz0_gt, 1), f"X11 -> view1 | GT K\nmed {_stat_median(intr_viz0_gt):.2f}px")
            _audit_show(audit_axes[0, 2], _overlay(intr_viz0_estfxy, 1), f"X11 -> view1 | self K\nmed {_stat_median(intr_viz0_estfxy):.2f}px")
            if intr0_sfm is not None:
                _audit_show(audit_axes[0, 3], _overlay(intr_viz0_sets[-1][1], 1), f"X11 -> view1 | SfM K\nmed {_stat_median(intr_viz0_sets[-1][1]):.2f}px")
            else:
                audit_axes[0, 3].text(0.02, 0.98, "X11 -> view1 | SfM K\nmissing", va="top", ha="left", fontsize=9, family="monospace")

            _audit_show(audit_axes[1, 0], img1, "view2 RGB")
            _audit_show(audit_axes[1, 1], _overlay(intr_viz1_gt, 1), f"X22 -> view2 | GT K\nmed {_stat_median(intr_viz1_gt):.2f}px")
            _audit_show(audit_axes[1, 2], _overlay(intr_viz1_estfxy, 1), f"X22 -> view2 | self K\nmed {_stat_median(intr_viz1_estfxy):.2f}px")
            if intr1_sfm is not None:
                _audit_show(audit_axes[1, 3], _overlay(intr_viz1_sets[-1][1], 1), f"X22 -> view2 | SfM K\nmed {_stat_median(intr_viz1_sets[-1][1]):.2f}px")
            else:
                audit_axes[1, 3].text(0.02, 0.98, "X22 -> view2 | SfM K\nmissing", va="top", ha="left", fontsize=9, family="monospace")

            x21_gt = _cross_view_viz(cross_pts21, target_from_source=gt_v2_from_v1, target_intr=intr1_estfxy, target_rgb=img1, target_support=support1, target_valid=valid1)
            _audit_show(audit_axes[2, 0], img1, "target for X21: view2")
            _audit_show(audit_axes[2, 1], _overlay(x21_gt, 5), f"X21 -> view2 | GT pose + self K\nmed {_stat_median(x21_gt):.2f}px")
            if sfm_v2_from_v1 is not None and intr1_sfm is not None:
                x21_sfm = _cross_view_viz(cross_pts21, target_from_source=sfm_v2_from_v1, target_intr=intr1_sfm, target_rgb=img1, target_support=support1, target_valid=valid1)
                _audit_show(audit_axes[2, 2], _overlay(x21_sfm, 5), f"X21 -> view2 | SfM pose + SfM K\nmed {_stat_median(x21_sfm):.2f}px")
            else:
                audit_axes[2, 2].text(0.02, 0.98, "X21 -> view2 | SfM pose + SfM K\nmissing", va="top", ha="left", fontsize=9, family="monospace")
            if self_v2_from_v1 is not None:
                x21_self = _cross_view_viz(cross_pts21, target_from_source=self_v2_from_v1, target_intr=intr1_estfxy, target_rgb=img1, target_support=support1, target_valid=valid1)
                _audit_show(audit_axes[2, 3], _overlay(x21_self, 5), f"X21 -> view2 | self pose + self K\nmed {_stat_median(x21_self):.2f}px")
            else:
                audit_axes[2, 3].text(0.02, 0.98, "X21 -> view2 | self pose + self K\nmissing", va="top", ha="left", fontsize=9, family="monospace")

            x12_gt = _cross_view_viz(cross_pts12, target_from_source=gt_v1_from_v2, target_intr=intr0_estfxy, target_rgb=img0, target_support=support0, target_valid=valid0)
            _audit_show(audit_axes[3, 0], img0, "target for X12: view1")
            _audit_show(audit_axes[3, 1], _overlay(x12_gt, 5), f"X12 -> view1 | GT pose + self K\nmed {_stat_median(x12_gt):.2f}px")
            if sfm_v1_from_v2 is not None and intr0_sfm is not None:
                x12_sfm = _cross_view_viz(cross_pts12, target_from_source=sfm_v1_from_v2, target_intr=intr0_sfm, target_rgb=img0, target_support=support0, target_valid=valid0)
                _audit_show(audit_axes[3, 2], _overlay(x12_sfm, 5), f"X12 -> view1 | SfM pose + SfM K\nmed {_stat_median(x12_sfm):.2f}px")
            else:
                audit_axes[3, 2].text(0.02, 0.98, "X12 -> view1 | SfM pose + SfM K\nmissing", va="top", ha="left", fontsize=9, family="monospace")
            if self_v1_from_v2 is not None:
                x12_self = _cross_view_viz(cross_pts12, target_from_source=self_v1_from_v2, target_intr=intr0_estfxy, target_rgb=img0, target_support=support0, target_valid=valid0)
                _audit_show(audit_axes[3, 3], _overlay(x12_self, 5), f"X12 -> view1 | self pose + self K\nmed {_stat_median(x12_self):.2f}px")
            else:
                audit_axes[3, 3].text(0.02, 0.98, "X12 -> view1 | self pose + self K\nmissing", va="top", ha="left", fontsize=9, family="monospace")

            x12_pose_transforms = {
                "pose_gt": gt_v1_from_v2,
            }
            x21_pose_transforms = {
                "pose_gt": gt_v2_from_v1,
            }
            if sfm_v1_from_v2 is not None:
                x12_pose_transforms["pose_sfm"] = sfm_v1_from_v2
            if sfm_v2_from_v1 is not None:
                x21_pose_transforms["pose_sfm"] = sfm_v2_from_v1
            if self_v1_from_v2 is not None:
                x12_pose_transforms["pose_self"] = self_v1_from_v2
            if self_v2_from_v1 is not None:
                x21_pose_transforms["pose_self"] = self_v2_from_v1

            x12_intrinsics = {
                "intrinsics_gt": display_intrs[0][0],
                "intrinsics_estfxy": intr0_estfxy,
            }
            x21_intrinsics = {
                "intrinsics_gt": display_intrs[1][0],
                "intrinsics_estfxy": intr1_estfxy,
            }
            if intr0_sfm is not None:
                x12_intrinsics["intrinsics_sfm"] = intr0_sfm
            if intr1_sfm is not None:
                x21_intrinsics["intrinsics_sfm"] = intr1_sfm

            for intr_name, intr_target in x12_intrinsics.items():
                for pose_name, target_from_source in x12_pose_transforms.items():
                    viz = _cross_view_viz(
                        cross_pts12,
                        target_from_source=target_from_source,
                        target_intr=intr_target,
                        target_rgb=img0,
                        target_support=support0,
                        target_valid=valid0,
                    )
                    rr.log(
                        f"idx-0/image/view-0/{intr_name}/reproj_overlay_20px__x12_{pose_name}",
                        rr.Image(_overlay(viz, 20)),
                    )
            for intr_name, intr_target in x21_intrinsics.items():
                for pose_name, target_from_source in x21_pose_transforms.items():
                    viz = _cross_view_viz(
                        cross_pts21,
                        target_from_source=target_from_source,
                        target_intr=intr_target,
                        target_rgb=img1,
                        target_support=support1,
                        target_valid=valid1,
                    )
                    rr.log(
                        f"idx-0/image/view-1/{intr_name}/reproj_overlay_20px__x21_{pose_name}",
                        rr.Image(_overlay(viz, 20)),
                    )

            audit_fig.suptitle("H11 intrinsics / pose audit", fontsize=11)
            audit_fig.tight_layout()
            _save_fig(audit_fig, "h11_intrinsics_pose_audit", dpi=180)

        _write_quick_index()

    if not stream_to_rerun:
        os.makedirs(os.path.dirname(rerun_save_path), exist_ok=True)
        rr.save(rerun_save_path)
        print(f'>> saved rerun to {rerun_save_path}')


@torch.no_grad()
def inference(pairs, model, device, batch_size=8, verbose=True):
    if verbose:
        print(f'>> Inference with model on {len(pairs)} image pairs')
    result = []

    # first, check if all images have the same size
    multiple_shapes = not (check_if_same_size(pairs))
    if multiple_shapes:  # force bs=1
        batch_size = 1

    for i in tqdm.trange(0, len(pairs), batch_size, disable=not verbose):
        res = loss_of_one_batch(
            collate_with_cat(pairs[i:i + batch_size]),
            model,
            None,
            device,
            iteration_idx=i,
        )
        result.append(to_cpu(res))

    result = collate_with_cat(result, lists=multiple_shapes)

    return result


def check_if_same_size(pairs):
    shapes1 = [img1['img'].shape[-2:] for img1, img2 in pairs]
    shapes2 = [img2['img'].shape[-2:] for img1, img2 in pairs]
    return all(shapes1[0] == s for s in shapes1) and all(shapes2[0] == s for s in shapes2)


def find_opt_scaling(gt_pts1, gt_pts2, pr_pts1, pr_pts2=None, fit_mode='weiszfeld_stop_grad', valid1=None, valid2=None):
    assert gt_pts1.ndim == pr_pts1.ndim == 4
    assert gt_pts1.shape == pr_pts1.shape
    if gt_pts2 is not None:
        assert gt_pts2.ndim == pr_pts2.ndim == 4
        assert gt_pts2.shape == pr_pts2.shape

    # concat the pointcloud
    nan_gt_pts1 = invalid_to_nans(gt_pts1, valid1).flatten(1, 2)
    nan_gt_pts2 = invalid_to_nans(gt_pts2, valid2).flatten(1, 2) if gt_pts2 is not None else None

    pr_pts1 = invalid_to_nans(pr_pts1, valid1).flatten(1, 2)
    pr_pts2 = invalid_to_nans(pr_pts2, valid2).flatten(1, 2) if pr_pts2 is not None else None

    all_gt = torch.cat((nan_gt_pts1, nan_gt_pts2), dim=1) if gt_pts2 is not None else nan_gt_pts1
    all_pr = torch.cat((pr_pts1, pr_pts2), dim=1) if pr_pts2 is not None else pr_pts1

    dot_gt_pr = (all_pr * all_gt).sum(dim=-1)
    dot_gt_gt = all_gt.square().sum(dim=-1)

    if fit_mode.startswith('avg'):
        # scaling = (all_pr / all_gt).view(B, -1).mean(dim=1)
        scaling = dot_gt_pr.nanmean(dim=1) / dot_gt_gt.nanmean(dim=1)
    elif fit_mode.startswith('median'):
        scaling = (dot_gt_pr / dot_gt_gt).nanmedian(dim=1).values
    elif fit_mode.startswith('weiszfeld'):
        # init scaling with l2 closed form
        scaling = dot_gt_pr.nanmean(dim=1) / dot_gt_gt.nanmean(dim=1)
        # iterative re-weighted least-squares
        for iter in range(10):
            # re-weighting by inverse of distance
            dis = (all_pr - scaling.view(-1, 1, 1) * all_gt).norm(dim=-1)
            # print(dis.nanmean(-1))
            w = dis.clip_(min=1e-8).reciprocal()
            # update the scaling with the new weights
            scaling = (w * dot_gt_pr).nanmean(dim=1) / (w * dot_gt_gt).nanmean(dim=1)
    else:
        raise ValueError(f'bad {fit_mode=}')

    if fit_mode.endswith('stop_grad'):
        scaling = scaling.detach()

    scaling = scaling.clip(min=1e-3)
    # assert scaling.isfinite().all(), bb()
    return scaling
