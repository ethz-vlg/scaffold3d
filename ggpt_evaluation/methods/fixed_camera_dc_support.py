from __future__ import annotations

import hashlib
from typing import Any, Dict

import torch

from .ggpt_feedforward import world_points_to_depth_map


def extract_fixed_camera_prior_payload(
        prior_pred: Dict[str, Any],
        *,
        label: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if "camera_extrinsics" not in prior_pred or "camera_intrinsics" not in prior_pred:
        raise KeyError(f"{label} prior runner is missing camera predictions.")
    if "dlt_points" in prior_pred and "dlt_mask" in prior_pred:
        dlt_points = torch.as_tensor(prior_pred["dlt_points"]).detach().cpu().float()
        dlt_mask = torch.as_tensor(prior_pred["dlt_mask"]).detach().cpu().bool()
    else:
        if "points" not in prior_pred:
            raise KeyError(f"{label} prior runner is missing both dlt_points and points.")
        dlt_points = torch.as_tensor(prior_pred["points"]).detach().cpu().float()
        dlt_mask_raw = prior_pred.get("mask")
        if dlt_mask_raw is None:
            dlt_mask = torch.isfinite(dlt_points).all(dim=-1)
        else:
            dlt_mask = torch.as_tensor(dlt_mask_raw).detach().cpu().bool()
    dlt_extrinsics = torch.as_tensor(prior_pred["camera_extrinsics"]).detach().cpu().float()
    dlt_intrinsics = torch.as_tensor(prior_pred["camera_intrinsics"]).detach().cpu().float()
    if dlt_points.ndim != 4 or dlt_points.shape[-1] != 3:
        raise AssertionError(f"{label} DLT points must be [V,H,W,3], got {tuple(dlt_points.shape)}")
    if dlt_mask.shape != dlt_points.shape[:3]:
        raise AssertionError(
            f"{label} DLT mask must match [V,H,W], got {tuple(dlt_mask.shape)} vs {tuple(dlt_points.shape)}"
        )
    return dlt_points, dlt_mask, dlt_extrinsics, dlt_intrinsics


def build_dense_fixed_camera_depth_condition(
        *,
        dlt_points: torch.Tensor,
        dlt_mask: torch.Tensor,
        dlt_extrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    depth_condition = world_points_to_depth_map(
        dlt_points,
        dlt_extrinsics,
        dlt_mask,
    ).detach().cpu().float()
    cond_mask = dlt_mask & torch.isfinite(depth_condition) & (depth_condition > 1e-6)
    depth_condition = torch.where(cond_mask, depth_condition, torch.zeros_like(depth_condition))
    return depth_condition, cond_mask


def overwrite_completed_depth_with_fixed_camera_support(
        *,
        depth_pred: torch.Tensor,
        pred_mask: torch.Tensor,
        depth_condition: torch.Tensor,
        cond_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_depth = torch.where(pred_mask, depth_pred, torch.zeros_like(depth_pred))
    fused_mask = pred_mask | cond_mask
    # "pp" variants preserve the exact DLT support pixels and only let the monocular
    # completion network fill the holes between them.
    fused_depth = torch.where(cond_mask, depth_condition, pred_depth)
    fused_depth = torch.where(fused_mask, fused_depth, torch.zeros_like(fused_depth))
    return fused_depth, fused_mask


def _tensor_digest_fragment(x: torch.Tensor) -> bytes:
    t = torch.as_tensor(x).detach().cpu().contiguous()
    h = hashlib.sha1()
    h.update(str(t.dtype).encode("utf-8"))
    h.update(str(tuple(t.shape)).encode("utf-8"))
    h.update(t.numpy().tobytes())
    return h.digest()


def fixed_camera_condition_cache_tag(
        *,
        depth_condition: torch.Tensor,
        mask_condition: torch.Tensor,
) -> str:
    h = hashlib.sha1()
    h.update(_tensor_digest_fragment(depth_condition))
    h.update(_tensor_digest_fragment(mask_condition))
    return h.hexdigest()[:16]
