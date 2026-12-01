from __future__ import annotations

from typing import Any, Dict

import torch

from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch

from .abstract import ModelRunner
from .common import _assert_batch_intrinsics_centered
from .ggpt_feedforward import world_points_to_depth_map

_GEOM_RESULT_KEYS = (
    "dlt_points",
    "dlt_mask",
    "dlt_scores",
    "dlt_score_default_key",
    "dlt_score_variants",
    "sfm_camera_intrinsics",
    "sfm_points",
    "sfm_points_score_default_key",
    "sfm_points_score",
    "sfm_points_score_variants",
    "sfm_points_dense_dlt",
    "dlt_tracks_xyz",
    "dlt_tracks_xy",
    "dlt_tracks_mask",
    "dlt_tracks_score_variants",
    "dlt_tracks_raster_hw",
)


def fit_scale_depth_completion(
        prior_depth: torch.Tensor,
        dlt_depth: torch.Tensor,
        overlap_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if prior_depth.ndim != 3 or dlt_depth.ndim != 3:
        raise AssertionError(
            f"prior_depth and dlt_depth must be [V,H,W], got {tuple(prior_depth.shape)} and {tuple(dlt_depth.shape)}"
        )
    if prior_depth.shape != dlt_depth.shape:
        raise AssertionError(
            f"prior_depth and dlt_depth must match, got {tuple(prior_depth.shape)} vs {tuple(dlt_depth.shape)}"
        )
    if overlap_mask.shape != prior_depth.shape:
        raise AssertionError(
            f"overlap_mask must match [V,H,W], got {tuple(overlap_mask.shape)} vs {tuple(prior_depth.shape)}"
        )

    out_depth = torch.zeros_like(prior_depth)
    out_mask = torch.zeros_like(overlap_mask, dtype=torch.bool)
    eps = 1e-6

    for view_idx in range(int(prior_depth.shape[0])):
        prior_depth_v = prior_depth[view_idx]
        dlt_depth_v = dlt_depth[view_idx]
        overlap_v = overlap_mask[view_idx]

        prior_valid_v = torch.isfinite(prior_depth_v) & (prior_depth_v > eps)
        dlt_valid_v = torch.isfinite(dlt_depth_v) & (dlt_depth_v > eps)
        fit_mask_v = overlap_v & prior_valid_v & dlt_valid_v

        scale = prior_depth_v.new_tensor(1.0)
        if int(fit_mask_v.sum().item()) >= 8:
            ratios = dlt_depth_v[fit_mask_v] / prior_depth_v[fit_mask_v].clamp_min(eps)
            ratios = ratios[torch.isfinite(ratios) & (ratios > eps)]
            if int(ratios.numel()) > 0:
                scale = ratios.median().detach()

        if (not torch.isfinite(scale)) or float(scale.item()) <= 0.0:
            scale = prior_depth_v.new_tensor(1.0)

        pred_depth_v = scale * prior_depth_v
        pred_valid_v = prior_valid_v & torch.isfinite(pred_depth_v) & (pred_depth_v > eps)

        out_depth[view_idx] = torch.where(pred_valid_v, pred_depth_v, torch.zeros_like(pred_depth_v))
        out_mask[view_idx] = pred_valid_v

    return out_depth, out_mask


def _masked_points_flat(points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    flat = points[mask].reshape(-1, 3)
    return flat[torch.isfinite(flat).all(dim=1)]


def build_dummy4_fused_prediction(
        *,
        prior_pred: Dict[str, Any],
        dlt_pred: Dict[str, Any],
        images: torch.Tensor | None = None,
        paste_scaffold: bool = True,
) -> Dict[str, Any]:
    if "points" not in prior_pred:
        raise KeyError("Dummy4 prior is missing points.")
    if "camera_extrinsics" not in prior_pred:
        raise KeyError("Dummy4 prior is missing camera_extrinsics.")
    if "camera_extrinsics" not in dlt_pred or "camera_intrinsics" not in dlt_pred:
        raise KeyError("Dummy4 DLT support is missing camera predictions.")

    prior_points = torch.as_tensor(prior_pred["points"]).detach().cpu().float()
    if prior_points.ndim != 4 or prior_points.shape[-1] != 3:
        raise AssertionError(f"Dummy4 prior points must be [V,H,W,3], got {tuple(prior_points.shape)}")
    prior_mask_raw = prior_pred.get("mask")
    if prior_mask_raw is None:
        prior_mask = torch.isfinite(prior_points).all(dim=-1)
    else:
        prior_mask = torch.as_tensor(prior_mask_raw).detach().cpu().bool()
    if prior_mask.shape != prior_points.shape[:3]:
        raise AssertionError(
            f"Dummy4 prior mask must match [V,H,W], got {tuple(prior_mask.shape)} vs {tuple(prior_points.shape)}"
        )
    prior_extrinsics = torch.as_tensor(prior_pred["camera_extrinsics"]).detach().cpu().float()

    if "dlt_points" in dlt_pred and "dlt_mask" in dlt_pred:
        dlt_points = torch.as_tensor(dlt_pred["dlt_points"]).detach().cpu().float()
        dlt_mask = torch.as_tensor(dlt_pred["dlt_mask"]).detach().cpu().bool()
    else:
        if "points" not in dlt_pred:
            raise KeyError("Dummy4 DLT support is missing both dlt_points and points.")
        dlt_points = torch.as_tensor(dlt_pred["points"]).detach().cpu().float()
        dlt_mask_raw = dlt_pred.get("mask")
        if dlt_mask_raw is None:
            dlt_mask = torch.isfinite(dlt_points).all(dim=-1)
        else:
            dlt_mask = torch.as_tensor(dlt_mask_raw).detach().cpu().bool()
    if dlt_points.ndim != 4 or dlt_points.shape[-1] != 3:
        raise AssertionError(f"Dummy4 DLT points must be [V,H,W,3], got {tuple(dlt_points.shape)}")
    if dlt_mask.shape != dlt_points.shape[:3]:
        raise AssertionError(
            f"Dummy4 DLT mask must match [V,H,W], got {tuple(dlt_mask.shape)} vs {tuple(dlt_points.shape)}"
        )

    dlt_extrinsics = torch.as_tensor(dlt_pred["camera_extrinsics"]).detach().cpu().float()
    dlt_intrinsics = torch.as_tensor(dlt_pred["camera_intrinsics"]).detach().cpu().float()
    if dlt_intrinsics.ndim != 3 or dlt_intrinsics.shape[-2:] != (3, 3):
        raise AssertionError(f"Dummy4 DLT intrinsics must be [V,3,3], got {tuple(dlt_intrinsics.shape)}")

    if prior_points.shape != dlt_points.shape:
        raise AssertionError(
            f"Dummy4 requires prior/DLT pointmap shape match, got {tuple(prior_points.shape)} vs {tuple(dlt_points.shape)}"
        )
    if prior_extrinsics.shape[0] != prior_points.shape[0]:
        raise AssertionError(
            f"Dummy4 prior extrinsics must match view count, got {tuple(prior_extrinsics.shape)} vs {tuple(prior_points.shape)}"
        )
    if dlt_extrinsics.shape[0] != dlt_points.shape[0]:
        raise AssertionError(
            f"Dummy4 DLT extrinsics must match view count, got {tuple(dlt_extrinsics.shape)} vs {tuple(dlt_points.shape)}"
        )

    # Dummy4 treats the prior as a depth prior on the image grid and trusts the DLT
    # camera model for the final output. The prior cameras are only used to read out
    # the prior depth before the per-view scale calibration.
    prior_depth = world_points_to_depth_map(
        prior_points,
        prior_extrinsics,
        prior_mask,
    )
    dlt_depth = world_points_to_depth_map(
        dlt_points,
        dlt_extrinsics,
        dlt_mask,
    )
    completion_depth, completion_mask = fit_scale_depth_completion(
        prior_depth,
        dlt_depth,
        prior_mask & dlt_mask,
    )

    final_depth = completion_depth.clone()
    final_mask = completion_mask.clone()
    if paste_scaffold:
        dlt_valid_depth_mask = dlt_mask & torch.isfinite(dlt_depth) & (dlt_depth > 1e-6)
        final_depth[dlt_valid_depth_mask] = dlt_depth[dlt_valid_depth_mask]
        final_mask = final_mask | dlt_valid_depth_mask
    final_depth = torch.where(final_mask, final_depth, torch.zeros_like(final_depth))
    final_points = unproject_depth_map_to_point_map_torch(
        final_depth,
        dlt_extrinsics,
        dlt_intrinsics,
    ).detach().cpu().float()

    out = {
        "points": final_points,
        "mask": final_mask.detach().cpu().bool(),
        "camera_extrinsics": dlt_extrinsics,
        "camera_intrinsics": dlt_intrinsics,
        "dlt_points": dlt_points,
        "dlt_mask": dlt_mask,
    }
    if images is None:
        images = prior_pred.get("images", dlt_pred.get("images"))
    if images is not None:
        out["images"] = torch.as_tensor(images).detach().cpu().float()
    for key in _GEOM_RESULT_KEYS:
        if key in dlt_pred:
            out[key] = dlt_pred[key]
    if "sfm_points_dense_dlt" not in out:
        out["sfm_points_dense_dlt"] = _masked_points_flat(dlt_points, dlt_mask)
    return out


class Dummy4FusionRunner(ModelRunner):
    def __init__(
            self,
            *,
            name: str,
            prior_runner: ModelRunner,
            dlt_runner: ModelRunner,
    ):
        self.name = str(name)
        self.prior_runner = prior_runner
        self.dlt_runner = dlt_runner

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        _assert_batch_intrinsics_centered(batch)
        prior = self.prior_runner.predict(batch)
        dlt = self.dlt_runner.predict(batch)
        return build_dummy4_fused_prediction(prior_pred=prior, dlt_pred=dlt)

    def close(self) -> None:
        self.prior_runner.close()
        self.dlt_runner.close()
