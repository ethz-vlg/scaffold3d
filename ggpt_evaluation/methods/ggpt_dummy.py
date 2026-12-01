from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict

import torch

from ggpt_evaluation.metrics import umeyama_alignment
from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from .common import _prepare_geom_for_eval_input

if TYPE_CHECKING:
    from .ggpt_pipeline import GgptPipelineRunner


def dummy_fusion_mode() -> str:
    """Fusion behavior selector for the naive scaffold-fusion baselines, read from
    ``GGPT_DUMMY_FUSION_MODE`` so the same registered methods can be re-run in a
    different output root as an ablation without new registrations.

    - ``paste`` (default): complete the scaffold's sparse depth with the aligned
      feed-forward depth and paste the scaffold depth back at supported pixels
      (the B/C variants).
    - ``nopaste``: identical alignment, but output the aligned feed-forward depth
      everywhere (no scaffold paste-back) -- the B'/C' variants.
    - ``vipe``: VIPE's post-processed dense depth alignment (Huang et al. 2025,
      Sec. 3.3), ported to the static multi-view setting -- fit a per-view
      inverse-depth affine of the feed-forward monocular depth to the scaffold's
      sparse depth and output the aligned depth everywhere. No 3D pre-alignment,
      no scaffold paste-back, per-view fit (momentum m=0), no PriorDA infill.
    """
    mode = str(os.environ.get("GGPT_DUMMY_FUSION_MODE", "") or "").strip().lower()
    if mode in ("", "paste"):
        return "paste"
    if mode in ("nopaste", "no_paste", "noscaffold"):
        return "nopaste"
    if mode in ("vipe", "vipe_align", "d"):
        return "vipe"
    raise ValueError(
        f"Unknown GGPT_DUMMY_FUSION_MODE={mode!r} (expected paste|nopaste|vipe)."
    )


def build_dummy_prediction(
        self: "GgptPipelineRunner",
        batch: Dict[str, torch.Tensor],
        cache: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    if "dummy" in cache:
        return
    self.load_or_build_ff_stage(batch, cache)
    ff = cache["ff"]
    self.load_or_build_geom_stage(batch, cache)
    geom = _prepare_geom_for_eval_input(
        cache["geom"],
        gt_mask_geo_input=bool(getattr(self, "gt_mask_geo_input", False)),
        gt_sfm_geo_input=bool(getattr(self, "gt_sfm_geo_input", False)),
        gt_points_at_dlt_support=bool(getattr(self, "gt_points_at_dlt_support", False)),
        dlt_reproj_min=getattr(self, "dlt_reproj_min", None),
        match_cycle_min=getattr(self, "match_cycle_min", None),
        match_score_min=getattr(self, "match_score_min", None),
    )
    geom_payload = self.materialize_geom_eval_payload(ff=ff, geom=geom, finite_dense_dlt=False)
    dlt_points = geom_payload["dlt_points"]
    dlt_mask = geom_payload["dlt_mask"]

    init_points = ff["points"].clone().float()
    init_mask = ff["mask"].clone().bool()

    if init_points.shape != dlt_points.shape:
        raise AssertionError(
            f"ggpt_dummy requires init/dlt shape match, got "
            f"{tuple(init_points.shape)} vs {tuple(dlt_points.shape)}"
        )
    if dlt_mask.shape != init_points.shape[:3]:
        raise AssertionError(
            f"ggpt_dummy dlt mask shape mismatch: {tuple(dlt_mask.shape)} "
            f"vs points {tuple(init_points.shape)}"
        )

    align_mask = dlt_mask
    align_mask = align_mask & torch.isfinite(dlt_points).all(dim=-1)
    align_mask = align_mask & torch.isfinite(init_points).all(dim=-1)
    if int(align_mask.sum().item()) < 3:
        raise AssertionError(
            f"ggpt_dummy requires >=3 valid dlt-init correspondences for Umeyama, "
            f"got {int(align_mask.sum().item())}"
        )

    dlt_aligned, _dummy_sim3d = umeyama_alignment(
        B=init_points,
        A=dlt_points,
        mask=align_mask,
        max_error=0.03,
    )
    if dlt_aligned.shape != init_points.shape:
        raise AssertionError(
            f"ggpt_dummy aligned dlt shape mismatch: "
            f"{tuple(dlt_aligned.shape)} vs {tuple(init_points.shape)}"
        )
    if torch.isfinite(dlt_aligned).all() is False:
        raise AssertionError("ggpt_dummy produced non-finite aligned dlt points.")

    dummy_points = init_points.clone()
    dummy_points[align_mask] = dlt_aligned[align_mask]
    dummy_mask = init_mask | align_mask

    cache["dummy"] = self.cache_result(
        points=dummy_points,
        mask=dummy_mask,
        payload=geom_payload,
        camera_extrinsics=ff["camera_extrinsics"],
        extra={"images": ff["images_ff"]},
    )


def fit_affine_invdepth_completion(
        ff_depth: torch.Tensor,
        dlt_depth: torch.Tensor,
        overlap_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ff_depth.ndim != 3 or dlt_depth.ndim != 3:
        raise AssertionError(
            f"ff_depth and dlt_depth must be [V,H,W], got {tuple(ff_depth.shape)} and {tuple(dlt_depth.shape)}"
        )
    if ff_depth.shape != dlt_depth.shape:
        raise AssertionError(
            f"ff_depth and dlt_depth must match, got {tuple(ff_depth.shape)} vs {tuple(dlt_depth.shape)}"
        )
    if overlap_mask.shape != ff_depth.shape:
        raise AssertionError(
            f"overlap_mask must match [V,H,W], got {tuple(overlap_mask.shape)} vs {tuple(ff_depth.shape)}"
        )

    out_depth = torch.zeros_like(ff_depth)
    out_mask = torch.zeros_like(overlap_mask, dtype=torch.bool)
    eps = 1e-6

    for view_idx in range(int(ff_depth.shape[0])):
        ff_depth_v = ff_depth[view_idx]
        dlt_depth_v = dlt_depth[view_idx]
        overlap_v = overlap_mask[view_idx]

        ff_valid_v = torch.isfinite(ff_depth_v) & (ff_depth_v > eps)
        dlt_valid_v = torch.isfinite(dlt_depth_v) & (dlt_depth_v > eps)
        fit_mask_v = overlap_v & ff_valid_v & dlt_valid_v

        ff_inv_all = torch.zeros_like(ff_depth_v)
        ff_inv_all[ff_valid_v] = 1.0 / ff_depth_v[ff_valid_v]

        scale = ff_depth_v.new_tensor(1.0)
        shift = ff_depth_v.new_tensor(0.0)
        if int(fit_mask_v.sum().item()) >= 8:
            x = ff_inv_all[fit_mask_v]
            y = 1.0 / dlt_depth_v[fit_mask_v]
            x_mean = x.mean()
            y_mean = y.mean()
            x_centered = x - x_mean
            denom = (x_centered * x_centered).sum()
            if bool(torch.isfinite(denom)) and float(denom.item()) > 1e-12:
                scale = ((x_centered * (y - y_mean)).sum() / denom).detach()
                shift = (y_mean - scale * x_mean).detach()
            else:
                scale = (y / x.clamp_min(eps)).median().detach()
                shift = ff_depth_v.new_tensor(0.0)

        if (not torch.isfinite(scale)) or float(scale.item()) <= 0.0:
            scale = ff_depth_v.new_tensor(1.0)
            shift = ff_depth_v.new_tensor(0.0)
        if not torch.isfinite(shift):
            shift = ff_depth_v.new_tensor(0.0)

        pred_inv_v = scale * ff_inv_all + shift
        pred_valid_v = ff_valid_v & torch.isfinite(pred_inv_v) & (pred_inv_v > eps)
        pred_depth_v = torch.zeros_like(ff_depth_v)
        pred_depth_v[pred_valid_v] = 1.0 / pred_inv_v[pred_valid_v]

        out_depth[view_idx] = pred_depth_v
        out_mask[view_idx] = pred_valid_v

    return out_depth, out_mask


def build_maskonly_prediction(
        self: "GgptPipelineRunner",
        batch: Dict[str, torch.Tensor],
        cache: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    """Unconditioned feed-forward prediction with the scaffold attached ONLY as the
    evaluation mask (dlt_points/dlt_mask in the payload), enabling the outside-support
    (N) breakdown for raw backbones. The prediction itself is untouched: this is
    variant A without the Umeyama alignment and without the paste."""
    if "maskonly" in cache:
        return
    self.load_or_build_ff_stage(batch, cache)
    ff = cache["ff"]
    self.load_or_build_geom_stage(batch, cache)
    geom = _prepare_geom_for_eval_input(
        cache["geom"],
        gt_mask_geo_input=bool(getattr(self, "gt_mask_geo_input", False)),
        gt_sfm_geo_input=bool(getattr(self, "gt_sfm_geo_input", False)),
        gt_points_at_dlt_support=bool(getattr(self, "gt_points_at_dlt_support", False)),
        dlt_reproj_min=getattr(self, "dlt_reproj_min", None),
        match_cycle_min=getattr(self, "match_cycle_min", None),
        match_score_min=getattr(self, "match_score_min", None),
    )
    geom_payload = self.materialize_geom_eval_payload(ff=ff, geom=geom, finite_dense_dlt=False)
    cache["maskonly"] = self.cache_result(
        points=ff["points"].clone().float(),
        mask=ff["mask"].clone().bool(),
        payload=geom_payload,
        extra={"images": ff["images_ff"]},
    )


def build_dummy3_prediction(
        self: "GgptPipelineRunner",
        batch: Dict[str, torch.Tensor],
        cache: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    if "dummy3" in cache:
        return

    self.load_or_build_ff_stage(batch, cache)
    ff = cache["ff"]
    self.load_or_build_geom_stage(batch, cache)
    geom = _prepare_geom_for_eval_input(
        cache["geom"],
        gt_mask_geo_input=bool(getattr(self, "gt_mask_geo_input", False)),
        gt_sfm_geo_input=bool(getattr(self, "gt_sfm_geo_input", False)),
        gt_points_at_dlt_support=bool(getattr(self, "gt_points_at_dlt_support", False)),
        dlt_reproj_min=getattr(self, "dlt_reproj_min", None),
        match_cycle_min=getattr(self, "match_cycle_min", None),
        match_score_min=getattr(self, "match_score_min", None),
    )
    geom_payload = self.materialize_geom_eval_payload(ff=ff, geom=geom, finite_dense_dlt=False)
    dlt_points = geom_payload["dlt_points"]
    dlt_mask = geom_payload["dlt_mask"]
    dlt_extrinsics = geom_payload["camera_extrinsics"]

    ff_points = ff["points"].clone().float()
    ff_mask = ff["mask"].clone().bool()
    if ff_points.shape != dlt_points.shape:
        raise AssertionError(
            f"ggpt_dummy3 requires ff/dlt shape match, got "
            f"{tuple(ff_points.shape)} vs {tuple(dlt_points.shape)}"
        )
    if dlt_mask.shape != ff_points.shape[:3]:
        raise AssertionError(
            f"ggpt_dummy3 dlt mask shape mismatch: {tuple(dlt_mask.shape)} vs points {tuple(ff_points.shape)}"
        )

    align_mask = ff_mask & dlt_mask
    align_mask = align_mask & torch.isfinite(ff_points).all(dim=-1)
    align_mask = align_mask & torch.isfinite(dlt_points).all(dim=-1)
    if int(align_mask.sum().item()) < 3:
        raise AssertionError(
            f"ggpt_dummy3 requires >=3 valid ff-dlt overlap correspondences, "
            f"got {int(align_mask.sum().item())}"
        )

    fusion_mode = dummy_fusion_mode()

    if fusion_mode == "vipe":
        # VIPE (Huang et al. 2025) reads the feed-forward monocular depth directly
        # (its own predicted cameras), with no 3D Umeyama pre-alignment; the per-view
        # inverse-depth affine below absorbs scale and shift.
        ff_depth_for_fit = self.world_points_to_depth_map(
            ff_points,
            ff["camera_extrinsics"],
            ff_mask,
        )
    else:
        ff_aligned, _dummy3_sim3d = umeyama_alignment(
            B=dlt_points,
            A=ff_points,
            mask=align_mask,
            max_error=0.03,
        )
        if ff_aligned.shape != ff_points.shape:
            raise AssertionError(
                f"ggpt_dummy3 aligned ff shape mismatch: {tuple(ff_aligned.shape)} vs {tuple(ff_points.shape)}"
            )
        if torch.isfinite(ff_aligned).all() is False:
            raise AssertionError("ggpt_dummy3 produced non-finite aligned ff points.")
        ff_depth_for_fit = self.world_points_to_depth_map(
            ff_aligned,
            dlt_extrinsics,
            ff_mask,
        )

    dlt_depth = self.world_points_to_depth_map(
        dlt_points,
        dlt_extrinsics,
        dlt_mask,
    )
    ff_completion_depth, ff_completion_mask = self.fit_affine_invdepth_completion(
        ff_depth_for_fit,
        dlt_depth,
        align_mask,
    )

    final_depth = ff_completion_depth.clone()
    final_mask = ff_completion_mask.clone()
    if fusion_mode == "paste":
        dlt_valid_depth_mask = dlt_mask & torch.isfinite(dlt_depth) & (dlt_depth > 1e-6)
        final_depth[dlt_valid_depth_mask] = dlt_depth[dlt_valid_depth_mask]
        final_mask = final_mask | dlt_valid_depth_mask
    final_depth = torch.where(final_mask, final_depth, torch.zeros_like(final_depth))
    dummy3_points = unproject_depth_map_to_point_map_torch(
        final_depth,
        dlt_extrinsics,
        geom_payload["camera_intrinsics"],
    ).detach().cpu().float()

    cache["dummy3"] = self.cache_result(
        points=dummy3_points,
        mask=final_mask,
        payload=geom_payload,
        extra={"images": ff["images_ff"]},
    )
