from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch

from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from ggpt_evaluation.utils.omnidc_official import run_omnidc_scene

from .abstract import ModelRunner
from .common import _assert_batch_intrinsics_centered, _sanitize_path_component
from .dummy4 import _GEOM_RESULT_KEYS
from .fixed_camera_dc_support import (
    build_dense_fixed_camera_depth_condition,
    extract_fixed_camera_prior_payload,
    fixed_camera_condition_cache_tag,
    overwrite_completed_depth_with_fixed_camera_support,
)


class OmniDCDepthCompletionRunner(ModelRunner):
    def __init__(
            self,
            *,
            name: str,
            prior_runner: ModelRunner,
            cache_root: str,
            repo_root: str | Path | None = None,
            device: str | None = None,
            load_dav2: bool = True,
            preserve_prior_pixels: bool = False,
    ):
        self.name = str(name)
        self.prior_runner = prior_runner
        self.cache_root = Path(cache_root).resolve()
        self.repo_root = None if repo_root is None else Path(repo_root).resolve()
        self.device = None if device is None else str(device)
        self.load_dav2 = bool(load_dav2)
        self.preserve_prior_pixels = bool(preserve_prior_pixels)

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        _assert_batch_intrinsics_centered(batch)
        prior = self.prior_runner.predict(batch)
        dlt_points, dlt_mask, dlt_extrinsics, dlt_intrinsics = extract_fixed_camera_prior_payload(
            prior,
            label="OMNI-DC",
        )

        rgb_n3hw = torch.as_tensor(batch["images"]).detach().cpu().float().permute(0, 3, 1, 2).contiguous()
        seq_name = str(batch["seq_name"])
        depth_condition, cond_mask = build_dense_fixed_camera_depth_condition(
            dlt_points=dlt_points,
            dlt_mask=dlt_mask,
            dlt_extrinsics=dlt_extrinsics,
        )
        cache_scene_dir = (
            self.cache_root
            / "omnidc_cache"
            / _sanitize_path_component(self.name)
            / _sanitize_path_component(seq_name)
            / f"cond_{fixed_camera_condition_cache_tag(depth_condition=depth_condition, mask_condition=cond_mask)}"
        )

        depth_pred = run_omnidc_scene(
            rgb_n3hw=rgb_n3hw,
            depth_condition_nhw=depth_condition,
            mask_condition_nhw=cond_mask,
            cache_dir=cache_scene_dir,
            repo_root=self.repo_root,
            device=self.device,
            load_dav2=self.load_dav2,
        )
        pred_mask = torch.isfinite(depth_pred) & (depth_pred > 1e-6)
        if self.preserve_prior_pixels:
            pred_depth, pred_mask = overwrite_completed_depth_with_fixed_camera_support(
                depth_pred=depth_pred,
                pred_mask=pred_mask,
                depth_condition=depth_condition,
                cond_mask=cond_mask,
            )
        else:
            pred_depth = torch.where(pred_mask, depth_pred, torch.zeros_like(depth_pred))
        pred_points = unproject_depth_map_to_point_map_torch(
            pred_depth,
            dlt_extrinsics,
            dlt_intrinsics,
        ).detach().cpu().float()

        out = {
            "points": pred_points,
            "mask": pred_mask.detach().cpu().bool(),
            "camera_extrinsics": dlt_extrinsics,
            "camera_intrinsics": dlt_intrinsics,
            "dlt_points": dlt_points,
            "dlt_mask": dlt_mask,
            "images": torch.as_tensor(batch["images"]).detach().cpu().float(),
        }
        for key in _GEOM_RESULT_KEYS:
            if key in prior:
                out[key] = prior[key]
        return out

    def close(self) -> None:
        self.prior_runner.close()
