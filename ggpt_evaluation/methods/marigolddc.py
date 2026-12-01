from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

import torch

from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from ggpt_evaluation.utils.marigolddc_official import MarigoldDCWorkerSession, run_marigolddc_scene

from .abstract import ModelRunner
from .common import _assert_batch_intrinsics_centered, _sanitize_path_component
from .dummy4 import _GEOM_RESULT_KEYS
from .fixed_camera_dc_support import (
    build_dense_fixed_camera_depth_condition,
    extract_fixed_camera_prior_payload,
    fixed_camera_condition_cache_tag,
    overwrite_completed_depth_with_fixed_camera_support,
)


def _tensor_digest_fragment(x: torch.Tensor) -> bytes:
    t = torch.as_tensor(x).detach().cpu().contiguous()
    h = hashlib.sha1()
    h.update(str(t.dtype).encode("utf-8"))
    h.update(str(tuple(t.shape)).encode("utf-8"))
    h.update(t.numpy().tobytes())
    return h.digest()


def _marigolddc_scene_cache_tag(
        *,
        rgb_n3hw: torch.Tensor,
        depth_condition: torch.Tensor,
        mask_condition: torch.Tensor,
) -> str:
    h = hashlib.sha1()
    h.update(_tensor_digest_fragment(rgb_n3hw))
    h.update(fixed_camera_condition_cache_tag(
        depth_condition=depth_condition,
        mask_condition=mask_condition,
    ).encode("utf-8"))
    return h.hexdigest()[:16]


class MarigoldDCDepthCompletionRunner(ModelRunner):
    def __init__(
            self,
            *,
            name: str,
            prior_runner: ModelRunner,
            cache_root: str,
            repo_root: str | Path | None = None,
            device: str | None = None,
            checkpoint: str = "prs-eth/marigold-depth-v1-0",
            num_inference_steps: int = 50,
            ensemble_size: int = 1,
            processing_resolution: int = 768,
            use_full_precision: bool = False,
            use_tiny_vae: bool = False,
            preserve_prior_pixels: bool = False,
    ):
        self.name = str(name)
        self.prior_runner = prior_runner
        self.cache_root = Path(cache_root).resolve()
        self.repo_root = None if repo_root is None else Path(repo_root).resolve()
        self.device = None if device is None else str(device)
        self.checkpoint = str(checkpoint)
        self.num_inference_steps = int(num_inference_steps)
        self.ensemble_size = int(ensemble_size)
        self.processing_resolution = int(processing_resolution)
        self.use_full_precision = bool(use_full_precision)
        self.use_tiny_vae = bool(use_tiny_vae)
        self.preserve_prior_pixels = bool(preserve_prior_pixels)
        self._worker_session = MarigoldDCWorkerSession(
            repo_root=self.repo_root,
            device=self.device,
            checkpoint=self.checkpoint,
            num_inference_steps=self.num_inference_steps,
            ensemble_size=self.ensemble_size,
            processing_resolution=self.processing_resolution,
            use_full_precision=self.use_full_precision,
            use_tiny_vae=self.use_tiny_vae,
        )

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        _assert_batch_intrinsics_centered(batch)
        prior = self.prior_runner.predict(batch)
        dlt_points, dlt_mask, dlt_extrinsics, dlt_intrinsics = extract_fixed_camera_prior_payload(
            prior,
            label="Marigold-DC",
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
            / "marigolddc_cache"
            / _sanitize_path_component(self.name)
            / _sanitize_path_component(seq_name)
            / f"scene_{_marigolddc_scene_cache_tag(rgb_n3hw=rgb_n3hw, depth_condition=depth_condition, mask_condition=cond_mask)}"
        )

        depth_pred = run_marigolddc_scene(
            rgb_n3hw=rgb_n3hw,
            depth_condition_nhw=depth_condition,
            mask_condition_nhw=cond_mask,
            cache_dir=cache_scene_dir,
            repo_root=self.repo_root,
            device=self.device,
            checkpoint=self.checkpoint,
            num_inference_steps=self.num_inference_steps,
            ensemble_size=self.ensemble_size,
            processing_resolution=self.processing_resolution,
            use_full_precision=self.use_full_precision,
            use_tiny_vae=self.use_tiny_vae,
            worker_session=self._worker_session,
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
        self._worker_session.close()
        self.prior_runner.close()
