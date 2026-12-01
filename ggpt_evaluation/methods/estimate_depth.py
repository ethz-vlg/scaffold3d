from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from .abstract import ModelRunner
from .common import _sanitize_path_component
from .ggpt_feedforward import world_points_to_depth_map


class EstimateDepthRunner(ModelRunner):
    def __init__(self, estimator_name: str, cache_root: str):
        self.name = estimator_name
        self.cache_root = cache_root

    def _run_estimator(
            self,
            batch: Dict[str, torch.Tensor],
            *,
            conditioning_intrs: np.ndarray | None = None,
            conditioning_extrs: np.ndarray | None = None,
            conditioning_depths: np.ndarray | None = None,
            conditioning_tag: str | None = None,
            conditioning_is_metric_scale: bool | None = None,
    ) -> Dict[str, np.ndarray]:
        from ggpt_evaluation.utils.mapanything_depth import estimate_depth

        images = batch["images"]
        depths = batch["depths"]
        intrs = batch["intrinsics"]
        extrs = batch["extrinsics"][:, :3, :]

        rgbs = (images.clamp(0, 1) * 255.0).byte().cpu().numpy()
        rgbs = rgbs[:, None]
        depth_np = depths.cpu().numpy()[:, None, :, :, None]
        intrs_np = intrs.cpu().numpy()[:, None]
        extrs_np = extrs.cpu().numpy()[:, None]

        outputs = estimate_depth(
            cache_root=self.cache_root,
            sequence_name=batch["seq_name"],
            rgbs=rgbs,
            depths=depth_np,
            intrs=intrs_np,
            extrs=extrs_np,
            estimator_name=self.name,
            conditioning_intrs=conditioning_intrs,
            conditioning_extrs=conditioning_extrs,
            conditioning_depths=conditioning_depths,
            conditioning_tag=conditioning_tag,
            conditioning_is_metric_scale=conditioning_is_metric_scale,
        )
        return outputs

    def _prediction_from_outputs(
            self,
            outputs: Dict[str, np.ndarray],
            batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        pred_mask = None
        if "depth_valid_mask" in outputs:
            pred_mask = torch.from_numpy(outputs["depth_valid_mask"][:, 0, :, :, 0]).bool()

        if "intrs" not in outputs or "extrs" not in outputs:
            missing = []
            if "intrs" not in outputs:
                missing.append("intrs")
            if "extrs" not in outputs:
                missing.append("extrs")
            raise RuntimeError(
                f"{self.name} output is missing camera predictions: {missing}. "
                "No GT fallback is allowed."
            )
        intr_pred_native = torch.as_tensor(outputs["intrs"][:, 0]).float()
        # Unproject with MapAnything's raw predicted intrinsics.
        intr_pred = intr_pred_native.cpu().numpy()
        extr_pred = outputs["extrs"][:, 0]

        depth_pred = torch.from_numpy(outputs["depths"][:, 0, :, :, 0]).float()
        points = unproject_depth_map_to_point_map_torch(
            depth_pred,
            torch.from_numpy(extr_pred).float(),
            intr_pred_native,
        )
        out = {
            "points": points,
            "mask": pred_mask,
            "camera_extrinsics": torch.from_numpy(np.asarray(extr_pred)).float(),
            "camera_intrinsics": torch.from_numpy(np.asarray(intr_pred)).float(),
        }
        out["depth"] = depth_pred
        out["camera_intrinsics_centered_contract"] = False
        return out

    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        outputs = self._run_estimator(batch)
        return self._prediction_from_outputs(outputs, batch)


class ConditionedMapAnythingRunner(EstimateDepthRunner):
    def __init__(
            self,
            estimator_name: str,
            cache_root: str,
            *,
            prior_runner: ModelRunner,
            conditioning_mode: str,
            conditioning_cache_tag: str,
    ):
        super().__init__(estimator_name=estimator_name, cache_root=cache_root)
        if not str(estimator_name).startswith("mapanything"):
            raise ValueError(
                f"ConditionedMapAnythingRunner requires a mapanything* estimator name, got {estimator_name!r}"
            )
        mode = str(conditioning_mode).strip()
        if mode not in {"cams", "cams_and_points"}:
            raise ValueError(f"Unsupported MapAnything conditioning mode: {conditioning_mode!r}")
        self.prior_runner = prior_runner
        self.conditioning_mode = mode
        cache_tag = _sanitize_path_component(str(conditioning_cache_tag).strip())
        if cache_tag == "":
            raise ValueError("ConditionedMapAnythingRunner requires a non-empty conditioning_cache_tag.")
        self.conditioning_cache_tag = cache_tag

    def _extract_conditioning(
            self,
            prior: Dict[str, torch.Tensor],
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if "camera_intrinsics" not in prior or "camera_extrinsics" not in prior:
            raise KeyError(
                "MapAnything conditioned runner requires prior cameras "
                "('camera_intrinsics' and 'camera_extrinsics')."
            )
        cond_intr = torch.as_tensor(prior["camera_intrinsics"]).detach().cpu().float()
        cond_extr = torch.as_tensor(prior["camera_extrinsics"]).detach().cpu().float()
        if cond_intr.ndim != 3 or cond_intr.shape[-2:] != (3, 3):
            raise AssertionError(f"Prior intrinsics must be [V,3,3], got {tuple(cond_intr.shape)}")
        if cond_extr.ndim != 3:
            raise AssertionError(f"Prior extrinsics must be rank-3, got {tuple(cond_extr.shape)}")
        if cond_extr.shape[-2:] == (4, 4):
            # Some prior runners expose homogeneous world-to-camera transforms. MapAnything only
            # consumes the camera block, so canonicalize those priors here instead of forcing every
            # upstream runner to special-case this adapter.
            cond_extr = cond_extr[:, :3, :]
        elif cond_extr.shape[-2:] != (3, 4):
            raise AssertionError(f"Prior extrinsics must be [V,3,4] or [V,4,4], got {tuple(cond_extr.shape)}")

        cond_depth = None
        if self.conditioning_mode == "cams_and_points":
            if "points" not in prior:
                raise KeyError(f"MapAnything {self.conditioning_mode} mode requires prior world points.")
            prior_points = torch.as_tensor(prior["points"]).detach().cpu().float()
            if prior_points.ndim != 4 or prior_points.shape[-1] != 3:
                raise AssertionError(f"Prior points must be [V,H,W,3], got {tuple(prior_points.shape)}")
            prior_mask_raw = prior.get("mask")
            if prior_mask_raw is None:
                prior_mask = torch.isfinite(prior_points).all(dim=-1)
            else:
                prior_mask = torch.as_tensor(prior_mask_raw).detach().cpu().bool()
            cond_depth = world_points_to_depth_map(
                prior_points,
                cond_extr,
                prior_mask,
            )

        cond_intr_np = cond_intr[:, None].numpy()
        # MapAnything's explicit depth_z API requires a camera frame. The active
        # conditioned surface therefore exposes only a true camera-only ablation
        # and a camera+depth ablation.
        cond_extr_np = cond_extr[:, None].numpy()
        cond_depth_np = None if cond_depth is None else cond_depth[:, None, :, :, None].numpy()
        return cond_intr_np, cond_extr_np, cond_depth_np

    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        prior = self.prior_runner.predict(batch)
        cond_intrs, cond_extrs, cond_depths = self._extract_conditioning(prior)
        outputs = self._run_estimator(
            batch,
            conditioning_intrs=cond_intrs,
            conditioning_extrs=cond_extrs,
            conditioning_depths=cond_depths,
            conditioning_tag=self.conditioning_cache_tag,
            conditioning_is_metric_scale=False,
        )
        out = self._prediction_from_outputs(outputs, batch)
        # Carry the prior's scaffold fields so the eval can report the
        # outside-support (N) breakdown, matching every other scaffold-consuming row.
        from .dummy4 import _GEOM_RESULT_KEYS

        for key in ("dlt_points", "dlt_mask", *_GEOM_RESULT_KEYS):
            if key in prior and key not in out:
                out[key] = prior[key]
        return out

    def close(self) -> None:
        self.prior_runner.close()
