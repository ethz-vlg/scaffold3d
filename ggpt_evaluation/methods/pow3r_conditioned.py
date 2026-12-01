from __future__ import annotations

from typing import Any, Dict

import torch

from dust3r.utils.geometry import normalize_centered_intrinsics_to_opencv
from ggpt_evaluation.utils.dga import run_dga_free_cameras, run_dga_with_fixed_cameras, stable_dga_seed
from ggpt_evaluation.utils.geometry import closed_form_inverse_se3
from ggpt_evaluation.utils.pow3r_official import build_pow3r_pair_preds

from .abstract import ModelRunner
from .fixed_camera_dc_support import extract_fixed_camera_prior_payload
from .ggpt_feedforward import world_points_to_depth_map


def _select_prior_dlt_scores_internal(prior: Dict[str, Any], dlt_mask: torch.Tensor) -> torch.Tensor | None:
    scores = prior.get("dlt_scores_internal")
    if scores is not None:
        out = torch.as_tensor(scores).detach().cpu().float()
        if out.shape != dlt_mask.shape:
            raise AssertionError(
                f"Prior dlt_scores_internal must match [V,H,W], got {tuple(out.shape)} vs {tuple(dlt_mask.shape)}"
            )
        return out
    variants = prior.get("dlt_score_variants_internal")
    if not isinstance(variants, dict):
        return None
    default_key = str(prior.get("dlt_score_default_key", "reproj_inv1p"))
    if default_key in variants:
        out = torch.as_tensor(variants[default_key]).detach().cpu().float()
    elif "reproj_inv1p" in variants:
        out = torch.as_tensor(variants["reproj_inv1p"]).detach().cpu().float()
    else:
        return None
    if out.shape != dlt_mask.shape:
        raise AssertionError(
            f"Prior DLT score variant must match [V,H,W], got {tuple(out.shape)} vs {tuple(dlt_mask.shape)}"
        )
    return out


class ConditionedPow3RRunner(ModelRunner):
    def __init__(
            self,
            *,
            name: str,
            model: torch.nn.Module,
            device: torch.device,
            prior_runner: ModelRunner,
            conditioning_mode: str,
            final_dga_mode: str = "free",
            dlt_anchor_weight: float = 0.0,
    ):
        self.name = str(name)
        self.model = model
        self.device = device
        self.prior_runner = prior_runner
        mode = str(conditioning_mode).strip()
        if mode not in {"cams", "points", "cams_and_points"}:
            raise ValueError(f"Unsupported Pow3R conditioning mode: {conditioning_mode!r}")
        self.conditioning_mode = mode
        final_mode = str(final_dga_mode).strip().lower()
        if final_mode not in {"free", "fixed"}:
            raise ValueError(f"Unsupported Pow3R final DGA mode: {final_dga_mode!r}")
        self.final_dga_mode = final_mode
        self.dlt_anchor_weight = float(dlt_anchor_weight)
        if self.final_dga_mode == "free" and abs(self.dlt_anchor_weight) > 1e-12:
            raise ValueError("Free-camera conditioned Pow3R does not support a nonzero DLT anchor weight.")

    def _extract_conditioning(
            self,
            prior: Dict[str, Any],
    ) -> Dict[str, torch.Tensor | None]:
        dlt_points, dlt_mask, cond_extr_w2c, cond_intr = extract_fixed_camera_prior_payload(
            prior,
            label="Conditioned Pow3R",
        )

        cond_pose_c2w = None
        if self.conditioning_mode in {"cams", "cams_and_points"}:
            cond_pose_c2w = closed_form_inverse_se3(cond_extr_w2c).detach().cpu().float()

        cond_depth = None
        if self.conditioning_mode in {"points", "cams_and_points"}:
            cond_depth = world_points_to_depth_map(
                dlt_points,
                cond_extr_w2c,
                dlt_mask,
            ).detach().cpu().float()
        return {
            "cond_intr": cond_intr,
            "cond_extr_w2c": cond_extr_w2c,
            "cond_pose_c2w": cond_pose_c2w,
            "cond_depth": cond_depth,
            "dlt_points_internal": dlt_points,
            "dlt_mask_internal": dlt_mask,
            "dlt_scores_internal": _select_prior_dlt_scores_internal(prior, dlt_mask),
        }

    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        prior = self.prior_runner.predict(batch)
        guidance = self._extract_conditioning(prior)
        cond_intr = guidance["cond_intr"]
        cond_extr_w2c = guidance["cond_extr_w2c"]
        cond_pose_c2w = guidance["cond_pose_c2w"]
        cond_depth = guidance["cond_depth"]
        dlt_points_internal = guidance["dlt_points_internal"]
        dlt_mask_internal = guidance["dlt_mask_internal"]
        dlt_scores_internal = guidance["dlt_scores_internal"]

        images_model = torch.as_tensor(batch["images"]).detach().cpu().float()
        if images_model.ndim != 4 or images_model.shape[-1] != 3:
            raise AssertionError(f"Pow3R images must be [V,H,W,3], got {tuple(images_model.shape)}")
        num_views = int(images_model.shape[0])
        if num_views < 2:
            raise AssertionError(f"Conditioned Pow3R requires at least 2 views, got {num_views}")
        height = int(images_model.shape[1])
        width = int(images_model.shape[2])
        if height > width:
            raise AssertionError(f"Conditioned Pow3R expects landscape inputs, got {(height, width)}")
        if (height % 16) != 0 or (width % 16) != 0:
            raise AssertionError(f"Conditioned Pow3R expects eval size divisible by 16, got {(height, width)}")

        views = []
        for view_idx in range(num_views):
            img_t = images_model[view_idx].permute(2, 0, 1).contiguous()
            img_t = (img_t - 0.5) / 0.5
            view = {
                "img": img_t.unsqueeze(0).to(self.device),
                "true_shape": torch.as_tensor([[height, width]], dtype=torch.int64, device=self.device),
                "orig_shape": torch.as_tensor([height, width], dtype=torch.int64),
                "camera_intrinsics": cond_intr[view_idx:view_idx + 1].to(self.device).float(),
            }
            if cond_pose_c2w is not None:
                view["camera_pose"] = cond_pose_c2w[view_idx:view_idx + 1].to(self.device).float()
            if cond_depth is not None:
                view["depthmap"] = cond_depth[view_idx:view_idx + 1].to(self.device).float()
            views.append(view)

        pair_preds = {}
        with torch.no_grad():
            for i in range(num_views):
                for j in range(i + 1, num_views):
                    pair_preds[(i, j)] = build_pow3r_pair_preds(self.model, views[i], views[j])

        if self.final_dga_mode == "fixed":
            dga_out = run_dga_with_fixed_cameras(
                pair_preds=pair_preds,
                fixed_camera_extrinsics_w2c=cond_extr_w2c,
                fixed_camera_intrinsics=cond_intr,
                dlt_mask_internal=dlt_mask_internal,
                dlt_points_internal=dlt_points_internal,
                dlt_scores_internal=dlt_scores_internal,
                conf_guidance_mode="none",
                dlt_anchor_weight=float(self.dlt_anchor_weight),
                dga_seed=stable_dga_seed(
                    "pow3r-conditioned-fixedcam-dga",
                    self.name,
                    batch.get("dataset_name", "ggpt"),
                    batch.get("seq_name", "seq"),
                    height,
                    width,
                ),
                device=self.device,
                verbose=False,
            )
        else:
            dga_out = run_dga_free_cameras(
                pair_preds=pair_preds,
                dga_seed=stable_dga_seed(
                    "pow3r-conditioned-freecam-dga",
                    self.name,
                    batch.get("dataset_name", "ggpt"),
                    batch.get("seq_name", "seq"),
                    height,
                    width,
                ),
                device=self.device,
                verbose=False,
            )
        points = dga_out["points_internal"].detach().cpu().float().clone()
        intrinsics = normalize_centered_intrinsics_to_opencv(
            dga_out["camera_intrinsics_internal"].detach().float(),
            height,
            width,
        ).detach().cpu().float()
        out = {
            "points": points,
            "mask": torch.isfinite(points).all(dim=-1),
            "camera_extrinsics": dga_out["camera_extrinsics_w2c"].detach().cpu().float(),
            "camera_intrinsics": intrinsics,
        }
        if self.final_dga_mode == "fixed":
            out["dlt_points"] = dlt_points_internal.detach().cpu().float()
            out["dlt_mask"] = dlt_mask_internal.detach().cpu().bool()
        return out

    def close(self) -> None:
        self.prior_runner.close()
