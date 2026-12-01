from __future__ import annotations

from typing import Any, Dict

import torch

from dust3r.utils.geometry import normalize_centered_intrinsics_to_opencv
from ggpt_evaluation.utils.benchmark_weights import PI3X_REVISION
from ggpt_evaluation.utils.geometry import closed_form_inverse_se3
from .abstract import ModelRunner
from .common import (
    _assert_batch_intrinsics_centered,
    _resize_rgb_hw_last_lanczos,
    _temporary_pi3_curope_shim,
)
from .ggpt_feedforward import _target_14_multiple, run_pi3_feedforward, world_points_to_depth_map
from .ggpt_pipeline import _GEOM_RESULT_KEYS, GgptPipelineRunner


class ConditionedPi3XRunner(ModelRunner):
    """Pi3X conditioned on an EXTERNAL scaffold (e.g. the ours-scaffold
    ggpt_dlt_h10dga_11 prior), unlike the pi3x_with_* rows whose scaffold is
    chained from Pi3X's own feedforward. Built so the paper's
    "same dataset-specific SfM scaffold" protocol holds for Pi3X too.

    The prior runner does all the heavy lifting (matching/BA/DLT, disk-cached
    with its own identity); the Pi3X forward itself is cheap and not cached.
    """

    def __init__(
            self,
            *,
            name: str,
            device: torch.device,
            prior_runner: ModelRunner,
            use_points: bool,
            freeze_cams: bool = False,
            pi3x_checkpoint: str | None = None,
    ):
        self.name = str(name)
        self.device = device
        self.prior_runner = prior_runner
        self.use_points = bool(use_points)
        # Pi3X has no upstream option to keep the conditioning cameras fixed —
        # its camera head always re-predicts. freeze_cams is the eval-time
        # equivalent: strip the predicted cameras off the pointmaps, apply one
        # median gauge scale (scaffold depth / predicted depth over conditioned
        # support), and recompose with the scaffold cameras (see predict()).
        self.freeze_cams = bool(freeze_cams)
        if self.freeze_cams and not self.use_points:
            raise ValueError(
                "freeze_cams requires use_points: the gauge scale is estimated from the "
                "conditioned scaffold depth, and without it the recomposition is the "
                "known-collapsing unscaled variant."
            )
        self.pi3x_checkpoint = None if pi3x_checkpoint is None else str(pi3x_checkpoint)
        # Duck-typed attributes so run_pi3_feedforward (written against
        # GgptPipelineRunner) works on this runner as-is.
        self.runtime_init_backend = "pi3x"
        with _temporary_pi3_curope_shim():
            from pi3.models.pi3x import Pi3X

            model = Pi3X.from_pretrained("yyfz233/Pi3X", revision=PI3X_REVISION)
            if self.pi3x_checkpoint is not None:
                ckpt = torch.load(self.pi3x_checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model"], strict=True)
                del ckpt
            self.ff_model = model.to(device).eval()

    _resize_hw_last_tensor = staticmethod(GgptPipelineRunner._resize_hw_last_tensor)
    _resize_intrinsics = staticmethod(GgptPipelineRunner._resize_intrinsics)
    run_pi3_feedforward = run_pi3_feedforward

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        _assert_batch_intrinsics_centered(batch)
        prior = self.prior_runner.predict(batch)

        images_eval = batch["images"].to(self.device).float()
        eval_h = int(images_eval.shape[1])
        eval_w = int(images_eval.shape[2])
        model_h, model_w = _target_14_multiple(eval_h, eval_w)
        internal_resize = (model_h != eval_h) or (model_w != eval_w)
        images_model = (
            _resize_rgb_hw_last_lanczos(images_eval, model_h, model_w)
            if internal_resize
            else images_eval
        )

        dlt_points_eval = prior["dlt_points"].detach().to(self.device).float()
        dlt_mask_eval = prior["dlt_mask"].detach().to(self.device).bool()
        dlt_extr_eval = prior["camera_extrinsics"].detach().to(self.device).float()
        dlt_intr_eval = prior["camera_intrinsics"].detach().to(self.device).float()
        if internal_resize:
            dlt_points_model = self._resize_hw_last_tensor(dlt_points_eval, model_h, model_w, mode="nearest")
            dlt_mask_model = self._resize_hw_last_tensor(dlt_mask_eval.float(), model_h, model_w, mode="nearest") > 0.5
            dlt_intr_model = self._resize_intrinsics(dlt_intr_eval, eval_h, eval_w, model_h, model_w)
        else:
            dlt_points_model = dlt_points_eval
            dlt_mask_model = dlt_mask_eval
            dlt_intr_model = dlt_intr_eval

        depth_model = None
        if self.use_points:
            depth_model = world_points_to_depth_map(dlt_points_model, dlt_extr_eval, dlt_mask_model)
        poses_c2w_model = closed_form_inverse_se3(dlt_extr_eval).detach().float()

        ff = self.run_pi3_feedforward(
            images_model,
            depths_model=depth_model,
            intrinsics_model=dlt_intr_model,
            poses_c2w_model=poses_c2w_model,
        )

        points_model = ff["points"].detach().to(self.device).float()
        pred_extr = ff["extrinsics"].detach().to(self.device).float()
        if self.freeze_cams:
            # Per view: local = pred_w2c @ points, one GLOBAL gauge scale to move
            # Pi3X's predicted metric gauge onto the scaffold gauge (estimated as
            # the median scaffold-depth / predicted-depth ratio over conditioned
            # support pixels), then world = scaffold_c2w @ (s * local). A naive
            # rigid swap without s collapses: the views shear apart because
            # Pi3X's gauge differs from the scaffold BA gauge.
            ones = torch.ones_like(points_model[..., :1])
            pts_h = torch.cat([points_model, ones], dim=-1)
            local_model = torch.einsum("vij,vhwj->vhwi", pred_extr[:, :3, :], pts_h)
            scale = 1.0
            if depth_model is not None:
                support = dlt_mask_model & (depth_model > 1e-6) & (local_model[..., 2] > 1e-6)
                if int(support.sum().item()) >= 32:
                    ratios = depth_model[support] / local_model[..., 2][support]
                    ratios = ratios[torch.isfinite(ratios) & (ratios > 0)]
                    if int(ratios.numel()) >= 32:
                        scale = float(ratios.median().item())
            scaffold_c2w = closed_form_inverse_se3(dlt_extr_eval)
            local_h = torch.cat([local_model * scale, ones], dim=-1)
            points_model = torch.einsum("vij,vhwj->vhwi", scaffold_c2w[:, :3, :], local_h)
            pred_extr = dlt_extr_eval
        intr_model = normalize_centered_intrinsics_to_opencv(
            ff["intrinsics"].detach().to(self.device).float(),
            model_h,
            model_w,
        )
        if internal_resize:
            points_eval = self._resize_hw_last_tensor(points_model, eval_h, eval_w, mode="nearest")
            intr_eval = self._resize_intrinsics(intr_model, model_h, model_w, eval_h, eval_w)
        else:
            points_eval = points_model
            intr_eval = intr_model

        out: Dict[str, Any] = {
            "points": points_eval.detach().cpu().float(),
            "mask": torch.isfinite(points_eval).all(dim=-1).detach().cpu(),
            "camera_extrinsics": pred_extr.detach().cpu().float(),
            "camera_intrinsics": intr_eval.detach().cpu().float(),
            "images": batch["images"].detach().cpu().float(),
        }
        for key in _GEOM_RESULT_KEYS:
            if key in prior:
                out[key] = prior[key]
        return out

    def close(self) -> None:
        self.prior_runner.close()
