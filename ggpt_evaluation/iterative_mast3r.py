from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ggpt_evaluation.methods import GgptPipelineRunner, ModelRunner, _assert_batch_intrinsics_centered
from ggpt_evaluation.metrics import _assert_intrinsics_hw
from ggpt_evaluation.utils.dga import run_dga_free_cameras, run_dga_with_fixed_cameras, stable_dga_seed
from ggpt_evaluation.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map_torch
from ggpt_evaluation.utils.ggptsfm_cache import build_dlt_cache, build_sparse_cache
from ggpt_evaluation.utils.scaffold_resolution import check_scaffold_resolution
from mast3r.datasets.utils.cropping import extract_correspondences_from_pts3d_multiview


def _required_checkpoint_scaffold_score_variant(model: torch.nn.Module, *, context: str) -> str:
    variant = getattr(model, "_checkpoint_scaffold_score_variant", None)
    if not isinstance(variant, str) or str(variant).strip() == "":
        ckpt_path = getattr(model, "_checkpoint_scaffold_score_variant_ckpt", "<unknown>")
        raise AssertionError(
            f"{context} requires a model loaded from a checkpoint that explicitly declares "
            f"scaffold_score_variant; missing on model from {ckpt_path}."
        )
    return str(variant).strip()


def _select_ggptsfm_score_variant(
        *,
        default_score: torch.Tensor,
        score_variants: Optional[Dict[str, torch.Tensor]],
        requested_variant: str,
        default_key: str,
        context: str,
) -> tuple[torch.Tensor, str]:
    score = default_score.detach().cpu().float().contiguous()
    variant = str(requested_variant).strip() or "cache_default"
    if variant in ("cache_default", "default", str(default_key)):
        return score, str(default_key)
    if variant == "ones":
        return torch.ones_like(score), "ones"
    if not isinstance(score_variants, dict):
        raise AssertionError(
            f"{context} requested score variant {variant!r}, but no score_variants dict was provided."
        )
    available = sorted(str(k) for k in score_variants.keys())
    if variant not in score_variants:
        raise AssertionError(
            f"{context} missing requested GGPTSfM score variant {variant!r}; available={available}"
        )
    selected = torch.as_tensor(score_variants[variant]).detach().cpu().float().contiguous()
    if selected.shape != score.shape:
        raise AssertionError(
            f"{context} score variant shape mismatch for {variant!r}: "
            f"{tuple(selected.shape)} vs {tuple(score.shape)}"
        )
    return selected, variant


def _select_checkpoint_ggptsfm_score_variant(
        *,
        model: torch.nn.Module,
        default_score: torch.Tensor,
        score_variants: Optional[Dict[str, torch.Tensor]],
        default_key: str,
        context: str,
) -> tuple[torch.Tensor, str]:
    variant = _required_checkpoint_scaffold_score_variant(model, context=context)
    return _select_ggptsfm_score_variant(
        default_score=default_score,
        score_variants=score_variants,
        requested_variant=variant,
        default_key=default_key,
        context=context,
    )


def _assert_landscape_hw(true_h: int, true_w: int, *, context: str) -> None:
    if true_w < true_h:
        raise AssertionError(f"{context} expects landscape input, got true_hw={(true_h, true_w)}")


def _safe_debug_name(value: Any) -> str:
    text = str(value)
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)


def _tree_to_detached_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _tree_to_detached_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_tree_to_detached_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_tree_to_detached_cpu(v) for v in value)
    return value


def _maybe_dump_iterative_debug_payload(
        *,
        runner_name: str,
        dataset_name: str,
        seq_name: str,
        stage_name: str,
        payload: Dict[str, Any],
) -> None:
    dump_root = os.getenv("GGPT_DUMP_ITERATIVE_DEBUG_DIR", "").strip()
    if not dump_root:
        return
    out_dir = Path(dump_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = "__".join(
        _safe_debug_name(part)
        for part in (runner_name, dataset_name, seq_name, stage_name)
    ) + ".pt"
    torch.save(_tree_to_detached_cpu(payload), out_dir / filename)


def _iterative_view_resize_crop_meta(in_h: int, in_w: int) -> Dict[str, int | float]:
    scale = 512.0 / float(max(int(in_h), int(in_w)))
    new_w = int(round(int(in_w) * scale))
    new_h = int(round(int(in_h) * scale))
    if new_w % 2 != 0:
        new_w += 1
    if new_h % 2 != 0:
        new_h += 1
    crop_h = new_h - (new_h % 16)
    crop_w = new_w - (new_w % 16)
    top = (new_h - crop_h) // 2
    left = (new_w - crop_w) // 2
    return {
        "new_h": int(new_h),
        "new_w": int(new_w),
        "crop_h": int(crop_h),
        "crop_w": int(crop_w),
        "top": int(top),
        "left": int(left),
    }


def _resize_crop_intrinsics_for_iterative_views(
        intrinsics: torch.Tensor,
        src_h: int,
        src_w: int,
        resize_crop: Dict[str, int | float],
) -> torch.Tensor:
    new_h = int(resize_crop["new_h"])
    new_w = int(resize_crop["new_w"])
    sx = float(new_w) / float(src_w)
    sy = float(new_h) / float(src_h)
    top = int(resize_crop["top"])
    left = int(resize_crop["left"])
    out = intrinsics.detach().cpu().float().clone()
    out[:, 0, :] *= sx
    out[:, 1, :] *= sy
    out[:, 0, 2] = out[:, 0, 2] + 0.5 * (sx - 1.0) - float(left)
    out[:, 1, 2] = out[:, 1, 2] + 0.5 * (sy - 1.0) - float(top)
    _assert_intrinsics_hw(
        out,
        int(resize_crop["crop_h"]),
        int(resize_crop["crop_w"]),
        name="iterative resize+crop intrinsics",
    )
    return out


def _resize_crop_scalar_tensors_for_iterative_views(
        x: torch.Tensor,
        resize_crop: Dict[str, int | float],
        *,
        mode: str = "nearest",
) -> torch.Tensor:
    if x.ndim != 3:
        raise AssertionError(f"x must be [V,H,W], got {tuple(x.shape)}")
    new_h = int(resize_crop["new_h"])
    new_w = int(resize_crop["new_w"])
    crop_h = int(resize_crop["crop_h"])
    crop_w = int(resize_crop["crop_w"])
    top = int(resize_crop["top"])
    left = int(resize_crop["left"])
    x_nchw = x.detach().cpu().float().unsqueeze(1)
    if mode == "nearest":
        y = torch.nn.functional.interpolate(x_nchw, size=(new_h, new_w), mode="nearest")
    else:
        y = torch.nn.functional.interpolate(
            x_nchw,
            size=(new_h, new_w),
            mode=mode,
            align_corners=False,
        )
    return y[:, 0, top:top + crop_h, left:left + crop_w].contiguous()


def _resize_crop_dense_world_tensors_for_iterative_views(
        points: torch.Tensor,
        mask: torch.Tensor,
        resize_crop: Dict[str, int | float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    new_h = int(resize_crop["new_h"])
    new_w = int(resize_crop["new_w"])
    crop_h = int(resize_crop["crop_h"])
    crop_w = int(resize_crop["crop_w"])
    top = int(resize_crop["top"])
    left = int(resize_crop["left"])
    pts = points.detach().cpu().float().permute(0, 3, 1, 2)
    pts = torch.nn.functional.interpolate(pts, size=(new_h, new_w), mode="nearest")
    pts = pts[:, :, top:top + crop_h, left:left + crop_w].permute(0, 2, 3, 1).contiguous()
    msk = mask.detach().cpu().float().unsqueeze(1)
    msk = torch.nn.functional.interpolate(msk, size=(new_h, new_w), mode="nearest")
    msk = (msk[:, :, top:top + crop_h, left:left + crop_w] > 0.5)[:, 0].contiguous()
    return pts, msk


def _debug_tensors_from_iterative_views(
        views: List[Dict[str, Any]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    points = torch.stack([v["pts3d"][0].detach().cpu().float() for v in views], dim=0).contiguous()
    mask = torch.stack([v["valid_mask"][0].detach().cpu().bool() for v in views], dim=0).contiguous()
    images = torch.stack(
        [
            (v["img"][0].detach().cpu().float() * 0.5 + 0.5)
            .clamp(0.0, 1.0)
            .permute(1, 2, 0)
            .contiguous()
            for v in views
        ],
        dim=0,
    )
    return points, mask, images


def _uncrop_resize_dense_world_tensors_from_iterative_views(
        points: torch.Tensor,
        mask: torch.Tensor,
        target_h: int,
        target_w: int,
        resize_crop: Dict[str, int | float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    crop_h = int(resize_crop["crop_h"])
    crop_w = int(resize_crop["crop_w"])
    top = int(resize_crop["top"])
    left = int(resize_crop["left"])
    new_h = int(resize_crop["new_h"])
    new_w = int(resize_crop["new_w"])
    if points.ndim != 4 or points.shape[-1] != 3:
        raise AssertionError(f"points must be [V,H,W,3], got {tuple(points.shape)}")
    if mask.ndim != 3 or mask.shape != points.shape[:3]:
        raise AssertionError(f"mask/points mismatch: {tuple(mask.shape)} vs {tuple(points.shape)}")
    if tuple(points.shape[1:3]) != (crop_h, crop_w):
        raise AssertionError(
            f"points internal crop shape mismatch: {tuple(points.shape[1:3])} vs {(crop_h, crop_w)}"
        )
    V = int(points.shape[0])
    pts_uncropped = torch.zeros((V, new_h, new_w, 3), dtype=torch.float32)
    pts_uncropped[:, top:top + crop_h, left:left + crop_w, :] = points.detach().cpu().float()
    msk_uncropped = torch.zeros((V, new_h, new_w), dtype=torch.bool)
    msk_uncropped[:, top:top + crop_h, left:left + crop_w] = mask.detach().cpu().bool()
    if new_h == int(target_h) and new_w == int(target_w):
        return pts_uncropped.contiguous(), msk_uncropped.contiguous()
    pts = torch.nn.functional.interpolate(
        pts_uncropped.permute(0, 3, 1, 2),
        size=(int(target_h), int(target_w)),
        mode="nearest",
    ).permute(0, 2, 3, 1).contiguous()
    msk = torch.nn.functional.interpolate(
        msk_uncropped.float().unsqueeze(1),
        size=(int(target_h), int(target_w)),
        mode="nearest",
    )
    msk = (msk > 0.5)[:, 0].contiguous()
    return pts, msk


def _uncrop_resize_intrinsics_from_iterative_views(
        intrinsics: torch.Tensor,
        target_h: int,
        target_w: int,
        resize_crop: Dict[str, int | float],
) -> torch.Tensor:
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise AssertionError(f"intrinsics must be [V,3,3], got {tuple(intrinsics.shape)}")
    new_h = int(resize_crop["new_h"])
    new_w = int(resize_crop["new_w"])
    top = int(resize_crop["top"])
    left = int(resize_crop["left"])
    out = intrinsics.detach().cpu().float().clone()
    out[:, 0, 2] = out[:, 0, 2] + float(left)
    out[:, 1, 2] = out[:, 1, 2] + float(top)
    if new_h != int(target_h) or new_w != int(target_w):
        sx = float(target_w) / float(new_w)
        sy = float(target_h) / float(new_h)
        out[:, 0, :] *= sx
        out[:, 1, :] *= sy
        out[:, 0, 2] = out[:, 0, 2] + 0.5 * (sx - 1.0)
        out[:, 1, 2] = out[:, 1, 2] + 0.5 * (sy - 1.0)
    _assert_intrinsics_hw(
        out,
        int(target_h),
        int(target_w),
        name="_uncrop_resize_intrinsics_from_iterative_views intrinsics",
    )
    return out


class IterativePointmapRunner(ModelRunner):
    def __init__(
            self,
            name: str,
            model: torch.nn.Module,
            device: torch.device,
            ggpt_output_dir: str,
            log_to_rerun: bool = False,
            rerun_criterion: torch.nn.Module | None = None,
            precomputed_cache_builder: Callable[[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]] | None = None,
            initial_pred_cache_builder: Callable[
                [Dict[str, torch.Tensor], List[Dict[str, Any]]],
                Dict[tuple[int, int], Dict[str, torch.Tensor]],
            ] | None = None,
            final_alignment: str | None = None,
            final_dga_dlt_anchor_weight: float | None = None,
            build_gt_pair_corres: bool | None = None,
            alignment_verbose: int = 1,
            **loss_of_one_epoch_kwargs,
    ):
        self.name = name
        self.model = model
        self.device = device
        self.ggpt_output_dir = ggpt_output_dir
        self.loss_of_one_epoch_kwargs = loss_of_one_epoch_kwargs
        self.log_to_rerun = log_to_rerun
        self.precomputed_cache_builder = precomputed_cache_builder
        self.initial_pred_cache_builder = initial_pred_cache_builder
        self.alignment_verbose = bool(int(alignment_verbose))
        self.final_alignment = final_alignment
        self.final_dga_dlt_anchor_weight = (
            None if final_dga_dlt_anchor_weight is None else float(final_dga_dlt_anchor_weight)
        )
        if self.final_dga_dlt_anchor_weight is not None and self.final_dga_dlt_anchor_weight < 0.0:
            raise ValueError("final_dga_dlt_anchor_weight must be non-negative.")
        self.build_gt_pair_corres = None if build_gt_pair_corres is None else bool(build_gt_pair_corres)
        if rerun_criterion is None:
            from mast3r.losses import Regr3D
            from dust3r.losses import L21

            rerun_criterion = Regr3D(L21, norm_mode="avg_dis", sky_loss_value=0)
        self.rerun_criterion = rerun_criterion

    def _build_final_dga_cameras(
            self,
            batch: Dict[str, torch.Tensor],
            resize_crop: Dict[str, int | float],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        return None

    def _build_final_dga_guidance(
            self,
            batch: Dict[str, torch.Tensor],
            resize_crop: Dict[str, int | float],
    ) -> Optional[Dict[str, torch.Tensor]]:
        return None

    def _build_final_rerun_sfm_payload(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[Dict[str, Any]]:
        return None

    def _build_final_rerun_dense_dlt_payload(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[Dict[str, Any]]:
        return None

    def _build_final_rerun_sfm_intrinsics(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        return None

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        from dust3r.inference import loss_of_one_batch

        _assert_batch_intrinsics_centered(batch)

        sfm_backend = self.loss_of_one_epoch_kwargs["sfm_backend"]
        if (
                sfm_backend == "ggptsfm-precomputed"
                and self.precomputed_cache_builder is None
        ):
            raise AssertionError(
                "ggptsfm-precomputed requires a per-view scaffold cache builder."
            )

        images_np = (batch["images"].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        intrs_np = batch["intrinsics"].cpu().numpy()
        depths_np = batch["depths"].cpu().numpy()
        extrs_np = batch["extrinsics"].cpu().numpy()
        dataset_name = batch.get("dataset_name", "ggpt")
        seq_name = batch.get("seq_name", "seq")
        if len({im.shape[:2] for im in images_np}) != 1:
            raise AssertionError("Iterative runner expects same image size.")

        in_h, in_w = images_np[0].shape[:2]
        resize_crop = _iterative_view_resize_crop_meta(in_h, in_w)
        new_w = int(resize_crop["new_w"])
        new_h = int(resize_crop["new_h"])
        crop_h = int(resize_crop["crop_h"])
        crop_w = int(resize_crop["crop_w"])
        check_scaffold_resolution(self.model, crop_h, crop_w)
        top = int(resize_crop["top"])
        left = int(resize_crop["left"])

        views = []
        for v in range(images_np.shape[0]):
            img_v = cv2.resize(images_np[v], (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            img_v = img_v[top:top + crop_h, left:left + crop_w]
            Hc, Wc = img_v.shape[:2]
            _assert_landscape_hw(Hc, Wc, context="IterativePointmapRunner.predict")
            img_t = torch.from_numpy(img_v).float().permute(2, 0, 1) / 255.0
            img_t = (img_t - 0.5) / 0.5

            K = _resize_crop_intrinsics_for_iterative_views(
                torch.from_numpy(intrs_np[v:v + 1]).float(),
                src_h=in_h,
                src_w=in_w,
                resize_crop=resize_crop,
            )[0]

            depth_v = cv2.resize(depths_np[v], (new_w, new_h), interpolation=cv2.INTER_NEAREST_EXACT)
            depth_v = depth_v[top:top + crop_h, left:left + crop_w]
            valid_v = depth_v > 1e-5
            sky_v = np.zeros_like(valid_v, dtype=bool)
            depth_t = torch.from_numpy(depth_v).float().unsqueeze(0)
            K_gt = K.unsqueeze(0)
            extr_t = torch.from_numpy(extrs_np[v][:3, :]).float().unsqueeze(0)
            pts3d = unproject_depth_map_to_point_map_torch(depth_t, extr_t, K_gt)
            cam_pose = closed_form_inverse_se3(torch.from_numpy(extrs_np[v]).float().unsqueeze(0))
            gt_payload = {
                "pts3d": pts3d,
                "valid_mask": torch.from_numpy(valid_v).bool().unsqueeze(0),
                "sky_mask": torch.from_numpy(sky_v).bool().unsqueeze(0),
                "camera_pose": cam_pose,
                "is_metric_scale": torch.zeros((1,), dtype=torch.bool),
            }

            views.append(
                {
                    "img": img_t.unsqueeze(0).to(self.device),
                    "true_shape": torch.as_tensor(np.int32([[Hc, Wc]]), device=self.device),
                    "camera_intrinsics": K.unsqueeze(0).to(self.device),
                    "dataset": np.array([dataset_name]),
                    "label": np.array([seq_name]),
                    "instance": np.array([f"{v:03d}"]),
                    **gt_payload,
                }
            )

        if len(views) < 2:
            raise ValueError("Iterative runner expects at least 2 views.")
        if self.precomputed_cache_builder is not None:
            cache_list = self.precomputed_cache_builder(batch)
            if len(cache_list) != len(views):
                raise AssertionError(
                    f"precomputed_cache_builder returned {len(cache_list)} views, expected {len(views)}"
                )
            for view_idx, cache_v in enumerate(cache_list):
                if not isinstance(cache_v, dict):
                    raise AssertionError(
                        f"precomputed_cache_builder must return list[dict], got {type(cache_v)} at view {view_idx}"
                    )
                views[view_idx]["scaffold_cache"] = [cache_v]

        pair_corres = {}
        sfm_backend_for_overlap = str(self.loss_of_one_epoch_kwargs.get("sfm_backend", "none"))
        build_gt_pair_corres = (
                sfm_backend_for_overlap in ("gt", "ggptsfm-precomputed")
                and (
                    self.build_gt_pair_corres
                    if self.build_gt_pair_corres is not None
                    else os.getenv("GGPT_BUILD_GT_PAIR_CORRES", "1") == "1"
                )
        )
        if build_gt_pair_corres:
            corr_views = []
            for v in range(len(views)):
                pts3d_v = views[v]["pts3d"][0].detach().cpu().numpy()
                valid_v = views[v]["valid_mask"][0].detach().cpu().numpy().astype(bool)
                depth_valid = valid_v.astype(np.float32)
                corr_views.append(
                    {
                        "pts3d": pts3d_v,
                        "depthmap": depth_valid,
                        "camera_intrinsics": views[v]["camera_intrinsics"][0].detach().cpu().numpy(),
                        "camera_pose": views[v]["camera_pose"][0].detach().cpu().numpy(),
                    }
                )
            pair_corres_np = extract_correspondences_from_pts3d_multiview(
                corr_views,
                target_n_corres=None,
                rng=np.random,
                ret_xy=True,
            )
            for (i, j), entry in pair_corres_np.items():
                if len(entry) < 2:
                    raise AssertionError(f"Invalid pair_corres entry for pair {(i, j)}")
                pos_i_np, pos_j_np = entry[:2]
                pos_i = torch.as_tensor(pos_i_np, dtype=torch.long, device=self.device).unsqueeze(0)
                pos_j = torch.as_tensor(pos_j_np, dtype=torch.long, device=self.device).unsqueeze(0)
                valid = torch.ones((1, pos_i.shape[1]), dtype=torch.bool, device=self.device)
                pair_corres[(int(i), int(j))] = (pos_i, pos_j, valid)
            if len(pair_corres) == 0:
                raise AssertionError("GT backend requires non-empty pair_corres for overlap-aware sparse sampling.")

        initial_pred_cache = None
        if self.initial_pred_cache_builder is not None:
            initial_pred_cache = self.initial_pred_cache_builder(batch, views)
            if not isinstance(initial_pred_cache, dict):
                raise AssertionError(
                    f"initial_pred_cache_builder must return dict[(i,j)->pair_pred], got {type(initial_pred_cache)!r}"
                )

        tstmp = time.strftime("%Y%m%d_%H%M%S")
        pred_out = loss_of_one_batch(
            (views, pair_corres if len(pair_corres) > 0 else None),
            model=self.model,
            criterion=self.rerun_criterion,
            device=self.device,
            symmetrize_batch=True,
            use_amp=False,
            ret="pred_cache",
            log_to_rerun=False,
            stream_to_rerun=os.getenv("STREAM_RERUN", "0") == "1",
            rerun_save_path=os.path.join(self.ggpt_output_dir, f"{self.name}_{dataset_name}_{seq_name}__{tstmp}.rrd"),
            initial_pred_cache=initial_pred_cache,
            **self.loss_of_one_epoch_kwargs,
        )
        pred_cache = pred_out["pred_cache"]
        if pred_cache is None:
            raise RuntimeError("No pairwise predictions were cached for alignment.")
        _maybe_dump_iterative_debug_payload(
            runner_name=self.name,
            dataset_name=dataset_name,
            seq_name=seq_name,
            stage_name="pred_cache",
            payload={
                "runner_name": self.name,
                "dataset_name": dataset_name,
                "seq_name": seq_name,
                "pred_cache": pred_cache,
            },
        )

        alignment = str(self.final_alignment or sfm_backend)
        target_h, target_w = batch["images"].shape[1:3]
        resize_crop_meta = {
            "new_h": int(new_h),
            "new_w": int(new_w),
            "crop_h": int(crop_h),
            "crop_w": int(crop_w),
            "top": int(top),
            "left": int(left),
        }
        dga_conf_guidance_mode = "none"
        dlt_anchor_weight = 0.0
        if alignment == "dga-fixedcam-dltmaskmin":
            dga_conf_guidance_mode = "min"
            alignment = "dga-fixedcam"
        elif alignment == "dga-fixedcam-dltmaskzero":
            dga_conf_guidance_mode = "zero"
            alignment = "dga-fixedcam"
        elif alignment == "dga-fixedcam-dltanchor":
            dlt_anchor_weight = (
                float(os.getenv("GGPT_DGA_DLT_ANCHOR_WEIGHT", "1.0"))
                if self.final_dga_dlt_anchor_weight is None
                else self.final_dga_dlt_anchor_weight
            )
            alignment = "dga-fixedcam"
        elif alignment == "dga-freecam-dltanchor":
            dlt_anchor_weight = (
                float(os.getenv("GGPT_DGA_DLT_ANCHOR_WEIGHT", "1.0"))
                if self.final_dga_dlt_anchor_weight is None
                else self.final_dga_dlt_anchor_weight
            )
            alignment = "dga-freecam"

        dlt_scores_eval = torch.zeros((0, 0, 0), dtype=torch.float32)
        dlt_score_default_key = "reproj_inv1p"
        dlt_score_variants_eval: Dict[str, torch.Tensor] = {}
        sfm_points_score_default_key = "reproj_inv1p"
        sfm_points_score_variants_eval: Dict[str, torch.Tensor] = {}

        if alignment in ("dga-fixedcam", "dga-freecam"):
            debug_gt_points_internal = None
            debug_gt_mask_internal = None
            debug_images_internal = None
            if os.getenv("GGPT_DGA_DEBUG_RRD", "").strip():
                debug_gt_points_internal, debug_gt_mask_internal, debug_images_internal = (
                    _debug_tensors_from_iterative_views(views)
                )

            final_dga_guidance = None
            if dga_conf_guidance_mode != "none" or float(dlt_anchor_weight) > 0.0:
                final_dga_guidance = self._build_final_dga_guidance(batch, resize_crop=resize_crop)
                if final_dga_guidance is None:
                    raise AssertionError(
                        "DGA guidance backend requires _build_final_dga_guidance() to provide DLT tensors."
                    )
            if alignment == "dga-fixedcam":
                final_dga_cameras = self._build_final_dga_cameras(batch, resize_crop=resize_crop)
                if final_dga_cameras is None:
                    raise AssertionError(
                        "final backend 'dga-fixedcam' requires fixed cameras from _build_final_dga_cameras()."
                    )
                dga_extrinsics_w2c, dga_intrinsics_internal = final_dga_cameras
                dga_out = run_dga_with_fixed_cameras(
                    pair_preds=pred_cache,
                    fixed_camera_extrinsics_w2c=dga_extrinsics_w2c,
                    fixed_camera_intrinsics=dga_intrinsics_internal,
                    dlt_mask_internal=None if final_dga_guidance is None else final_dga_guidance["dlt_mask_internal"],
                    dlt_points_internal=None if final_dga_guidance is None else final_dga_guidance["dlt_points_internal"],
                    dlt_scores_internal=None if final_dga_guidance is None else final_dga_guidance["dlt_scores_internal"],
                    conf_guidance_mode=dga_conf_guidance_mode,
                    dlt_anchor_weight=dlt_anchor_weight,
                    debug_gt_points_internal=debug_gt_points_internal,
                    debug_gt_mask_internal=debug_gt_mask_internal,
                    debug_images_internal=debug_images_internal,
                    dga_seed=stable_dga_seed(
                        "iterative-final-fixedcam-dga",
                        self.name,
                        dataset_name,
                        seq_name,
                        crop_h,
                        crop_w,
                    ),
                    device=self.device,
                    verbose=self.alignment_verbose,
                )
            else:
                dga_out = run_dga_free_cameras(
                    pair_preds=pred_cache,
                    dlt_mask_internal=None if final_dga_guidance is None else final_dga_guidance["dlt_mask_internal"],
                    dlt_points_internal=None if final_dga_guidance is None else final_dga_guidance["dlt_points_internal"],
                    dlt_scores_internal=None if final_dga_guidance is None else final_dga_guidance["dlt_scores_internal"],
                    conf_guidance_mode=dga_conf_guidance_mode,
                    dlt_anchor_weight=dlt_anchor_weight,
                    debug_gt_points_internal=debug_gt_points_internal,
                    debug_gt_mask_internal=debug_gt_mask_internal,
                    debug_images_internal=debug_images_internal,
                    dga_seed=stable_dga_seed(
                        "iterative-final-freecam-dga",
                        self.name,
                        dataset_name,
                        seq_name,
                        crop_h,
                        crop_w,
                    ),
                    device=self.device,
                    verbose=self.alignment_verbose,
                )
            points, mask = _uncrop_resize_dense_world_tensors_from_iterative_views(
                dga_out["points_internal"],
                dga_out["mask_internal"],
                target_h=target_h,
                target_w=target_w,
                resize_crop=resize_crop_meta,
            )
            _maybe_dump_iterative_debug_payload(
                runner_name=self.name,
                dataset_name=dataset_name,
                seq_name=seq_name,
                stage_name="final_dga",
                payload={
                    "runner_name": self.name,
                    "dataset_name": dataset_name,
                    "seq_name": seq_name,
                    "dga_out": dga_out,
                    "points_eval": points,
                    "mask_eval": mask,
                },
            )
            pred_extrinsics = dga_out["camera_extrinsics_w2c"]
            pred_intrinsics = _uncrop_resize_intrinsics_from_iterative_views(
                dga_out["camera_intrinsics_internal"],
                target_h=target_h,
                target_w=target_w,
                resize_crop=resize_crop_meta,
            )
            rerun_sfm = self._build_final_rerun_sfm_payload(batch)
            if rerun_sfm is None:
                sfm_points = torch.zeros((0, 3), dtype=torch.float32)
                sfm_scores = torch.zeros((0,), dtype=torch.float32)
                sfm_points_score_default_key = "reproj_inv1p"
                sfm_points_score_variants_eval = {}
            else:
                sfm_points = torch.as_tensor(rerun_sfm["points"]).detach().cpu().float().reshape(-1, 3).contiguous()
                sfm_scores = torch.as_tensor(rerun_sfm["score"]).detach().cpu().float().reshape(-1).contiguous()
                sfm_points_score_default_key = str(rerun_sfm.get("score_default_key", "reproj_inv1p"))
                sfm_points_score_variants_eval = {
                    str(name): torch.as_tensor(values).detach().cpu().float().reshape(-1).contiguous()
                    for name, values in (rerun_sfm.get("score_variants") or {}).items()
                }
            rerun_dense_dlt = self._build_final_rerun_dense_dlt_payload(batch)
            if rerun_dense_dlt is None:
                dlt_points_eval = torch.zeros((0, 0, 0, 3), dtype=torch.float32)
                dlt_mask_eval = torch.zeros((0, 0, 0), dtype=torch.bool)
                sfm_points_dense_dlt = torch.zeros((0, 3), dtype=torch.float32)
                dlt_scores_eval = torch.zeros((0, 0, 0), dtype=torch.float32)
                dlt_score_default_key = "reproj_inv1p"
                dlt_score_variants_eval = {}
            else:
                dlt_points_eval = torch.as_tensor(rerun_dense_dlt["points"]).detach().cpu().float().contiguous()
                dlt_mask_eval = torch.as_tensor(rerun_dense_dlt["mask"]).detach().cpu().bool().contiguous()
                if dlt_points_eval.ndim != 4 or dlt_points_eval.shape[-1] != 3:
                    raise AssertionError(
                        f"final rerun dense DLT points must be [V,H,W,3], got {tuple(dlt_points_eval.shape)}"
                    )
                if dlt_mask_eval.ndim != 3 or dlt_mask_eval.shape != dlt_points_eval.shape[:3]:
                    raise AssertionError(
                        f"final rerun dense DLT mask mismatch: {tuple(dlt_mask_eval.shape)} "
                        f"vs {tuple(dlt_points_eval.shape)}"
                    )
                sfm_points_dense_dlt = dlt_points_eval[dlt_mask_eval].reshape(-1, 3)
                sfm_points_dense_dlt = sfm_points_dense_dlt[torch.isfinite(sfm_points_dense_dlt).all(dim=1)]
                dlt_scores_eval = torch.as_tensor(
                    rerun_dense_dlt.get("score", dlt_mask_eval.float())
                ).detach().cpu().float().contiguous()
                if dlt_scores_eval.shape != dlt_mask_eval.shape:
                    raise AssertionError(
                        f"final rerun dense DLT score shape mismatch: {tuple(dlt_scores_eval.shape)} "
                        f"vs {tuple(dlt_mask_eval.shape)}"
                    )
                dlt_score_default_key = str(rerun_dense_dlt.get("score_default_key", "reproj_inv1p"))
                dlt_score_variants_eval = {
                    str(name): torch.as_tensor(values).detach().cpu().float().contiguous()
                    for name, values in (rerun_dense_dlt.get("score_variants") or {}).items()
                }
        else:
            raise ValueError(f"Unsupported final alignment {alignment!r}; select a DGA alignment mode.")

        sfm_camera_intrinsics = self._build_final_rerun_sfm_intrinsics(batch)
        if sfm_camera_intrinsics is not None:
            sfm_camera_intrinsics = sfm_camera_intrinsics.detach().cpu().float().contiguous()
            if sfm_camera_intrinsics.ndim != 3 or tuple(sfm_camera_intrinsics.shape[1:]) != (3, 3):
                raise AssertionError(
                    f"final rerun sfm intrinsics must be [V,3,3], got {tuple(sfm_camera_intrinsics.shape)}"
                )

        return {
            "points": points,
            "mask": mask,
            "camera_extrinsics": pred_extrinsics,
            "camera_intrinsics": pred_intrinsics,
            "sfm_camera_intrinsics": sfm_camera_intrinsics,
            "dlt_points": dlt_points_eval,
            "dlt_mask": dlt_mask_eval,
            "dlt_scores": dlt_scores_eval,
            "dlt_score_default_key": dlt_score_default_key,
            "dlt_score_variants": dlt_score_variants_eval,
            "sfm_points": sfm_points,
            "sfm_points_score": sfm_scores,
            "sfm_points_score_default_key": sfm_points_score_default_key,
            "sfm_points_score_variants": sfm_points_score_variants_eval,
            "sfm_points_dense_dlt": sfm_points_dense_dlt,
        }


class IterativeGgptSfmRunner(IterativePointmapRunner):
    def __init__(
            self,
            name: str,
            model: torch.nn.Module,
            device: torch.device,
            ggpt_output_dir: str,
            ggptsfm_variant: str,
            ggpt_cache_mode: str = "ggpt_post",
            ggpt_init_backend: str = "vggt",
            ggpt_init_model_override: Optional[torch.nn.Module] = None,
            ba_camera_type: str = "PINHOLE",
            ba_shared_camera: bool = False,
            dlt_reproj_min: float | None = None,
            match_cycle_min: float | None = None,
            match_score_min: float | None = None,
            gt_sfm_geo_input: bool = False,
            gt_points_at_dlt_support: bool = False,
            romav2_fullres_matching: bool = False,
            **loss_of_one_epoch_kwargs,
    ):
        if ggptsfm_variant not in ("sparse", "dlt"):
            raise ValueError(f"Unsupported ggptsfm_variant={ggptsfm_variant!r}")
        if ggpt_cache_mode not in ("ggpt_post", "ggpt_post_no_gt_input_filters", "ggpt_dlt"):
            raise ValueError(f"Unsupported ggpt_cache_mode={ggpt_cache_mode!r}")
        self.ggptsfm_variant = ggptsfm_variant
        self.ggpt_cache_mode = str(ggpt_cache_mode)
        ggpt_cache_root = str((Path(ggpt_output_dir).resolve() / "cache"))
        self.ggpt_runner = GgptPipelineRunner(
            mode=self.ggpt_cache_mode,
            device=device,
            disk_cache_root=ggpt_cache_root,
            init_backend=str(ggpt_init_backend),
            init_model_override=ggpt_init_model_override,
            ba_camera_type=str(ba_camera_type),
            ba_shared_camera=bool(ba_shared_camera),
            dlt_reproj_min=dlt_reproj_min,
            match_cycle_min=match_cycle_min,
            match_score_min=match_score_min,
            gt_mask_geo_input=bool(gt_sfm_geo_input),
            gt_sfm_geo_input=bool(gt_sfm_geo_input),
            gt_points_at_dlt_support=gt_points_at_dlt_support,
            romav2_fullres_matching=romav2_fullres_matching,
        )
        self._post_last_key: Tuple[Any, ...] | None = None
        self._post_last_result: Dict[str, torch.Tensor] | None = None
        super().__init__(
            name=name,
            model=model,
            device=device,
            ggpt_output_dir=ggpt_output_dir,
            precomputed_cache_builder=self._build_live_cache,
            **loss_of_one_epoch_kwargs,
        )

    def _scene_key(self, batch: Dict[str, torch.Tensor]) -> Tuple[str, str, int, int]:
        return (
            str(batch.get("dataset_name", "unknown")),
            str(batch.get("seq_name", "unknown")),
            int(batch["images"].shape[1]),
            int(batch["images"].shape[2]),
        )

    def _ggpt_cache_result(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        key = self._scene_key(batch)
        if self._post_last_key == key and self._post_last_result is not None:
            return self._post_last_result
        if self.ggpt_cache_mode in ("ggpt_post", "ggpt_post_no_gt_input_filters"):
            cache: Dict[str, Dict[str, torch.Tensor]] = {}
            self.ggpt_runner.build_post_prediction(batch, cache)
            result = cache[self.ggpt_runner.post_cache_name()]
        else:
            result = self.ggpt_runner.predict(batch)
        self._post_last_key = key
        self._post_last_result = result
        return result

    def _build_live_cache(self, batch: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        result = self._ggpt_cache_result(batch)
        src_h = int(batch["images"].shape[1])
        src_w = int(batch["images"].shape[2])
        resize_crop = _iterative_view_resize_crop_meta(src_h, src_w)
        intr_iter = _resize_crop_intrinsics_for_iterative_views(
            result["camera_intrinsics"],
            src_h=src_h,
            src_w=src_w,
            resize_crop=resize_crop,
        )
        image_hw = (int(resize_crop["crop_h"]), int(resize_crop["crop_w"]))
        _assert_landscape_hw(image_hw[0], image_hw[1], context="IterativeGgptSfmRunner._build_live_cache")
        true_shapes = torch.as_tensor(
            [[image_hw[0], image_hw[1]]] * int(result["camera_extrinsics"].shape[0]),
            dtype=torch.int64,
        )
        if self.ggptsfm_variant == "sparse":
            sfm_points_score_selected, sfm_points_score_selected_key = _select_checkpoint_ggptsfm_score_variant(
                model=self.model,
                default_score=result["sfm_points_score"],
                score_variants=result.get("sfm_points_score_variants"),
                default_key=str(result.get("sfm_points_score_default_key", "reproj_inv1p")),
                context="IterativeGgptSfmRunner sparse live cache",
            )
            return build_sparse_cache(
                sfm_points_world=result["sfm_points"],
                sfm_points_score=sfm_points_score_selected,
                score_default_key=sfm_points_score_selected_key,
                extrinsics=result["camera_extrinsics"],
                intrinsics=intr_iter,
                true_shapes=true_shapes,
                score_variants=result.get("sfm_points_score_variants"),
            )
        dlt_points_iter, dlt_mask_iter = _resize_crop_dense_world_tensors_for_iterative_views(
            result["dlt_points"],
            result["dlt_mask"],
            resize_crop=resize_crop,
        )
        dlt_scores_iter = _resize_crop_scalar_tensors_for_iterative_views(
            result["dlt_scores"],
            resize_crop=resize_crop,
            mode="nearest",
        ).detach().cpu().float()
        dlt_score_variants_iter = {
            str(name): _resize_crop_scalar_tensors_for_iterative_views(
                vv,
                resize_crop=resize_crop,
                mode="nearest",
            ).detach().cpu().float()
            for name, vv in (result.get("dlt_score_variants") or {}).items()
        }
        dlt_scores_iter, dlt_scores_selected_key = _select_checkpoint_ggptsfm_score_variant(
            model=self.model,
            default_score=dlt_scores_iter,
            score_variants=dlt_score_variants_iter,
            default_key=str(result.get("dlt_score_default_key", "reproj_inv1p")),
            context="IterativeGgptSfmRunner dense live cache",
        )
        return build_dlt_cache(
            dlt_points=dlt_points_iter,
            dlt_mask=dlt_mask_iter,
            dlt_scores=dlt_scores_iter,
            score_default_key=dlt_scores_selected_key,
            extrinsics=result["camera_extrinsics"],
            intrinsics=intr_iter,
            true_shapes=true_shapes,
            score_variants=dlt_score_variants_iter,
        )

    def _build_final_dga_cameras(
            self,
            batch: Dict[str, torch.Tensor],
            resize_crop: Dict[str, int | float],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        result = self._ggpt_cache_result(batch)
        src_h = int(batch["images"].shape[1])
        src_w = int(batch["images"].shape[2])
        intr_iter = _resize_crop_intrinsics_for_iterative_views(
            result["camera_intrinsics"],
            src_h=src_h,
            src_w=src_w,
            resize_crop=resize_crop,
        ).detach().cpu().float()
        return result["camera_extrinsics"].detach().cpu().float().clone(), intr_iter

    def _build_final_dga_guidance(
            self,
            batch: Dict[str, torch.Tensor],
            resize_crop: Dict[str, int | float],
    ) -> Optional[Dict[str, torch.Tensor]]:
        result = self._ggpt_cache_result(batch)
        dlt_points_internal, dlt_mask_internal = _resize_crop_dense_world_tensors_for_iterative_views(
            result["dlt_points"],
            result["dlt_mask"],
            resize_crop=resize_crop,
        )
        dlt_scores_internal = _resize_crop_scalar_tensors_for_iterative_views(
            result["dlt_scores"],
            resize_crop=resize_crop,
            mode="nearest",
        )
        dlt_score_variants_internal = {
            str(name): _resize_crop_scalar_tensors_for_iterative_views(
                vv,
                resize_crop=resize_crop,
                mode="nearest",
            ).detach().cpu().float().contiguous()
            for name, vv in (result.get("dlt_score_variants") or {}).items()
        }
        dlt_scores_internal, _ = _select_checkpoint_ggptsfm_score_variant(
            model=self.model,
            default_score=dlt_scores_internal,
            score_variants=dlt_score_variants_internal,
            default_key=str(result.get("dlt_score_default_key", "reproj_inv1p")),
            context="IterativeGgptSfmRunner final DGA guidance",
        )
        dlt_scores_internal = dlt_scores_internal.detach().cpu().float().contiguous()
        dlt_scores_internal[~dlt_mask_internal] = 0.0
        return {
            "dlt_points_internal": dlt_points_internal.detach().cpu().float().contiguous(),
            "dlt_mask_internal": dlt_mask_internal.detach().cpu().bool().contiguous(),
            "dlt_scores_internal": dlt_scores_internal,
        }

    def _build_final_rerun_sfm_payload(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[Dict[str, Any]]:
        result = self._ggpt_cache_result(batch)
        dlt_pts = result["dlt_points"].detach().cpu().float()
        dlt_mask = result["dlt_mask"].detach().cpu().bool()
        dlt_scores = result["dlt_scores"].detach().cpu().float()
        if dlt_pts.ndim != 4 or dlt_pts.shape[-1] != 3:
            raise AssertionError(f"GGPT DLT points must be [V,H,W,3], got {tuple(dlt_pts.shape)}")
        if dlt_mask.ndim != 3 or dlt_mask.shape != dlt_pts.shape[:3]:
            raise AssertionError(
                f"GGPT DLT mask shape mismatch: {tuple(dlt_mask.shape)} vs {tuple(dlt_pts.shape)}"
            )
        if dlt_scores.shape != dlt_mask.shape:
            raise AssertionError(
                f"GGPT DLT score shape mismatch: {tuple(dlt_scores.shape)} vs {tuple(dlt_mask.shape)}"
            )
        keep = dlt_mask & torch.isfinite(dlt_pts).all(dim=-1) & torch.isfinite(dlt_scores)
        if keep.any() is False:
            return (
                torch.zeros((0, 3), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.float32),
            )
        selected_scores, _ = _select_checkpoint_ggptsfm_score_variant(
            model=self.model,
            default_score=dlt_scores,
            score_variants=result.get("dlt_score_variants"),
            default_key=str(result.get("dlt_score_default_key", "reproj_inv1p")),
            context="IterativeGgptSfmRunner final rerun dense DLT",
        )
        return {
            "points": dlt_pts[keep].reshape(-1, 3).contiguous(),
            "score": selected_scores[keep].reshape(-1).contiguous(),
            "score_default_key": str(result.get("dlt_score_default_key", "reproj_inv1p")),
            "score_variants": {
                str(name): torch.as_tensor(values)[keep].reshape(-1).detach().cpu().float().contiguous()
                for name, values in (result.get("dlt_score_variants") or {}).items()
            },
        }

    def _build_final_rerun_dense_dlt_payload(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[Dict[str, Any]]:
        result = self._ggpt_cache_result(batch)
        return {
            "points": result["dlt_points"].detach().cpu().float().contiguous(),
            "mask": result["dlt_mask"].detach().cpu().bool().contiguous(),
            "score": result["dlt_scores"].detach().cpu().float().contiguous(),
            "score_default_key": str(result.get("dlt_score_default_key", "reproj_inv1p")),
            "score_variants": {
                str(name): torch.as_tensor(values).detach().cpu().float().contiguous()
                for name, values in (result.get("dlt_score_variants") or {}).items()
            },
        }

    def _build_final_rerun_sfm_intrinsics(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        result = self._ggpt_cache_result(batch)
        sfm_intr = result.get("sfm_camera_intrinsics")
        if sfm_intr is None:
            return None
        return sfm_intr.detach().cpu().float().contiguous()


class IterativeSelfBootstrapRunner(IterativePointmapRunner):
    def __init__(
            self,
            name: str,
            model: torch.nn.Module,
            device: torch.device,
            ggpt_output_dir: str,
            ggptsfm_variant: str = "dlt",
            bootstrap_init_backend: str = "h10dga",
            bootstrap_init_model_override: Optional[torch.nn.Module] = None,
            ba_camera_type: str = "PINHOLE",
            ba_shared_camera: bool = False,
            dlt_reproj_min: float | None = None,
            match_cycle_min: float | None = None,
            match_score_min: float | None = None,
            gt_sfm_geo_input: bool = False,
            gt_points_at_dlt_support: bool = False,
            romav2_fullres_matching: bool = False,
            **loss_of_one_epoch_kwargs,
    ):
        if bootstrap_init_backend not in (
            "vggt",
            "pi3",
            "pi3x",
            "mapanything",
            "h10dga",
            "pow3r",
            "mast3r",
            "dust3r",
            "mast3rsfm",
        ):
            raise ValueError(
                f"Unsupported bootstrap_init_backend={bootstrap_init_backend!r}; "
                "expected 'vggt', 'pi3', 'pi3x', 'mapanything', 'h10dga', 'pow3r', 'mast3r', 'dust3r', "
                "or 'mast3rsfm'."
            )
        if ggptsfm_variant not in ("sparse", "dlt"):
            raise ValueError(f"Unsupported ggptsfm_variant={ggptsfm_variant!r}")
        self.ggptsfm_variant = str(ggptsfm_variant)
        self.bootstrap_init_backend = str(bootstrap_init_backend)
        self.ba_camera_type = str(ba_camera_type)
        self.ba_shared_camera = bool(ba_shared_camera)
        self.romav2_fullres_matching = bool(romav2_fullres_matching)
        self.gt_sfm_geo_input = bool(gt_sfm_geo_input)
        ggpt_cache_root = str((Path(ggpt_output_dir).resolve() / "cache"))
        self._bootstrap_init_model = (
            None if bootstrap_init_model_override is None else bootstrap_init_model_override.to(device).eval()
        )
        super().__init__(
            name=name,
            model=model,
            device=device,
            ggpt_output_dir=ggpt_output_dir,
            precomputed_cache_builder=self._build_live_cache,
            **loss_of_one_epoch_kwargs,
        )
        self._final_dga_runner = GgptPipelineRunner(
            mode="ggpt_dlt",
            device=device,
            disk_cache_root=ggpt_cache_root,
            init_backend=self.bootstrap_init_backend,
            init_model_override=self._bootstrap_init_model,
            ba_camera_type=self.ba_camera_type,
            ba_shared_camera=self.ba_shared_camera,
            dlt_reproj_min=dlt_reproj_min,
            match_cycle_min=match_cycle_min,
            match_score_min=match_score_min,
            gt_mask_geo_input=self.gt_sfm_geo_input,
            gt_sfm_geo_input=self.gt_sfm_geo_input,
            gt_points_at_dlt_support=gt_points_at_dlt_support,
            romav2_fullres_matching=self.romav2_fullres_matching,
        )
        self._final_dga_last_key: Tuple[Any, ...] | None = None
        self._final_dga_last_result: Dict[str, torch.Tensor] | None = None

    def _scene_key(self, batch: Dict[str, torch.Tensor]) -> Tuple[str, str, int, int]:
        return (
            str(batch.get("dataset_name", "unknown")),
            str(batch.get("seq_name", "unknown")),
            int(batch["images"].shape[1]),
            int(batch["images"].shape[2]),
        )

    def _ensure_final_dga_cache(self, batch: Dict[str, torch.Tensor]) -> None:
        key = self._scene_key(batch)
        if self._final_dga_last_key == key and self._final_dga_last_result is not None:
            return
        dlt = self._final_dga_runner.predict(batch)
        dlt_points = dlt.get("dlt_points", dlt.get("points"))
        dlt_mask = dlt.get("dlt_mask", dlt.get("mask"))
        camera_extrinsics = dlt.get("camera_extrinsics")
        camera_intrinsics = dlt.get("camera_intrinsics")
        sfm_camera_intrinsics = dlt.get("sfm_camera_intrinsics")
        sfm_points = dlt.get("sfm_points")
        sfm_points_score = dlt.get("sfm_points_score")
        sfm_points_score_variants_raw = dlt.get("sfm_points_score_variants")
        sfm_points_score_default_key = str(dlt.get("sfm_points_score_default_key", "reproj_inv1p"))
        if dlt_points is None or dlt_mask is None or camera_extrinsics is None or camera_intrinsics is None:
            raise AssertionError(
                "final DGA cache requires DLT points/mask and camera extrinsics/intrinsics from the selected ggpt_dlt bootstrap runner"
            )
        dlt_points = dlt_points.detach().cpu().float().contiguous()
        dlt_mask = dlt_mask.detach().cpu().bool().contiguous()
        camera_extrinsics = camera_extrinsics.detach().cpu().float().contiguous()
        camera_intrinsics = camera_intrinsics.detach().cpu().float().contiguous()
        if dlt_points.ndim != 4 or dlt_points.shape[-1] != 3:
            raise AssertionError(f"final DGA DLT points must be [V,H,W,3], got {tuple(dlt_points.shape)}")
        if dlt_mask.ndim != 3 or dlt_mask.shape != dlt_points.shape[:3]:
            raise AssertionError(f"final DGA DLT mask mismatch: {tuple(dlt_mask.shape)} vs {tuple(dlt_points.shape)}")
        if camera_intrinsics.ndim != 3 or camera_intrinsics.shape[1:] != (3, 3):
            raise AssertionError(f"final DGA intrinsics must be [V,3,3], got {tuple(camera_intrinsics.shape)}")
        if camera_extrinsics.ndim != 3 or camera_extrinsics.shape[1:] not in ((3, 4), (4, 4)):
            raise AssertionError(
                f"final DGA extrinsics must be [V,3,4] or [V,4,4], got {tuple(camera_extrinsics.shape)}"
            )
        dlt_scores = dlt.get("dlt_scores")
        dlt_score_variants_raw = dlt.get("dlt_score_variants")
        dlt_score_default_key = str(dlt.get("dlt_score_default_key", "reproj_inv1p"))
        if dlt_scores is None:
            dlt_scores = torch.ones(dlt_mask.shape, dtype=torch.float32)
            dlt_scores[~dlt_mask] = 0.0
        else:
            dlt_scores = dlt_scores.detach().cpu().float().contiguous()
            if dlt_scores.shape != dlt_mask.shape:
                raise AssertionError(
                    f"final DGA DLT scores must match DLT mask shape, got {tuple(dlt_scores.shape)} vs {tuple(dlt_mask.shape)}"
                )
            dlt_scores = torch.nan_to_num(dlt_scores, nan=0.0, posinf=0.0, neginf=0.0)
            dlt_scores[~dlt_mask] = 0.0
        dlt_score_variants: Dict[str, torch.Tensor] = {}
        if isinstance(dlt_score_variants_raw, dict):
            for name, values in dlt_score_variants_raw.items():
                vv = torch.as_tensor(values).detach().cpu().float().contiguous()
                if vv.shape != dlt_mask.shape:
                    raise AssertionError(
                        f"final DGA DLT score variant {name!r} must match DLT mask shape, "
                        f"got {tuple(vv.shape)} vs {tuple(dlt_mask.shape)}"
                    )
                vv = torch.nan_to_num(vv, nan=0.0, posinf=0.0, neginf=0.0)
                vv[~dlt_mask] = 0.0
                dlt_score_variants[str(name)] = vv
        if sfm_points is None:
            sfm_points = torch.zeros((0, 3), dtype=torch.float32)
        else:
            sfm_points = sfm_points.detach().cpu().float().reshape(-1, 3)
            sfm_points = sfm_points[torch.isfinite(sfm_points).all(dim=1)]
        if sfm_points_score is None:
            sfm_points_score = torch.zeros((int(sfm_points.shape[0]),), dtype=torch.float32)
        else:
            sfm_points_score = sfm_points_score.detach().cpu().float().reshape(-1)
            if sfm_points_score.shape[0] != sfm_points.shape[0]:
                n = min(int(sfm_points.shape[0]), int(sfm_points_score.shape[0]))
                sfm_points = sfm_points[:n]
                sfm_points_score = sfm_points_score[:n]
        sfm_points_score_variants: Dict[str, torch.Tensor] = {}
        if isinstance(sfm_points_score_variants_raw, dict):
            for name, values in sfm_points_score_variants_raw.items():
                vv = torch.as_tensor(values).detach().cpu().float().reshape(-1)
                if vv.shape[0] != sfm_points.shape[0]:
                    n = min(int(sfm_points.shape[0]), int(vv.shape[0]))
                    vv = vv[:n]
                sfm_points_score_variants[str(name)] = vv.contiguous()
        self._final_dga_last_key = key
        self._final_dga_last_result = {
            "dlt_points": dlt_points,
            "dlt_mask": dlt_mask,
            "camera_extrinsics": camera_extrinsics,
            "camera_intrinsics": camera_intrinsics,
            "sfm_camera_intrinsics": None if sfm_camera_intrinsics is None else sfm_camera_intrinsics.detach().cpu().float().contiguous(),
            "sfm_points": sfm_points.contiguous(),
            "sfm_points_score": sfm_points_score.contiguous(),
            "sfm_points_score_default_key": sfm_points_score_default_key,
            "sfm_points_score_variants": sfm_points_score_variants,
            "dlt_scores": dlt_scores.contiguous(),
            "dlt_score_default_key": dlt_score_default_key,
            "dlt_score_variants": dlt_score_variants,
        }

    def _final_dga_result(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self._ensure_final_dga_cache(batch)
        if self._final_dga_last_result is None:
            raise AssertionError("final DGA cache unexpectedly empty after ensure")
        return self._final_dga_last_result

    def _build_live_cache(self, batch: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        dlt = self._final_dga_result(batch)
        src_h = int(batch["images"].shape[1])
        src_w = int(batch["images"].shape[2])
        resize_crop = _iterative_view_resize_crop_meta(src_h, src_w)
        intr_iter = _resize_crop_intrinsics_for_iterative_views(
            dlt["camera_intrinsics"],
            src_h=src_h,
            src_w=src_w,
            resize_crop=resize_crop,
        )
        image_hw = (int(resize_crop["crop_h"]), int(resize_crop["crop_w"]))
        _assert_landscape_hw(image_hw[0], image_hw[1], context="IterativeSelfBootstrapRunner._build_live_cache")
        true_shapes = torch.as_tensor(
            [[image_hw[0], image_hw[1]]] * int(dlt["camera_extrinsics"].shape[0]),
            dtype=torch.int64,
        )
        if self.ggptsfm_variant == "sparse":
            sfm_points_score, sfm_points_score_key = _select_checkpoint_ggptsfm_score_variant(
                model=self.model,
                default_score=dlt["sfm_points_score"],
                score_variants=dlt.get("sfm_points_score_variants"),
                default_key=str(dlt.get("sfm_points_score_default_key", "reproj_inv1p")),
                context="IterativeSelfBootstrapRunner sparse live cache",
            )
            return build_sparse_cache(
                sfm_points_world=dlt["sfm_points"],
                sfm_points_score=sfm_points_score,
                score_default_key=sfm_points_score_key,
                extrinsics=dlt["camera_extrinsics"],
                intrinsics=intr_iter,
                true_shapes=true_shapes,
                score_variants=dlt.get("sfm_points_score_variants"),
            )
        dlt_points_iter, dlt_mask_iter = _resize_crop_dense_world_tensors_for_iterative_views(
            dlt["dlt_points"],
            dlt["dlt_mask"],
            resize_crop=resize_crop,
        )
        dlt_scores_iter = _resize_crop_scalar_tensors_for_iterative_views(
            dlt["dlt_scores"],
            resize_crop=resize_crop,
            mode="nearest",
        ).detach().cpu().float()
        dlt_score_variants_iter = {
            str(name): _resize_crop_scalar_tensors_for_iterative_views(
                vv,
                resize_crop=resize_crop,
                mode="nearest",
            ).detach().cpu().float()
            for name, vv in (dlt.get("dlt_score_variants") or {}).items()
        }
        dlt_scores_iter, dlt_scores_selected_key = _select_checkpoint_ggptsfm_score_variant(
            model=self.model,
            default_score=dlt_scores_iter,
            score_variants=dlt_score_variants_iter,
            default_key=str(dlt.get("dlt_score_default_key", "reproj_inv1p")),
            context="IterativeSelfBootstrapRunner dense live cache",
        )
        dlt_scores_iter[~dlt_mask_iter] = 0.0
        return build_dlt_cache(
            dlt_points=dlt_points_iter,
            dlt_mask=dlt_mask_iter,
            dlt_scores=dlt_scores_iter,
            score_default_key=dlt_scores_selected_key,
            extrinsics=dlt["camera_extrinsics"],
            intrinsics=intr_iter,
            true_shapes=true_shapes,
            score_variants=dlt_score_variants_iter,
        )

    def _build_final_dga_cameras(
            self,
            batch: Dict[str, torch.Tensor],
            resize_crop: Dict[str, int | float],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        dlt = self._final_dga_result(batch)
        src_h = int(batch["images"].shape[1])
        src_w = int(batch["images"].shape[2])
        intr_iter = _resize_crop_intrinsics_for_iterative_views(
            dlt["camera_intrinsics"],
            src_h=src_h,
            src_w=src_w,
            resize_crop=resize_crop,
        ).detach().cpu().float()
        return dlt["camera_extrinsics"].detach().cpu().float().clone(), intr_iter

    def _build_final_dga_guidance(
            self,
            batch: Dict[str, torch.Tensor],
            resize_crop: Dict[str, int | float],
    ) -> Optional[Dict[str, torch.Tensor]]:
        dlt = self._final_dga_result(batch)
        dlt_points_internal, dlt_mask_internal = _resize_crop_dense_world_tensors_for_iterative_views(
            dlt["dlt_points"],
            dlt["dlt_mask"],
            resize_crop=resize_crop,
        )
        dlt_scores_internal = _resize_crop_scalar_tensors_for_iterative_views(
            dlt["dlt_scores"],
            resize_crop=resize_crop,
            mode="nearest",
        ).detach().cpu().float().contiguous()
        dlt_score_variants_internal = {
            str(name): _resize_crop_scalar_tensors_for_iterative_views(
                vv,
                resize_crop=resize_crop,
                mode="nearest",
            ).detach().cpu().float().contiguous()
            for name, vv in (dlt.get("dlt_score_variants") or {}).items()
        }
        dlt_scores_internal, _ = _select_checkpoint_ggptsfm_score_variant(
            model=self.model,
            default_score=dlt_scores_internal,
            score_variants=dlt_score_variants_internal,
            default_key=str(dlt.get("dlt_score_default_key", "reproj_inv1p")),
            context="IterativeSelfBootstrapRunner final DGA guidance",
        )
        dlt_scores_internal[~dlt_mask_internal] = 0.0
        return {
            "dlt_points_internal": dlt_points_internal.detach().cpu().float().contiguous(),
            "dlt_mask_internal": dlt_mask_internal.detach().cpu().bool().contiguous(),
            "dlt_scores_internal": dlt_scores_internal,
        }

    def _build_final_rerun_sfm_payload(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[Dict[str, Any]]:
        dlt = self._final_dga_result(batch)
        sfm_points_score, _ = _select_checkpoint_ggptsfm_score_variant(
            model=self.model,
            default_score=dlt["sfm_points_score"],
            score_variants=dlt.get("sfm_points_score_variants"),
            default_key=str(dlt.get("sfm_points_score_default_key", "reproj_inv1p")),
            context="IterativeSelfBootstrapRunner final rerun sparse SfM",
        )
        return {
            "points": dlt["sfm_points"],
            "score": sfm_points_score,
            "score_default_key": str(dlt.get("sfm_points_score_default_key", "reproj_inv1p")),
            "score_variants": {
                str(name): torch.as_tensor(values).detach().cpu().float().reshape(-1).contiguous()
                for name, values in (dlt.get("sfm_points_score_variants") or {}).items()
            },
        }

    def _build_final_rerun_dense_dlt_payload(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[Dict[str, Any]]:
        dlt = self._final_dga_result(batch)
        return {
            "points": dlt["dlt_points"].detach().cpu().float().contiguous(),
            "mask": dlt["dlt_mask"].detach().cpu().bool().contiguous(),
            "score": dlt["dlt_scores"].detach().cpu().float().contiguous(),
            "score_default_key": str(dlt.get("dlt_score_default_key", "reproj_inv1p")),
            "score_variants": {
                str(name): torch.as_tensor(values).detach().cpu().float().contiguous()
                for name, values in (dlt.get("dlt_score_variants") or {}).items()
            },
        }

    def _build_final_rerun_sfm_intrinsics(
            self,
            batch: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        dlt = self._final_dga_result(batch)
        intr = dlt.get("sfm_camera_intrinsics")
        if intr is None:
            intr = dlt["camera_intrinsics"]
        return intr.detach().cpu().float().contiguous()
