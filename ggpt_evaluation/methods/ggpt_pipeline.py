from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from dust3r.utils.geometry import normalize_centered_intrinsics_to_opencv
from ggpt_evaluation.metrics import _assert_intrinsics_hw
from ggpt_evaluation.utils.benchmark_weights import PI3_REVISION, PI3X_REVISION
from ggpt_evaluation.utils.cache_fingerprint import pair_model_cache_key
from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from .abstract import ModelRunner
from .common import (
    _assert_batch_intrinsics_centered,
    _extract_model_state_dict_from_checkpoint,
    _filter_kwargs_for_callable,
    _prepare_geom_for_eval_input,
    _resolve_local_path,
    _sanitize_path_component,
    _temporary_pi3_curope_shim,
    _torch_save_atomic,
    _tree_to_cpu,
)
from .dummy4 import build_dummy4_fused_prediction, fit_scale_depth_completion
from .ggpt_dummy import (
    build_dummy3_prediction,
    build_dummy_prediction,
    build_maskonly_prediction,
    dummy_fusion_mode,
    fit_affine_invdepth_completion,
)
from .ggpt_feedforward import (
    load_or_build_ff_stage,
    mast3rsfm_runtime_key,
    run_mapanything_feedforward,
    run_mast3rsfm_yutong_feedforward,
    run_pairmodel_freecam_dga_feedforward,
    run_pi3_feedforward,
    run_pow3r_feedforward,
    run_pi3x_with_dlt_prior_feedforward,
    run_vggtomega_feedforward,
    world_points_to_depth_map,
)
from .ggpt_post import build_post_prediction
from ggpt_evaluation.utils.pow3r_official import get_pow3r_checkpoint_path, get_shared_pow3r_model
from ggpt_evaluation.utils.vggtomega_official import (
    load_vggtomega_model,
    resolve_vggtomega_repo_root,
    vggtomega_runtime_key,
)

_GGPT_BASE_MODES = (
    "ggpt_post_no_gt_input_filters",
    "ggpt_init",
    "ggpt_dlt",
    "ggpt_post",
    "ggpt_dummy",
    "ggpt_maskonly",
    "ggpt_dummy3",
    "ggpt_dummy4",
)
_GGPT_INIT_BACKENDS = (
    "vggt",
    "vggtomega",
    "da3",
    "pi3",
    "pi3x",
    "mapanything",
    "mast3rsfm",
    "h10dga",
    "mast3r",
    "dust3r",
    "pow3r",
    "pow3r_gtcam",
    "pow3r_gtpts",
    "pow3r_gtcampts",
    "pow3r_gt",
    "pi3x_with_pi3x_dlt",
    "pi3x_with_dlt_cams_and_points",
    "pi3x_with_pi3x_dlt_cams",
)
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
_POST_RESULT_KEYS = ("eval_mask", "eval_mask_kind")


def _parse_ggpt_model_name(model_name: str) -> Tuple[str, str] | None:
    core_name = str(model_name)
    if core_name in _GGPT_BASE_MODES:
        return core_name, "vggt"
    for base_mode in _GGPT_BASE_MODES:
        prefix = f"{base_mode}_"
        if core_name.startswith(prefix) is False:
            continue
        init_backend = core_name[len(prefix):]
        if init_backend not in _GGPT_INIT_BACKENDS:
            return None
        return base_mode, init_backend
    return None


def _device_cache_key(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index
        if index is None:
            index = int(torch.cuda.current_device())
        return f"cuda:{int(index)}"
    return str(device)


class _SingleSceneGgptDataset:
    def __init__(self, base_dataset_cls, scene: Dict[str, Any], **kwargs):
        self._inner = base_dataset_cls(**kwargs)
        self._inner.mode = "val"
        self._scene = scene

    def __len__(self) -> int:
        return 1

    def load_scene(self, idx: int) -> Dict[str, Any]:
        if int(idx) != 0:
            raise IndexError(idx)
        return self._scene

    def __getitem__(self, idx: int):
        self._inner.load_scene = self.load_scene
        return self._inner[idx]

    def unnormalize_pts(self, chunk: Dict[str, torch.Tensor], pts: torch.Tensor) -> torch.Tensor:
        return self._inner.unnormalize_pts(chunk, pts)


def _make_legacy_val_single_scene_ggpt_dataset(base_dataset_cls):
    class _LegacyValSingleSceneGgptDataset(base_dataset_cls):
        def __init__(self, scene: Dict[str, Any], **kwargs):
            super().__init__(**kwargs)
            self.mode = "val"
            self._legacy_scene = scene

        def __len__(self) -> int:
            return 1

        def load_scene(self, idx: int) -> Dict[str, Any]:
            if int(idx) != 0:
                raise IndexError(idx)
            scene = {}
            for key, value in self._legacy_scene.items():
                if torch.is_tensor(value):
                    scene[key] = value.clone()
                else:
                    scene[key] = value
            return scene

        def load_scene_(self, idx):
            from utils.points import umeyama_alignment

            if self._single_scene_cache is not None:
                return self._clone_scene(self._single_scene_cache)
            scene = self.load_scene(idx)
            if isinstance(scene, dict) and scene.get("skip_eval", False):
                return scene
            num_geo_pts = int(torch.as_tensor(scene["geo_msks"]).sum().item())
            if num_geo_pts < 3:
                raise ValueError(
                    f"scene {scene.get('scene_name', '<unknown>')} has only {num_geo_pts} "
                    "geo points after selection; need at least 3 for Umeyama alignment"
                )
            # Keep canonical benchmark post rows on the historical EvalDataset
            # frame contract so H10/H16 report reproduction does not silently
            # change when GGPT training-time alignment evolves.
            scene["ff_pts_original"] = scene["ff_pts"].clone()
            scene["ff_pts"] = umeyama_alignment(
                B=scene["geo_pts"],
                A=scene["ff_pts"],
                mask=scene["geo_msks"],
            )[0]
            scene["gt_pts_metric"] = scene["gt_pts"].clone()
            scene["gt_pts"] = umeyama_alignment(
                B=scene["geo_pts"],
                A=scene["gt_pts"],
                mask=scene["gt_msks"] & scene["geo_msks"],
            )[0]
            scene["gt_pts"][~scene["gt_msks"]] = 0

            if self.disable_gt_input_filters is False:
                if "tandt" in scene["dataset_name"]:
                    roi_min, roi_max = self.get_bbox(scene)
                    scene["geo_msks"] &= (
                        (scene["geo_pts"] >= roi_min) & (scene["geo_pts"] <= roi_max)
                    ).all(dim=-1)
                    scene["ff_msks"] = (
                        (scene["ff_pts"] >= roi_min) & (scene["ff_pts"] <= roi_max)
                    ).all(dim=-1)
                if "4ddress" in scene["dataset_name"]:
                    scene["geo_msks"] &= scene["gt_msks"]
                    scene["ff_msks"] = scene["gt_msks"]

            if "ff_msks" in scene:
                scene["radius"] = torch.std(scene["ff_pts"][scene["ff_msks"]], dim=0).mean().item() * 3
            else:
                scene["radius"] = torch.std(scene["ff_pts"], dim=0).mean().item() * 3

            self._single_scene_cache = self._clone_scene(scene)
            return scene

    return _LegacyValSingleSceneGgptDataset


def _load_aligned_single_ggpt_scene(
        *,
        base_dataset_cls,
        scene: Dict[str, Any],
        dataset_kwargs: Dict[str, Any],
        mode: str,
) -> Dict[str, Any]:
    inner = base_dataset_cls(**dataset_kwargs)
    inner.mode = str(mode)

    def load_scene(idx: int) -> Dict[str, Any]:
        if int(idx) != 0:
            raise IndexError(idx)
        return scene

    inner.load_scene = load_scene
    return inner.load_scene_(0)


def _load_ggpt_post_state(
        *,
        repo_root: Path,
        device: torch.device,
        base_dataset_cls: type,
        train_run_dir: str | None,
        ckpt_path: str | None,
        model_overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    if train_run_dir is not None:
        run_dir = _resolve_local_path(str(train_run_dir), base_dir=Path.cwd())
        cfg_path = run_dir / ".hydra" / "config.yaml"
        if cfg_path.is_file() is False:
            raise FileNotFoundError(f"GGPT train-run config not found: {cfg_path}")
        cfg = OmegaConf.load(str(cfg_path))
        model_cfg = cfg.get("model_config")
        if model_cfg is None:
            raise KeyError(f"model_config missing in {cfg_path}")
        dataset_cfg_raw = cfg.get("valdataset_configs")
        if dataset_cfg_raw is None:
            raise KeyError(f"valdataset_configs missing in {cfg_path}")
        dataset_target = str(dataset_cfg_raw.get("_target_", ""))
        if ckpt_path is None:
            resolved_ckpt = run_dir / "checkpoints" / "checkpoint-last.pth"
        else:
            resolved_ckpt = _resolve_local_path(str(ckpt_path), base_dir=run_dir)
        cache_id_prefix = str(run_dir)
    else:
        cfg = OmegaConf.load(str(repo_root / "configs" / "benchmark_ggpt.yaml"))
        model_cfg = cfg.ggptmodel_config
        dataset_cfg_raw = cfg.valdataset_configs
        dataset_target = str(dataset_cfg_raw.get("_target_", ""))
        if ckpt_path is not None:
            resolved_ckpt = _resolve_local_path(str(ckpt_path), base_dir=repo_root)
        else:
            resolved_ckpt = _resolve_local_path(str(cfg.common_config.load_ckpt), base_dir=repo_root)
        cache_id_prefix = "benchmark"

    dataset_cfg = OmegaConf.to_container(dataset_cfg_raw, resolve=True)
    if not isinstance(dataset_cfg, dict):
        raise TypeError(f"Expected dataset config dict, got {type(dataset_cfg)!r}")
    dataset_cfg = dict(dataset_cfg)
    dense_stride = int(dataset_cfg.get("stride", 4))
    dense_vggt_feature_filename = dataset_cfg.get("vggt_feature_filename")
    dense_require_vggt_features = bool(dataset_cfg.get("require_vggt_features", False))
    image_feature_mode = str(model_cfg.get("image_feature_mode", "") or "").strip()
    if image_feature_mode in {"vggt__cnn_upsample", "vggt__anyup_upsample"}:
        dense_require_vggt_features = True
        if not dense_vggt_feature_filename:
            dense_vggt_feature_filename = "vggt_cnn_features.bin"
    elif image_feature_mode == "vggt__dpt_upsample":
        dense_require_vggt_features = True
        if not dense_vggt_feature_filename:
            dense_vggt_feature_filename = "vggt_dpt_tokens.bin"
    for key in (
            "_target_",
            "data_dict",
            "scene_root",
            "scene_name_allowlist",
            "num_data_per_scene",
            "seed",
            "stride",
            "vggt_feature_filename",
            "require_vggt_features",
    ):
        dataset_cfg.pop(key, None)
    dataset_kwargs = _filter_kwargs_for_callable(base_dataset_cls.__init__, dataset_cfg)

    model_cfg = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=False))
    model_target = str(model_cfg.get("_target_", "") or "").strip()
    saved_scene_norm = str(model_cfg.get("scene_normalization_mode", "none") or "none").strip().lower()
    # Only the dense plain-PT GGPT checkpoints understand the scene-normalization override.
    # The older benchmark BasePredictor rows remain on their native config contract.
    if saved_scene_norm == "none" and model_target == "ggpt.model.plain_point_transformer.PlainPointTransformerPredictor":
        model_cfg["scene_normalization_mode"] = "vggt_first_camera_avgdist"
    if model_overrides:
        for key, value in model_overrides.items():
            model_cfg[key] = value
    model = instantiate(model_cfg).to(device).eval()
    if resolved_ckpt.is_file() is False:
        raise FileNotFoundError(f"GGPT checkpoint not found: {resolved_ckpt}")
    ckpt = torch.load(str(resolved_ckpt), map_location="cpu", weights_only=False)
    model.load_state_dict(_extract_model_state_dict_from_checkpoint(ckpt), strict=True)
    resolved_ckpt_str = str(resolved_ckpt.resolve())
    cache_key = (
        f"{cache_id_prefix}::{resolved_ckpt.resolve()}::{resolved_ckpt.stat().st_mtime_ns}"
        f"::post_align=v2::scene_norm={str(model_cfg.get('scene_normalization_mode', 'none'))}"
    )
    return {
        "ggpt_model": model,
        "ggpt_dataset_kwargs": dataset_kwargs,
        "dataset_target": dataset_target,
        "dense_stride": dense_stride,
        "dense_vggt_feature_filename": dense_vggt_feature_filename,
        "dense_require_vggt_features": dense_require_vggt_features,
        "cache_key": cache_key,
        "resolved_ckpt": resolved_ckpt_str,
    }


def build_geom_gt_inputs(
        self: "GgptPipelineRunner",
        *,
        batch: Dict[str, torch.Tensor],
        ff: Dict[str, Any],
) -> Dict[str, Any]:
    eval_h = int(ff["eval_h"])
    eval_w = int(ff["eval_w"])
    model_h = int(ff["model_h"])
    model_w = int(ff["model_w"])
    internal_resize = bool(ff["internal_resize"])

    gt_depth_eval = batch["depths"].to(self.device).float()
    gt_intr_eval = batch["intrinsics"].to(self.device).float()
    _assert_intrinsics_hw(
        gt_intr_eval,
        eval_h,
        eval_w,
        name="GgptPipelineRunner.build_geom_gt_inputs gt_intrinsics",
    )
    gt_extr4 = batch["extrinsics"].to(self.device).float()
    gt_extr34 = gt_extr4[:, :3, :]
    gt_mask_eval = batch.get("point_masks")
    if gt_mask_eval is None:
        gt_mask_eval = gt_depth_eval > 1e-5
    else:
        gt_mask_eval = gt_mask_eval.to(self.device).bool()
    gt_points_eval = unproject_depth_map_to_point_map_torch(gt_depth_eval, gt_extr34, gt_intr_eval)
    if internal_resize:
        gt_depth_model = self._resize_hw_last_tensor(gt_depth_eval, model_h, model_w, mode="nearest")
        gt_mask_model = self._resize_hw_last_tensor(gt_mask_eval.float(), model_h, model_w, mode="nearest") > 0.5
        gt_intr_model = self._resize_intrinsics(gt_intr_eval, eval_h, eval_w, model_h, model_w)
    else:
        gt_depth_model = gt_depth_eval
        gt_mask_model = gt_mask_eval
        gt_intr_model = gt_intr_eval
    gt_points_model = unproject_depth_map_to_point_map_torch(gt_depth_model, gt_extr34, gt_intr_model)
    return {
        "eval_h": int(eval_h),
        "eval_w": int(eval_w),
        "model_h": int(model_h),
        "model_w": int(model_w),
        "images_model": ff["images_model_dev"].to(self.device),
        "gt_points_eval": gt_points_eval,
        "gt_mask_eval": gt_mask_eval,
        "gt_intr_eval": gt_intr_eval,
        "gt_points_model": gt_points_model,
        "gt_mask_model": gt_mask_model,
        "gt_intr_model": gt_intr_model,
        "gt_extr4": gt_extr4,
        "gt_extr34": gt_extr34,
    }


def augment_geom_with_eval_gt(
        self: "GgptPipelineRunner",
        *,
        batch: Dict[str, torch.Tensor],
        geom: Dict[str, Any],
) -> Dict[str, Any]:
    if {"gt_points_eval", "gt_mask_eval", "gt_intr_eval"} <= set(geom.keys()):
        return geom
    gt_depth_eval = batch["depths"].to(self.device).float()
    gt_intr_eval = batch["intrinsics"].to(self.device).float()
    gt_extr4 = batch["extrinsics"].to(self.device).float()
    gt_extr34 = gt_extr4[:, :3, :]
    gt_mask_eval = batch.get("point_masks")
    if gt_mask_eval is None:
        gt_mask_eval = gt_depth_eval > 1e-5
    else:
        gt_mask_eval = gt_mask_eval.to(self.device).bool()
    out = dict(geom)
    out["gt_points_eval"] = unproject_depth_map_to_point_map_torch(
        gt_depth_eval,
        gt_extr34,
        gt_intr_eval,
    ).detach().cpu().float()
    out["gt_mask_eval"] = gt_mask_eval.detach().cpu().bool()
    out["gt_intr_eval"] = gt_intr_eval.detach().cpu().float()
    return out


def _romav2_matching_images(
        self: "GgptPipelineRunner",
        *,
        batch: Dict[str, torch.Tensor],
        eval_images: torch.Tensor,
) -> torch.Tensor:
    if not self.romav2_fullres_matching:
        return eval_images
    images = batch.get("romav2_fullres_images")
    if images is None:
        raise KeyError(
            "romav2_fullres_matching=True but batch is missing romav2_fullres_images. "
            "Run through the H16 fullres_romav2 protocol or set GGPT_ROMAV2_FULLRES_MATCHING=1."
        )
    images = torch.as_tensor(images, device=self.device).float().contiguous()
    if images.ndim != 4 or int(images.shape[-1]) != 3:
        raise ValueError(f"romav2_fullres_images must have shape [V,H,W,3], got {tuple(images.shape)}")
    if int(images.shape[0]) != int(eval_images.shape[0]):
        raise ValueError(
            f"romav2_fullres_images view count mismatch: {int(images.shape[0])} vs {int(eval_images.shape[0])}"
        )
    if not torch.isfinite(images).all():
        raise ValueError("romav2_fullres_images contains non-finite values")
    return images.clamp(0.0, 1.0)


def _maybe_write_romav2_fullres_verify(
        self: "GgptPipelineRunner",
        *,
        batch: Dict[str, torch.Tensor],
        eval_images: torch.Tensor,
        match_images: torch.Tensor,
) -> None:
    if not self.romav2_fullres_matching:
        return
    if os.environ.get("GGPT_ROMAV2_FULLRES_VERIFY", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    verify_root_env = os.environ.get("GGPT_ROMAV2_FULLRES_VERIFY_DIR", "").strip()
    if verify_root_env:
        verify_root = Path(verify_root_env)
    elif self.disk_cache_root is not None:
        verify_root = self.disk_cache_root.parent / "romav2_fullres_verify"
    else:
        return
    dataset_name = _sanitize_path_component(str(batch.get("dataset_name", "unknown")))
    seq_name = _sanitize_path_component(str(batch.get("seq_name", "unknown")))
    scene_dir = verify_root / dataset_name / seq_name
    manifest_path = scene_dir / "manifest.json"
    if manifest_path.is_file():
        return
    scene_dir.mkdir(parents=True, exist_ok=True)

    def _to_u8(x: torch.Tensor) -> "Any":
        import numpy as np

        arr = x.detach().cpu().float().clamp(0.0, 1.0).numpy()
        return np.clip(arr * 255.0, 0.0, 255.0).astype("uint8")

    def _resize_to_height(img, target_h: int):
        import cv2

        h, w = img.shape[:2]
        if h == target_h:
            return img
        new_w = max(1, int(round(float(w) * float(target_h) / float(h))))
        return cv2.resize(img, (new_w, int(target_h)), interpolation=cv2.INTER_AREA)

    try:
        import imageio.v2 as imageio
        import numpy as np

        view0_eval = _to_u8(eval_images[0])
        view0_match = _to_u8(match_images[0])
        imageio.imwrite(scene_dir / "view00_matcher_target_canvas.png", view0_eval)
        imageio.imwrite(scene_dir / "view00_romav2_input.png", view0_match)
        target_h = int(view0_eval.shape[0])
        side_by_side = np.concatenate(
            [
                view0_eval,
                _resize_to_height(view0_match, target_h),
            ],
            axis=1,
        )
        imageio.imwrite(scene_dir / "view00_matcher_target_vs_romav2_input.png", side_by_side)
    except Exception as exc:
        # Verification images are diagnostic only; the shape manifest below is the hard check.
        image_error = repr(exc)
    else:
        image_error = None

    import json

    meta = batch.get("romav2_fullres_meta") or {}
    manifest = {
        "dataset": str(batch.get("dataset_name", "unknown")),
        "sequence": str(batch.get("seq_name", "unknown")),
        "policy": "largest center crop with the same 4:3 FOV as the 512x384 eval canvas",
        "matcher_target_shape_vhwc": [int(x) for x in eval_images.shape],
        "romav2_input_shape_vhwc": [int(x) for x in match_images.shape],
        "romav2_fullres_meta": meta,
        "image_error": image_error,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def run_geom_stage(
        self: "GgptPipelineRunner",
        *,
        batch: Dict[str, torch.Tensor],
        ff: Dict[str, Any],
        gt: Dict[str, Any],
) -> Dict[str, Any]:
    matching_images = self._romav2_matching_images(batch=batch, eval_images=gt["images_model"])
    self._maybe_write_romav2_fullres_verify(
        batch=batch,
        eval_images=gt["images_model"],
        match_images=matching_images,
    )
    return self._run_sfm(
        images=matching_images,
        ff_outputs={
            "images_ff": ff["images_ff_dev"].to(self.device),
            "points": ff["ff_points_dev"].to(self.device),
            "points_conf": ff["ff_conf_dev"].to(self.device),
            "extrinsics": ff["ff_extr_dev"].to(self.device),
            "intrinsics": ff["ff_intr_dev"].to(self.device),
        },
        match_models=self.match_models,
        cfg=self.cfg_sfm,
        gt={
            "intrinsics": gt["gt_intr_model"],
            "extrinsics": gt["gt_extr34"],
            "points": gt["gt_points_model"],
            "point_masks": gt["gt_mask_model"],
        },
        output_dir=batch.get("_ggptsfm_match_grid_dir") or os.environ.get("GGPTSFM_MATCH_GRID_DIR", "").strip() or None,
    )


def resolve_geom_camera_payload(
        self: "GgptPipelineRunner",
        *,
        ff: Dict[str, Any],
        sfm_outputs: Dict[str, Any],
        model_h: int,
        model_w: int,
) -> Dict[str, Any]:
    if sfm_outputs.get("camera_success", False):
        cam_extr = sfm_outputs["extrinsics"].detach().cpu().float()
        cam_intr_internal = normalize_centered_intrinsics_to_opencv(
            sfm_outputs["intrinsics"].detach().cpu().float(),
            model_h,
            model_w,
        )
        sfm_cam_intr_internal = cam_intr_internal.clone()
    else:
        cam_extr = ff["camera_extrinsics"].detach().cpu().float().clone()
        cam_intr_internal = ff["camera_intrinsics_internal"].detach().cpu().float().clone()
        sfm_cam_intr_internal = None
    return {
        "camera_extrinsics": cam_extr,
        "camera_intrinsics_internal": cam_intr_internal.detach().cpu().float(),
        "sfm_camera_intrinsics_internal": (
            None
            if sfm_cam_intr_internal is None
            else sfm_cam_intr_internal.detach().cpu().float()
        ),
    }


def sanitize_dense_dlt_scores(self: "GgptPipelineRunner", *, sfm_outputs: Dict[str, Any]) -> Dict[str, Any]:
    dlt_scores_internal = sfm_outputs.get("point_scores")
    if dlt_scores_internal is None:
        raise AssertionError("GGPT SfM dense score outputs missing from run_sfm")
    dlt_scores_internal = dlt_scores_internal.detach().cpu().float()
    dlt_score_variants_internal_raw = sfm_outputs.get("point_score_variants")
    dlt_score_variants_internal: Dict[str, torch.Tensor] = {}
    if isinstance(dlt_score_variants_internal_raw, dict):
        for name, values in dlt_score_variants_internal_raw.items():
            vv = torch.as_tensor(values).detach().cpu().float()
            if vv.shape != dlt_scores_internal.shape:
                raise AssertionError(
                    f"GGPT SfM dense score variant shape mismatch for {name!r}: "
                    f"{tuple(vv.shape)} vs {tuple(dlt_scores_internal.shape)}"
                )
            dlt_score_variants_internal[str(name)] = vv.contiguous()
    if "track_length_ratio" not in dlt_score_variants_internal:
        valid = sfm_outputs["point_masks"].detach().cpu().bool()
        dlt_score_variants_internal["track_length_ratio"] = (
                valid.to(dtype=dlt_scores_internal.dtype) * (2.0 / float(max(int(valid.shape[0]), 1)))
        ).contiguous()
    return {
        "dlt_score_default_key": "reproj_inv1p",
        "dlt_scores_internal": dlt_scores_internal.contiguous(),
        "dlt_score_variants_internal": {
            str(name): vv.contiguous()
            for name, vv in dlt_score_variants_internal.items()
        },
    }


def sanitize_sparse_sfm_outputs(self: "GgptPipelineRunner", *, sfm_outputs: Dict[str, Any]) -> Dict[str, Any]:
    sfm_points_world = sfm_outputs.get("sfm_points_world")
    sfm_points_score = sfm_outputs.get("sfm_points_score")
    sfm_points_score_variants_raw = sfm_outputs.get("sfm_points_score_variants")
    if sfm_points_world is None:
        sfm_points_world = torch.zeros((0, 3), dtype=torch.float32)
        finite_sparse = torch.zeros((0,), dtype=torch.bool)
    else:
        sfm_points_world = sfm_points_world.detach().cpu().float().reshape(-1, 3)
        finite_sparse = torch.isfinite(sfm_points_world).all(dim=1)
        sfm_points_world = sfm_points_world[finite_sparse]
    if sfm_points_score is None:
        sfm_points_score = torch.zeros((0,), dtype=torch.float32)
    else:
        sfm_points_score = sfm_points_score.detach().cpu().float().reshape(-1)
        if int(finite_sparse.shape[0]) > 0:
            if sfm_points_score.shape[0] < finite_sparse.shape[0]:
                raise AssertionError(
                    f"GGPT SfM sparse score shorter than sparse points: {tuple(sfm_points_score.shape)} "
                    f"vs {tuple(finite_sparse.shape)}"
                )
            sfm_points_score = sfm_points_score[: int(finite_sparse.shape[0])][finite_sparse]
    sfm_points_score_variants: Dict[str, torch.Tensor] = {}
    if isinstance(sfm_points_score_variants_raw, dict):
        for name, values in sfm_points_score_variants_raw.items():
            vv = torch.as_tensor(values).detach().cpu().float().reshape(-1)
            if int(finite_sparse.shape[0]) > 0:
                if vv.shape[0] < finite_sparse.shape[0]:
                    raise AssertionError(
                        f"GGPT SfM sparse score variant {name!r} shorter than sparse points: "
                        f"{tuple(vv.shape)} vs {tuple(finite_sparse.shape)}"
                    )
                vv = vv[: int(finite_sparse.shape[0])][finite_sparse]
            sfm_points_score_variants[str(name)] = vv.contiguous()
    if sfm_points_score.shape[0] != sfm_points_world.shape[0]:
        n = min(int(sfm_points_score.shape[0]), int(sfm_points_world.shape[0]))
        sfm_points_world = sfm_points_world[:n]
        sfm_points_score = sfm_points_score[:n]
        for name in list(sfm_points_score_variants.keys()):
            sfm_points_score_variants[name] = sfm_points_score_variants[name][:n].contiguous()
    return {
        "sfm_points": sfm_points_world.contiguous(),
        "sfm_points_score_default_key": "reproj_inv1p",
        "sfm_points_score": sfm_points_score.contiguous(),
        "sfm_points_score_variants": {
            str(name): vv.contiguous()
            for name, vv in sfm_points_score_variants.items()
        },
    }


def build_geom_stage_payload(
        self: "GgptPipelineRunner",
        *,
        gt: Dict[str, Any],
        sfm_outputs: Dict[str, Any],
        camera_payload: Dict[str, Any],
        dense_score_payload: Dict[str, Any],
        sparse_payload: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "gt_points_eval": gt["gt_points_eval"].detach().cpu().float(),
        "gt_mask_eval": gt["gt_mask_eval"].detach().cpu().bool(),
        "gt_intr_eval": gt["gt_intr_eval"].detach().cpu().float(),
        "gt_points_model": gt["gt_points_model"].detach().cpu().float(),
        "gt_mask_model": gt["gt_mask_model"].detach().cpu().bool(),
        "gt_intr_model": gt["gt_intr_model"].detach().cpu().float(),
        "gt_extr4": gt["gt_extr4"].detach().cpu().float(),
        "gt_extr34": gt["gt_extr34"].detach().cpu().float(),
        "camera_extrinsics": camera_payload["camera_extrinsics"],
        "camera_intrinsics_internal": camera_payload["camera_intrinsics_internal"],
        "sfm_camera_intrinsics_internal": camera_payload["sfm_camera_intrinsics_internal"],
        "dlt_points_internal": sfm_outputs["points"].detach().cpu().float(),
        "dlt_mask_internal": sfm_outputs["point_masks"].detach().cpu().bool(),
        # The native model resolution the SfM/BA stage was built at. Normally identical
        # to the consuming ff stage's own model_h/model_w (same backend built both), but
        # NOT when geom_init_backend_override pairs a scaffold from one backend with a
        # different backend's ff prediction (e.g. pi3's 392x518 scaffold with a MASt3R
        # 384x512 ff prediction) — materialize_geom_eval_payload needs this to resize
        # geom's tensors to the eval canvas using the RIGHT source resolution.
        "geom_model_h": int(gt["model_h"]),
        "geom_model_w": int(gt["model_w"]),
        **dense_score_payload,
        **sparse_payload,
        # DLT-surviving multi-view tracks (present only in caches written
        # after the 2026-07 track export; consumers must tolerate absence).
        **{
            key: sfm_outputs[key]
            for key in (
                "dlt_tracks_xyz",
                "dlt_tracks_xy",
                "dlt_tracks_mask",
                "dlt_tracks_score_variants",
                "dlt_tracks_raster_hw",
            )
            if key in sfm_outputs
        },
        # BA SolverSummary diagnostics (present only in caches written after
        # the 2026-07 solver-signal capture; consumers must tolerate absence).
        **{
            key: sfm_outputs[key]
            for key in (
                "ba_termination_type",
                "ba_is_solution_usable",
                "ba_initial_cost",
                "ba_final_cost",
                "ba_num_successful_steps",
            )
            if key in sfm_outputs
        },
    }


def load_or_build_geom_stage(
        self: "GgptPipelineRunner",
        batch: Dict[str, torch.Tensor],
        cache: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    if "geom" in cache:
        return
    geom_disk = self._load_stage_disk_cache(batch, "geom")
    if geom_disk is not None:
        cache["geom"] = self.augment_geom_with_eval_gt(batch=batch, geom=geom_disk)
        return
    if self.geom_init_backend_override is not None:
        # By design this override only ever repoints the geom-stage cache lookup at
        # a DIFFERENT backend's scaffold (e.g. reusing 4D-DRESS's officially-used
        # pi3-seeded scaffold for a MASt3R-dagger dummy baseline). It must never fall
        # through to building a fresh scaffold seeded from this runner's own ff
        # backend, since that would silently defeat the point of the override.
        raise FileNotFoundError(
            f"geom_init_backend_override={self.geom_init_backend_override!r} requires an "
            f"existing disk cache for that backend; none found for this scene. Build it "
            f"first with the override backend as a normal init_backend run."
        )

    self.load_or_build_ff_stage(batch, cache)
    ff = cache["ff"]
    gt = self.build_geom_gt_inputs(batch=batch, ff=ff)
    sfm_outputs = self.run_geom_stage(batch=batch, ff=ff, gt=gt)
    if sfm_outputs.get("points_success", False) is False:
        raise RuntimeError("GGPT DLT pipeline failed: SfM returned no valid points.")
    camera_payload = self.resolve_geom_camera_payload(
        ff=ff,
        sfm_outputs=sfm_outputs,
        model_h=int(gt["model_h"]),
        model_w=int(gt["model_w"]),
    )
    dense_score_payload = self.sanitize_dense_dlt_scores(sfm_outputs=sfm_outputs)
    sparse_payload = self.sanitize_sparse_sfm_outputs(sfm_outputs=sfm_outputs)
    cache["geom"] = self.build_geom_stage_payload(
        gt=gt,
        sfm_outputs=sfm_outputs,
        camera_payload=camera_payload,
        dense_score_payload=dense_score_payload,
        sparse_payload=sparse_payload,
    )
    self._save_stage_disk_cache(batch, "geom", cache["geom"])


def masked_points_flat(points: torch.Tensor, mask: torch.Tensor, *, finite_only: bool) -> torch.Tensor:
    flat = points[mask].reshape(-1, 3)
    return flat[torch.isfinite(flat).all(dim=1)] if finite_only else flat


def materialize_geom_eval_payload(
        self: "GgptPipelineRunner",
        *,
        ff: Dict[str, Any],
        geom: Dict[str, Any],
        finite_dense_dlt: bool,
) -> Dict[str, Any]:
    eval_h = int(ff["eval_h"])
    eval_w = int(ff["eval_w"])
    # geom's OWN native model resolution, which is what its cached tensors are actually
    # stored at. Equal to ff's model_h/model_w whenever the same backend built both (the
    # normal case) but NOT under geom_init_backend_override, where a different backend's
    # already-cached scaffold (e.g. pi3 at 392x518) is paired with this runner's own ff
    # prediction (e.g. MASt3R-dagger at 384x512) — silently reusing ff's model_h/model_w
    # here would resize/interpret geom's tensors at the wrong source resolution.
    if "geom_model_h" in geom and "geom_model_w" in geom:
        model_h = int(geom["geom_model_h"])
        model_w = int(geom["geom_model_w"])
    elif self.geom_init_backend_override is not None:
        raise AssertionError(
            f"geom_init_backend_override={self.geom_init_backend_override!r} requires the "
            f"geom cache to carry its own geom_model_h/geom_model_w (rebuild it with the "
            f"current code); falling back to this runner's own ff model_h/model_w would "
            f"silently mis-resize a scaffold built at a different backend's resolution."
        )
    else:
        model_h = int(ff["model_h"])
        model_w = int(ff["model_w"])
    internal_resize = (model_h, model_w) != (eval_h, eval_w)
    gt_sfm_eval = bool(geom.get("_gt_sfm_geo_input", False))

    if gt_sfm_eval:
        missing = [
            key
            for key in ("gt_points_eval", "gt_mask_eval", "gt_intr_eval", "dlt_mask_internal")
            if key not in geom
        ]
        if missing:
            raise AssertionError(f"GT-SfM eval payload is missing eval-canvas GT keys: {missing}")
        gt_points_eval = geom["gt_points_eval"].detach().cpu().float()
        dlt_mask_source = geom.get("dlt_mask_internal_scaffold_support", geom["dlt_mask_internal"])
        if internal_resize:
            dlt_mask = (
                    self._resize_hw_last_tensor(
                        torch.as_tensor(dlt_mask_source).float(),
                        eval_h,
                        eval_w,
                        mode="nearest",
                    ) > 0.5
            ).detach().cpu().bool()
        else:
            dlt_mask = torch.as_tensor(dlt_mask_source).detach().cpu().bool()
        dlt_mask = dlt_mask & geom["gt_mask_eval"].detach().cpu().bool()
        dlt_points = torch.where(
            dlt_mask.unsqueeze(-1),
            gt_points_eval,
            torch.zeros_like(gt_points_eval),
        ).contiguous()
        camera_intrinsics = geom["gt_intr_eval"].detach().cpu().float().clone()
        sfm_camera_intrinsics = camera_intrinsics.clone()
        dlt_scores = dlt_mask.to(dtype=torch.float32)
        dlt_score_variants = {
            str(name): dlt_scores.clone()
            for name in (geom.get("dlt_score_variants_internal") or {}).keys()
        }
    else:
        dlt_points = geom["dlt_points_internal"].detach().cpu().float()
        dlt_mask = geom["dlt_mask_internal"].detach().cpu().bool()
    if (not gt_sfm_eval) and internal_resize:
        dlt_points = self._resize_hw_last_tensor(dlt_points, eval_h, eval_w, mode="nearest").detach().cpu().float()
        dlt_mask = (
                self._resize_hw_last_tensor(dlt_mask.float(), eval_h, eval_w, mode="nearest") > 0.5
        ).detach().cpu().bool()
        camera_intrinsics = self._resize_intrinsics(
            geom["camera_intrinsics_internal"].to(self.device),
            model_h,
            model_w,
            eval_h,
            eval_w,
        ).detach().cpu().float()
        sfm_camera_intrinsics = (
            None
            if geom.get("sfm_camera_intrinsics_internal") is None
            else self._resize_intrinsics(
                geom["sfm_camera_intrinsics_internal"].to(self.device),
                model_h,
                model_w,
                eval_h,
                eval_w,
            ).detach().cpu().float()
        )
        dlt_scores = self._resize_hw_last_tensor(
            geom["dlt_scores_internal"],
            eval_h,
            eval_w,
            mode="nearest",
        ).detach().cpu().float()
        dlt_score_variants = {
            str(name): self._resize_hw_last_tensor(vv, eval_h, eval_w, mode="nearest").detach().cpu().float()
            for name, vv in (geom.get("dlt_score_variants_internal") or {}).items()
        }
    elif not gt_sfm_eval:
        camera_intrinsics = geom["camera_intrinsics_internal"].detach().cpu().float().clone()
        sfm_camera_intrinsics = (
            None
            if geom.get("sfm_camera_intrinsics_internal") is None
            else geom["sfm_camera_intrinsics_internal"].detach().cpu().float().clone()
        )
        dlt_scores = geom["dlt_scores_internal"].detach().cpu().float().clone()
        dlt_score_variants = {
            str(name): torch.as_tensor(vv).detach().cpu().float().contiguous()
            for name, vv in (geom.get("dlt_score_variants_internal") or {}).items()
        }
    sfm_points = self.masked_points_flat(
        dlt_points,
        dlt_mask,
        finite_only=bool(finite_dense_dlt),
    )
    if gt_sfm_eval:
        sfm_points_score = torch.ones((int(sfm_points.shape[0]),), dtype=torch.float32)
        sfm_points_score_variants = {
            str(name): sfm_points_score.clone()
            for name in dlt_score_variants.keys()
        }
    else:
        sfm_points_score = geom["sfm_points_score"].detach().cpu().float().clone()
        sfm_points_score_variants = {
            str(name): torch.as_tensor(vv).detach().cpu().float().contiguous()
            for name, vv in (geom.get("sfm_points_score_variants") or {}).items()
        }

    return {
        "camera_extrinsics": geom["camera_extrinsics"].detach().cpu().float().clone(),
        "camera_intrinsics": camera_intrinsics,
        "sfm_camera_intrinsics": sfm_camera_intrinsics,
        "dlt_points": dlt_points,
        "dlt_mask": dlt_mask,
        "dlt_scores": dlt_scores,
        "dlt_score_default_key": geom.get("dlt_score_default_key", "reproj_inv1p"),
        "dlt_score_variants": dlt_score_variants,
        "sfm_points": sfm_points if gt_sfm_eval else geom["sfm_points"].detach().cpu().float().clone(),
        "sfm_points_score_default_key": geom.get("sfm_points_score_default_key", "reproj_inv1p"),
        "sfm_points_score": sfm_points_score,
        "sfm_points_score_variants": sfm_points_score_variants,
        "sfm_points_dense_dlt": sfm_points,
        # Tracks stay on their own raster (dlt_tracks_raster_hw), so they pass
        # through unresized; absent for gt-scaffold mode and pre-export caches.
        **{
            key: geom[key]
            for key in (
                "dlt_tracks_xyz",
                "dlt_tracks_xy",
                "dlt_tracks_mask",
                "dlt_tracks_score_variants",
                "dlt_tracks_raster_hw",
            )
            if (not gt_sfm_eval) and key in geom
        },
    }


class GgptPipelineRunner(ModelRunner):
    _shared_state_by_backend: Dict[str, Dict[str, Any]] = {}
    _ggpt_post_state_by_key: Dict[str, Dict[str, Any]] = {}
    _shared_vggt_feature_state_by_device: Dict[str, Dict[str, Any]] = {}
    SingleSceneGgptDataset = _SingleSceneGgptDataset
    make_legacy_val_single_scene_ggpt_dataset = staticmethod(_make_legacy_val_single_scene_ggpt_dataset)
    load_aligned_single_ggpt_scene = staticmethod(_load_aligned_single_ggpt_scene)

    def __init__(
            self,
            mode: str,
            device: torch.device,
            init_backend: str = "vggt",
            init_model_override: Optional[torch.nn.Module] = None,
            ba_camera_type: str = "PINHOLE",
            ba_shared_camera: bool = False,
            ba_calibrated: bool | None = None,
            pi3x_dlt_chain_iters: int = 1,
            pi3x_checkpoint: str | None = None,
            ggpt_train_run_dir: str | None = None,
            ggpt_ckpt_path: str | None = None,
            ggpt_model_overrides: Dict[str, Any] | None = None,
            disk_cache_root: str | None = None,
            gt_mask_geo_input: bool = False,
            gt_sfm_geo_input: bool = False,
            gt_points_at_dlt_support: bool = False,
            shuffle_vggt_features: bool = False,
            dlt_reproj_min: float | None = None,
            match_cycle_min: float | None = None,
            match_score_min: float | None = None,
            romav2_fullres_matching: bool = False,
            geom_init_backend_override: str | None = None,
            geom_init_backend_model_override: Optional[torch.nn.Module] = None,
    ):
        if mode not in _GGPT_BASE_MODES:
            raise ValueError(f"Unsupported GGPT mode: {mode}")
        if init_backend not in _GGPT_INIT_BACKENDS:
            raise ValueError(f"Unsupported GGPT init_backend: {init_backend!r}")
        if ba_camera_type not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"Unsupported GGPT BA camera_type: {ba_camera_type!r}")
        self.name = mode if init_backend == "vggt" else f"{mode}_{init_backend}"
        self.mode = mode
        self.device = device
        self.init_backend = str(init_backend)
        self.pi3x_dlt_chain_iters = int(pi3x_dlt_chain_iters)
        self.runtime_init_backend = (
            "pi3x"
            if self.init_backend in ("pi3x_with_pi3x_dlt", "pi3x_with_dlt_cams_and_points", "pi3x_with_pi3x_dlt_cams")
            else self.init_backend
        )
        pi3x_ckpt_path: Path | None = None
        if pi3x_checkpoint is not None and str(pi3x_checkpoint).strip():
            if self.runtime_init_backend != "pi3x":
                raise ValueError(
                    f"pi3x_checkpoint is only valid for pi3x-based init backends, got {self.init_backend!r}"
                )
            pi3x_ckpt_path = _resolve_local_path(str(pi3x_checkpoint), base_dir=Path.cwd())
            if pi3x_ckpt_path.is_file() is False:
                raise FileNotFoundError(f"Pi3X finetuned checkpoint not found: {pi3x_ckpt_path}")
        self.pi3x_checkpoint = None if pi3x_ckpt_path is None else str(pi3x_ckpt_path)
        self._disk_cache_pi3x_model_key = (
            None
            if pi3x_ckpt_path is None
            else f"{pi3x_ckpt_path}::{pi3x_ckpt_path.stat().st_mtime_ns}"
        )
        self.init_model_override = init_model_override
        self.ba_camera_type = str(ba_camera_type)
        self.ba_shared_camera = bool(ba_shared_camera)
        if ba_calibrated is None:
            _env_cal = os.environ.get("GGPT_BA_CALIBRATED", "").strip()
            ba_calibrated = bool(int(_env_cal)) if _env_cal else None
        self.ba_calibrated = None if ba_calibrated is None else bool(ba_calibrated)
        self.ggpt_model_overrides = None if ggpt_model_overrides is None else dict(ggpt_model_overrides)
        self.disk_cache_root = (
            _resolve_local_path(str(disk_cache_root), base_dir=Path.cwd())
            if disk_cache_root is not None and str(disk_cache_root).strip()
            else None
        )
        self.gt_mask_geo_input = bool(gt_mask_geo_input)
        self.gt_sfm_geo_input = bool(gt_sfm_geo_input)
        self.gt_points_at_dlt_support = bool(gt_points_at_dlt_support)
        if self.gt_sfm_geo_input and self.gt_points_at_dlt_support:
            raise ValueError("gt_sfm_geo_input and gt_points_at_dlt_support are mutually exclusive.")
        self.shuffle_vggt_features = bool(shuffle_vggt_features)
        self.dlt_reproj_min = None if dlt_reproj_min is None else float(dlt_reproj_min)
        self.match_cycle_min = None if match_cycle_min is None else float(match_cycle_min)
        self.match_score_min = None if match_score_min is None else float(match_score_min)
        self.romav2_fullres_matching = bool(romav2_fullres_matching)
        # Lets the geom (scaffold/BA) stage read a DIFFERENT backend's already-cached
        # disk scaffold than the one this runner's own feedforward stage uses — e.g.
        # pairing MASt3R-dagger's raw ff prediction with 4D-DRESS's officially-used
        # pi3-seeded scaffold, instead of building a new (never-used-elsewhere) scaffold
        # seeded from MASt3R-dagger's own ff. Only ever reads an existing cache; never
        # builds a new scaffold under the override backend (see load_or_build_geom_stage).
        self.geom_init_backend_override = (
            None if geom_init_backend_override is None else str(geom_init_backend_override)
        )
        # Only needed when geom_init_backend_override is one of h10dga/mast3r/dust3r,
        # which (per _stage_cache_settings) require an explicit resolved checkpoint
        # identity to compute the SAME pair_model cache-key that backend's own runs
        # used — this runner's own init_model_override belongs to its OWN ff backend
        # (e.g. Pi3), not the override backend, so it cannot be reused for this.
        self.geom_init_backend_model_override = geom_init_backend_model_override
        self._pi3x_dlt_prior_runner: Optional["GgptPipelineRunner"] = None
        self._post_dataset_target: str | None = None
        self._post_dense_stride: int = 4
        self._post_dense_require_vggt_features: bool = False
        self.mast3rsfm_config_name = "unposed"
        self._disk_cache_mast3rsfm_runtime_key: str | None = None
        if self.init_backend in ("pi3x_with_pi3x_dlt", "pi3x_with_dlt_cams_and_points", "pi3x_with_pi3x_dlt_cams"):
            if self.pi3x_dlt_chain_iters < 1:
                raise ValueError(
                    f"{self.init_backend!r} requires pi3x_dlt_chain_iters >= 1, got {self.pi3x_dlt_chain_iters}"
                )

        repo_root = None
        for parent in Path(__file__).resolve().parents:
            candidate = parent / "third_party" / "GGPT"
            if candidate.is_dir():
                repo_root = candidate
                break
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[1] / "third_party" / "GGPT"
        if repo_root.is_dir() is False:
            raise FileNotFoundError(f"GGPT repo not found at {repo_root}")
        self.repo_root = repo_root

        repo_root_str = str(repo_root)
        vggt_root_str = str(repo_root / "vggt")
        if repo_root_str not in sys.path:
            sys.path.insert(0, repo_root_str)
        if vggt_root_str not in sys.path:
            sys.path.insert(0, vggt_root_str)

        if self.runtime_init_backend == "vggt":
            ff_backend_name = "vggt-point"
        elif self.runtime_init_backend == "da3":
            ff_backend_name = "dav3"
        elif self.runtime_init_backend in (
                "pi3",
                "pi3x",
                "mapanything",
                "mast3rsfm",
                "h10dga",
                "mast3r",
                "dust3r",
                "pow3r",
                "pow3r_gtcam",
                "pow3r_gtpts",
                "pow3r_gtcampts",
                "pow3r_gt",
        ):
            ff_backend_name = None
        else:
            ff_backend_name = None

        resolved_pair_model_key: tuple[str, str] | None = None
        resolved_pow3r_model_key: str | None = None
        resolved_mast3rsfm_runtime_key: str | None = None
        resolved_vggtomega_runtime_key: str | None = None
        if self.runtime_init_backend in ("h10dga", "mast3r", "dust3r"):
            if self.init_model_override is None:
                raise ValueError(
                    f"init_backend={self.runtime_init_backend!r} requires an explicit init_model_override; "
                    "hidden checkpoint fallback is disabled."
                )
            resolved_pair_model_key = pair_model_cache_key(self.init_model_override)
        elif self.runtime_init_backend == "mast3rsfm":
            resolved_mast3rsfm_runtime_key = mast3rsfm_runtime_key(config_name=self.mast3rsfm_config_name)
        elif self.runtime_init_backend in ("pow3r", "pow3r_gtcam", "pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt"):
            resolved_pow3r_model_key = str(get_pow3r_checkpoint_path().resolve())
        elif self.runtime_init_backend == "vggtomega":
            resolved_vggtomega_runtime_key = vggtomega_runtime_key()
            self._vggtomega_repo_root = str(resolve_vggtomega_repo_root())
        else:
            self._vggtomega_repo_root = None
        self._disk_cache_pair_model_key = resolved_pair_model_key
        self._disk_cache_pow3r_model_key = resolved_pow3r_model_key
        self._disk_cache_mast3rsfm_runtime_key = resolved_mast3rsfm_runtime_key
        self._disk_cache_vggtomega_runtime_key = resolved_vggtomega_runtime_key

        # Same resolution as above, but for geom_init_backend_override's identity
        # (e.g. h10dga) instead of this runner's own ff backend (e.g. Pi3) — needed
        # so the geom-stage cache lookup reconstructs the SAME settings tuple the
        # override backend's own runs were cached under.
        self._geom_override_pair_model_key: tuple[str, str] | None = None
        self._geom_override_pow3r_model_key: str | None = None
        self._geom_override_mast3rsfm_runtime_key: str | None = None
        self._geom_override_vggtomega_runtime_key: str | None = None
        if self.geom_init_backend_override in ("h10dga", "mast3r", "dust3r"):
            if self.geom_init_backend_model_override is None:
                raise ValueError(
                    f"geom_init_backend_override={self.geom_init_backend_override!r} requires an "
                    "explicit geom_init_backend_model_override; hidden checkpoint fallback is disabled."
                )
            self._geom_override_pair_model_key = pair_model_cache_key(self.geom_init_backend_model_override)
        elif self.geom_init_backend_override == "mast3rsfm":
            self._geom_override_mast3rsfm_runtime_key = mast3rsfm_runtime_key(config_name=self.mast3rsfm_config_name)
        elif self.geom_init_backend_override in ("pow3r", "pow3r_gtcam", "pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt"):
            self._geom_override_pow3r_model_key = str(get_pow3r_checkpoint_path().resolve())
        elif self.geom_init_backend_override == "vggtomega":
            self._geom_override_vggtomega_runtime_key = vggtomega_runtime_key()

        backend_key_parts = [
            str(self.runtime_init_backend),
            f"device={_device_cache_key(device)}",
            f"camera_type={self.ba_camera_type}",
            f"shared_camera={int(self.ba_shared_camera)}",
            f"romav2_fullres={int(self.romav2_fullres_matching)}",
        ]
        if self.ba_calibrated is not None:
            backend_key_parts.append(f"calibrated={int(self.ba_calibrated)}")
        if resolved_pair_model_key is not None:
            backend_key_parts.append(f"pair_model={resolved_pair_model_key}")
        if resolved_mast3rsfm_runtime_key is not None:
            backend_key_parts.append(f"mast3rsfm_runtime={resolved_mast3rsfm_runtime_key}")
        if resolved_pow3r_model_key is not None:
            backend_key_parts.append(f"pow3r_model={resolved_pow3r_model_key}")
        if resolved_vggtomega_runtime_key is not None:
            backend_key_parts.append(f"vggtomega_runtime={resolved_vggtomega_runtime_key}")
        if self._disk_cache_pi3x_model_key is not None:
            backend_key_parts.append(f"pi3x_model={self._disk_cache_pi3x_model_key}")
        backend_key = "::".join(backend_key_parts)
        if backend_key not in GgptPipelineRunner._shared_state_by_backend:
            from omegaconf import OmegaConf
            from feedforward import FeedForward_Model
            from matching import init_match_models
            from sfm.sfm_func import run_sfm
            from ggpt.dataloader.base_dataset import BaseDataset as GgptBaseDataset
            from utils.points import aggregate_chunks
            from utils.common import move_to_device

            torch.set_float32_matmul_precision("highest")

            cfg_sfm = OmegaConf.load(str(repo_root / "configs" / "benchmark_sfm.yaml"))
            if ff_backend_name is not None:
                cfg_sfm.feedforward_config.model = ff_backend_name
            if self.runtime_init_backend == "da3":
                cfg_sfm.feedforward_config.dav3.input_pose = False
                if bool(cfg_sfm.feedforward_config.dav3.get("input_pose", False)):
                    raise AssertionError("GGPT init backend 'da3' must not use GT camera inputs in eval.")
            if self.runtime_init_backend == "pi3x":
                cfg_sfm.feedforward_config.pi3x.input_intrinsics = False
                cfg_sfm.feedforward_config.pi3x.input_extrinsics = False
            cfg_sfm.match_config.models = [
                m.strip() for m in os.environ.get("GGPT_MATCH_MODEL", "romav2-base").split(",") if m.strip()
            ]
            cfg_sfm.match_config.save_vis = False
            cfg_sfm.common_config.save_vis = False
            cfg_sfm.common_config.save_outputs = False
            cfg_sfm.common_config.run_sfm = True
            cfg_sfm.ba_config.camera_type = str(self.ba_camera_type)
            cfg_sfm.ba_config.shared_camera = bool(self.ba_shared_camera)
            if self.ba_calibrated is not None:
                cfg_sfm.ba_config.calibrated = bool(self.ba_calibrated)

            cfg_ggpt = OmegaConf.load(str(repo_root / "configs" / "benchmark_ggpt.yaml"))
            ff_model = None
            if self.runtime_init_backend in ("h10dga", "mast3r", "dust3r"):
                ff_model = self.init_model_override.to(device).eval()
            elif self.runtime_init_backend in ("pow3r", "pow3r_gtcam", "pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt"):
                ff_model = get_shared_pow3r_model(repo_root=repo_root.parent.parent, device=device)
            elif self.runtime_init_backend == "vggtomega":
                ff_model = load_vggtomega_model(device=device)
            elif self.runtime_init_backend in ("pi3", "pi3x"):
                try:
                    with _temporary_pi3_curope_shim():
                        if self.runtime_init_backend == "pi3x":
                            from pi3.models.pi3x import Pi3X
                            ff_model = Pi3X.from_pretrained("yyfz233/Pi3X", revision=PI3X_REVISION)
                            if self.pi3x_checkpoint is not None:
                                # scripts.pi3x.train checkpoints: {"model": state_dict, ...} with the
                                # same architecture as the released Pi3X config, so strict load.
                                ckpt = torch.load(self.pi3x_checkpoint, map_location="cpu", weights_only=False)
                                ff_model.load_state_dict(_extract_model_state_dict_from_checkpoint(ckpt), strict=True)
                                del ckpt
                            ff_model = ff_model.to(device).eval()
                        else:
                            from pi3.models.pi3 import Pi3
                            ff_model = Pi3.from_pretrained("yyfz233/Pi3", revision=PI3_REVISION).to(device).eval()
                except ModuleNotFoundError as e:
                    raise RuntimeError(
                        f"GGPT init backend {self.init_backend!r} requires the upstream Pi3 package to be installed "
                        "in the active environment."
                    ) from e
            elif ff_backend_name is not None:
                try:
                    ff_model = FeedForward_Model(cfg_sfm.feedforward_config).to(device).eval()
                except ModuleNotFoundError as e:
                    raise RuntimeError(
                        f"GGPT init backend {self.init_backend!r} is configured in third_party/GGPT, "
                        f"but its dependency is missing from this environment: {e}"
                    ) from e
            match_models = init_match_models(cfg_sfm.match_config.models, device=device)

            GgptPipelineRunner._shared_state_by_backend[backend_key] = {
                "aggregate_chunks": aggregate_chunks,
                "move_to_device": move_to_device,
                "run_sfm": run_sfm,
                "ggpt_base_dataset_cls": GgptBaseDataset,
                "cfg_sfm": cfg_sfm,
                "ff_model": ff_model,
                "match_models": match_models,
            }

        shared = GgptPipelineRunner._shared_state_by_backend[backend_key]
        self._aggregate_chunks = shared["aggregate_chunks"]
        self._move_to_device = shared["move_to_device"]
        self._run_sfm = shared["run_sfm"]
        self._ggpt_base_dataset_cls = shared["ggpt_base_dataset_cls"]
        self.cfg_sfm = shared["cfg_sfm"]
        self.ff_model = shared["ff_model"]
        self.match_models = shared["match_models"]
        self.ggpt_model = None
        self.ggpt_dataset_kwargs = None
        self._vggt_feature_ff_model: torch.nn.Module | None = None
        if self.mode in ("ggpt_post", "ggpt_post_no_gt_input_filters"):
            post_state_lookup_key = "::".join(
                [
                    f"device={_device_cache_key(device)}",
                    str(ggpt_train_run_dir or "<benchmark>"),
                    str(ggpt_ckpt_path or "<default>"),
                    str(sorted((self.ggpt_model_overrides or {}).items())),
                ]
            )
            if post_state_lookup_key not in GgptPipelineRunner._ggpt_post_state_by_key:
                GgptPipelineRunner._ggpt_post_state_by_key[post_state_lookup_key] = _load_ggpt_post_state(
                    repo_root=repo_root,
                    device=device,
                    base_dataset_cls=self._ggpt_base_dataset_cls,
                    train_run_dir=ggpt_train_run_dir,
                    ckpt_path=ggpt_ckpt_path,
                    model_overrides=self.ggpt_model_overrides,
                )
            post_state = GgptPipelineRunner._ggpt_post_state_by_key[post_state_lookup_key]
            self.ggpt_model = post_state["ggpt_model"]
            self.ggpt_dataset_kwargs = post_state["ggpt_dataset_kwargs"]
            self._post_dataset_target = str(post_state.get("dataset_target") or "")
            self._post_dense_stride = int(post_state.get("dense_stride", 4))
            self._post_dense_require_vggt_features = bool(post_state.get("dense_require_vggt_features", False))
            if self._post_dense_require_vggt_features:
                if self.runtime_init_backend == "vggt":
                    self._vggt_feature_ff_model = self.ff_model
                else:
                    vggt_feature_key = f"device={_device_cache_key(device)}"
                    if vggt_feature_key not in GgptPipelineRunner._shared_vggt_feature_state_by_device:
                        from omegaconf import OmegaConf
                        from feedforward import FeedForward_Model

                        cfg_vggt = OmegaConf.load(str(repo_root / "configs" / "benchmark_sfm.yaml"))
                        cfg_vggt.feedforward_config.model = "vggt-point"
                        GgptPipelineRunner._shared_vggt_feature_state_by_device[vggt_feature_key] = {
                            "ff_model": FeedForward_Model(cfg_vggt.feedforward_config).to(device).eval(),
                        }
                    self._vggt_feature_ff_model = GgptPipelineRunner._shared_vggt_feature_state_by_device[
                        vggt_feature_key
                    ]["ff_model"]
        if self.init_backend in ("pi3x_with_pi3x_dlt", "pi3x_with_dlt_cams_and_points", "pi3x_with_pi3x_dlt_cams"):
            child_iters = self.pi3x_dlt_chain_iters - 1
            child_init_backend = "pi3x" if child_iters <= 0 else self.init_backend
            self._pi3x_dlt_prior_runner = GgptPipelineRunner(
                mode="ggpt_dlt",
                device=device,
                init_backend=child_init_backend,
                ba_camera_type=ba_camera_type,
                ba_shared_camera=ba_shared_camera,
                ba_calibrated=ba_calibrated,
                pi3x_dlt_chain_iters=max(child_iters, 1),
                pi3x_checkpoint=self.pi3x_checkpoint,
                disk_cache_root=disk_cache_root,
                gt_mask_geo_input=self.gt_mask_geo_input,
                gt_sfm_geo_input=self.gt_sfm_geo_input,
                gt_points_at_dlt_support=self.gt_points_at_dlt_support,
                romav2_fullres_matching=self.romav2_fullres_matching,
            )

    def post_cache_name(self) -> str:
        return "post_no_gt_input_filters" if self.mode == "ggpt_post_no_gt_input_filters" else "post"

    def _scene_cache_key(self, batch: Dict[str, torch.Tensor]) -> Tuple[str, str, int, int]:
        return (
            str(batch.get("dataset_name", "unknown")),
            str(batch.get("seq_name", "unknown")),
            int(batch["images"].shape[1]),
            int(batch["images"].shape[2]),
        )

    @staticmethod
    def _resize_hw_last_tensor(x: torch.Tensor, target_h: int, target_w: int, mode: str) -> torch.Tensor:
        if x.ndim == 4:
            x_nchw = x.permute(0, 3, 1, 2)
            if mode == "nearest":
                y = torch.nn.functional.interpolate(x_nchw, size=(int(target_h), int(target_w)), mode="nearest")
            else:
                y = torch.nn.functional.interpolate(
                    x_nchw,
                    size=(int(target_h), int(target_w)),
                    mode=mode,
                    align_corners=False,
                )
            return y.permute(0, 2, 3, 1).contiguous()
        if x.ndim == 3:
            x_nchw = x.unsqueeze(1)
            y = torch.nn.functional.interpolate(x_nchw, size=(int(target_h), int(target_w)), mode="nearest")
            return y[:, 0]
        raise ValueError(f"Unsupported tensor shape for resize: {tuple(x.shape)}")

    @staticmethod
    def _resize_intrinsics(
            intrinsics: torch.Tensor,
            src_h: int,
            src_w: int,
            dst_h: int,
            dst_w: int,
    ) -> torch.Tensor:
        from ggpt_evaluation.metrics import _assert_intrinsics_hw

        sx = float(dst_w) / float(src_w)
        sy = float(dst_h) / float(src_h)
        out = intrinsics.clone()
        out[:, 0, :] = out[:, 0, :] * sx
        out[:, 1, :] = out[:, 1, :] * sy
        out[:, 0, 2] = out[:, 0, 2] + 0.5 * (sx - 1.0)
        out[:, 1, 2] = out[:, 1, 2] + 0.5 * (sy - 1.0)
        _assert_intrinsics_hw(out, dst_h, dst_w, name="resized intrinsics")
        return out

    def _stage_cache_settings(self, stage_name: str) -> Tuple[Tuple[str, str], ...]:
        if stage_name not in ("ff", "geom"):
            raise ValueError(f"Unsupported cache stage {stage_name!r}")
        # geom_init_backend_override only ever changes which EXISTING disk cache the
        # geom stage looks up (see load_or_build_geom_stage); it never changes what the
        # ff stage itself does. So the settings tuple below must look exactly like the
        # override backend's own settings tuple would, or the lookup silently misses.
        use_override = stage_name == "geom" and self.geom_init_backend_override is not None
        eff_init_backend = self.geom_init_backend_override if use_override else self.init_backend
        eff_runtime_init_backend = self.geom_init_backend_override if use_override else self.runtime_init_backend
        eff_pair_model_key = self._geom_override_pair_model_key if use_override else self._disk_cache_pair_model_key
        eff_mast3rsfm_runtime_key = (
            self._geom_override_mast3rsfm_runtime_key if use_override else self._disk_cache_mast3rsfm_runtime_key
        )
        eff_pow3r_model_key = self._geom_override_pow3r_model_key if use_override else self._disk_cache_pow3r_model_key
        eff_vggtomega_runtime_key = (
            self._geom_override_vggtomega_runtime_key if use_override else self._disk_cache_vggtomega_runtime_key
        )
        # Every stage result must be uniquely identified by the settings that can change its payload.
        # Keep this list explicit rather than hiding it behind one opaque cache key or content hash.
        settings = [
            ("init_backend", str(eff_init_backend)),
        ]
        if self._disk_cache_pi3x_model_key is not None and not use_override:
            # A finetuned Pi3X changes every ff/geom payload; without this key a
            # checkpoint swap would silently reuse public-weights caches.
            settings.append(("pi3x_model", self._disk_cache_pi3x_model_key))
        if eff_runtime_init_backend in ("h10dga", "mast3r", "dust3r"):
            if eff_pair_model_key is None:
                raise AssertionError(
                    f"{eff_runtime_init_backend} disk cache key requires an explicit resolved pair-model identity"
                )
            path, version = eff_pair_model_key
            settings.append(("pair_model", path))
            if version:
                settings.append(("pair_model_version", version))
        if eff_runtime_init_backend == "mast3rsfm":
            if (
                    not isinstance(eff_mast3rsfm_runtime_key, str)
                    or not eff_mast3rsfm_runtime_key.strip()
            ):
                raise AssertionError(f"{eff_runtime_init_backend} disk cache key requires an explicit runtime fingerprint")
            settings.append(("mast3rsfm_runtime", eff_mast3rsfm_runtime_key))
        if eff_runtime_init_backend in ("pow3r", "pow3r_gtcam", "pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt"):
            if not isinstance(eff_pow3r_model_key, str) or not eff_pow3r_model_key.strip():
                raise AssertionError("pow3r disk cache key requires an explicit resolved pow3r model identity")
            settings.append(("pow3r_model", eff_pow3r_model_key))
        if eff_runtime_init_backend == "vggtomega":
            if (
                    not isinstance(eff_vggtomega_runtime_key, str)
                    or not eff_vggtomega_runtime_key.strip()
            ):
                raise AssertionError("vggtomega disk cache key requires an explicit runtime fingerprint")
            settings.append(("vggtomega_runtime", eff_vggtomega_runtime_key))
        if not use_override and self.init_backend in (
                "pi3x_with_pi3x_dlt", "pi3x_with_dlt_cams_and_points", "pi3x_with_pi3x_dlt_cams",
        ):
            settings.append(("pi3x_dlt_chain_iters", str(int(self.pi3x_dlt_chain_iters))))
            if self.gt_mask_geo_input:
                settings.append(("gt_mask_geo_input", "1"))
            if self.gt_sfm_geo_input:
                settings.append(("gt_sfm_geo_input", "1"))
            if self.gt_points_at_dlt_support:
                settings.append(("gt_points_at_dlt_support", "1"))
        if stage_name == "geom":
            settings.extend(
                [
                    ("ba_camera_type", str(self.ba_camera_type)),
                    ("ba_shared_camera", str(int(self.ba_shared_camera))),
                ]
            )
            if self.ba_calibrated is not None:
                settings.append(("ba_calibrated", str(int(self.ba_calibrated))))
            if self.romav2_fullres_matching:
                settings.append(("romav2_fullres_matching", "1"))
        return tuple(settings)

    def _shared_cache_dir(self, batch: Dict[str, torch.Tensor], stage_name: str) -> Path | None:
        if self.disk_cache_root is None:
            return None
        dataset_name, seq_name, eval_h, eval_w = self._scene_cache_key(batch)
        cache_dir = (
            self.disk_cache_root
            / "shared"
            / _sanitize_path_component(dataset_name)
            / _sanitize_path_component(seq_name)
            / f"{int(eval_h)}x{int(eval_w)}"
            / _sanitize_path_component(stage_name)
        )
        for key, value in self._stage_cache_settings(stage_name):
            cache_dir = cache_dir / f"{_sanitize_path_component(key)}={_sanitize_path_component(value)}"
        return cache_dir

    def post_uses_dense_scene(self) -> bool:
        target = str(self._post_dataset_target or "")
        if target.endswith("DenseTrainDataset"):
            return True
        if self.ggpt_model is not None and self.ggpt_model.__class__.__name__ == "PlainPointTransformerPredictor":
            return True
        return False

    def _shared_cache_path(self, batch: Dict[str, torch.Tensor], stage_name: str) -> Path | None:
        cache_dir = self._shared_cache_dir(batch, stage_name)
        if cache_dir is None:
            return None
        return cache_dir / "cache.pt"

    def _load_disk_cache(self, path: Path | None) -> Any | None:
        if path is None or path.is_file() is False:
            return None
        return torch.load(str(path), map_location="cpu", weights_only=False)

    def _save_disk_cache(self, path: Path | None, payload: Any) -> None:
        if path is None:
            return
        _torch_save_atomic(path, _tree_to_cpu(payload))

    def _load_stage_disk_cache(self, batch: Dict[str, torch.Tensor], stage_name: str) -> Dict[str, Any] | None:
        path = self._shared_cache_path(batch, stage_name)
        payload = self._load_disk_cache(path)
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise TypeError(f"Expected dict payload for cached {stage_name} stage, got {type(payload)!r}")
        expected_settings = dict(self._stage_cache_settings(stage_name))
        cached_settings = payload.get("_cache_settings")
        if cached_settings != expected_settings:
            return None
        out = dict(payload)
        out.pop("_cache_settings", None)
        return out

    def _save_stage_disk_cache(self, batch: Dict[str, torch.Tensor], stage_name: str, payload: Dict[str, Any]) -> None:
        path = self._shared_cache_path(batch, stage_name)
        stored_payload = dict(payload)
        stored_payload["_cache_settings"] = dict(self._stage_cache_settings(stage_name))
        self._save_disk_cache(path, stored_payload)

    run_pi3_feedforward = run_pi3_feedforward
    run_pairmodel_freecam_dga_feedforward = run_pairmodel_freecam_dga_feedforward
    run_pow3r_feedforward = run_pow3r_feedforward
    run_mapanything_feedforward = run_mapanything_feedforward
    run_vggtomega_feedforward = run_vggtomega_feedforward
    world_points_to_depth_map = staticmethod(world_points_to_depth_map)
    run_pi3x_with_dlt_prior_feedforward = run_pi3x_with_dlt_prior_feedforward
    load_or_build_ff_stage = load_or_build_ff_stage

    build_geom_gt_inputs = build_geom_gt_inputs
    _romav2_matching_images = _romav2_matching_images
    _maybe_write_romav2_fullres_verify = _maybe_write_romav2_fullres_verify
    run_geom_stage = run_geom_stage
    resolve_geom_camera_payload = resolve_geom_camera_payload
    sanitize_dense_dlt_scores = sanitize_dense_dlt_scores
    sanitize_sparse_sfm_outputs = sanitize_sparse_sfm_outputs
    augment_geom_with_eval_gt = augment_geom_with_eval_gt
    build_geom_stage_payload = build_geom_stage_payload
    load_or_build_geom_stage = load_or_build_geom_stage
    masked_points_flat = staticmethod(masked_points_flat)
    materialize_geom_eval_payload = materialize_geom_eval_payload

    build_post_prediction = build_post_prediction

    @staticmethod
    def cache_result(
            *,
            points: torch.Tensor,
            mask: torch.Tensor,
            payload: Dict[str, Any],
            camera_extrinsics: torch.Tensor | None = None,
            extra: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        out = {
            "points": points.detach().cpu().float(),
            "mask": mask.detach().cpu().bool(),
            "camera_extrinsics": (
                payload["camera_extrinsics"]
                if camera_extrinsics is None
                else camera_extrinsics.detach().cpu().float()
            ),
            "camera_intrinsics": payload["camera_intrinsics"],
        }
        if "images" in payload:
            out["images"] = torch.as_tensor(payload["images"]).detach().cpu().float()
        elif "images_ff" in payload:
            out["images"] = torch.as_tensor(payload["images_ff"]).detach().cpu().float()
        for key in _GEOM_RESULT_KEYS:
            if key in payload:
                out[key] = payload[key]
        if extra:
            out.update(extra)
        return out

    @staticmethod
    def _prediction_from_cache(
            cache_entry: Dict[str, Any],
            *,
            points_conf_key: str | None = None,
            include_post_keys: bool = False,
    ) -> Dict[str, Any]:
        out = {
            "points": cache_entry["points"],
            "mask": cache_entry["mask"],
            "camera_extrinsics": cache_entry["camera_extrinsics"],
            "camera_intrinsics": cache_entry["camera_intrinsics"],
        }
        if "images" in cache_entry:
            out["images"] = cache_entry["images"]
        elif "images_ff" in cache_entry:
            out["images"] = cache_entry["images_ff"]
        if points_conf_key is not None:
            out["points_conf"] = cache_entry[points_conf_key]
        for key in _GEOM_RESULT_KEYS:
            if key in cache_entry:
                out[key] = cache_entry[key]
        if include_post_keys:
            for key in _POST_RESULT_KEYS:
                if key in cache_entry:
                    out[key] = cache_entry[key]
        return out

    build_dummy_prediction = build_dummy_prediction
    build_maskonly_prediction = build_maskonly_prediction
    fit_affine_invdepth_completion = staticmethod(fit_affine_invdepth_completion)
    build_dummy3_prediction = build_dummy3_prediction
    fit_scale_depth_completion = staticmethod(fit_scale_depth_completion)

    def build_dummy4_prediction(self, batch: Dict[str, torch.Tensor], cache: Dict[str, Dict[str, Any]]) -> None:
        if "dummy4" in cache:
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
        dummy4 = build_dummy4_fused_prediction(
            prior_pred={
                "points": ff["points"],
                "mask": ff["mask"],
                "camera_extrinsics": ff["camera_extrinsics"],
                "images": ff["images_ff"],
            },
            dlt_pred=geom_payload,
            images=ff["images_ff"],
            paste_scaffold=(dummy_fusion_mode() == "paste"),
        )
        cache["dummy4"] = dummy4

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        _assert_batch_intrinsics_centered(batch)
        cache: Dict[str, Dict[str, Any]] = {}

        if self.mode == "ggpt_init":
            self.load_or_build_ff_stage(batch, cache)
            return self._prediction_from_cache(
                cache["ff"],
                points_conf_key="ff_conf",
            )

        if self.mode == "ggpt_dummy":
            self.build_dummy_prediction(batch, cache)
            return self._prediction_from_cache(cache["dummy"])

        if self.mode == "ggpt_maskonly":
            self.build_maskonly_prediction(batch, cache)
            return self._prediction_from_cache(cache["maskonly"])

        if self.mode == "ggpt_dummy3":
            self.build_dummy3_prediction(batch, cache)
            return self._prediction_from_cache(cache["dummy3"])

        if self.mode == "ggpt_dummy4":
            self.build_dummy4_prediction(batch, cache)
            return self._prediction_from_cache(cache["dummy4"])

        if self.mode == "ggpt_dlt":
            self.load_or_build_ff_stage(batch, cache)
            self.load_or_build_geom_stage(batch, cache)
            geom = _prepare_geom_for_eval_input(
                cache["geom"],
                gt_mask_geo_input=bool(getattr(self, "gt_mask_geo_input", False)),
                gt_sfm_geo_input=bool(getattr(self, "gt_sfm_geo_input", False)),
                gt_points_at_dlt_support=bool(getattr(self, "gt_points_at_dlt_support", False)),
                dlt_reproj_min=self.dlt_reproj_min,
                match_cycle_min=self.match_cycle_min,
                match_score_min=self.match_score_min,
            )
            geom_payload = self.materialize_geom_eval_payload(
                ff=cache["ff"],
                geom=geom,
                finite_dense_dlt=True,
            )
            return self._prediction_from_cache(
                self.cache_result(
                    points=geom_payload["dlt_points"],
                    mask=geom_payload["dlt_mask"],
                    payload=geom_payload,
                    extra={"images": cache["ff"]["images_ff"]},
                )
            )
        self.build_post_prediction(batch, cache)
        return self._prediction_from_cache(
            cache[self.post_cache_name()],
            include_post_keys=True,
        )
