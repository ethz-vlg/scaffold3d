from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Tuple

import numpy as np
import torch

from dust3r.utils.geometry import normalize_centered_intrinsics_to_opencv
from ggpt_evaluation.metrics import _assert_intrinsics_hw
from ggpt_evaluation.utils.dga import stable_dga_seed
from ggpt_evaluation.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map_torch
from .common import _recover_focal_shift_from_local_points, _resize_rgb_hw_last_lanczos

if TYPE_CHECKING:
    from .ggpt_pipeline import GgptPipelineRunner


def mast3rsfm_runtime_key(*args, **kwargs) -> str:
    from ggpt_evaluation.utils.mast3rsfm_public import mast3rsfm_runtime_key as _runtime_key

    return _runtime_key(*args, **kwargs)


def _required_post_vggt_feature_kind(self: "GgptPipelineRunner") -> str | None:
    if not bool(getattr(self, "_post_dense_require_vggt_features", False)):
        return None
    ggpt_model = getattr(self, "ggpt_model", None)
    if ggpt_model is None:
        return None
    mode = str(getattr(ggpt_model, "image_feature_mode", "") or "").strip().lower()
    if mode in {"vggt__cnn_upsample", "vggt__anyup_upsample"}:
        return "cnn"
    if mode == "vggt__dpt_upsample":
        return "dpt"
    return None


def _ensure_post_vggt_features(
        self: "GgptPipelineRunner",
        *,
        ff_cache: Dict[str, Any],
        images_model: torch.Tensor,
        gt_intr_model: torch.Tensor,
        gt_extr34: torch.Tensor,
) -> bool:
    kind = _required_post_vggt_feature_kind(self)
    if kind is None:
        return False
    if kind == "cnn" and isinstance(ff_cache.get("vggt_cnn_features"), torch.Tensor):
        return False
    if kind == "dpt" and isinstance(ff_cache.get("vggt_dpt_tokens"), (list, tuple)):
        return False
    if self._vggt_feature_ff_model is None:
        raise AssertionError(
            "GGPT post row requires VGGT side features, but no auxiliary VGGT feedforward model was loaded."
        )
    with torch.no_grad():
        vggt_outputs = self._vggt_feature_ff_model(
            images=images_model,
            preprocessed=True,
            gt_dict={"intrinsics": gt_intr_model, "extrinsics": gt_extr34},
        )
    changed = False
    if isinstance(vggt_outputs.get("vggt_cnn_features"), torch.Tensor):
        ff_cache["vggt_cnn_features"] = vggt_outputs["vggt_cnn_features"].detach().cpu().float()
        changed = True
    if isinstance(vggt_outputs.get("vggt_dpt_tokens"), (list, tuple)):
        ff_cache["vggt_dpt_tokens"] = tuple(
            torch.as_tensor(x).detach().cpu().float() for x in vggt_outputs["vggt_dpt_tokens"]
        )
        changed = True
    if kind == "cnn" and "vggt_cnn_features" not in ff_cache:
        raise AssertionError("Auxiliary VGGT feedforward did not return vggt_cnn_features.")
    if kind == "dpt" and "vggt_dpt_tokens" not in ff_cache:
        raise AssertionError("Auxiliary VGGT feedforward did not return vggt_dpt_tokens.")
    return changed


def run_vggtomega_feedforward(
        self: "GgptPipelineRunner",
        images_model: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    if self.ff_model is None:
        raise AssertionError("VGGT-Omega feedforward requested without a loaded model.")
    repo = getattr(self, "_vggtomega_repo_root", None)
    if repo is not None and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from vggt_omega.utils.pose_enc import encoding_to_camera

    imgs = images_model.permute(0, 3, 1, 2).unsqueeze(0).to(self.device).contiguous()
    with torch.no_grad():
        preds = self.ff_model(imgs)
    pose_enc = preds.get("pose_enc")
    depth = preds.get("depth")
    depth_conf = preds.get("depth_conf")
    if not isinstance(pose_enc, torch.Tensor):
        raise RuntimeError("VGGT-Omega output is missing pose_enc.")
    if not isinstance(depth, torch.Tensor):
        raise RuntimeError("VGGT-Omega output is missing depth.")
    extr, intr_native = encoding_to_camera(pose_enc, imgs.shape[-2:])
    extr = extr[0].float()
    intr_native = intr_native[0].float()
    if depth.ndim == 5 and depth.shape[-1] == 1:
        depth_map = depth[0, ..., 0].float()
    elif depth.ndim == 4:
        depth_map = depth[0].float()
    else:
        raise RuntimeError(f"Unsupported VGGT-Omega depth shape: {tuple(depth.shape)}")
    points = unproject_depth_map_to_point_map_torch(depth_map, extr, intr_native)
    if isinstance(depth_conf, torch.Tensor):
        conf = depth_conf[0].float()
        if conf.ndim == 4 and conf.shape[-1] == 1:
            conf = conf[..., 0]
    else:
        conf = torch.isfinite(points).all(dim=-1).float()
    return {
        "images_ff": images_model,
        "points": points.float(),
        "points_conf": conf.float(),
        "extrinsics": extr.float(),
        # Keep the released model's native center convention here. The shared
        # GGPT wrapper normalizes it to OpenCV centers after any internal resize.
        "intrinsics": intr_native.float(),
    }


def run_pi3_feedforward(
        self: "GgptPipelineRunner",
        images_model: torch.Tensor,
        *,
        depths_model: torch.Tensor | None = None,
        intrinsics_model: torch.Tensor | None = None,
        poses_c2w_model: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    if self.ff_model is None:
        raise AssertionError("Pi3 feedforward requested without a loaded Pi3 model.")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    imgs = images_model.permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
    kwargs: Dict[str, Any] = {}
    if depths_model is not None or intrinsics_model is not None or poses_c2w_model is not None:
        if self.runtime_init_backend != "pi3x":
            raise AssertionError(
                f"Multimodal priors are only supported for Pi3X, got runtime backend {self.runtime_init_backend!r}"
            )
        num_views = int(images_model.shape[0])
        mask_add_depth = torch.ones((1, num_views), dtype=torch.bool,
                                    device=self.device) if depths_model is not None else torch.zeros((1, num_views),
                                                                                                     dtype=torch.bool,
                                                                                                     device=self.device)
        mask_add_ray = torch.ones((1, num_views), dtype=torch.bool,
                                  device=self.device) if intrinsics_model is not None else torch.zeros(
            (1, num_views), dtype=torch.bool, device=self.device)
        mask_add_pose = torch.ones((1, num_views), dtype=torch.bool,
                                   device=self.device) if poses_c2w_model is not None else torch.zeros(
            (1, num_views), dtype=torch.bool, device=self.device)
        kwargs.update(
            with_prior=True,
            mask_add_depth=mask_add_depth,
            mask_add_ray=mask_add_ray,
            mask_add_pose=mask_add_pose,
        )
        if depths_model is not None:
            kwargs["depths"] = depths_model.unsqueeze(0).to(self.device).float()
        if intrinsics_model is not None:
            kwargs["intrinsics"] = intrinsics_model.unsqueeze(0).to(self.device).float()
        if poses_c2w_model is not None:
            kwargs["poses"] = poses_c2w_model.unsqueeze(0).to(self.device).float()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            res = self.ff_model(imgs, **kwargs)
    local_points = res["local_points"][0].float()
    conf_logits = res["conf"][0, ..., 0].float()
    hh = int(local_points.shape[1])
    ww = int(local_points.shape[2])
    if intrinsics_model is not None:
        intrinsics = intrinsics_model.to(self.device).float()
    else:
        conf_mask = torch.sigmoid(conf_logits) > 0.1
        focal_rel, _shift = _recover_focal_shift_from_local_points(local_points, conf_mask)
        aspect_ratio = float(ww) / float(hh)
        focal_px = (focal_rel / 2.0 * (1.0 + aspect_ratio ** 2) ** 0.5) * float(hh)
        intrinsics = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(
            local_points.shape[0], 1, 1)
        intrinsics[:, 0, 0] = focal_px
        intrinsics[:, 1, 1] = focal_px
        intrinsics[:, 0, 2] = (float(ww) - 1.0) / 2.0
        intrinsics[:, 1, 2] = (float(hh) - 1.0) / 2.0
    extrinsics = closed_form_inverse_se3(res["camera_poses"][0].float())
    return {
        "images_ff": images_model,
        "points": res["points"][0].float(),
        "points_conf": conf_logits.exp() + 1.0,
        "extrinsics": extrinsics.float(),
        "intrinsics": intrinsics,
    }


def _pair_preds_from_pair_model(
        model: torch.nn.Module,
        view1: dict,
        view2: dict,
        *,
        device: torch.device,
) -> Dict[str, torch.Tensor]:
    from mast3r.cloud_opt.sparse_ga import symmetric_inference

    res11, res21, res22, res12 = symmetric_inference(model, view1, view2, device=device)

    def _crop_tensor(x: Any, height: int, width: int) -> Any:
        if not isinstance(x, torch.Tensor):
            return x
        if x.ndim == 2 and x.shape[0] >= height and x.shape[1] >= width:
            return x[:height, :width]
        if x.ndim == 3 and x.shape[0] >= height and x.shape[1] >= width:
            return x[:height, :width]
        if x.ndim == 3 and x.shape[1] >= height and x.shape[2] >= width:
            return x[:, :height, :width]
        if x.ndim == 4 and x.shape[1] >= height and x.shape[2] >= width:
            return x[:, :height, :width]
        if x.ndim == 4 and x.shape[2] >= height and x.shape[3] >= width:
            return x[:, :, :height, :width]
        return x

    def _crop_res(res: Dict[str, torch.Tensor], height: int, width: int) -> Dict[str, torch.Tensor]:
        return {k: _crop_tensor(v, height, width) for k, v in res.items()}

    h1, w1 = view1["orig_shape"].tolist()
    h2, w2 = view2["orig_shape"].tolist()
    res11 = _crop_res(res11, h1, w1)
    res12 = _crop_res(res12, h1, w1)
    res21 = _crop_res(res21, h2, w2)
    res22 = _crop_res(res22, h2, w2)

    def _pack(res: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {
            "pts3d": res["pts3d"].detach().cpu().float(),
            "conf": res["conf"].detach().cpu().float(),
        }
        desc = res.get("desc")
        if isinstance(desc, torch.Tensor):
            desc_conf = res.get("desc_conf", res.get("conf"))
            if not isinstance(desc_conf, torch.Tensor):
                raise TypeError(f"desc_conf must be a tensor when desc is present, got {type(desc_conf)!r}")
            out["desc"] = desc.detach().cpu().float()
            out["desc_conf"] = desc_conf.detach().cpu().float()
        return out

    p11 = _pack(res11)
    p21 = _pack(res21)
    p22 = _pack(res22)
    p12 = _pack(res12)

    pair = {
        "X11": p11["pts3d"],
        "C11": p11["conf"],
        "X21": p21["pts3d"],
        "C21": p21["conf"],
        "X22": p22["pts3d"],
        "C22": p22["conf"],
        "X12": p12["pts3d"],
        "C12": p12["conf"],
    }
    if "desc" in p11:
        pair.update({
            "desc11": p11["desc"],
            "qonfs11": p11["desc_conf"],
            "desc21": p21["desc"],
            "qonfs21": p21["desc_conf"],
            "desc22": p22["desc"],
            "qonfs22": p22["desc_conf"],
            "desc12": p12["desc"],
            "qonfs12": p12["desc_conf"],
        })
    return pair


def run_pairmodel_freecam_dga_feedforward(
        self: "GgptPipelineRunner",
        images_model: torch.Tensor,
        *,
        debug_gt_points_model: torch.Tensor | None = None,
        debug_gt_mask_model: torch.Tensor | None = None,
        debug_images_model: torch.Tensor | None = None,
        dga_seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    from ggpt_evaluation.utils.dga import run_dga_free_cameras

    if self.ff_model is None:
        raise AssertionError("H10DGA feedforward requested without a loaded H10 model.")
    if images_model.ndim != 4 or images_model.shape[-1] != 3:
        raise AssertionError(f"H10DGA images_model must be [V,H,W,3], got {tuple(images_model.shape)}")
    num_views = int(images_model.shape[0])
    if num_views < 2:
        raise AssertionError(f"H10DGA requires at least 2 views, got {num_views}")
    height = int(images_model.shape[1])
    width = int(images_model.shape[2])
    if height > width:
        raise AssertionError(f"H10DGA expects landscape inputs, got {(height, width)}")
    if (height % 16) != 0 or (width % 16) != 0:
        raise AssertionError(f"H10DGA expects eval size divisible by 16, got {(height, width)}")

    views = []
    for view_idx in range(num_views):
        img_t = images_model[view_idx].detach().cpu().float().permute(2, 0, 1).contiguous()
        img_t = (img_t - 0.5) / 0.5
        views.append(
            {
                "img": img_t.unsqueeze(0),
                "true_shape": np.int32([[height, width]]),
                "orig_shape": torch.as_tensor([height, width], dtype=torch.int64),
            }
        )

    pair_preds: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        for i in range(num_views):
            for j in range(i + 1, num_views):
                pair_preds[(i, j)] = _pair_preds_from_pair_model(self.ff_model, views[i], views[j], device=self.device)

    dga_out = run_dga_free_cameras(
        pair_preds=pair_preds,
        debug_gt_points_internal=debug_gt_points_model,
        debug_gt_mask_internal=debug_gt_mask_model,
        debug_images_internal=debug_images_model,
        dga_seed=dga_seed,
        device=self.device,
        verbose=False,
    )
    return {
        "images_ff": images_model,
        "points": dga_out["points_internal"].detach().float().clone(),
        "points_conf": dga_out["conf_internal"].detach().float().clone(),
        "extrinsics": dga_out["camera_extrinsics_w2c"].detach().float(),
        "intrinsics": dga_out["camera_intrinsics_internal"].detach().float(),
    }


def run_mast3rsfm_yutong_feedforward(
        self: "GgptPipelineRunner",
        images_model: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    from ggpt_evaluation.utils.mast3rsfm_public import run_mast3rsfm_scene

    if images_model.ndim != 4 or images_model.shape[-1] != 3:
        raise AssertionError(f"MASt3R-SfM images_model must be [V,H,W,3], got {tuple(images_model.shape)}")
    return run_mast3rsfm_scene(
        images_vhw3=images_model,
        cache_dir=str(self.disk_cache_root or Path.cwd() / ".cache"),
        config_name=str(getattr(self, "mast3rsfm_config_name", "unposed")),
        device=str(self.device),
    )


def run_pow3r_feedforward(
        self: "GgptPipelineRunner",
        images_model: torch.Tensor,
        *,
        gt_intr_model: torch.Tensor | None = None,
        gt_extr4_model: torch.Tensor | None = None,
        depths_model: torch.Tensor | None = None,
        dga_seed: int | None = None,
) -> Dict[str, torch.Tensor]:
    from ggpt_evaluation.utils.dga import run_dga_free_cameras
    from ggpt_evaluation.utils.pow3r_official import build_pow3r_pair_preds

    if self.ff_model is None:
        raise AssertionError("Pow3R feedforward requested without a loaded Pow3R model.")
    if images_model.ndim != 4 or images_model.shape[-1] != 3:
        raise AssertionError(f"Pow3R images_model must be [V,H,W,3], got {tuple(images_model.shape)}")
    num_views = int(images_model.shape[0])
    if num_views < 2:
        raise AssertionError(f"Pow3R requires at least 2 views, got {num_views}")
    height = int(images_model.shape[1])
    width = int(images_model.shape[2])
    if height > width:
        raise AssertionError(f"Pow3R expects landscape inputs, got {(height, width)}")
    if (height % 16) != 0 or (width % 16) != 0:
        raise AssertionError(f"Pow3R expects eval size divisible by 16, got {(height, width)}")

    backend = str(self.runtime_init_backend)
    use_gt_intr = backend in ("pow3r_gtcam", "pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt")
    use_gt_pose = backend in ("pow3r_gtcam", "pow3r_gtcampts", "pow3r_gt")
    use_gt_depth = backend in ("pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt")
    force_gt_rays = backend == "pow3r_gt"

    if (use_gt_intr or use_gt_pose or use_gt_depth) and (gt_intr_model is None or gt_extr4_model is None):
        raise AssertionError(f"{backend} requires GT intrinsics and extrinsics.")
    if use_gt_depth and depths_model is None:
        raise AssertionError(f"{backend} requires GT depths.")

    views = []
    poses_c2w_model = None
    if gt_extr4_model is not None:
        poses_c2w_model = closed_form_inverse_se3(gt_extr4_model.to(self.device).float())
    for view_idx in range(num_views):
        img_t = images_model[view_idx].detach().cpu().float().permute(2, 0, 1).contiguous()
        img_t = (img_t - 0.5) / 0.5
        view = {
            "img": img_t.unsqueeze(0).to(self.device),
            "true_shape": torch.as_tensor([[height, width]], dtype=torch.int64, device=self.device),
            "orig_shape": torch.as_tensor([height, width], dtype=torch.int64),
        }
        if use_gt_intr:
            if gt_intr_model is None:
                raise AssertionError(f"{backend} missing gt_intr_model")
            view["camera_intrinsics"] = gt_intr_model[view_idx:view_idx + 1].to(self.device).float()
        if use_gt_pose:
            if poses_c2w_model is None:
                raise AssertionError(f"{backend} missing poses_c2w_model")
            view["camera_pose"] = poses_c2w_model[view_idx:view_idx + 1].to(self.device).float()
        if use_gt_depth:
            if depths_model is None:
                raise AssertionError(f"{backend} missing depths_model")
            view["depthmap"] = depths_model[view_idx:view_idx + 1].to(self.device).float()
        if force_gt_rays:
            view["_pow3r_force_gt_rays"] = True
        views.append(view)

    pair_preds: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        for i in range(num_views):
            for j in range(i + 1, num_views):
                pair_preds[(i, j)] = build_pow3r_pair_preds(self.ff_model, views[i], views[j])

    dga_out = run_dga_free_cameras(
        pair_preds=pair_preds,
        dga_seed=dga_seed,
        device=self.device,
        verbose=False,
    )
    return {
        "images_ff": images_model,
        "points": dga_out["points_internal"].detach().float().clone(),
        "points_conf": dga_out["conf_internal"].detach().float().clone(),
        "extrinsics": dga_out["camera_extrinsics_w2c"].detach().float(),
        "intrinsics": dga_out["camera_intrinsics_internal"].detach().float(),
    }


def run_mapanything_feedforward(
        self: "GgptPipelineRunner",
        batch: Dict[str, torch.Tensor],
        images_model: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    from .estimate_depth import EstimateDepthRunner

    cache_root = str(self.disk_cache_root or (self.repo_root.parent.parent / "tmp" / "mapanything_cache"))
    runner = EstimateDepthRunner("mapanything_noposes", cache_root=cache_root)
    pred = runner.predict(batch)

    points = torch.as_tensor(pred["points"]).detach().to(self.device).float()
    pred_mask = pred.get("mask")
    if pred_mask is None:
        mask = torch.isfinite(points).all(dim=-1)
    else:
        mask = torch.as_tensor(pred_mask).detach().to(self.device).bool()
    conf = mask.float()

    extrinsics = torch.as_tensor(pred["camera_extrinsics"]).detach().to(self.device).float()
    intrinsics = torch.as_tensor(pred["camera_intrinsics"]).detach().to(self.device).float().clone()
    height = int(images_model.shape[1])
    width = int(images_model.shape[2])
    intrinsics[:, 0, 2] = (float(width) - 1.0) / 2.0
    intrinsics[:, 1, 2] = (float(height) - 1.0) / 2.0
    _assert_intrinsics_hw(
        intrinsics,
        height,
        width,
        name="GgptPipelineRunner mapanything bootstrap intrinsics",
    )
    depth = pred.get("depth")
    if depth is None:
        raise KeyError(
            "MapAnything GGPT bootstrap requires predicted depth so the centered-principal-point "
            "adaptation can recook points consistently."
        )
    points = unproject_depth_map_to_point_map_torch(
        torch.as_tensor(depth).detach().to(self.device).float(),
        extrinsics,
        intrinsics,
    )

    return {
        "images_ff": images_model,
        "points": points,
        "points_conf": conf,
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
    }


def _target_14_multiple(height: int, width: int) -> tuple[int, int]:
    return ((int(height) + 13) // 14) * 14, ((int(width) + 13) // 14) * 14


def _target_16_multiple(height: int, width: int) -> tuple[int, int]:
    return ((int(height) + 15) // 16) * 16, ((int(width) + 15) // 16) * 16


def world_points_to_depth_map(
        points_world: torch.Tensor,
        extrinsics_w2c: torch.Tensor,
        valid_mask: torch.Tensor,
) -> torch.Tensor:
    if points_world.ndim != 4 or points_world.shape[-1] != 3:
        raise AssertionError(f"points_world must be [V,H,W,3], got {tuple(points_world.shape)}")
    if valid_mask.ndim != 3 or valid_mask.shape != points_world.shape[:3]:
        raise AssertionError(
            f"valid_mask must match [V,H,W], got {tuple(valid_mask.shape)} vs {tuple(points_world.shape)}"
        )
    if extrinsics_w2c.ndim != 3 or extrinsics_w2c.shape[0] != points_world.shape[0]:
        raise AssertionError(
            f"extrinsics_w2c must match view count, got {tuple(extrinsics_w2c.shape)} vs {tuple(points_world.shape)}"
        )
    if extrinsics_w2c.shape[-2:] == (3, 4):
        rot = extrinsics_w2c[:, :3, :3]
        trans = extrinsics_w2c[:, :3, 3]
        points_cam = torch.einsum("vij,vhwj->vhwi", rot, points_world) + trans[:, None, None, :]
    elif extrinsics_w2c.shape[-2:] == (4, 4):
        points_h = torch.cat((points_world, torch.ones_like(points_world[..., :1])), dim=-1)
        points_cam = torch.einsum("vij,vhwj->vhwi", extrinsics_w2c, points_h)[..., :3]
    else:
        raise AssertionError(f"bad extrinsics_w2c shape: {tuple(extrinsics_w2c.shape)}")
    depth = points_cam[..., 2]
    keep = valid_mask & torch.isfinite(points_world).all(dim=-1) & torch.isfinite(depth) & (depth > 1e-6)
    return torch.where(keep, depth, torch.zeros_like(depth))


def run_pi3x_with_dlt_prior_feedforward(
        self: "GgptPipelineRunner",
        *,
        batch: Dict[str, torch.Tensor],
        images_model: torch.Tensor,
        eval_h: int,
        eval_w: int,
        model_h: int,
        model_w: int,
        internal_resize: bool,
        inject_depth: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    if self.runtime_init_backend != "pi3x":
        raise AssertionError(
            f"pi3x_with_pi3x_dlt helper expects runtime backend 'pi3x', got {self.runtime_init_backend!r}"
        )
    if self._pi3x_dlt_prior_runner is None:
        raise AssertionError("pi3x_with_pi3x_dlt requires a child ggpt_dlt pi3x runner.")

    post = self._pi3x_dlt_prior_runner.predict(batch)

    dlt_points_eval = post["dlt_points"].detach().to(self.device).float()
    dlt_mask_eval = post["dlt_mask"].detach().to(self.device).bool()
    dlt_camera_extr_eval = post["camera_extrinsics"].detach().to(self.device).float()
    dlt_camera_intr_eval = post["camera_intrinsics"].detach().to(self.device).float()

    if internal_resize:
        dlt_points_model = self._resize_hw_last_tensor(dlt_points_eval, model_h, model_w, mode="nearest")
        dlt_mask_model = self._resize_hw_last_tensor(
            dlt_mask_eval.float(),
            model_h,
            model_w,
            mode="nearest",
        ) > 0.5
        dlt_camera_intr_model = self._resize_intrinsics(
            dlt_camera_intr_eval,
            eval_h,
            eval_w,
            model_h,
            model_w,
        )
    else:
        dlt_points_model = dlt_points_eval
        dlt_mask_model = dlt_mask_eval
        dlt_camera_intr_model = dlt_camera_intr_eval

    dlt_depth_model = None
    if inject_depth:
        dlt_depth_model = self.world_points_to_depth_map(
            dlt_points_model,
            dlt_camera_extr_eval,
            dlt_mask_model,
        )
    dlt_camera_pose_c2w_model = closed_form_inverse_se3(dlt_camera_extr_eval).detach().float()
    ff_outputs = self.run_pi3_feedforward(
        images_model,
        depths_model=dlt_depth_model,
        intrinsics_model=dlt_camera_intr_model,
        poses_c2w_model=dlt_camera_pose_c2w_model,
    )
    prior_cache = {
        "dlt_points": post["dlt_points"].detach().cpu().float(),
        "dlt_mask": post["dlt_mask"].detach().cpu().bool(),
        "dlt_scores": post["dlt_scores"].detach().cpu().float(),
        "dlt_score_default_key": str(post.get("dlt_score_default_key", "reproj_inv1p")),
        "dlt_score_variants": {
            str(name): torch.as_tensor(values).detach().cpu().float().contiguous()
            for name, values in (post.get("dlt_score_variants") or {}).items()
        },
        "sfm_camera_intrinsics": None if post.get("sfm_camera_intrinsics") is None else post[
            "sfm_camera_intrinsics"].detach().cpu().float(),
        "sfm_points": post["sfm_points"].detach().cpu().float(),
        "sfm_points_score_default_key": str(post.get("sfm_points_score_default_key", "reproj_inv1p")),
        "sfm_points_score": post["sfm_points_score"].detach().cpu().float(),
        "sfm_points_score_variants": {
            str(name): torch.as_tensor(values).detach().cpu().float().contiguous()
            for name, values in (post.get("sfm_points_score_variants") or {}).items()
        },
        "sfm_points_dense_dlt": post["sfm_points_dense_dlt"].detach().cpu().float(),
    }
    return ff_outputs, prior_cache


def _build_pairmodel_dga_debug_gt_tensors(
        self: "GgptPipelineRunner",
        *,
        batch: Dict[str, torch.Tensor],
        gt_intr_orig: torch.Tensor,
        gt_extr34: torch.Tensor,
        images_model: torch.Tensor,
        eval_h: int,
        eval_w: int,
        model_h: int,
        model_w: int,
        internal_resize: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    depths_orig = batch["depths"].to(self.device).float()
    gt_mask_orig = batch.get("point_masks")
    if gt_mask_orig is None:
        gt_mask_orig = depths_orig > 1e-5
    else:
        gt_mask_orig = gt_mask_orig.to(self.device).bool()
    gt_points_orig = unproject_depth_map_to_point_map_torch(
        depths_orig,
        gt_extr34,
        gt_intr_orig,
    )
    if internal_resize:
        gt_points_model = self._resize_hw_last_tensor(gt_points_orig, model_h, model_w, mode="nearest")
        gt_mask_model = torch.nn.functional.interpolate(
            gt_mask_orig.float().unsqueeze(1),
            size=(int(model_h), int(model_w)),
            mode="nearest",
        )[:, 0] > 0.5
    else:
        if tuple(gt_points_orig.shape[1:3]) != (int(eval_h), int(eval_w)):
            raise AssertionError(
                f"GT debug points/eval shape mismatch: {tuple(gt_points_orig.shape[1:3])} vs {(int(eval_h), int(eval_w))}"
            )
        gt_points_model = gt_points_orig
        gt_mask_model = gt_mask_orig
    return (
        gt_points_model.detach().cpu().float().contiguous(),
        gt_mask_model.detach().cpu().bool().contiguous(),
        images_model.detach().cpu().float().contiguous(),
    )


def load_or_build_ff_stage(
        self: "GgptPipelineRunner",
        batch: Dict[str, torch.Tensor],
        cache: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    if "ff" in cache:
        return
    images_orig = batch["images"].to(self.device).float()
    gt_intr_orig = batch["intrinsics"].to(self.device).float()
    _assert_intrinsics_hw(
        gt_intr_orig,
        int(images_orig.shape[1]),
        int(images_orig.shape[2]),
        name="GgptPipelineRunner.load_or_build_ff_stage gt_intrinsics",
    )
    gt_extr4_orig = batch["extrinsics"].to(self.device).float()
    images_eval = images_orig
    gt_intr_eval = gt_intr_orig
    gt_extr4 = gt_extr4_orig
    gt_extr34 = gt_extr4[:, :3, :].float()
    eval_h = int(images_eval.shape[1])
    eval_w = int(images_eval.shape[2])
    if self.runtime_init_backend == "da3":
        from feedforward import preprocess
        images_model = preprocess(images_eval, output_width=504).clamp(0.0, 1.0).to(self.device)
        model_h = int(images_model.shape[1])
        model_w = int(images_model.shape[2])
        internal_resize = (model_h != eval_h) or (model_w != eval_w)
        if internal_resize:
            gt_intr_model = self._resize_intrinsics(gt_intr_eval, eval_h, eval_w, model_h, model_w)
        else:
            gt_intr_model = gt_intr_eval
    elif self.runtime_init_backend in (
            "h10dga",
            "mast3rsfm",
            "mapanything",
            "mast3r",
            "dust3r",
            "pow3r",
            "pow3r_gtcam",
            "pow3r_gtpts",
            "pow3r_gtcampts",
            "pow3r_gt",
    ):
        model_h = eval_h
        model_w = eval_w
        internal_resize = False
        images_model = images_eval
        gt_intr_model = gt_intr_eval
    elif self.runtime_init_backend == "vggtomega":
        from ggpt_evaluation.utils.vggtomega_official import (
            resize_vggtomega_images,
            vggtomega_image_resolution,
            vggtomega_target_shape,
        )

        omega_resolution = vggtomega_image_resolution()
        model_h, model_w = (
            _target_16_multiple(eval_h, eval_w)
            if omega_resolution is None
            else vggtomega_target_shape(eval_h, eval_w, omega_resolution)
        )
        internal_resize = (model_h != eval_h) or (model_w != eval_w)
        if internal_resize:
            images_model = (
                _resize_rgb_hw_last_lanczos(images_eval, model_h, model_w)
                if omega_resolution is None
                else resize_vggtomega_images(images_eval, model_h, model_w)
            )
            gt_intr_model = self._resize_intrinsics(gt_intr_eval, eval_h, eval_w, model_h, model_w)
        else:
            images_model = images_eval
            gt_intr_model = gt_intr_eval
    else:
        model_h, model_w = _target_14_multiple(eval_h, eval_w)
        internal_resize = (model_h != eval_h) or (model_w != eval_w)
        if internal_resize:
            images_model = _resize_rgb_hw_last_lanczos(images_eval, model_h, model_w)
            gt_intr_model = self._resize_intrinsics(gt_intr_eval, eval_h, eval_w, model_h, model_w)
        else:
            images_model = images_eval
            gt_intr_model = gt_intr_eval
    force_pairmodel_dga_debug = (
            bool(os.getenv("GGPT_DGA_DEBUG_RRD", "").strip())
            and self.runtime_init_backend in ("h10dga", "mast3r", "dust3r")
    )
    ff_disk = None if force_pairmodel_dga_debug else self._load_stage_disk_cache(batch, "ff")
    if ff_disk is not None:
        cache["ff"] = ff_disk
        if _ensure_post_vggt_features(
                self,
                ff_cache=cache["ff"],
                images_model=images_model,
                gt_intr_model=gt_intr_model,
                gt_extr34=gt_extr34,
        ):
            self._save_stage_disk_cache(batch, "ff", cache["ff"])
        return
    ff_prior_cache: Dict[str, torch.Tensor] | None = None
    if self.runtime_init_backend in ("h10dga", "mast3r", "dust3r"):
        debug_gt_points_model = None
        debug_gt_mask_model = None
        debug_images_model = None
        if force_pairmodel_dga_debug:
            debug_gt_points_model, debug_gt_mask_model, debug_images_model = _build_pairmodel_dga_debug_gt_tensors(
                self,
                batch=batch,
                gt_intr_orig=gt_intr_orig,
                gt_extr34=gt_extr34,
                images_model=images_model,
                eval_h=eval_h,
                eval_w=eval_w,
                model_h=model_h,
                model_w=model_w,
                internal_resize=internal_resize,
            )
        ff_outputs = run_pairmodel_freecam_dga_feedforward(
            self,
            images_model,
            debug_gt_points_model=debug_gt_points_model,
            debug_gt_mask_model=debug_gt_mask_model,
            debug_images_model=debug_images_model,
            dga_seed=stable_dga_seed(
                "feedforward-freecam-dga",
                self.runtime_init_backend,
                batch.get("dataset_name", "ggpt"),
                batch.get("seq_name", "seq"),
                model_h,
                model_w,
            ),
        )
    elif self.runtime_init_backend == "mast3rsfm":
        ff_outputs = run_mast3rsfm_yutong_feedforward(self, images_model)
    elif self.runtime_init_backend == "mapanything":
        ff_outputs = run_mapanything_feedforward(self, batch, images_model)
    elif self.runtime_init_backend in ("pow3r", "pow3r_gtcam", "pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt"):
        depths_model = (
            batch["depths"].to(self.device).float()
            if self.runtime_init_backend in ("pow3r_gtpts", "pow3r_gtcampts", "pow3r_gt")
            else None
        )
        ff_outputs = run_pow3r_feedforward(
            self,
            images_model,
            gt_intr_model=gt_intr_model,
            gt_extr4_model=gt_extr4,
            depths_model=depths_model,
            dga_seed=stable_dga_seed(
                "pow3r-feedforward-freecam-dga",
                self.runtime_init_backend,
                batch.get("dataset_name", "ggpt"),
                batch.get("seq_name", "seq"),
                model_h,
                model_w,
            ),
        )
    elif self.init_backend in ("pi3x_with_pi3x_dlt", "pi3x_with_dlt_cams_and_points"):
        ff_outputs, ff_prior_cache = self.run_pi3x_with_dlt_prior_feedforward(
            batch=batch,
            images_model=images_model,
            eval_h=eval_h,
            eval_w=eval_w,
            model_h=model_h,
            model_w=model_w,
            internal_resize=internal_resize,
        )
    elif self.init_backend == "pi3x_with_pi3x_dlt_cams":
        ff_outputs, ff_prior_cache = self.run_pi3x_with_dlt_prior_feedforward(
            batch=batch,
            images_model=images_model,
            eval_h=eval_h,
            eval_w=eval_w,
            model_h=model_h,
            model_w=model_w,
            internal_resize=internal_resize,
            inject_depth=False,
        )
    elif self.runtime_init_backend in ("pi3", "pi3x"):
        ff_outputs = self.run_pi3_feedforward(images_model)
    elif self.runtime_init_backend == "vggtomega":
        ff_outputs = run_vggtomega_feedforward(self, images_model)
    else:
        gt_dict = None if self.runtime_init_backend == "da3" else {"intrinsics": gt_intr_model,
                                                                   "extrinsics": gt_extr34}
        ff_outputs = self.ff_model(
            images=images_model,
            preprocessed=True,
            gt_dict=gt_dict,
        )

    def _ff_tensor_to_device(name: str) -> torch.Tensor:
        x = ff_outputs.get(name)
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"GGPT feedforward output {name!r} must be a torch.Tensor, got {type(x)!r}")
        return x.detach().to(self.device).float()

    ff_points_dev_internal = _ff_tensor_to_device("points")
    ff_conf_dev_internal = _ff_tensor_to_device("points_conf")
    ff_extr_dev = _ff_tensor_to_device("extrinsics")
    ff_intr_dev_internal = normalize_centered_intrinsics_to_opencv(
        _ff_tensor_to_device("intrinsics"),
        model_h,
        model_w,
    )
    images_ff_dev_internal = _ff_tensor_to_device("images_ff")
    if internal_resize:
        ff_points_dev_eval = self._resize_hw_last_tensor(ff_points_dev_internal, eval_h, eval_w, mode="nearest")
        ff_conf_dev_eval = self._resize_hw_last_tensor(ff_conf_dev_internal, eval_h, eval_w, mode="nearest")
        images_ff_dev_eval = _resize_rgb_hw_last_lanczos(images_ff_dev_internal, eval_h, eval_w)
        ff_intr_dev_eval = self._resize_intrinsics(
            ff_intr_dev_internal,
            model_h,
            model_w,
            eval_h,
            eval_w,
        )
    else:
        ff_points_dev_eval = ff_points_dev_internal
        ff_conf_dev_eval = ff_conf_dev_internal
        images_ff_dev_eval = images_ff_dev_internal
        ff_intr_dev_eval = ff_intr_dev_internal
    ff_mask_dev_internal = torch.isfinite(ff_points_dev_internal).all(dim=-1)
    ff_points = ff_points_dev_eval.detach().cpu().float()
    ff_mask = torch.isfinite(ff_points).all(dim=-1)
    ff_conf = ff_conf_dev_eval.detach().cpu().float()
    ff_images = images_ff_dev_eval.detach().cpu().float()
    ff_extr_dev_cpu = ff_extr_dev.detach().cpu().float()
    ff_intr_dev_eval_cpu = ff_intr_dev_eval.detach().cpu().float()
    ff_camera_extr = ff_extr_dev_cpu.clone()
    ff_camera_intr = ff_intr_dev_eval_cpu.clone()
    cache["ff"] = {
        "points": ff_points,
        "mask": ff_mask,
        "camera_extrinsics": ff_camera_extr,
        "camera_intrinsics": ff_camera_intr,
        "images_ff": ff_images,
        "ff_conf": ff_conf,
        "ff_points_dev": ff_points_dev_internal,
        "ff_mask_dev": ff_mask_dev_internal.detach().cpu().bool(),
        "ff_conf_dev": ff_conf_dev_internal,
        "ff_extr_dev": ff_extr_dev,
        "ff_intr_dev": ff_intr_dev_internal,
        "images_ff_dev": images_ff_dev_internal,
        "camera_intrinsics_internal": ff_intr_dev_internal.detach().cpu().float(),
        "images_model_dev": images_model.detach(),
        "internal_resize": bool(internal_resize),
        "eval_h": int(eval_h),
        "eval_w": int(eval_w),
        "model_h": int(model_h),
        "model_w": int(model_w),
    }
    if isinstance(ff_outputs.get("vggt_cnn_features"), torch.Tensor):
        cache["ff"]["vggt_cnn_features"] = ff_outputs["vggt_cnn_features"].detach().cpu().float()
    if isinstance(ff_outputs.get("vggt_dpt_tokens"), (list, tuple)):
        cache["ff"]["vggt_dpt_tokens"] = tuple(
            torch.as_tensor(x).detach().cpu().float() for x in ff_outputs["vggt_dpt_tokens"]
        )
    _ensure_post_vggt_features(
        self,
        ff_cache=cache["ff"],
        images_model=images_model,
        gt_intr_model=gt_intr_model,
        gt_extr34=gt_extr34,
    )
    if ff_prior_cache is not None:
        cache["ff"].update(ff_prior_cache)
    self._save_stage_disk_cache(batch, "ff", cache["ff"])
