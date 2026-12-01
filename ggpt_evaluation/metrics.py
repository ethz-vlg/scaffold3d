from __future__ import annotations

import os
from typing import Dict, Tuple

import cv2
import numpy as np
import pycolmap
import torch

from dust3r.utils.geometry import assert_centered_principal_point
from .utils.geometry import closed_form_inverse_se3
from .utils.io import create_error_map, get_errormap_max, save_images_as_grid
from .utils.metric_camera import compute_extrinsic_error, compute_intrinsic_error


def _assert_intrinsics_hw(
        intrinsics: torch.Tensor | np.ndarray,
        height: int,
        width: int,
        *,
        name: str,
        require_centered_principal_point: bool = True,
) -> torch.Tensor:
    if isinstance(intrinsics, np.ndarray):
        intrinsics_t = torch.from_numpy(intrinsics).float()
    elif isinstance(intrinsics, torch.Tensor):
        intrinsics_t = intrinsics.float()
    else:
        raise TypeError(f"intrinsics must be tensor/ndarray, got {type(intrinsics)}")
    if intrinsics_t.shape[-2:] != (3, 3):
        raise ValueError(f"intrinsics must end with (3,3), got {tuple(intrinsics_t.shape)}")
    if require_centered_principal_point:
        assert_centered_principal_point(
            intrinsics_t,
            int(height),
            int(width),
            tol_px=1e-3,
            name=name,
        )
    return intrinsics_t


def umeyama_alignment(B, A, mask=None, max_error=0.03):
    if mask is None:
        mask = torch.ones_like(A[:, 0], dtype=torch.bool)
    n_valid = int(mask.sum().item())
    if n_valid < 3:
        raise AssertionError(
            f"umeyama_alignment requires at least 3 valid points, got {n_valid}"
        )
    src = A[mask].detach().cpu().numpy()
    tgt = B[mask].detach().cpu().numpy()

    while True:
        estimation_options = pycolmap.RANSACOptions(
            max_error=max_error,
            min_inlier_ratio=0.8,
        )
        sim3d = pycolmap.estimate_sim3d_robust(src, tgt, estimation_options=estimation_options)
        if sim3d is None:
            if max_error > 0.3:
                print(f"Aligning points failed, max_error is too large: {max_error}, give up using robust alignment")
                sim3d = pycolmap.estimate_sim3d(src, tgt)
                break
            max_error *= 3
            print(f"Aligning points failed, increasing max_error to {max_error}")
        else:
            break
    shape0 = A.shape
    if A.ndim != 2:
        A = A.reshape(-1, 3)
    if B.ndim != 2:
        B = B.reshape(-1, 3)
    if sim3d is None:
        A_aligned = A
        sim3d_mat = torch.eye(4, device=A.device).float()[:3, :]
    else:
        A_homo = torch.cat([A, torch.ones_like(A[:, -1:])], axis=1)
        if isinstance(sim3d, dict):
            sim3d = sim3d["tgt_from_src"]
        sim3d_mat = torch.from_numpy(sim3d.matrix()).to(A_homo.device).float()
        A_aligned = torch.einsum("ij,nj->ni", sim3d_mat, A_homo)
    return A_aligned.reshape(shape0), sim3d_mat


def _add_auc_metrics(output_dict, rmses, unit_name):
    threshold = torch.arange(1, 11).to(rmses.device)
    recalls = (rmses[:, None] < threshold[None, :]).float().mean(0)
    aucs = torch.cumsum(recalls, axis=0) / threshold
    for i in [1, 5, 10]:
        output_dict[f"points/auc@{i:02d}{unit_name}(%)"] = aucs[i - 1].item() * 100


def rmse(gt_points, pred_points, eval_mask=None, unit=("cm", 100)):
    if eval_mask is None:
        eval_mask = torch.ones_like(gt_points[..., 0], dtype=torch.bool)
    output_dict = {}
    errors_m = torch.sqrt(torch.sum((gt_points[eval_mask] - pred_points[eval_mask]) ** 2, axis=-1))
    rmses = errors_m * unit[1]
    output_dict["rmses"] = rmses
    output_dict[f"points/rmse_mean({unit[0]})"] = rmses.mean().item()
    output_dict[f"points/rmse_median({unit[0]})"] = rmses.median().item()
    _add_auc_metrics(output_dict=output_dict, rmses=rmses, unit_name=unit[0])
    if unit[0] == "cm":
        _add_auc_metrics(output_dict=output_dict, rmses=errors_m * 10.0, unit_name="dm")
    return output_dict


def eval_points(
        gt_points,
        pred_points,
        eval_mask=None,
        align_mask=None,
        umeyama=True,
        unit=("cm", 100),
        umeyama_max_error=0.03,
        save_errormap=False,
        output_filename=None,
):
    output_dict = {}

    N, H, W, _ = gt_points.shape
    device = gt_points.device
    if eval_mask is None:
        eval_mask = torch.ones([N, H, W], dtype=torch.bool).to(device)
    if umeyama:
        if align_mask is None:
            align_mask = eval_mask
        pred_points_aligned, sim3d_mat = umeyama_alignment(
            B=gt_points,
            A=pred_points,
            mask=align_mask,
            max_error=umeyama_max_error,
        )
    else:
        pred_points_aligned = pred_points
        sim3d_mat = torch.eye(4).to(device)[:3, :]
    rmses_dict = rmse(gt_points=gt_points, pred_points=pred_points_aligned, eval_mask=eval_mask, unit=unit)
    output_dict.update(rmses_dict)

    if save_errormap:
        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        errormap_max = get_errormap_max(default=10.0)
        errormap1D, errorbar = create_error_map(
            output_dict["rmses"],
            min_val=0,
            max_val=errormap_max,
            cmap="jet",
            unit=unit[0],
        )
        cv2.imwrite(output_filename.replace(".ply", "_bar.png"), errorbar[..., [2, 1, 0]])
        errormap2D = np.ones([N, H, W, 3], dtype=np.uint8) * 255
        errormap2D[eval_mask.cpu().numpy()] = errormap1D
        save_images_as_grid(errormap2D, output_filename.replace(".ply", "_2D.png"), num_per_row=4)
        if os.environ.get("GGPT_WRITE_ERRORMAP_PLY", "0") == "1":
            from .utils.io import save_xyzrgb_to_ply

            save_xyzrgb_to_ply(points=pred_points_aligned[eval_mask], rgb=errormap1D, filename=output_filename)
    return output_dict, pred_points_aligned, sim3d_mat


def _ensure_w2c_4x4(extrinsics: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(extrinsics, np.ndarray):
        extrinsics = torch.from_numpy(extrinsics)
    if not isinstance(extrinsics, torch.Tensor):
        raise TypeError(f"extrinsics must be tensor/ndarray, got {type(extrinsics)}")
    if extrinsics.ndim != 3:
        raise ValueError(f"extrinsics must be [V,3,4] or [V,4,4], got {tuple(extrinsics.shape)}")
    if extrinsics.shape[1:] == (4, 4):
        return extrinsics.float()
    if extrinsics.shape[1:] == (3, 4):
        out = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(extrinsics.shape[0], 1, 1)
        out[:, :3, :] = extrinsics.float()
        return out
    raise ValueError(f"extrinsics must be [V,3,4] or [V,4,4], got {tuple(extrinsics.shape)}")


def _compute_camera_metrics(
        gt_extrinsics_w2c: torch.Tensor,
        gt_intrinsics: torch.Tensor,
        pred_extrinsics_w2c: torch.Tensor,
        pred_intrinsics: torch.Tensor,
        gt_image_hw: Tuple[int, int],
        pred_camera_crop_meta: Dict[str, int] | None = None,
        pred_intrinsics_require_centered_principal_point: bool = True,
) -> Dict[str, float]:
    gt_w2c = _ensure_w2c_4x4(gt_extrinsics_w2c)
    gt_h = int(gt_image_hw[0])
    gt_w = int(gt_image_hw[1])
    gt_K = _assert_intrinsics_hw(gt_intrinsics, gt_h, gt_w, name="camera metrics gt_intrinsics")
    pr_w2c = _ensure_w2c_4x4(pred_extrinsics_w2c)
    pred_h = gt_h
    pred_w = gt_w
    if pred_camera_crop_meta is not None:
        if "r1" in pred_camera_crop_meta and "r2" in pred_camera_crop_meta:
            pred_h = int(pred_camera_crop_meta["r2"]) - int(pred_camera_crop_meta["r1"])
        if "c1" in pred_camera_crop_meta and "c2" in pred_camera_crop_meta:
            pred_w = int(pred_camera_crop_meta["c2"]) - int(pred_camera_crop_meta["c1"])
    pr_K = _assert_intrinsics_hw(
        pred_intrinsics,
        pred_h,
        pred_w,
        name="camera metrics pred_intrinsics",
        require_centered_principal_point=pred_intrinsics_require_centered_principal_point,
    )

    if pr_w2c.shape[0] != gt_w2c.shape[0]:
        raise ValueError(
            f"camera count mismatch between pred and gt: {pr_w2c.shape[0]} vs {gt_w2c.shape[0]}"
        )
    if pr_K.shape[0] != gt_K.shape[0]:
        raise ValueError(
            f"intrinsics count mismatch between pred and gt: {pr_K.shape[0]} vs {gt_K.shape[0]}"
        )

    valid = torch.isfinite(pr_w2c).all(dim=(1, 2)) & torch.isfinite(pr_K).all(dim=(1, 2))
    if int(valid.sum().item()) < 2:
        return {
            "extrinsics/auc@01(%)": 0.0,
            "extrinsics/auc@03(%)": 0.0,
            "extrinsics/auc@05(%)": 0.0,
            "extrinsics/auc@10(%)": 0.0,
            "fovx_error_mean(deg)": float("nan"),
            "fovy_error_mean(deg)": float("nan"),
            "fov_error_mean(deg)": float("nan"),
        }
    gt_w2c = gt_w2c[valid]
    gt_K = gt_K[valid]
    pr_w2c = pr_w2c[valid]
    pr_K = pr_K[valid]

    c2w_pred = closed_form_inverse_se3(pr_w2c)
    c2w_gt = closed_form_inverse_se3(gt_w2c)
    metrics = compute_extrinsic_error(
        c2w_pred=c2w_pred.detach().cpu().numpy(),
        c2w_gt=c2w_gt.detach().cpu().numpy(),
    )
    metrics.update(
        compute_intrinsic_error(
            intrinsics_pred=pr_K.detach().cpu().numpy(),
            intrinsics_gt=gt_K.detach().cpu().numpy(),
            Hs=float(pred_h),
            Ws=float(pred_w),
        )
    )
    return {k: float(v) for k, v in metrics.items()}


def _pred_depth_from_world_points(
        pred_points_world: torch.Tensor,
        pred_extrinsics_w2c_4x4: torch.Tensor,
) -> torch.Tensor:
    if pred_points_world.ndim != 4 or pred_points_world.shape[-1] != 3:
        raise ValueError(f"pred_points_world must be [V,H,W,3], got {tuple(pred_points_world.shape)}")
    if pred_extrinsics_w2c_4x4.ndim != 3 or pred_extrinsics_w2c_4x4.shape[1:] != (4, 4):
        raise ValueError(
            f"pred_extrinsics_w2c_4x4 must be [V,4,4], got {tuple(pred_extrinsics_w2c_4x4.shape)}"
        )
    if pred_points_world.shape[0] != pred_extrinsics_w2c_4x4.shape[0]:
        raise ValueError(
            f"camera/point view mismatch: {pred_points_world.shape[0]} vs {pred_extrinsics_w2c_4x4.shape[0]}"
        )

    pred_extrinsics_w2c_4x4 = pred_extrinsics_w2c_4x4.to(pred_points_world.device).float()
    V, H, W, _ = pred_points_world.shape
    pts_h = torch.cat(
        [pred_points_world.float(), torch.ones((V, H, W, 1), dtype=torch.float32, device=pred_points_world.device)],
        dim=-1,
    )
    cam = torch.einsum("vij,vhwj->vhwi", pred_extrinsics_w2c_4x4[:, :3, :], pts_h)
    return cam[..., 2]


_DEPTH_TAU_THRESHOLDS: tuple[float, ...] = (1.01, 1.03, 1.10)


def _depth_metric_suffix_from_threshold(threshold: float) -> str:
    return f"{int(round(float(threshold) * 100)):03d}"


def _estimate_scene_depth_scale_median(
        gt_depths: torch.Tensor,
        pred_depths: torch.Tensor,
        valid_mask: torch.Tensor,
) -> float | None:
    ratios = gt_depths[valid_mask] / pred_depths[valid_mask].clamp_min(1e-8)
    ratios = ratios[torch.isfinite(ratios) & (ratios > 0)]
    if int(ratios.numel()) == 0:
        return None
    return float(torch.median(ratios).item())


def _estimate_scene_depth_scale_shift_lstsq(
        gt_depths: torch.Tensor,
        pred_depths: torch.Tensor,
        valid_mask: torch.Tensor,
) -> tuple[float, float] | tuple[None, None]:
    x = pred_depths[valid_mask].reshape(-1).float()
    y = gt_depths[valid_mask].reshape(-1).float()
    finite = torch.isfinite(x) & torch.isfinite(y)
    x = x[finite]
    y = y[finite]
    if int(x.numel()) < 2:
        return None, None
    a = torch.stack([x, torch.ones_like(x)], dim=1)
    try:
        sol = torch.linalg.lstsq(a, y[:, None]).solution[:, 0]
    except RuntimeError:
        return None, None
    scale = float(sol[0].item())
    shift = float(sol[1].item())
    if np.isfinite(scale) is False or np.isfinite(shift) is False:
        return None, None
    return scale, shift


def _apply_sim3d_to_points(points_xyz: torch.Tensor, sim3d_mat: torch.Tensor | None) -> torch.Tensor:
    if sim3d_mat is None:
        return points_xyz
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(f"points_xyz must be [N,3], got {tuple(points_xyz.shape)}")
    if sim3d_mat.ndim != 2 or sim3d_mat.shape != (3, 4):
        raise ValueError(f"sim3d_mat must be [3,4], got {tuple(sim3d_mat.shape)}")
    sim = sim3d_mat.to(device=points_xyz.device, dtype=points_xyz.dtype)
    ones = torch.ones((points_xyz.shape[0], 1), device=points_xyz.device, dtype=points_xyz.dtype)
    pts_h = torch.cat([points_xyz, ones], dim=1)
    return torch.einsum("ij,nj->ni", sim, pts_h)


def _apply_sim3d_to_camera_poses(
        camera_poses_c2w: torch.Tensor,
        sim3d_mat: torch.Tensor | None,
) -> torch.Tensor:
    if sim3d_mat is None:
        return camera_poses_c2w
    if camera_poses_c2w.ndim != 3 or camera_poses_c2w.shape[1:] != (4, 4):
        raise ValueError(f"camera_poses_c2w must be [V,4,4], got {tuple(camera_poses_c2w.shape)}")
    if sim3d_mat.ndim != 2 or sim3d_mat.shape != (3, 4):
        raise ValueError(f"sim3d_mat must be [3,4], got {tuple(sim3d_mat.shape)}")
    sim = sim3d_mat.to(device=camera_poses_c2w.device, dtype=camera_poses_c2w.dtype)
    sim_lin = sim[:, :3]
    sim_t = sim[:, 3]
    sim_scale = sim_lin.norm(dim=0).mean().clamp_min(1e-12)
    sim_rot = sim_lin / sim_scale
    out = camera_poses_c2w.clone()
    out[:, :3, :3] = torch.einsum("ij,vjk->vik", sim_rot, camera_poses_c2w[:, :3, :3])
    out[:, :3, 3] = torch.einsum("ij,vj->vi", sim_lin, camera_poses_c2w[:, :3, 3]) + sim_t.unsqueeze(0)
    return out


def _camera_poses_c2w_after_sim3d(
        *,
        extrinsics_w2c: torch.Tensor,
        sim3d_mat: torch.Tensor | None,
) -> torch.Tensor:
    w2c_t = _ensure_w2c_4x4(extrinsics_w2c).float()
    c2w_t = closed_form_inverse_se3(w2c_t)
    return _apply_sim3d_to_camera_poses(c2w_t, sim3d_mat)


def _compute_scene_depth_quality_metrics(
        *,
        gt_depths: torch.Tensor,
        pred_points_world: torch.Tensor,
        pred_extrinsics_w2c: torch.Tensor,
        eval_mask: torch.Tensor,
        pred_mask: torch.Tensor | None,
        sim3d_mat: torch.Tensor | None,
) -> Dict[str, float]:
    gt_depths = gt_depths.detach().cpu().float()
    pred_points_world = pred_points_world.detach().cpu().float()
    pred_extrinsics_w2c_4x4 = _ensure_w2c_4x4(pred_extrinsics_w2c.detach().cpu().float())
    eval_mask = eval_mask.detach().cpu().bool()
    if gt_depths.ndim != 3:
        raise ValueError(f"gt_depths must be [V,H,W], got {tuple(gt_depths.shape)}")
    if pred_points_world.ndim != 4 or pred_points_world.shape[-1] != 3:
        raise ValueError(f"pred_points_world must be [V,H,W,3], got {tuple(pred_points_world.shape)}")
    if tuple(gt_depths.shape) != tuple(eval_mask.shape):
        raise ValueError(f"gt_depths/eval_mask mismatch: {tuple(gt_depths.shape)} vs {tuple(eval_mask.shape)}")
    if tuple(pred_points_world.shape[:3]) != tuple(eval_mask.shape):
        raise ValueError(
            f"pred_points_world/eval_mask mismatch: {tuple(pred_points_world.shape[:3])} vs {tuple(eval_mask.shape)}"
        )

    pred_depths = _pred_depth_from_world_points(pred_points_world, pred_extrinsics_w2c_4x4).detach().cpu().float()
    valid = (
            eval_mask
            & torch.isfinite(gt_depths)
            & (gt_depths > 1e-5)
            & torch.isfinite(pred_depths)
            & (pred_depths > 1e-5)
            & torch.isfinite(pred_points_world).all(dim=-1)
    )
    _ = pred_mask

    out: Dict[str, float] = {}
    if bool(valid.any()) is False:
        return out

    def _accumulate(prefix: str, pred_depths_base: torch.Tensor, scale: float = 1.0, shift: float = 0.0) -> None:
        if np.isfinite(scale) is False:
            return
        pred_aligned = pred_depths_base * float(scale) + float(shift)
        pred_eval = pred_aligned.clamp_min(1e-6)
        rel = ((pred_eval - gt_depths).abs() / gt_depths.clamp_min(1e-6))[valid]
        if int(rel.numel()) == 0:
            return
        out[f"{prefix}_rel"] = float(rel.mean().item() * 100.0)
        r1 = gt_depths[valid] / pred_eval[valid]
        r2 = pred_eval[valid] / gt_depths[valid].clamp_min(1e-6)
        rmax = torch.maximum(r1, r2)
        for tau in _DEPTH_TAU_THRESHOLDS:
            out[f"{prefix}_tau{_depth_metric_suffix_from_threshold(tau)}"] = float(
                (rmax < float(tau)).float().mean().item() * 100.0
            )

    scale_only = _estimate_scene_depth_scale_median(gt_depths, pred_depths, valid)
    if scale_only is not None:
        _accumulate("depth_scale", pred_depths, scale_only, 0.0)

    scale_ss, shift_ss = _estimate_scene_depth_scale_shift_lstsq(gt_depths, pred_depths, valid)
    if scale_ss is not None and shift_ss is not None:
        _accumulate("depth_scale_shift", pred_depths, scale_ss, shift_ss)

    if sim3d_mat is not None:
        pred_points_world_flat = pred_points_world.reshape(-1, 3)
        pred_points_world_umeyama = _apply_sim3d_to_points(pred_points_world_flat, sim3d_mat).reshape_as(
            pred_points_world)
        pred_c2w_umeyama = _camera_poses_c2w_after_sim3d(
            extrinsics_w2c=pred_extrinsics_w2c_4x4,
            sim3d_mat=sim3d_mat,
        )
        pred_w2c_umeyama = closed_form_inverse_se3(pred_c2w_umeyama).detach().cpu().float()
        pred_depths_umeyama = _pred_depth_from_world_points(
            pred_points_world_umeyama,
            pred_w2c_umeyama,
        ).detach().cpu().float()
        _accumulate("depth_umeyama", pred_depths_umeyama, 1.0, 0.0)

    return out


_OVERLAP_BIN_SPECS: tuple[tuple[str, str], ...] = (
    ("1", "1"),
    ("2p", "2+"),
    ("2", "2"),
    ("3", "3"),
    ("4", "4"),
    ("4p", "4+"),
)


def _overlap_bin_mask(overlap_counts: torch.Tensor, bin_tag: str) -> torch.Tensor:
    if bin_tag == "1":
        return overlap_counts == 1
    if bin_tag == "2p":
        return overlap_counts >= 2
    if bin_tag == "2":
        return overlap_counts == 2
    if bin_tag == "3":
        return overlap_counts == 3
    if bin_tag == "4":
        return overlap_counts == 4
    if bin_tag == "4p":
        return overlap_counts >= 4
    raise ValueError(f"unknown overlap bin tag: {bin_tag}")


def _compute_overlap_bin_point_metrics(
        *,
        gt_points: torch.Tensor,
        pred_points_aligned: torch.Tensor,
        eval_mask: torch.Tensor,
        gt_overlap_counts: torch.Tensor,
        dlt_mask: torch.Tensor | None,
        unit: tuple[str, float],
) -> Dict[str, float]:
    if tuple(gt_points.shape[:3]) != tuple(eval_mask.shape):
        raise ValueError(
            f"gt_points/eval_mask shape mismatch: gt_points={tuple(gt_points.shape)} eval_mask={tuple(eval_mask.shape)}"
        )
    if tuple(gt_overlap_counts.shape) != tuple(eval_mask.shape):
        raise ValueError(
            f"gt_overlap_counts/eval_mask shape mismatch: overlap={tuple(gt_overlap_counts.shape)} eval_mask={tuple(eval_mask.shape)}"
        )
    out: Dict[str, float] = {}
    overlap_counts = gt_overlap_counts.to(eval_mask.device)
    if dlt_mask is not None:
        if tuple(dlt_mask.shape) != tuple(eval_mask.shape):
            raise ValueError(
                f"dlt_mask/eval_mask shape mismatch: dlt_mask={tuple(dlt_mask.shape)} eval_mask={tuple(eval_mask.shape)}"
            )
        dlt_mask = dlt_mask.to(eval_mask.device).bool()
        # This is the per-scene fraction of evaluated GT-valid pixels that were covered by
        # the method's own dense DLT support mask. We keep it alongside the overlap-binned
        # geometry AUCs so reports can expose how much of the scene was actually carried by DLT.
        out["overlap@dlt/ratio(%)"] = float(
            100.0 * (eval_mask & dlt_mask).sum().item() / max(1, int(eval_mask.sum().item()))
        )
        for support_tag, support_mask in (
                ("nodlt", eval_mask & (~dlt_mask)),
                ("dlt", eval_mask & dlt_mask),
        ):
            if bool(support_mask.any()) is False:
                continue
            metrics = rmse(
                gt_points=gt_points,
                pred_points=pred_points_aligned,
                eval_mask=support_mask,
                unit=unit,
            )
            for key, value in metrics.items():
                if key == "rmses":
                    continue
                out[f"overlap@{support_tag}/{key}"] = float(value)
    for bin_tag, _bin_label in _OVERLAP_BIN_SPECS:
        mask = eval_mask & _overlap_bin_mask(overlap_counts, bin_tag)
        if bool(mask.any()) is False:
            continue
        metrics = rmse(
            gt_points=gt_points,
            pred_points=pred_points_aligned,
            eval_mask=mask,
            unit=unit,
        )
        for key, value in metrics.items():
            if key == "rmses":
                continue
            out[f"overlap@{bin_tag}/{key}"] = float(value)
    return out
