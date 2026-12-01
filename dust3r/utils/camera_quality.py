from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

from ggpt_evaluation.utils.geometry import closed_form_inverse_se3
from ggpt_evaluation.utils.metric_posediffuse import rotation_angle, translation_angle


def _as_44_batch(x: torch.Tensor) -> torch.Tensor:
    x_t = torch.as_tensor(x, dtype=torch.float32)
    if x_t.ndim != 3:
        raise AssertionError(f"expected batched extrinsics, got shape={tuple(x_t.shape)}")
    if x_t.shape[-2:] == (4, 4):
        return x_t
    if x_t.shape[-2:] == (3, 4):
        out = torch.eye(4, dtype=x_t.dtype, device=x_t.device).unsqueeze(0).repeat(x_t.shape[0], 1, 1)
        out[:, :3, :] = x_t
        return out
    raise AssertionError(f"unsupported extrinsics shape={tuple(x_t.shape)}")


def _apply_sim3_to_camera_poses_c2w(camera_poses_c2w: torch.Tensor, sim3d_mat: torch.Tensor) -> torch.Tensor:
    poses = torch.as_tensor(camera_poses_c2w, dtype=torch.float32)
    sim = torch.as_tensor(sim3d_mat, dtype=torch.float32)
    if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
        raise AssertionError(f"camera_poses_c2w must be [V,4,4], got {tuple(poses.shape)}")
    if sim.shape == (4, 4):
        sim = sim[:3, :]
    if sim.shape != (3, 4):
        raise AssertionError(f"sim3d_mat must be [3,4] or [4,4], got {tuple(sim.shape)}")
    sim_lin = sim[:, :3]
    sim_t = sim[:, 3]
    sim_scale = sim_lin.norm(dim=0).mean().clamp_min(1e-12)
    sim_rot = sim_lin / sim_scale
    out = poses.clone()
    out[:, :3, :3] = torch.einsum("ij,vjk->vik", sim_rot, poses[:, :3, :3])
    out[:, :3, 3] = torch.einsum("ij,vj->vi", sim_lin, poses[:, :3, 3]) + sim_t.unsqueeze(0)
    return out


def apply_sim3_to_extrinsics_w2c(extrinsics_w2c: torch.Tensor, sim3d_mat: torch.Tensor) -> torch.Tensor:
    w2c = _as_44_batch(extrinsics_w2c)
    c2w = closed_form_inverse_se3(w2c).detach().cpu()
    c2w_aligned = _apply_sim3_to_camera_poses_c2w(c2w, sim3d_mat)
    return closed_form_inverse_se3(c2w_aligned)


def camera_intrinsics_fov_error_deg(
        pred_K: torch.Tensor,
        gt_K: torch.Tensor,
        heights: np.ndarray,
        widths: np.ndarray,
) -> float:
    pred = torch.as_tensor(pred_K, dtype=torch.float32).detach().cpu().numpy()
    gt = torch.as_tensor(gt_K, dtype=torch.float32).detach().cpu().numpy()
    heights_np = np.asarray(heights, dtype=np.float32).reshape(-1)
    widths_np = np.asarray(widths, dtype=np.float32).reshape(-1)
    if pred.shape != gt.shape:
        raise AssertionError(f"intrinsics shape mismatch: pred={pred.shape}, gt={gt.shape}")
    if pred.ndim != 3 or pred.shape[-2:] != (3, 3):
        raise AssertionError(f"expected intrinsics shape (N,3,3), got {pred.shape}")
    if pred.shape[0] != heights_np.shape[0] or pred.shape[0] != widths_np.shape[0]:
        raise AssertionError(
            f"height/width count mismatch: N={pred.shape[0]}, "
            f"heights={heights_np.shape[0]}, widths={widths_np.shape[0]}"
        )
    fovx_pred = 2.0 * np.arctan(widths_np / (2.0 * pred[:, 0, 0])) * 180.0 / np.pi
    fovy_pred = 2.0 * np.arctan(heights_np / (2.0 * pred[:, 1, 1])) * 180.0 / np.pi
    fovx_gt = 2.0 * np.arctan(widths_np / (2.0 * gt[:, 0, 0])) * 180.0 / np.pi
    fovy_gt = 2.0 * np.arctan(heights_np / (2.0 * gt[:, 1, 1])) * 180.0 / np.pi
    return float((np.abs(fovx_pred - fovx_gt).mean() + np.abs(fovy_pred - fovy_gt).mean()) * 0.5)


def camera_pose_mean_errors_deg(pred_w2c: torch.Tensor, gt_w2c: torch.Tensor) -> Tuple[float, float]:
    pred_w2c_t = _as_44_batch(pred_w2c)
    gt_w2c_t = _as_44_batch(gt_w2c)
    if pred_w2c_t.shape != gt_w2c_t.shape:
        raise AssertionError(f"extrinsics shape mismatch: pred={pred_w2c_t.shape}, gt={gt_w2c_t.shape}")
    if pred_w2c_t.shape[0] < 2:
        return 0.0, 0.0
    pred_c2w = closed_form_inverse_se3(pred_w2c_t).detach().cpu().numpy()
    gt_c2w = closed_form_inverse_se3(gt_w2c_t).detach().cpu().numpy()
    pred_rel = []
    gt_rel = []
    for src in range(int(pred_c2w.shape[0])):
        for tgt in range(src + 1, int(pred_c2w.shape[0])):
            pred_rel.append(np.linalg.inv(pred_c2w[src]) @ pred_c2w[tgt])
            gt_rel.append(np.linalg.inv(gt_c2w[src]) @ gt_c2w[tgt])
    pred_rel_np = np.stack(pred_rel, axis=0)
    gt_rel_np = np.stack(gt_rel, axis=0)
    rot_deg = rotation_angle(gt_rel_np[:, :3, :3], pred_rel_np[:, :3, :3])
    trans_deg = translation_angle(gt_rel_np[:, :3, 3], pred_rel_np[:, :3, 3])
    return float(np.asarray(rot_deg).mean()), float(np.asarray(trans_deg).mean())


def camera_aligned_anchor_errors_deg(
        pred_w2c: torch.Tensor,
        gt_w2c: torch.Tensor,
) -> Tuple[float, float, float, float]:
    pred_aligned_w2c = _as_44_batch(pred_w2c).detach().cpu()
    gt_aligned_w2c = _as_44_batch(gt_w2c).detach().cpu()
    if pred_aligned_w2c.shape != gt_aligned_w2c.shape:
        raise AssertionError(
            f"aligned extrinsics shape mismatch: pred={pred_aligned_w2c.shape}, gt={gt_aligned_w2c.shape}"
        )

    pred_c2w_aligned = closed_form_inverse_se3(pred_aligned_w2c).detach().cpu()
    gt_c2w_aligned = closed_form_inverse_se3(gt_aligned_w2c).detach().cpu()
    rot_deg = np.asarray(
        rotation_angle(
            gt_c2w_aligned[:, :3, :3].numpy(),
            pred_c2w_aligned[:, :3, :3].numpy(),
        )
    )
    rot_mean_deg = float(rot_deg.mean())
    rot_max_deg = float(rot_deg.max())

    if pred_c2w_aligned.shape[0] < 2:
        return rot_mean_deg, 0.0, rot_max_deg, 0.0
    pred_offsets = pred_c2w_aligned[1:, :3, 3] - pred_c2w_aligned[:1, :3, 3]
    gt_offsets = gt_c2w_aligned[1:, :3, 3] - gt_c2w_aligned[:1, :3, 3]
    valid = (pred_offsets.norm(dim=-1) > 1e-8) & (gt_offsets.norm(dim=-1) > 1e-8)
    if not bool(valid.any()):
        return rot_mean_deg, 0.0, rot_max_deg, 0.0
    trans_deg = np.asarray(
        translation_angle(
            gt_offsets[valid].numpy(),
            pred_offsets[valid].numpy(),
        )
    )
    return rot_mean_deg, float(trans_deg.mean()), rot_max_deg, float(trans_deg.max())


def camera_filter_metrics_from_tensors(
        pred_K: Optional[torch.Tensor],
        pred_w2c: Optional[torch.Tensor],
        gt_K: Optional[torch.Tensor],
        gt_w2c: Optional[torch.Tensor],
        *,
        heights: np.ndarray,
        widths: np.ndarray,
) -> Tuple[Optional[Tuple[float, float, float]], str]:
    if pred_K is None or pred_w2c is None:
        return None, "pred cameras missing intrinsics/extrinsics"
    if gt_K is None or gt_w2c is None:
        return None, "gt cameras missing intrinsics/extrinsics"
    pred_K_t = torch.as_tensor(pred_K, dtype=torch.float32)
    pred_w2c_t = _as_44_batch(pred_w2c)
    gt_K_t = torch.as_tensor(gt_K, dtype=torch.float32)
    gt_w2c_t = _as_44_batch(gt_w2c)
    if not torch.isfinite(pred_K_t).all() or not torch.isfinite(pred_w2c_t).all():
        return None, "non-finite predicted cameras"
    if not torch.isfinite(gt_K_t).all() or not torch.isfinite(gt_w2c_t).all():
        return None, "non-finite gt cameras"
    try:
        fov_error_deg = camera_intrinsics_fov_error_deg(
            pred_K_t,
            gt_K_t,
            heights=heights,
            widths=widths,
        )
        rot_error_deg, trans_error_deg = camera_pose_mean_errors_deg(pred_w2c_t, gt_w2c_t)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return (fov_error_deg, rot_error_deg, trans_error_deg), ""


def camera_pass_flags_from_tensors(
        pred_K: Optional[torch.Tensor],
        pred_w2c: Optional[torch.Tensor],
        gt_K: Optional[torch.Tensor],
        gt_w2c: Optional[torch.Tensor],
        *,
        heights: np.ndarray,
        widths: np.ndarray,
        max_fov_error_deg: Optional[float],
        max_pose_rot_error_deg: Optional[float],
        max_pose_trans_error_deg: Optional[float],
) -> Tuple[Optional[Tuple[bool, bool]], str]:
    metrics, reason = camera_filter_metrics_from_tensors(
        pred_K,
        pred_w2c,
        gt_K,
        gt_w2c,
        heights=heights,
        widths=widths,
    )
    if metrics is None:
        return None, reason
    fov_error_deg, rot_error_deg, trans_error_deg = metrics
    intr_ok = (max_fov_error_deg is None) or (fov_error_deg <= max_fov_error_deg)
    pose_ok = True
    if max_pose_rot_error_deg is not None:
        pose_ok = pose_ok and (rot_error_deg <= max_pose_rot_error_deg)
    if max_pose_trans_error_deg is not None:
        pose_ok = pose_ok and (trans_error_deg <= max_pose_trans_error_deg)
    return (intr_ok, pose_ok), (
        f"fov_error_deg={fov_error_deg:.3f}, "
        f"pose_rot_error_deg={rot_error_deg:.3f}, "
        f"pose_trans_error_deg={trans_error_deg:.3f}"
    )


def camera_should_filter_from_tensors(
        pred_K: Optional[torch.Tensor],
        pred_w2c: Optional[torch.Tensor],
        gt_K: Optional[torch.Tensor],
        gt_w2c: Optional[torch.Tensor],
        *,
        heights: np.ndarray,
        widths: np.ndarray,
        max_fov_error_deg: Optional[float],
        max_pose_rot_error_deg: Optional[float],
        max_pose_trans_error_deg: Optional[float],
) -> Tuple[bool, str]:
    if (
        max_fov_error_deg is None
        and max_pose_rot_error_deg is None
        and max_pose_trans_error_deg is None
    ):
        return False, ""
    flags, reason = camera_pass_flags_from_tensors(
        pred_K,
        pred_w2c,
        gt_K,
        gt_w2c,
        heights=heights,
        widths=widths,
        max_fov_error_deg=max_fov_error_deg,
        max_pose_rot_error_deg=max_pose_rot_error_deg,
        max_pose_trans_error_deg=max_pose_trans_error_deg,
    )
    if flags is None:
        return True, reason
    intr_ok, pose_ok = flags
    if not intr_ok:
        return True, f"intrinsics failed ({reason})"
    if not pose_ok:
        return True, f"pose failed ({reason})"
    return False, ""


def aligned_camera_should_filter_from_tensors(
        pred_w2c: torch.Tensor,
        gt_w2c: torch.Tensor,
        *,
        max_pose_rot_error_deg: Optional[float],
        max_pose_trans_error_deg: Optional[float],
) -> Tuple[bool, str]:
    rot_mean_deg, trans_mean_deg, rot_max_deg, trans_max_deg = camera_aligned_anchor_errors_deg(
        pred_w2c,
        gt_w2c,
    )
    if max_pose_rot_error_deg is not None and rot_max_deg > max_pose_rot_error_deg:
        return True, (
            f"aligned pose failed (aligned_rot_mean_deg={rot_mean_deg:.3f}, "
            f"aligned_rot_max_deg={rot_max_deg:.3f}, "
            f"aligned_trans_mean_deg={trans_mean_deg:.3f}, "
            f"aligned_trans_max_deg={trans_max_deg:.3f})"
        )
    if max_pose_trans_error_deg is not None and trans_max_deg > max_pose_trans_error_deg:
        return True, (
            f"aligned pose failed (aligned_rot_mean_deg={rot_mean_deg:.3f}, "
            f"aligned_rot_max_deg={rot_max_deg:.3f}, "
            f"aligned_trans_mean_deg={trans_mean_deg:.3f}, "
            f"aligned_trans_max_deg={trans_max_deg:.3f})"
        )
    return False, ""
