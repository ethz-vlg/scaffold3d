# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Implementation of MASt3R training losses
# --------------------------------------------------------
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from dust3r.losses import BaseCriterion, Criterion, MultiLoss, Sum, ConfLoss, get_pred_pts3d
from dust3r.losses import Regr3D as Regr3D_dust3r
from dust3r.utils.geometry import (geotrf, inv, normalize_pointcloud)
from dust3r.utils.geometry import get_joint_pointcloud_depth, get_joint_pointcloud_center_scale
from dust3r.utils.geometry import xy_grid
from dust3r.utils.intrinsics_consistency import estimate_self_pose_from_pair


def apply_log_to_norm(xyz):
    d = xyz.norm(dim=-1, keepdim=True)
    xyz = xyz / d.clip(min=1e-8)
    xyz = xyz * torch.log1p(d)
    return xyz


def _zero_loss_from_pred(pred1):
    ref = pred1.get("pts3d")
    if isinstance(ref, torch.Tensor):
        return ref.new_zeros(())
    return torch.zeros(())


def _finite_camera_points_mask(pts: torch.Tensor, *, eps: float) -> torch.Tensor:
    return torch.isfinite(pts).all(dim=-1) & (pts[..., 2].abs() > eps)


def _estimate_batch_intrinsics_with_fixed_pp(
        *,
        points_cam: torch.Tensor,
        intrinsics_ref: torch.Tensor,
        valid_mask: torch.Tensor | None,
        vote_offset_min_px: float,
        focal_rel_tol: float | None,
        eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if points_cam.ndim != 4 or points_cam.shape[-1] != 3:
        raise AssertionError(f"points_cam must be [B,H,W,3], got {tuple(points_cam.shape)}")
    if intrinsics_ref.ndim != 3 or intrinsics_ref.shape[-2:] != (3, 3):
        raise AssertionError(f"intrinsics_ref must be [B,3,3], got {tuple(intrinsics_ref.shape)}")
    B, H, W, _ = points_cam.shape
    if intrinsics_ref.shape[0] != B:
        raise AssertionError(f"batch mismatch: points={tuple(points_cam.shape)} intrinsics={tuple(intrinsics_ref.shape)}")

    grid = xy_grid(W, H, device=points_cam.device).to(dtype=points_cam.dtype).view(1, H, W, 2)
    grid = grid.expand(B, -1, -1, -1)
    X = points_cam[..., 0]
    Y = points_cam[..., 1]
    Z = points_cam[..., 2]
    cx = intrinsics_ref[:, None, None, 0, 2]
    cy = intrinsics_ref[:, None, None, 1, 2]

    finite = torch.isfinite(points_cam).all(dim=-1)
    base_valid = finite & (Z.abs() > eps)
    if valid_mask is not None:
        if valid_mask.shape != tuple(base_valid.shape):
            raise AssertionError(f"valid_mask shape mismatch: {tuple(valid_mask.shape)} vs {tuple(base_valid.shape)}")
        base_valid = base_valid & valid_mask
    fx_valid = base_valid & (X.abs() > eps) & ((grid[..., 0] - cx).abs() >= float(vote_offset_min_px))
    fy_valid = base_valid & (Y.abs() > eps) & ((grid[..., 1] - cy).abs() >= float(vote_offset_min_px))

    fx_votes = torch.full((B, H, W), float("nan"), dtype=points_cam.dtype, device=points_cam.device)
    fy_votes = torch.full((B, H, W), float("nan"), dtype=points_cam.dtype, device=points_cam.device)
    fx_votes[fx_valid] = ((grid[..., 0] - cx)[fx_valid] * Z[fx_valid]) / X[fx_valid]
    fy_votes[fy_valid] = ((grid[..., 1] - cy)[fy_valid] * Z[fy_valid]) / Y[fy_valid]

    fx = torch.nanmedian(fx_votes.flatten(1), dim=-1).values
    fy = torch.nanmedian(fy_votes.flatten(1), dim=-1).values
    K_est = intrinsics_ref.clone()
    K_est[:, 0, 0] = fx
    K_est[:, 1, 1] = fy
    valid = torch.isfinite(fx) & torch.isfinite(fy)
    if focal_rel_tol is not None:
        fx_gt = intrinsics_ref[:, 0, 0]
        fy_gt = intrinsics_ref[:, 1, 1]
        gt_valid = torch.isfinite(fx_gt) & torch.isfinite(fy_gt) & (fx_gt.abs() > eps) & (fy_gt.abs() > eps)
        fx_rel = (fx - fx_gt).abs() / fx_gt.abs().clamp(min=eps)
        fy_rel = (fy - fy_gt).abs() / fy_gt.abs().clamp(min=eps)
        valid = valid & gt_valid & (fx_rel <= float(focal_rel_tol)) & (fy_rel <= float(focal_rel_tol))
    return K_est, valid


def _camera_pointmap_reprojection_loss(
        *,
        points_cam: torch.Tensor,
        intrinsics: torch.Tensor,
        sample_valid: torch.Tensor,
        valid_mask: torch.Tensor | None,
        normalize_by_image_size: bool,
        eps: float,
) -> tuple[torch.Tensor, float]:
    B, H, W, _ = points_cam.shape
    grid = xy_grid(W, H, device=points_cam.device).to(dtype=points_cam.dtype).view(1, H, W, 2)
    grid = grid.expand(B, -1, -1, -1)
    X = points_cam[..., 0]
    Y = points_cam[..., 1]
    Z = points_cam[..., 2]
    valid = _finite_camera_points_mask(points_cam, eps=eps) & sample_valid[:, None, None]
    if valid_mask is not None:
        if valid_mask.shape != tuple(valid.shape):
            raise AssertionError(f"valid_mask shape mismatch: {tuple(valid_mask.shape)} vs {tuple(valid.shape)}")
        valid = valid & valid_mask

    u_hat = intrinsics[:, None, None, 0, 0] * (X / Z) + intrinsics[:, None, None, 0, 2]
    v_hat = intrinsics[:, None, None, 1, 1] * (Y / Z) + intrinsics[:, None, None, 1, 2]
    reproj_err = torch.sqrt((u_hat - grid[..., 0]).square() + (v_hat - grid[..., 1]).square())
    if normalize_by_image_size:
        reproj_err = reproj_err / float(max(H, W))

    if valid.any():
        return reproj_err[valid].mean(), float(valid.sum().item())
    return points_cam.new_zeros(()), 0.0


def _resolve_self_consistency_intrinsics(
        *,
        view: dict,
        points_cam: torch.Tensor,
        intrinsics_source: str,
        valid_mask: torch.Tensor | None,
        vote_offset_min_px: float,
        focal_rel_tol: float | None,
        eps: float,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    B = int(points_cam.shape[0])
    device = points_cam.device
    dtype = points_cam.dtype

    if intrinsics_source == "gt":
        K = view["camera_intrinsics"].to(device=device, dtype=dtype)
        valid = torch.ones((B,), dtype=torch.bool, device=device)
        return K, valid

    if intrinsics_source == "sfm":
        K = view.get("sfm_camera_intrinsics")
        valid = view.get("sfm_camera_intrinsics_valid")
        if K is None or valid is None:
            return None, torch.zeros((B,), dtype=torch.bool, device=device)
        K = torch.as_tensor(K, device=device, dtype=dtype)
        valid = torch.as_tensor(valid, device=device).view(-1).bool()
        if K.ndim != 3 or K.shape[-2:] != (3, 3):
            raise AssertionError(f"sfm_camera_intrinsics must be [B,3,3], got {tuple(K.shape)}")
        if K.shape[0] != B or valid.shape[0] != B:
            raise AssertionError(
                f"sfm intrinsics batch mismatch: K={tuple(K.shape)} valid={tuple(valid.shape)} B={B}"
            )
        return K, valid

    if intrinsics_source in {"self_fxy", "self_focal"}:
        K_ref = torch.as_tensor(view["camera_intrinsics"], device=device, dtype=dtype)
        if K_ref.ndim != 3 or K_ref.shape[-2:] != (3, 3):
            raise AssertionError(f"camera_intrinsics must be [B,3,3], got {tuple(K_ref.shape)}")
        return _estimate_batch_intrinsics_with_fixed_pp(
            points_cam=points_cam,
            intrinsics_ref=K_ref,
            valid_mask=valid_mask,
            vote_offset_min_px=vote_offset_min_px,
            focal_rel_tol=focal_rel_tol,
            eps=eps,
        )

    if intrinsics_source == "self_fxy_then_sfm":
        iter_idx = view.get("sfm_iter_idx")
        if iter_idx is None:
            raise AssertionError("intrinsics_source='self_fxy_then_sfm' requires view['sfm_iter_idx'].")
        iter_idx = torch.as_tensor(iter_idx, device=device).view(-1)
        if int(iter_idx.shape[0]) != B:
            raise AssertionError(f"sfm_iter_idx batch mismatch: {tuple(iter_idx.shape)} vs B={B}")

        K_self, valid_self = _resolve_self_consistency_intrinsics(
            view=view,
            points_cam=points_cam,
            intrinsics_source="self_fxy",
            valid_mask=valid_mask,
            vote_offset_min_px=vote_offset_min_px,
            focal_rel_tol=focal_rel_tol,
            eps=eps,
        )
        K_out = K_self.clone()
        valid_out = valid_self.clone()

        K_sfm, valid_sfm = _resolve_self_consistency_intrinsics(
            view=view,
            points_cam=points_cam,
            intrinsics_source="sfm",
            valid_mask=valid_mask,
            vote_offset_min_px=vote_offset_min_px,
            focal_rel_tol=focal_rel_tol,
            eps=eps,
        )
        use_sfm = iter_idx > 0
        if K_sfm is not None:
            K_out[use_sfm] = K_sfm[use_sfm]
            valid_out[use_sfm] = valid_sfm[use_sfm]
        else:
            valid_out[use_sfm] = False
        return K_out, valid_out

    raise ValueError(f"unsupported intrinsics_source={intrinsics_source!r}")


def _resolve_cross_consistency_poses(
        *,
        source_view: dict,
        target_view: dict,
        pred1: dict,
        pred2: dict,
        pose_source: str,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int,
        self_pose_max_points: int,
        eps: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    if pose_source == "gt":
        source_pose = torch.as_tensor(source_view["camera_pose"], device=device, dtype=dtype)
        target_pose = torch.as_tensor(target_view["camera_pose"], device=device, dtype=dtype)
        valid = torch.ones((batch_size,), dtype=torch.bool, device=device)
        return source_pose, target_pose, valid

    if pose_source == "sfm":
        source_pose = source_view.get("sfm_camera_pose")
        target_pose = target_view.get("sfm_camera_pose")
        source_valid = source_view.get("sfm_camera_pose_valid")
        target_valid = target_view.get("sfm_camera_pose_valid")
        if source_pose is None or target_pose is None or source_valid is None or target_valid is None:
            return None, None, torch.zeros((batch_size,), dtype=torch.bool, device=device)
        source_pose = torch.as_tensor(source_pose, device=device, dtype=dtype)
        target_pose = torch.as_tensor(target_pose, device=device, dtype=dtype)
        source_valid = torch.as_tensor(source_valid, device=device).view(-1).bool()
        target_valid = torch.as_tensor(target_valid, device=device).view(-1).bool()
        if source_pose.ndim != 3 or source_pose.shape[-2:] != (4, 4):
            raise AssertionError(f"sfm_camera_pose must be [B,4,4], got {tuple(source_pose.shape)}")
        if target_pose.ndim != 3 or target_pose.shape[-2:] != (4, 4):
            raise AssertionError(f"sfm_camera_pose must be [B,4,4], got {tuple(target_pose.shape)}")
        if source_pose.shape[0] != batch_size or target_pose.shape[0] != batch_size:
            raise AssertionError(
                f"sfm pose batch mismatch: source={tuple(source_pose.shape)} target={tuple(target_pose.shape)} B={batch_size}"
            )
        valid = source_valid & target_valid
        return source_pose, target_pose, valid

    if pose_source == "self":
        self_pts = pred1.get("pts3d")
        cross_pts = pred2.get("pts3d_in_other_view")
        if not isinstance(self_pts, torch.Tensor) or not isinstance(cross_pts, torch.Tensor):
            return None, None, torch.zeros((batch_size,), dtype=torch.bool, device=device)
        if self_pts.ndim != 4 or self_pts.shape[-1] != 3:
            raise AssertionError(f"pred1['pts3d'] must be [B,H,W,3], got {tuple(self_pts.shape)}")
        if cross_pts.ndim != 4 or cross_pts.shape[-1] != 3:
            raise AssertionError(f"pred2['pts3d_in_other_view'] must be [B,H,W,3], got {tuple(cross_pts.shape)}")
        if self_pts.shape[0] != batch_size or cross_pts.shape[0] != batch_size:
            raise AssertionError(
                f"self pose batch mismatch: self={tuple(self_pts.shape)} cross={tuple(cross_pts.shape)} B={batch_size}"
            )
        if batch_size % 2 != 0:
            raise AssertionError(f"pose_source='self' requires symmetrized even batch size, got B={batch_size}")

        cross_conf = pred2.get("conf")
        self_conf = pred1.get("conf")
        if not isinstance(cross_conf, torch.Tensor):
            cross_conf = torch.ones(self_pts.shape[:-1], device=device, dtype=dtype)
        else:
            cross_conf = torch.as_tensor(cross_conf, device=device, dtype=dtype)
        if not isinstance(self_conf, torch.Tensor):
            self_conf = torch.ones(self_pts.shape[:-1], device=device, dtype=dtype)
        else:
            self_conf = torch.as_tensor(self_conf, device=device, dtype=dtype)
        if cross_conf.shape != self_pts.shape[:-1]:
            raise AssertionError(f"pred2['conf'] must be [B,H,W], got {tuple(cross_conf.shape)}")
        if self_conf.shape != self_pts.shape[:-1]:
            raise AssertionError(f"pred1['conf'] must be [B,H,W], got {tuple(self_conf.shape)}")

        target_self_pts = torch.empty_like(self_pts)
        target_self_pts[0::2] = self_pts[1::2]
        target_self_pts[1::2] = self_pts[0::2]
        target_self_conf = torch.empty_like(self_conf)
        target_self_conf[0::2] = self_conf[1::2]
        target_self_conf[1::2] = self_conf[0::2]

        source_pose = torch.eye(4, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        target_pose = torch.eye(4, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        valid = torch.zeros((batch_size,), dtype=torch.bool, device=device)

        for b in range(batch_size):
            target_from_source = estimate_self_pose_from_pair(
                cross_pts[b],
                target_self_pts[b],
                cross_conf[b],
                target_self_conf[b],
                max_points=self_pose_max_points,
                eps=eps,
            )
            if target_from_source is None:
                continue
            target_from_source = target_from_source.to(device=device, dtype=dtype)
            source_pose[b] = torch.eye(4, device=device, dtype=dtype)
            target_pose[b] = inv(target_from_source[None])[0]
            valid[b] = True

        return source_pose, target_pose, valid

    raise ValueError(f"unsupported pose_source={pose_source!r}")


class PinholeIntrinsicsSelfConsistencyLoss(MultiLoss):
    """
    Penalize reprojection error of each view's own self pointmap under a pinhole intrinsics model.

    - `intrinsics_source='self_fxy'`: estimate one focal per axis from the predicted self pointmap and
      reuse the current view principal point.
    - `intrinsics_source='gt'`: use GT intrinsics.
    - `intrinsics_source='sfm'`: use injected SfM/GGPT-DLT intrinsics when available.

    This acts on `pred1['pts3d']` for every symmetrized sample, so across a forward+reverse pair it
    naturally covers `X11` and `X22`.
    """

    def __init__(
            self,
            intrinsics_source: str = "self_fxy",
            normalize_by_image_size: bool = True,
            vote_offset_min_px: float = 4.0,
            self_focal_rel_tol: float | None = 0.20,
            use_gt_valid_mask: bool = True,
            eps: float = 1e-8,
    ):
        super().__init__()
        self.intrinsics_source = str(intrinsics_source)
        self.normalize_by_image_size = bool(normalize_by_image_size)
        self.vote_offset_min_px = float(vote_offset_min_px)
        self.self_focal_rel_tol = None if self_focal_rel_tol is None else float(self_focal_rel_tol)
        self.use_gt_valid_mask = bool(use_gt_valid_mask)
        self.eps = float(eps)

    def get_name(self):
        return f"PinholeIntrinsicsSelfConsistencyLoss({self.intrinsics_source})"

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        del gt2, pred2, kw
        points_cam = pred1.get("pts3d")
        if not isinstance(points_cam, torch.Tensor):
            return _zero_loss_from_pred(pred1), {
                "pinhole_self/count": 0.0,
                "pinhole_self/loss": 0.0,
            }
        if points_cam.ndim != 4 or points_cam.shape[-1] != 3:
            raise AssertionError(f"pred1['pts3d'] must be [B,H,W,3], got {tuple(points_cam.shape)}")
        valid_mask = None
        if self.use_gt_valid_mask:
            valid_mask = torch.as_tensor(gt1["valid_mask"], device=points_cam.device).bool()
            if valid_mask.shape != tuple(points_cam.shape[:3]):
                raise AssertionError(f"gt1['valid_mask'] shape mismatch: {tuple(valid_mask.shape)} vs {tuple(points_cam.shape[:3])}")

        K, sample_valid = _resolve_self_consistency_intrinsics(
            view=gt1,
            points_cam=points_cam,
            intrinsics_source=self.intrinsics_source,
            valid_mask=valid_mask,
            vote_offset_min_px=self.vote_offset_min_px,
            focal_rel_tol=self.self_focal_rel_tol,
            eps=self.eps,
        )
        if K is None:
            return points_cam.new_zeros(()), {
                "pinhole_self/count": 0.0,
                "pinhole_self/loss": 0.0,
            }

        loss, count = _camera_pointmap_reprojection_loss(
            points_cam=points_cam,
            intrinsics=K,
            sample_valid=sample_valid,
            valid_mask=valid_mask,
            normalize_by_image_size=self.normalize_by_image_size,
            eps=self.eps,
        )
        return loss, {
            "pinhole_self/count": count,
            "pinhole_self/loss": float(loss.detach()),
        }


class PinholeIntrinsicsCrossViewConsistencyLoss(MultiLoss):
    """
    Penalize pinhole reprojection error of cross-view pointmaps after moving them into the target camera frame.

    For each ordered sample:
    - take `pred2['pts3d_in_other_view']`, which lies in source-camera coordinates
    - transform it into the target camera frame using the chosen relative pose
    - enforce that it reprojects back to the target image pixel grid under one intrinsics model

    This directly regularizes the asymmetric branch (`X21` / `X12`).
    """

    def __init__(
            self,
            intrinsics_source: str = "self_fxy",
            pose_source: str = "gt",
            normalize_by_image_size: bool = True,
            vote_offset_min_px: float = 4.0,
            self_pose_max_points: int = 8192,
            self_focal_rel_tol: float | None = 0.20,
            use_gt_valid_mask: bool = True,
            eps: float = 1e-8,
    ):
        super().__init__()
        self.intrinsics_source = str(intrinsics_source)
        self.pose_source = str(pose_source)
        self.normalize_by_image_size = bool(normalize_by_image_size)
        self.vote_offset_min_px = float(vote_offset_min_px)
        self.self_pose_max_points = int(self_pose_max_points)
        self.self_focal_rel_tol = None if self_focal_rel_tol is None else float(self_focal_rel_tol)
        self.use_gt_valid_mask = bool(use_gt_valid_mask)
        self.eps = float(eps)

    def get_name(self):
        return f"PinholeIntrinsicsCrossViewConsistencyLoss({self.intrinsics_source},{self.pose_source})"

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        del kw
        cross_pts = pred2.get("pts3d_in_other_view")
        if not isinstance(cross_pts, torch.Tensor):
            return _zero_loss_from_pred(pred2), {
                "pinhole_cross/count": 0.0,
                "pinhole_cross/loss": 0.0,
            }
        if cross_pts.ndim != 4 or cross_pts.shape[-1] != 3:
            raise AssertionError(f"expected [B,H,W,3] cross pointmaps, got {tuple(cross_pts.shape)}")

        source_pose, target_pose, pose_valid = _resolve_cross_consistency_poses(
            source_view=gt1,
            target_view=gt2,
            pred1=pred1,
            pred2=pred2,
            pose_source=self.pose_source,
            device=cross_pts.device,
            dtype=cross_pts.dtype,
            batch_size=int(cross_pts.shape[0]),
            self_pose_max_points=self.self_pose_max_points,
            eps=self.eps,
        )
        if source_pose is None or target_pose is None:
            return cross_pts.new_zeros(()), {
                "pinhole_cross/count": 0.0,
                "pinhole_cross/loss": 0.0,
            }
        target_from_source = torch.eye(4, device=cross_pts.device, dtype=cross_pts.dtype).expand(
            int(cross_pts.shape[0]), -1, -1
        ).clone()
        if pose_valid.any():
            target_from_source[pose_valid] = inv(target_pose[pose_valid]) @ source_pose[pose_valid]
        cross_pts_target = geotrf(target_from_source, cross_pts)
        valid_mask = None
        if self.use_gt_valid_mask:
            valid_mask = torch.as_tensor(gt2["valid_mask"], device=cross_pts.device).bool()
            if valid_mask.shape != tuple(cross_pts.shape[:3]):
                raise AssertionError(f"gt2['valid_mask'] shape mismatch: {tuple(valid_mask.shape)} vs {tuple(cross_pts.shape[:3])}")

        K, sample_valid = _resolve_self_consistency_intrinsics(
            view=gt2,
            points_cam=cross_pts_target,
            intrinsics_source=self.intrinsics_source,
            valid_mask=valid_mask,
            vote_offset_min_px=self.vote_offset_min_px,
            focal_rel_tol=self.self_focal_rel_tol,
            eps=self.eps,
        )
        if K is None:
            return cross_pts.new_zeros(()), {
                "pinhole_cross/count": 0.0,
                "pinhole_cross/loss": 0.0,
            }
        sample_valid = sample_valid & pose_valid

        loss, count = _camera_pointmap_reprojection_loss(
            points_cam=cross_pts_target,
            intrinsics=K,
            sample_valid=sample_valid,
            valid_mask=valid_mask,
            normalize_by_image_size=self.normalize_by_image_size,
            eps=self.eps,
        )
        return loss, {
            "pinhole_cross/count": count,
            "pinhole_cross/loss": float(loss.detach()),
        }


class MatchedPoint3DConsistencyLoss(MultiLoss):
    """
    Encourage GT-corresponding predicted points to coincide in the shared anchor-camera frame.

    This reuses the MASt3R GT reciprocal correspondences (`corres` / `valid_corres`) and compares
    the predicted pointmaps directly in normalized prediction space, so it does not assume metric scale.
    """

    def __init__(
            self,
            norm_mode: str = "avg_dis",
            robust_beta: float = 0.03,
            use_gt_valid_mask: bool = True,
            name: str = "matched_pts3d",
    ):
        super().__init__()
        self.norm_mode = str(norm_mode)
        self.robust_beta = float(robust_beta)
        self.use_gt_valid_mask = bool(use_gt_valid_mask)
        self.name = str(name)

    def get_name(self):
        return f"MatchedPoint3DConsistencyLoss(norm={self.norm_mode}, beta={self.robust_beta:g})"

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        del kw
        pr_pts1 = get_pred_pts3d(gt1, pred1, use_pose=False).clone()
        pr_pts2 = get_pred_pts3d(gt2, pred2, use_pose=True).clone()

        valid1 = gt1["valid_mask"].clone()
        valid2 = gt2["valid_mask"].clone()
        if self.norm_mode:
            pr_pts1, pr_pts2 = normalize_pointcloud(pr_pts1, pr_pts2, self.norm_mode, valid1, valid2)

        corres1 = gt1.get("corres")
        corres2 = gt2.get("corres")
        valid_matches = gt1.get("valid_corres")
        if corres1 is None or corres2 is None or valid_matches is None:
            loss = _zero_loss_from_pred(pred1)
            return loss, {f"{self.name}/loss": float(loss.detach().item()), f"{self.name}/count": 0.0}

        (x1, y1), (x2, y2) = corres1.unbind(-1), corres2.unbind(-1)
        batchid = torch.arange(pr_pts1.shape[0], device=pr_pts1.device)[:, None].expand_as(x1)
        match_mask = valid_matches.bool()

        if self.use_gt_valid_mask:
            match_mask = match_mask & valid1[batchid, y1, x1] & valid2[batchid, y2, x2]

        pts1 = pr_pts1[batchid, y1, x1]
        pts2 = pr_pts2[batchid, y2, x2]
        match_mask = match_mask & torch.isfinite(pts1).all(dim=-1) & torch.isfinite(pts2).all(dim=-1)

        if not match_mask.any():
            loss = _zero_loss_from_pred(pred1)
            return loss, {f"{self.name}/loss": float(loss.detach().item()), f"{self.name}/count": 0.0}

        diff = pts1[match_mask] - pts2[match_mask]
        per_coord = F.smooth_l1_loss(
            diff,
            torch.zeros_like(diff),
            beta=self.robust_beta,
            reduction="none",
        )
        loss = per_coord.mean(dim=-1).mean()
        return loss, {
            f"{self.name}/loss": float(loss.detach().item()),
            f"{self.name}/count": float(match_mask.sum().item()),
        }


class Regr3D(Regr3D_dust3r):
    def __init__(self, criterion, norm_mode='avg_dis', gt_scale=False,
                 sky_loss_value=2, max_metric_scale=False, loss_in_log=False):
        self.loss_in_log = loss_in_log
        if norm_mode.startswith('?'):
            # do no norm pts from metric scale datasets
            self.norm_all = False
            self.norm_mode = norm_mode[1:]
        else:
            self.norm_all = True
            self.norm_mode = norm_mode
        super().__init__(criterion, self.norm_mode, gt_scale)

        self.sky_loss_value = sky_loss_value
        self.max_metric_scale = max_metric_scale

    def get_all_pts3d(self, gt1, gt2, pred1, pred2, dist_clip=None, return_norm_factor=False):
        # everything is normalized w.r.t. camera of view1
        in_camera1 = inv(gt1['camera_pose'])
        gt_pts1 = geotrf(in_camera1, gt1['pts3d'])  # B,H,W,3
        gt_pts2 = geotrf(in_camera1, gt2['pts3d'])  # B,H,W,3

        valid1 = gt1['valid_mask'].clone()
        valid2 = gt2['valid_mask'].clone()

        if dist_clip is not None:
            # points that are too far-away == invalid
            dis1 = gt_pts1.norm(dim=-1)  # (B, H, W)
            dis2 = gt_pts2.norm(dim=-1)  # (B, H, W)
            valid1 = valid1 & (dis1 <= dist_clip)
            valid2 = valid2 & (dis2 <= dist_clip)

        if self.loss_in_log == 'before':
            # this only make sense when depth_mode == 'linear'
            gt_pts1 = apply_log_to_norm(gt_pts1)
            gt_pts2 = apply_log_to_norm(gt_pts2)

        pr_pts1 = get_pred_pts3d(gt1, pred1, use_pose=False).clone()
        pr_pts2 = get_pred_pts3d(gt2, pred2, use_pose=True).clone()

        if not self.norm_all:
            if self.max_metric_scale:
                B = valid1.shape[0]
                # valid1: B, H, W
                # torch.linalg.norm(gt_pts1, dim=-1) -> B, H, W
                # dist1_to_cam1 -> reshape to B, H*W
                dist1_to_cam1 = torch.where(valid1, torch.linalg.norm(gt_pts1, dim=-1), 0).view(B, -1)
                dist2_to_cam1 = torch.where(valid2, torch.linalg.norm(gt_pts2, dim=-1), 0).view(B, -1)

                # is_metric_scale: B
                # dist1_to_cam1.max(dim=-1).values -> B
                gt1['is_metric_scale'] = gt1['is_metric_scale'] \
                                         & (dist1_to_cam1.max(dim=-1).values < self.max_metric_scale) \
                                         & (dist2_to_cam1.max(dim=-1).values < self.max_metric_scale)
                gt2['is_metric_scale'] = gt1['is_metric_scale']

            mask = ~gt1['is_metric_scale']
        else:
            mask = torch.ones_like(gt1['is_metric_scale'])

        # normalize 3d points
        pred_norm_factor = gt_pts1.new_ones((gt_pts1.shape[0], 1, 1, 1))
        gt_norm_factor = gt_pts1.new_ones((gt_pts1.shape[0], 1, 1, 1))
        if self.norm_mode and mask.any():
            pr_pts1[mask], pr_pts2[mask], pred_norm_factor_mask = normalize_pointcloud(
                pr_pts1[mask], pr_pts2[mask], self.norm_mode, valid1[mask], valid2[mask], ret_factor=True
            )
            pred_norm_factor[mask] = pred_norm_factor_mask

        if self.norm_mode and not self.gt_scale:
            gt_pts1, gt_pts2, gt_norm_factor = normalize_pointcloud(
                gt_pts1, gt_pts2, self.norm_mode, valid1, valid2, ret_factor=True
            )
            # apply the same normalization to prediction
            pr_pts1[~mask] = pr_pts1[~mask] / gt_norm_factor[~mask]
            pr_pts2[~mask] = pr_pts2[~mask] / gt_norm_factor[~mask]
            pred_norm_factor[~mask] = gt_norm_factor[~mask]

        # return sky segmentation, making sure they don't include any labelled 3d points
        sky1 = gt1['sky_mask'] & (~valid1)
        sky2 = gt2['sky_mask'] & (~valid2)
        if return_norm_factor:
            return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, sky1, sky2, {}, gt_norm_factor, pred_norm_factor
        return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, sky1, sky2, {}

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, sky1, sky2, monitoring = \
            self.get_all_pts3d(gt1, gt2, pred1, pred2, **kw)

        if self.sky_loss_value > 0:
            assert self.criterion.reduction == 'none', 'sky_loss_value should be 0 if no conf loss'
            # add the sky pixel as "valid" pixels...
            mask1 = mask1 | sky1
            mask2 = mask2 | sky2

        # loss on img1 side
        pred_pts1 = pred_pts1[mask1]
        gt_pts1 = gt_pts1[mask1]
        if self.loss_in_log and self.loss_in_log != 'before':
            # this only make sense when depth_mode == 'exp'
            pred_pts1 = apply_log_to_norm(pred_pts1)
            gt_pts1 = apply_log_to_norm(gt_pts1)
        l1 = self.criterion(pred_pts1, gt_pts1)

        # loss on gt2 side
        pred_pts2 = pred_pts2[mask2]
        gt_pts2 = gt_pts2[mask2]
        if self.loss_in_log and self.loss_in_log != 'before':
            pred_pts2 = apply_log_to_norm(pred_pts2)
            gt_pts2 = apply_log_to_norm(gt_pts2)
        l2 = self.criterion(pred_pts2, gt_pts2)

        if self.sky_loss_value > 0:
            assert self.criterion.reduction == 'none', 'sky_loss_value should be 0 if no conf loss'
            # ... but force the loss to be high there
            l1 = torch.where(sky1[mask1], self.sky_loss_value, l1)
            l2 = torch.where(sky2[mask2], self.sky_loss_value, l2)
        self_name = type(self).__name__
        details = {self_name + '_pts3d_1': float(l1.mean()), self_name + '_pts3d_2': float(l2.mean())}
        return Sum((l1, mask1), (l2, mask2)), (details | monitoring)


class Regr3D_SfmScaleAnchored(Regr3D):
    """
    Regr3D variant that anchors iter01+ prediction normalization to the injected SfM scale.

    On iter00, it behaves like the normal Regr3D(avg_dis): predictions are normalized by their own
    current prediction-space scale. On iter01+, when `sfm_points_scaffold_norm_factor` is available,
    predictions are divided by that injected prediction-space scale instead. GT points are still
    normalized in the usual way, so the loss becomes sensitive to scale drift away from the injected
    SfM scale.
    """

    def __init__(self, criterion, norm_mode='avg_dis', gt_scale=False,
                 sky_loss_value=2, max_metric_scale=False, loss_in_log=False, eps=1e-8):
        super().__init__(
            criterion,
            norm_mode=norm_mode,
            gt_scale=gt_scale,
            sky_loss_value=sky_loss_value,
            max_metric_scale=max_metric_scale,
            loss_in_log=loss_in_log,
        )
        self.eps = float(eps)

    def get_all_pts3d(self, gt1, gt2, pred1, pred2, dist_clip=None, return_norm_factor=False):
        in_camera1 = inv(gt1['camera_pose'])
        gt_pts1 = geotrf(in_camera1, gt1['pts3d'])
        gt_pts2 = geotrf(in_camera1, gt2['pts3d'])

        valid1 = gt1['valid_mask'].clone()
        valid2 = gt2['valid_mask'].clone()

        if dist_clip is not None:
            dis1 = gt_pts1.norm(dim=-1)
            dis2 = gt_pts2.norm(dim=-1)
            valid1 = valid1 & (dis1 <= dist_clip)
            valid2 = valid2 & (dis2 <= dist_clip)

        if self.loss_in_log == 'before':
            gt_pts1 = apply_log_to_norm(gt_pts1)
            gt_pts2 = apply_log_to_norm(gt_pts2)

        pr_pts1 = get_pred_pts3d(gt1, pred1, use_pose=False).clone()
        pr_pts2 = get_pred_pts3d(gt2, pred2, use_pose=True).clone()

        if not self.norm_all:
            if self.max_metric_scale:
                B = valid1.shape[0]
                dist1_to_cam1 = torch.where(valid1, torch.linalg.norm(gt_pts1, dim=-1), 0).view(B, -1)
                dist2_to_cam1 = torch.where(valid2, torch.linalg.norm(gt_pts2, dim=-1), 0).view(B, -1)
                gt1['is_metric_scale'] = gt1['is_metric_scale'] \
                                         & (dist1_to_cam1.max(dim=-1).values < self.max_metric_scale) \
                                         & (dist2_to_cam1.max(dim=-1).values < self.max_metric_scale)
                gt2['is_metric_scale'] = gt1['is_metric_scale']
            mask = ~gt1['is_metric_scale']
        else:
            mask = torch.ones_like(gt1['is_metric_scale'])

        pred_norm_factor = gt_pts1.new_ones((gt_pts1.shape[0], 1, 1, 1))
        gt_norm_factor = gt_pts1.new_ones((gt_pts1.shape[0], 1, 1, 1))
        monitoring = {}

        if self.norm_mode and mask.any():
            iter_idx = gt1.get("sfm_iter_idx")
            sfm_scale = gt1.get("sfm_points_scaffold_norm_factor")
            use_sfm = torch.zeros_like(mask, dtype=torch.bool)
            if iter_idx is not None and sfm_scale is not None:
                iter_idx = torch.as_tensor(iter_idx, device=gt_pts1.device).reshape(-1)
                sfm_scale = torch.as_tensor(sfm_scale, device=gt_pts1.device, dtype=gt_pts1.dtype).reshape(-1)
                use_sfm = (
                    mask
                    & (iter_idx > 0)
                    & torch.isfinite(sfm_scale)
                    & (sfm_scale > self.eps)
                )
            use_pred = mask & (~use_sfm)

            if use_pred.any():
                pr_pts1[use_pred], pr_pts2[use_pred], pred_norm_factor_mask = normalize_pointcloud(
                    pr_pts1[use_pred], pr_pts2[use_pred], self.norm_mode, valid1[use_pred], valid2[use_pred], ret_factor=True
                )
                pred_norm_factor[use_pred] = pred_norm_factor_mask

            if use_sfm.any():
                sfm_scale_map = sfm_scale[:, None, None, None]
                pr_pts1[use_sfm] = pr_pts1[use_sfm] / sfm_scale_map[use_sfm]
                pr_pts2[use_sfm] = pr_pts2[use_sfm] / sfm_scale_map[use_sfm]
                pred_norm_factor[use_sfm] = sfm_scale_map[use_sfm]
                monitoring["sfm_scale_anchor_count"] = float(use_sfm.sum().item())

        if self.norm_mode and not self.gt_scale:
            gt_pts1, gt_pts2, gt_norm_factor = normalize_pointcloud(
                gt_pts1, gt_pts2, self.norm_mode, valid1, valid2, ret_factor=True
            )
            pr_pts1[~mask] = pr_pts1[~mask] / gt_norm_factor[~mask]
            pr_pts2[~mask] = pr_pts2[~mask] / gt_norm_factor[~mask]
            pred_norm_factor[~mask] = gt_norm_factor[~mask]

        sky1 = gt1['sky_mask'] & (~valid1)
        sky2 = gt2['sky_mask'] & (~valid2)
        if return_norm_factor:
            return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, sky1, sky2, monitoring, gt_norm_factor, pred_norm_factor
        return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, sky1, sky2, monitoring


class Regr3D_NormGTOnly(Regr3D_dust3r):
    """
    Luigi-style: always normalize GT (in cam1 coords), never normalize predictions.
    This forces the network to regress points directly in the normalized space. ;)
    """

    def __init__(self, criterion, norm_mode="avg_dis", sky_loss_value=2, loss_in_log=False):
        self.loss_in_log = loss_in_log
        self.norm_mode = norm_mode
        super().__init__(criterion, norm_mode, gt_scale=False)  # keep gt_scale=False; we handle normalization ourselves
        self.sky_loss_value = sky_loss_value

    def get_all_pts3d(self, gt1, gt2, pred1, pred2, dist_clip=None, return_norm_factor=False):
        # everything expressed in camera1 coordinates (same as MASt3R Regr3D)
        in_camera1 = inv(gt1["camera_pose"])
        gt_pts1 = geotrf(in_camera1, gt1["pts3d"])  # (B,H,W,3)
        gt_pts2 = geotrf(in_camera1, gt2["pts3d"])  # (B,H,W,3)

        valid1 = gt1["valid_mask"].clone()
        valid2 = gt2["valid_mask"].clone()

        if dist_clip is not None:
            dis1 = gt_pts1.norm(dim=-1)
            dis2 = gt_pts2.norm(dim=-1)
            valid1 = valid1 & (dis1 <= dist_clip)
            valid2 = valid2 & (dis2 <= dist_clip)

        if self.loss_in_log == "before":
            gt_pts1 = apply_log_to_norm(gt_pts1)
            gt_pts2 = apply_log_to_norm(gt_pts2)

        # Predictions in the model’s native space (do NOT normalize them here)
        pred_norm_factor = gt_pts1.new_ones((gt_pts1.shape[0], 1, 1, 1))
        pr_pts1 = get_pred_pts3d(gt1, pred1, use_pose=False).clone()
        pr_pts2 = get_pred_pts3d(gt2, pred2, use_pose=True).clone()

        # Always normalize GT only (and return factor for logging/viz)
        gt_norm_factor = gt_pts1.new_ones((gt_pts1.shape[0], 1, 1, 1))
        if self.norm_mode:
            gt_pts1, gt_pts2, gt_norm_factor = normalize_pointcloud(
                gt_pts1, gt_pts2, self.norm_mode, valid1, valid2, ret_factor=True
            )

        sky1 = gt1["sky_mask"] & (~valid1)
        sky2 = gt2["sky_mask"] & (~valid2)

        if "sfm_points_norm_factor" in gt1:
            sfm_points_norm_factor = gt1["sfm_points_norm_factor"]
            non_zero = sfm_points_norm_factor != 0
            assert torch.allclose(sfm_points_norm_factor[non_zero], gt_norm_factor.squeeze([1, 2, 3])[non_zero],
                                  atol=0.1), "Inconsistent normalization factor between GT and SfM points"

        if return_norm_factor:
            return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, sky1, sky2, {}, gt_norm_factor, pred_norm_factor
        return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, sky1, sky2, {}

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        gt_pts1, gt_pts2, pr_pts1, pr_pts2, mask1, mask2, sky1, sky2, monitoring = \
            self.get_all_pts3d(gt1, gt2, pred1, pred2, **kw)

        if self.sky_loss_value > 0:
            assert self.criterion.reduction == "none"
            mask1 = mask1 | sky1
            mask2 = mask2 | sky2

        pr1 = pr_pts1[mask1]
        gt1m = gt_pts1[mask1]
        if self.loss_in_log and self.loss_in_log != "before":
            pr1 = apply_log_to_norm(pr1)
            gt1m = apply_log_to_norm(gt1m)
        l1 = self.criterion(pr1, gt1m)

        pr2 = pr_pts2[mask2]
        gt2m = gt_pts2[mask2]
        if self.loss_in_log and self.loss_in_log != "before":
            pr2 = apply_log_to_norm(pr2)
            gt2m = apply_log_to_norm(gt2m)
        l2 = self.criterion(pr2, gt2m)

        if self.sky_loss_value > 0:
            assert self.criterion.reduction == "none"
            l1 = torch.where(sky1[mask1], self.sky_loss_value, l1)
            l2 = torch.where(sky2[mask2], self.sky_loss_value, l2)

        details = {type(self).__name__ + "_pts3d_1": float(l1.mean()),
                   type(self).__name__ + "_pts3d_2": float(l2.mean())}
        return Sum((l1, mask1), (l2, mask2)), (details | monitoring)


class Regr3D_ShiftInv(Regr3D):
    """ Same than Regr3D but invariant to depth shift.
    """

    def get_all_pts3d(self, gt1, gt2, pred1, pred2):
        # compute unnormalized points
        gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, sky1, sky2, monitoring = \
            super().get_all_pts3d(gt1, gt2, pred1, pred2)

        # compute median depth
        gt_z1, gt_z2 = gt_pts1[..., 2], gt_pts2[..., 2]
        pred_z1, pred_z2 = pred_pts1[..., 2], pred_pts2[..., 2]
        gt_shift_z = get_joint_pointcloud_depth(gt_z1, gt_z2, mask1, mask2)[:, None, None]
        pred_shift_z = get_joint_pointcloud_depth(pred_z1, pred_z2, mask1, mask2)[:, None, None]

        # subtract the median depth
        gt_z1 -= gt_shift_z
        gt_z2 -= gt_shift_z
        pred_z1 -= pred_shift_z
        pred_z2 -= pred_shift_z

        # monitoring = dict(monitoring, gt_shift_z=gt_shift_z.mean().detach(), pred_shift_z=pred_shift_z.mean().detach())
        return gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, sky1, sky2, monitoring


class Regr3D_ScaleInv(Regr3D):
    """ Same than Regr3D but invariant to depth scale.
        if gt_scale == True: enforce the prediction to take the same scale than GT
    """

    def get_all_pts3d(self, gt1, gt2, pred1, pred2):
        # compute depth-normalized points
        gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, sky1, sky2, monitoring = \
            super().get_all_pts3d(gt1, gt2, pred1, pred2)

        # measure scene scale
        _, gt_scale = get_joint_pointcloud_center_scale(gt_pts1, gt_pts2, mask1, mask2)
        _, pred_scale = get_joint_pointcloud_center_scale(pred_pts1, pred_pts2, mask1, mask2)

        # prevent predictions to be in a ridiculous range
        pred_scale = pred_scale.clip(min=1e-3, max=1e3)

        # subtract the median depth
        if self.gt_scale:
            pred_pts1 *= gt_scale / pred_scale
            pred_pts2 *= gt_scale / pred_scale
            # monitoring = dict(monitoring, pred_scale=(pred_scale/gt_scale).mean())
        else:
            gt_pts1 /= gt_scale
            gt_pts2 /= gt_scale
            pred_pts1 /= pred_scale
            pred_pts2 /= pred_scale
            # monitoring = dict(monitoring, gt_scale=gt_scale.mean(), pred_scale=pred_scale.mean().detach())

        return gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, sky1, sky2, monitoring


class Regr3D_ScaleShiftInv(Regr3D_ScaleInv, Regr3D_ShiftInv):
    # calls Regr3D_ShiftInv first, then Regr3D_ScaleInv
    pass


def get_similarities(desc1, desc2, euc=False):
    if euc:  # euclidean distance in same range than similarities
        dists = (desc1[:, :, None] - desc2[:, None]).norm(dim=-1)
        sim = 1 / (1 + dists)
    else:
        # Compute similarities
        sim = desc1 @ desc2.transpose(-2, -1)
    return sim


class MatchingCriterion(BaseCriterion):
    def __init__(self, reduction='mean', fp=torch.float32):
        super().__init__(reduction)
        self.fp = fp

    def forward(self, a, b, valid_matches=None, euc=False):
        assert a.ndim >= 2 and 1 <= a.shape[-1], f'Bad shape = {a.shape}'
        dist = self.loss(a.to(self.fp), b.to(self.fp), valid_matches, euc=euc)
        # one dimension less or reduction to single value
        assert (valid_matches is None and dist.ndim == a.ndim -
                1) or self.reduction in ['mean', 'sum', '1-mean', 'none']
        if self.reduction == 'none':
            return dist
        if self.reduction == 'sum':
            return dist.sum()
        if self.reduction == 'mean':
            return dist.mean() if dist.numel() > 0 else dist.new_zeros(())
        if self.reduction == '1-mean':
            return 1. - dist.mean() if dist.numel() > 0 else dist.new_ones(())
        raise ValueError(f'bad {self.reduction=} mode')

    def loss(self, a, b, valid_matches=None):
        raise NotImplementedError


class InfoNCE(MatchingCriterion):
    def __init__(self, temperature=0.07, eps=1e-8, mode='all', **kwargs):
        super().__init__(**kwargs)
        self.temperature = temperature
        self.eps = eps
        assert mode in ['all', 'proper', 'dual']
        self.mode = mode

    def loss(self, desc1, desc2, valid_matches=None, euc=False):
        # valid positives are along diagonals
        B, N, D = desc1.shape
        B2, N2, D2 = desc2.shape
        assert B == B2 and D == D2

        if valid_matches is None:
            valid_matches = torch.ones([B, N], dtype=bool)
        assert valid_matches.shape == torch.Size([B, N])
        if valid_matches.sum() == 0:
            from builtins import print_original
            print_original(f"WARNING:::no valid matches found")

        # Tempered similarities
        sim = get_similarities(desc1, desc2, euc) / self.temperature
        sim[sim.isnan()] = -torch.inf  # ignore nans
        # Softmax of positives with temperature
        sim = sim.exp_()  # save peak memory
        positives = sim.diagonal(dim1=-2, dim2=-1)

        # Loss
        if self.mode == 'all':  # Previous InfoNCE
            loss = -torch.log((positives / sim.sum(dim=-1).sum(dim=-1, keepdim=True)).clip(self.eps))
        elif self.mode == 'proper':  # Proper InfoNCE
            loss = -(torch.log((positives / sim.sum(dim=-2)).clip(self.eps)) +
                     torch.log((positives / sim.sum(dim=-1)).clip(self.eps)))
        elif self.mode == 'dual':  # Dual Softmax
            loss = -(torch.log((positives ** 2 / sim.sum(dim=-1) / sim.sum(dim=-2)).clip(self.eps)))
        else:
            raise ValueError("This should not happen...")
        return loss[valid_matches]


class APLoss(MatchingCriterion):
    """ AP loss
    """

    def __init__(self, nq='torch', min=0, max=1, euc=False, **kw):
        super().__init__(**kw)
        # Exact/True AP loss (not differentiable)
        if nq == 0:
            nq = 'sklearn'  # special case
        try:
            self.compute_AP = eval('self.compute_true_AP_' + nq)
        except:
            raise ValueError("Unknown mode %s for AP loss" % nq)

    @staticmethod
    def compute_true_AP_sklearn(scores, labels):
        def compute_AP(label, score):
            return average_precision_score(label, score)

        aps = scores.new_zeros((scores.shape[0], scores.shape[1]))
        label_np = labels.cpu().numpy().astype(bool)
        scores_np = scores.cpu().numpy()
        for bi in range(scores_np.shape[0]):
            for i in range(scores_np.shape[1]):
                labels = label_np[bi, i, :]
                if labels.sum() < 1:
                    continue
                aps[bi, i] = compute_AP(labels, scores_np[bi, i, :])
        return aps

    @staticmethod
    def compute_true_AP_torch(scores, labels):
        assert scores.shape == labels.shape
        B, N, M = labels.shape
        dev = labels.device
        with torch.no_grad():
            # sort scores
            _, order = scores.sort(dim=-1, descending=True)
            # sort labels accordingly
            labels = labels[torch.arange(B, device=dev)[:, None, None].expand(order.shape),
            torch.arange(N, device=dev)[None, :, None].expand(order.shape),
            order]
            # compute number of positives per query
            npos = labels.sum(dim=-1)
            assert torch.all(torch.isclose(npos, npos[0, 0])
                             ), "only implemented for constant number of positives per query"
            npos = int(npos[0, 0])
            # compute precision at each recall point
            posrank = labels.nonzero()[:, -1].view(B, N, npos)
            recall = torch.arange(1, 1 + npos, dtype=torch.float32, device=dev)[None, None, :].expand(B, N, npos)
            precision = recall / (1 + posrank).float()
            # average precision values at all recall points
            aps = precision.mean(dim=-1)

        return aps

    def loss(self, desc1, desc2, valid_matches=None, euc=False):  # if matches is None, positives are the diagonal
        B, N1, D = desc1.shape
        B2, N2, D2 = desc2.shape
        assert B == B2 and D == D2

        scores = get_similarities(desc1, desc2, euc)

        labels = torch.zeros([B, N1, N2], dtype=scores.dtype, device=scores.device)

        # allow all diagonal positives and only mask afterwards
        labels.diagonal(dim1=-2, dim2=-1)[...] = 1.
        apscore = self.compute_AP(scores, labels)
        if valid_matches is not None:
            apscore = apscore[valid_matches]
        return apscore


class MatchingLoss(Criterion, MultiLoss):
    """
    Matching loss per image
    only compare pixels inside an image but not in the whole batch as what would be done usually
    """

    def __init__(self, criterion, withconf=False, use_pts3d=False, negatives_padding=0, blocksize=4096):
        super().__init__(criterion)
        self.negatives_padding = negatives_padding
        self.use_pts3d = use_pts3d
        self.blocksize = blocksize
        self.withconf = withconf

    def add_negatives(self, outdesc2, desc2, batchid, x2, y2):
        if self.negatives_padding:
            B, H, W, D = desc2.shape
            negatives = torch.ones([B, H, W], device=desc2.device, dtype=bool)
            negatives[batchid, y2, x2] = False
            sel = negatives & (negatives.view([B, -1]).cumsum(dim=-1).view(B, H, W)
                               <= self.negatives_padding)  # take the N-first negatives
            outdesc2 = torch.cat([outdesc2, desc2[sel].view([B, -1, D])], dim=1)
        return outdesc2

    def get_confs(self, pred1, pred2, sel1, sel2):
        if self.withconf:
            if self.use_pts3d:
                outconfs1 = pred1['conf'][sel1]
                outconfs2 = pred2['conf'][sel2]
            else:
                outconfs1 = pred1['desc_conf'][sel1]
                outconfs2 = pred2['desc_conf'][sel2]
        else:
            outconfs1 = outconfs2 = None
        return outconfs1, outconfs2

    def get_descs(self, pred1, pred2):
        if self.use_pts3d:
            desc1, desc2 = pred1['pts3d'], pred2['pts3d_in_other_view']
        else:
            desc1, desc2 = pred1['desc'], pred2['desc']
        return desc1, desc2

    def get_matching_descs(self, gt1, gt2, pred1, pred2, **kw):
        outdesc1 = outdesc2 = outconfs1 = outconfs2 = None
        # Recover descs, GT corres and valid mask
        desc1, desc2 = self.get_descs(pred1, pred2)

        (x1, y1), (x2, y2) = gt1['corres'].unbind(-1), gt2['corres'].unbind(-1)
        valid_matches = gt1['valid_corres']

        # Select descs that have GT matches
        B, N = x1.shape
        batchid = torch.arange(B)[:, None].repeat(1, N)  # B, N
        outdesc1, outdesc2 = desc1[batchid, y1, x1], desc2[batchid, y2, x2]  # B, N, D

        # Padd with unused negatives
        outdesc2 = self.add_negatives(outdesc2, desc2, batchid, x2, y2)

        # Gather confs if needed
        sel1 = batchid, y1, x1
        sel2 = batchid, y2, x2
        outconfs1, outconfs2 = self.get_confs(pred1, pred2, sel1, sel2)

        return outdesc1, outdesc2, outconfs1, outconfs2, valid_matches, {'use_euclidean_dist': self.use_pts3d}

    def blockwise_criterion(self, descs1, descs2, confs1, confs2, valid_matches, euc, rng=np.random, shuffle=True):
        loss = None
        details = {}
        B, N, D = descs1.shape

        if N <= self.blocksize:  # Blocks are larger than provided descs, compute regular loss
            loss = self.criterion(descs1, descs2, valid_matches, euc=euc)
        else:  # Compute criterion on the blockdiagonal only, after shuffling
            # Shuffle if necessary
            matches_perm = slice(None)
            if shuffle:
                matches_perm = np.stack([rng.choice(range(N), size=N, replace=False) for _ in range(B)])
                batchid = torch.tile(torch.arange(B), (N, 1)).T
                matches_perm = batchid, matches_perm

            descs1 = descs1[matches_perm]
            descs2 = descs2[matches_perm]
            valid_matches = valid_matches[matches_perm]

            assert N % self.blocksize == 0, "Error, can't chunk block-diagonal, please check blocksize"
            n_chunks = N // self.blocksize
            descs1 = descs1.reshape([B * n_chunks, self.blocksize, D])  # [B*(N//blocksize), blocksize, D]
            descs2 = descs2.reshape([B * n_chunks, self.blocksize, D])  # [B*(N//blocksize), blocksize, D]
            valid_matches = valid_matches.view([B * n_chunks, self.blocksize])
            loss = self.criterion(descs1, descs2, valid_matches, euc=euc)
            if self.withconf:
                confs1, confs2 = map(lambda x: x[matches_perm], (confs1, confs2))  # apply perm to confidences if needed

        if self.withconf:
            # split confidences between positives/negatives for loss computation
            details['conf_pos'] = map(lambda x: x[valid_matches.view(B, -1)], (confs1, confs2))
            details['conf_neg'] = map(lambda x: x[~valid_matches.view(B, -1)], (confs1, confs2))
            details['Conf1_std'] = confs1.std()
            details['Conf2_std'] = confs2.std()

        return loss, details

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        # Gather preds and GT
        descs1, descs2, confs1, confs2, valid_matches, monitoring = self.get_matching_descs(
            gt1, gt2, pred1, pred2, **kw)

        # loss on matches
        loss, details = self.blockwise_criterion(descs1, descs2, confs1, confs2,
                                                 valid_matches, euc=monitoring.pop('use_euclidean_dist', False))

        if loss.numel() == 0:
            # Keep autograd/DDP graph consistent across ranks even when this batch has no valid matches.
            loss = loss.sum() * 0.0
            matching_loss_value = 0.0
        else:
            if not torch.isfinite(loss).all():
                num_bad = int((~torch.isfinite(loss)).sum().item())
                raise AssertionError(
                    f"{type(self).__name__}: non-finite loss values ({num_bad}/{loss.numel()})"
                )
            matching_loss_value = float(loss.mean())
        details[type(self).__name__] = matching_loss_value
        return loss, (details | monitoring)


class ConfMatchingLoss(ConfLoss):
    """ Weight matching by learned confidence. Same as ConfLoss but for a matching criterion
        Assuming the input matching_loss is a match-level loss.
    """

    def __init__(self, pixel_loss, alpha=1., confmode='prod', neg_conf_loss_quantile=False):
        super().__init__(pixel_loss, alpha)
        self.pixel_loss.withconf = True
        self.confmode = confmode
        self.neg_conf_loss_quantile = neg_conf_loss_quantile

    def aggregate_confs(self, confs1, confs2):  # get the confidences resulting from the two view predictions
        if self.confmode == 'prod':
            confs = confs1 * confs2 if confs1 is not None and confs2 is not None else 1.
        elif self.confmode == 'mean':
            confs = .5 * (confs1 + confs2) if confs1 is not None and confs2 is not None else 1.
        else:
            raise ValueError(f"Unknown conf mode {self.confmode}")
        return confs

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        # compute per-pixel loss
        loss, details = self.pixel_loss(gt1, gt2, pred1, pred2, **kw)
        # Recover confidences for positive and negative samples
        conf1_pos, conf2_pos = details.pop('conf_pos')
        conf1_neg, conf2_neg = details.pop('conf_neg')
        conf_pos = self.aggregate_confs(conf1_pos, conf2_pos)

        # weight Matching loss by confidence on positives
        conf_pos, log_conf_pos = self.get_conf_log(conf_pos)
        conf_loss = loss * conf_pos - self.alpha * log_conf_pos
        # Keep tensor path when there are no valid matches, otherwise some ranks can skip this branch.
        conf_loss = conf_loss.mean() if conf_loss.numel() > 0 else (loss.sum() * 0.0)
        # Add negative confs loss to give some supervision signal to confidences for pixels that are not matched in GT
        if self.neg_conf_loss_quantile:
            conf_neg = torch.cat([conf1_neg, conf2_neg])
            conf_neg, log_conf_neg = self.get_conf_log(conf_neg)

            # recover quantile that will be used for negatives loss value assignment
            neg_loss_value = torch.quantile(loss, self.neg_conf_loss_quantile).detach()
            neg_loss = neg_loss_value * conf_neg - self.alpha * log_conf_neg

            neg_loss = neg_loss.mean() if neg_loss.numel() > 0 else 0
            conf_loss = conf_loss + neg_loss

        return conf_loss, dict(matching_conf_loss=float(conf_loss), **details)
