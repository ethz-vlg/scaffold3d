"""Scaffold caches / GT geometry -> Pi3X conditioning tensors.

Pi3X multimodal conditioning is, per view: a sparse depth map (0 = no prior),
intrinsics, a c2w pose, and boolean `mask_add_{depth,ray,pose}` flags. Two
scaffold sources are supported, mixed per sample with `gt_prob` (H17-style):

    ggptsfm - a GGPT ffgt payload (`sfm_dlt_outputs.bin`: dense DLT pointmaps
              + DLT cameras at the Pi3X grid). Depth/poses live in the
              payload's own normalized frame/scale; that is fine because Pi3X
              normalizes conditioning internally, but they must stay mutually
              consistent, so scaffold depth is taken in the payload camera
              frame. Payloads failing the H17 strict camera-quality filters
              are dropped (never condition on SfM failures).
    gt      - SfM-like scaffold synthesized from GT: pixels whose surface
              point is visible in >=2 views (matching the droid-overfit
              condition), GT depth values, GT poses.

On top of the source, upstream-Pi3X prior dropout decides per view which
conditions are injected (one forward pass per step; the unconditioned regime
is covered in expectation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ggpt_evaluation.utils.gt_overlap import compute_gt_overlap_counts

from scripts.pi3x.geometry import pi3x_intrinsics_to_repo_pixel_centers

# Upstream pi3x_dirty_training encode() prior-dropout probabilities.
UPSTREAM_P_DEPTH = 0.3
UPSTREAM_P_RAY = 0.5
UPSTREAM_P_POSE = 0.2

# DELIBERATE DEVIATION: upstream's conditioning scale augmentation is NOT
# ported. It perturbs the normalized depth INSIDE encode() (normalized_depth
# /= s, dep_median *= s); from outside the model any raw-depth scaling is
# cancelled by encode()'s mean normalization while still corrupting the pose
# branch (poses share dep_median), i.e. an external "aug" only injects a
# depth-vs-pose inconsistency (codex review finding). Scale robustness is
# left to prior dropout + the payloads' natural per-sample gauges.


@dataclass
class Conditioning:
    """Per-sample (unbatched) Pi3X conditioning tensors.

    depths: (V, H, W) sparse prior depth, 0 where absent.
    intrinsics: (V, 3, 3) Pi3X half-pixel-frame intrinsics.
    poses: (V, 4, 4) c2w in the scaffold frame.
    mask_*: (V,) bool per-view injection flags.
    support: (V, H, W) bool, pixels carrying prior depth (diagnostics/loss mask).
    source: 'ggptsfm' | 'gt' | 'none'.
    c2w_scaffold: raw scaffold poses kept for visualization.
    """

    depths: torch.Tensor
    intrinsics: torch.Tensor
    poses: torch.Tensor
    mask_depth: torch.Tensor
    mask_ray: torch.Tensor
    mask_pose: torch.Tensor
    support: torch.Tensor
    source: str
    c2w_scaffold: torch.Tensor


# H17/Scaffold3D strict scaffold filters (H17_01: FILTER_FOV=3, FILTER_ROT=5,
# FILTER_TRANS=5, action drop_cache): a scaffold whose DLT cameras disagree
# with GT beyond these thresholds is a reconstruction failure; training must
# not be conditioned on it (the sample falls back to unconditioned).
FILTER_MAX_FOV_ERROR_DEG = 3.0
FILTER_MAX_POSE_ROT_ERROR_DEG = 5.0
FILTER_MAX_POSE_TRANS_ERROR_DEG = 5.0

# Inner error threshold for the sample-level residual gate: a scaffold point
# counts as bad if its scale-aligned relative depth error vs GT exceeds this.
SFM_RESID_GATE_REL_ERR = 0.10


def payload_passes_filters(
        blob: dict,
        gt_intrinsics_pi3x: torch.Tensor,
        gt_c2w: torch.Tensor,
        dst_hw: tuple[int, int],
        *,
        max_fov_error_deg: float = FILTER_MAX_FOV_ERROR_DEG,
        max_rot_error_deg: float = FILTER_MAX_POSE_ROT_ERROR_DEG,
        max_trans_error_deg: float = FILTER_MAX_POSE_TRANS_ERROR_DEG,
) -> bool:
    """H17-equivalent quality gate on payload DLT cameras vs GT.

    Uses the same shared metric implementation as Scaffold3D training
    (`dust3r.utils.camera_quality`). Pose errors are pairwise relative-pose
    rotation/translation-direction angles, so the payload's re-anchored gauge
    (arbitrary global sim3) does not affect them; fov error only uses focals,
    valid since payload maps are pixel-identical to the Pi3X grid.
    """
    from dust3r.utils.camera_quality import camera_pass_flags_from_tensors

    extr = blob["extrinsics"].float()
    num_views = extr.shape[0]
    pred_w2c = torch.eye(4).repeat(num_views, 1, 1)
    pred_w2c[:, :3] = extr
    h, w = dst_hw
    flags, _reason = camera_pass_flags_from_tensors(
        blob["intrinsics"].float(),
        pred_w2c,
        gt_intrinsics_pi3x,
        torch.linalg.inv(gt_c2w),
        heights=np.full(num_views, float(h), dtype=np.float32),
        widths=np.full(num_views, float(w), dtype=np.float32),
        max_fov_error_deg=max_fov_error_deg,
        max_pose_rot_error_deg=max_rot_error_deg,
        max_pose_trans_error_deg=max_trans_error_deg,
    )
    if flags is None:
        return False
    intr_ok, pose_ok = flags
    return bool(intr_ok and pose_ok)


def scaffold_from_ggpt_payload(
        blob: dict,
        dst_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Scaffold from a GGPT ffgt payload (`sfm_dlt_outputs.bin`).

    The payload carries dense DLT-triangulated pointmaps `points` (V,H,W,3)
    with `point_masks`, plus `extrinsics` (V,3,4 w2c), all in the payload's
    own normalized world gauge and ALREADY at the Pi3X 14-px grid (verified
    pixel-identical to our resized frames for every h15 aspect bucket).
    Conditioning depth = z of the payload point in the payload camera frame,
    so depth and pose conditioning share one consistent frame, per-sample
    gauge notwithstanding (Pi3X normalizes conditioning internally).
    """
    if not (blob.get("camera_success", False) and blob.get("points_success", False)):
        return None
    points = blob["points"].float()
    masks = blob["point_masks"].bool()
    extr = blob["extrinsics"].float()
    num_views, h, w = masks.shape
    if (h, w) != tuple(dst_hw):
        raise ValueError(f"payload maps {h}x{w} do not match the Pi3X frame {dst_hw}")

    # No per-view point cap: the depth encoder consumes a dense HxW tensor
    # regardless, evaluation conditions on the FULL DLT support
    # (ggpt_feedforward), and capping created a train/eval density mismatch
    # (codex review finding).
    sparse_depths = torch.zeros((num_views, h, w), dtype=torch.float32)
    support = masks.clone()
    c2w = []
    for v in range(num_views):
        R, t = extr[v, :3, :3], extr[v, :3, 3]
        camz = torch.einsum("ij,hwj->hwi", R, points[v])[..., 2] + t[2]
        support[v] &= camz > 0
        sparse_depths[v] = torch.where(support[v], camz, torch.zeros_like(camz))
        e44 = torch.eye(4)
        e44[:3] = extr[v]
        c2w.append(torch.linalg.inv(e44))
    if not bool(support.any()):
        return None
    return sparse_depths, support, torch.stack(c2w)


def scaffold_from_gt(
        gt_world: torch.Tensor,
        depths: torch.Tensor,
        intrinsics_pi3x: torch.Tensor,
        c2w: torch.Tensor,
        valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SfM-like GT scaffold: pixels whose point is visible in >=2 views.

    Uncapped, matching the payload scaffold density and the full-support
    conditioning used at evaluation."""
    counts = compute_gt_overlap_counts(
        gt_points_world=gt_world,
        gt_intrinsics=pi3x_intrinsics_to_repo_pixel_centers(intrinsics_pi3x),
        gt_extrinsics_w2c=torch.linalg.inv(c2w),
        valid_mask=valid,
        gt_depths=depths,
    )
    support = valid & (counts.to(valid.device) >= 2)
    sparse_depths = torch.where(support, depths, torch.zeros_like(depths))
    return sparse_depths, support, c2w.clone()


def build_conditioning(
        *,
        rng: np.random.Generator,
        gt_world: torch.Tensor,
        depths: torch.Tensor,
        intrinsics_pi3x: torch.Tensor,
        c2w: torch.Tensor,
        valid: torch.Tensor,
        gt_prob: float,
        payload_blob: dict | None = None,
        filter_payload: bool = True,
        sfm_resid_gate: float = 0.0,
        bad_sfm_fallback: str = "none",
        p_depth: float = UPSTREAM_P_DEPTH,
        p_ray: float = UPSTREAM_P_RAY,
        p_pose: float = UPSTREAM_P_POSE,
) -> Conditioning:
    """Pick the scaffold source (gt_prob), then sample prior-dropout masks.

    The SfM-side scaffold comes from a GGPT ffgt payload (`payload_blob`).
    Payloads failing the H17 strict quality filters are dropped (drop_cache
    semantics: we must not condition on SfM failures). If the scaffold is
    missing/dropped and GT was not drawn, depth and pose conditioning are
    dropped for the whole sample (ray conditioning stays); that mirrors
    training with allow_missing_scaffold.

    sfm_resid_gate (ablation, 0 disables): SAMPLE-level quality gate on the
    whole reconstruction — on top of the H17 camera filter, drop the scaffold
    if more than this fraction of its verifiable points has a scale-aligned
    relative depth error above SFM_RESID_GATE_REL_ERR. The reconstruction is
    judged as a whole (cameras via the H17 gate + geometry here); individual
    points are never cherry-picked against GT.
    bad_sfm_fallback: what a dropped/missing scaffold becomes — 'none'
    (unconditioned, H17 drop_cache parity, the default) or 'gt' (fall back to
    the GT-as-SfM scaffold so the sample stays conditioned).
    """
    num_views, dst_h, dst_w = depths.shape
    use_gt = float(rng.random()) < gt_prob
    scaffold = None
    source = "none"
    if use_gt:
        scaffold = scaffold_from_gt(gt_world, depths, intrinsics_pi3x, c2w, valid)
        source = "gt"
    elif payload_blob is not None:
        if not filter_payload or payload_passes_filters(
                payload_blob, intrinsics_pi3x, c2w, (dst_h, dst_w)):
            scaffold = scaffold_from_ggpt_payload(payload_blob, (dst_h, dst_w))
        if scaffold is not None and sfm_resid_gate > 0.0:
            sparse_depths, support, _poses_s = scaffold
            verifiable = support & valid
            if int(verifiable.sum()) >= 10:
                camz = sparse_depths[verifiable]
                gtz = depths[verifiable]
                scale = float((camz / gtz).median())
                bad_frac = float((((camz / max(scale, 1e-12) - gtz).abs()
                                   > SFM_RESID_GATE_REL_ERR * gtz)).float().mean())
                if bad_frac > sfm_resid_gate:
                    scaffold = None
        source = "ggptsfm" if scaffold is not None else "none"

    if scaffold is None and not use_gt and bad_sfm_fallback == "gt":
        scaffold = scaffold_from_gt(gt_world, depths, intrinsics_pi3x, c2w, valid)
        source = "gt"

    if scaffold is None:
        sparse_depths = torch.zeros_like(depths)
        support = torch.zeros_like(valid)
        poses = c2w.clone()
        mask_depth = torch.zeros((num_views,), dtype=torch.bool)
        mask_pose = torch.zeros((num_views,), dtype=torch.bool)
    else:
        sparse_depths, support, poses = scaffold
        mask_depth = torch.from_numpy(rng.random(num_views) <= p_depth)
        mask_pose = torch.from_numpy(rng.random(num_views) <= p_pose)
    mask_ray = torch.from_numpy(rng.random(num_views) <= p_ray)

    # Pose conditioning is injected relatively; a single conditioned view
    # carries no information, so upstream zeroes it out below two views.
    if int(mask_pose.sum()) == 1:
        mask_pose[:] = False

    return Conditioning(
        depths=sparse_depths,
        intrinsics=intrinsics_pi3x.clone(),
        poses=poses,
        mask_depth=mask_depth,
        mask_ray=mask_ray,
        mask_pose=mask_pose,
        support=support,
        source=source,
        c2w_scaffold=poses.clone(),
    )
