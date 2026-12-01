"""Rerun visualization utilities shared by the Pi3X trainer and scripts.

Everything (trainer probes, training-batch dumps, overfit/eyeball scripts)
logs through `log_sample_entities`, so there is exactly one viz pipeline.

Conventions (per Frano):
- One stable application/recording id (`RERUN_APP_ID`) — viewer blueprints
  are keyed to it and reset whenever it changes, so never introduce another.
- Canonical display frame per sample: view-0 camera frame (RDF), scaled by
  1/norm_factor, so every sample opens with the same orientation/scale.
- The pred display is the model's OWN reconstruction (pred local points
  composed with PRED cameras), sim3-aligned to GT as a whole.
- Screen-space point radii (negative = UI points), nothing filtered.
- Error lines: green pred->GT points, cyan scaffold->GT points, red pred->GT
  camera centers, blue scaffold->GT camera centers.
"""

from __future__ import annotations

import cv2
import numpy as np
import rerun as rr
import torch

from scripts.pi3x.geometry import homogenize, umeyama_sim3

RERUN_APP_ID = "train_pi3x"

# Error colormap saturation, RELATIVE to the sample's norm_factor (Pi3 scene
# scale): matches GGPT's train viz (train_rerun.py OUTPUT_L2_MAX = 0.10,
# applied there in the already-normalized gauge) instead of a fixed
# meter threshold that under/over-saturates across dataset scales.
ERROR_REL_MAX = 0.10

# Subtrees written by log_sample_entities; timeline-multiplexed writers clear
# these between ticks so samples with fewer views don't show stale entities.
SAMPLE_ENTITY_SUBTREES = (
    "gt",
    "pred",
    "scaffold",
)


class ScaffoldViz:
    """GGPT-SfM scaffold tensors kept for the RRD (SfM frame).

    pts_world_sfm/rows/cols are per view and correspond elementwise: scaffold
    point i of view v projects to pixel (rows[i], cols[i]) in the Pi3X frame,
    giving dense scaffold<->GT 3D correspondences for visualization alignment.
    """

    def __init__(self, pts_world_sfm: list[torch.Tensor], rows: list[torch.Tensor],
                 cols: list[torch.Tensor], c2w_sfm: torch.Tensor):
        self.pts_world_sfm = pts_world_sfm
        self.rows = rows
        self.cols = cols
        self.c2w_sfm = c2w_sfm


def metric_points_and_poses(pred: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Pi3X inference-style metric points/poses for diagnostics only."""
    metric = pred["metric"].view(-1, 1, 1, 1, 1)
    # Pi3X first maps raw local points through raw camera poses, then applies the
    # scalar metric scale to the resulting world coordinates. Scaling local points
    # and camera translations first would scale the rotated local term twice.
    points = torch.einsum("bnij,bnhwj->bnhwi", pred["camera_poses"], homogenize(pred["local_points"]))[..., :3]
    points = points * metric
    camera_poses = pred["camera_poses"].clone()
    camera_poses[..., :3, 3] *= pred["metric"].view(-1, 1, 1)
    return points, camera_poses


def log_rerun_camera(camera_path: str, image: np.ndarray, intrinsics: np.ndarray, c2w: np.ndarray,
                     image_plane_distance: float = 0.2) -> None:
    """Log a camera with the standard Rerun transform/pinhole/image hierarchy."""
    height, width = image.shape[:2]
    rr.log(
        camera_path,
        rr.Transform3D(translation=c2w[:3, 3], mat3x3=c2w[:3, :3]),
    )
    rr.log(
        camera_path,
        rr.Pinhole(
            image_from_camera=intrinsics,
            width=width,
            height=height,
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=image_plane_distance,
        ),
    )
    rr.log(f"{camera_path}/image", rr.Image(image))


def error_colors(error: np.ndarray, max_error: float = 0.05) -> np.ndarray:
    """Map point errors to an RGB colormap for Rerun point clouds."""
    colors = np.full((error.shape[0], 3), 160, dtype=np.uint8)
    finite = np.isfinite(error)
    if finite.any():
        values = np.round(np.clip(error[finite], 0.0, max_error) / max_error * 255).astype(np.uint8)
        colors[finite] = cv2.applyColorMap(values[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]
    return colors


def log_sample_entities(
        root: str,
        sample,
        pred: dict[str, torch.Tensor],
        conditions,
        scaffold: ScaffoldViz | None,
        parts: dict[str, object],
) -> None:
    """Log one sample's GT/pred/scaffold entities under `root` in the current
    rerun recording (callers handle rr.init/save and timeline positioning).

    `sample` needs images/valid/intrinsics/gt_world/c2w tensors and
    `conditions` needs depth_support (duck-typed; the Sample/Conditions
    dataclasses of the overfit scripts qualify)."""

    images = sample.images.detach().cpu()
    valid = sample.valid.detach().cpu().numpy()
    intrinsics = sample.intrinsics.detach().cpu().numpy()
    gt_world = sample.gt_world.detach().cpu().numpy()
    c2w = sample.c2w.detach().cpu().numpy()

    gt_norm = parts["gt"]["norm_factor"][0]

    # The pred display is the model's OWN reconstruction: predicted local
    # pointmaps composed with the PREDICTED cameras (metric pair, one
    # consistent frame) — never GT extrinsics, so pose errors are visible as
    # misaligned view clouds. The whole reconstruction (points AND cameras)
    # is placed next to GT by ONE sim3 estimated from the dense pixel
    # correspondences (same recipe as the scaffold: 20k subsample + trimmed
    # refit), i.e. alignment cannot hide relative-pose errors.
    metric_pts, metric_c2w = metric_points_and_poses(pred)
    pred_world = metric_pts[0].detach().cpu().numpy()
    pred_c2w = metric_c2w[0].detach().cpu().numpy()
    src = pred_world[valid]
    dst = gt_world[valid]
    if len(src) > 20000:
        pick = np.random.default_rng(0).choice(len(src), 20000, replace=False)
        src, dst = src[pick], dst[pick]
    if len(src) >= 100:
        s_p, R_p, t_p = umeyama_sim3(src, dst)
        resid_p = np.linalg.norm((s_p * (R_p @ src.T)).T + t_p - dst, axis=1)
        keep_p = resid_p <= np.quantile(resid_p, 0.9)
        if keep_p.sum() >= 100:
            s_p, R_p, t_p = umeyama_sim3(src[keep_p], dst[keep_p])
    else:
        # Degenerate GT coverage: rigid view-0 anchor, unit scale.
        anchor44 = c2w[0] @ np.linalg.inv(pred_c2w[0])
        s_p, R_p, t_p = 1.0, anchor44[:3, :3], anchor44[:3, 3]
    pred_world = (s_p * np.einsum("ij,vhwj->vhwi", R_p, pred_world)) + t_p
    pred_c2w_aligned = pred_c2w.copy()
    pred_c2w_aligned[:, :3, :3] = np.einsum("ij,vjk->vik", R_p, pred_c2w[:, :3, :3])
    pred_c2w_aligned[:, :3, 3] = (s_p * (R_p @ pred_c2w[:, :3, 3].T)).T + t_p
    gt_centers = c2w[:, :3, 3]
    pred_centers = pred_c2w_aligned[:, :3, 3]

    # Canonical display frame: every sample is shown in view-0's camera frame
    # (OpenCV RDF: x right, y down, z forward), scaled by 1/norm_factor
    # (Pi3's scene normalization) — so each sample opens in the viewer with
    # the same orientation and ~unit scale instead of its dataset's arbitrary
    # world gauge. Residuals/colors stay computed on RAW geometry (meters);
    # only the logged positions are transformed.
    _viz_T = np.linalg.inv(c2w[0])
    _viz_s = 1.0 / max(float(gt_norm), 1e-9)

    def viz_pts(pts: np.ndarray) -> np.ndarray:
        return _viz_s * (np.einsum("ij,...j->...i", _viz_T[:3, :3], pts) + _viz_T[:3, 3])

    def viz_pose(c2w_v: np.ndarray) -> np.ndarray:
        out = _viz_T @ c2w_v
        out = out.copy()
        out[:3, 3] *= _viz_s
        return out

    rr.log(root, rr.ViewCoordinates.RDF, static=True)
    rr.log(
        f"{root}/gt/cameras/centers",
        rr.Points3D(viz_pts(gt_centers), colors=np.array([[255, 255, 255]], dtype=np.uint8), radii=-6.0),
    )
    rr.log(
        f"{root}/pred/cameras/centers",
        rr.Points3D(viz_pts(pred_centers), colors=np.array([[255, 180, 40]], dtype=np.uint8), radii=-5.0),
    )
    rr.log(
        f"{root}/pred/cameras/to_gt_center_lines",
        rr.LineStrips3D(
            np.stack([viz_pts(pred_centers), viz_pts(gt_centers)], axis=1),
            colors=np.array([[255, 30, 30]], dtype=np.uint8),
            radii=-0.75,
        ),
    )

    if scaffold is not None:
        # sim3 (viz only) estimated from dense scaffold<->GT point
        # correspondences: every scaffold point lands on a known pixel whose GT
        # 3D point we have. Umeyama on camera CENTERS alone is underdetermined
        # for 2 views (free rotation about the baseline) and noise-dominated
        # for a handful — that produced visibly misrotated scaffolds.
        src_list, dst_list = [], []
        for view_idx, pts in enumerate(scaffold.pts_world_sfm):
            rows = scaffold.rows[view_idx].numpy()
            cols = scaffold.cols[view_idx].numpy()
            sel = valid[view_idx][rows, cols]
            src_list.append(pts.numpy()[sel])
            dst_list.append(gt_world[view_idx][rows[sel], cols[sel]])
        src = np.concatenate(src_list)
        dst = np.concatenate(dst_list)
        if len(src) > 20000:
            pick = np.random.default_rng(0).choice(len(src), 20000, replace=False)
            src, dst = src[pick], dst[pick]
        s, R, t = umeyama_sim3(src, dst)
        # one trimmed refit: drop the worst 10% (SfM outliers) and re-estimate
        resid = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        keep = resid <= np.quantile(resid, 0.9)
        if keep.sum() >= 100:
            s, R, t = umeyama_sim3(src[keep], dst[keep])

        c2w_sfm = scaffold.c2w_sfm.numpy()
        scaffold_c2w_aligned = c2w_sfm.copy()
        scaffold_c2w_aligned[:, :3, :3] = np.einsum("ij,vjk->vik", R, c2w_sfm[:, :3, :3])
        scaffold_c2w_aligned[:, :3, 3] = (s * (R @ c2w_sfm[:, :3, 3].T)).T + t
        scaffold_centers = scaffold_c2w_aligned[:, :3, 3]
        rr.log(
            f"{root}/scaffold/cameras/centers",
            rr.Points3D(viz_pts(scaffold_centers), colors=np.array([[80, 200, 255]], dtype=np.uint8), radii=-5.0),
        )
        rr.log(
            f"{root}/scaffold/cameras/to_gt_center_lines",
            rr.LineStrips3D(
                np.stack([viz_pts(scaffold_centers), viz_pts(gt_centers)], axis=1),
                colors=np.array([[60, 90, 255]], dtype=np.uint8),
                radii=-0.75,
            ),
        )
        for view_idx, pts in enumerate(scaffold.pts_world_sfm):
            image = np.clip(images[view_idx].permute(1, 2, 0).numpy() * 255, 0, 255).astype(np.uint8)
            log_rerun_camera(
                f"{root}/scaffold/cameras/view_{view_idx:02d}", image,
                intrinsics[view_idx], viz_pose(scaffold_c2w_aligned[view_idx]),
            )
            pts_aligned = (s * (R @ pts.numpy().T)).T + t
            # Color scaffold points by distance to the GT point at their pixel
            # (JET like pred error; gray = pixel has no valid GT). Nothing is
            # filtered: bad DLT scaffolds (e.g. 2-view far scenes have meter-
            # scale triangulation error) ARE the conditioning the model sees,
            # and should be visibly bad rather than a uniform green blob.
            rows = scaffold.rows[view_idx].numpy()
            cols = scaffold.cols[view_idx].numpy()
            sel = valid[view_idx][rows, cols]
            res = np.full(len(pts_aligned), np.nan)
            res[sel] = np.linalg.norm(pts_aligned[sel] - gt_world[view_idx][rows[sel], cols[sel]], axis=1)
            rr.log(
                f"{root}/scaffold/points/view{view_idx}",
                rr.Points3D(viz_pts(pts_aligned),
                            colors=error_colors(res * _viz_s, max_error=ERROR_REL_MAX), radii=-2.5),
            )
            if np.any(sel):
                rr.log(
                    f"{root}/scaffold/to_gt_error_lines/view{view_idx}",
                    rr.LineStrips3D(
                        np.stack(
                            [viz_pts(pts_aligned[sel]), viz_pts(gt_world[view_idx][rows[sel], cols[sel]])],
                            axis=1,
                        ),
                        colors=np.array([[0, 255, 255]], dtype=np.uint8),
                        radii=-0.5,
                    ),
                )

    for view_idx in range(images.shape[0]):
        image = np.clip(images[view_idx].permute(1, 2, 0).numpy() * 255, 0, 255).astype(np.uint8)
        log_rerun_camera(f"{root}/gt/cameras/view_{view_idx:02d}", image, intrinsics[view_idx],
                         viz_pose(c2w[view_idx]))
        log_rerun_camera(
            f"{root}/pred/cameras/view_{view_idx:02d}", image, intrinsics[view_idx],
            viz_pose(pred_c2w_aligned[view_idx])
        )
        mask = valid[view_idx]
        gt_points = gt_world[view_idx][mask]
        rr.log(f"{root}/gt/rgbd/view{view_idx}", rr.Points3D(viz_pts(gt_points), colors=image[mask], radii=-2.5))
        if conditions.depth_support is not None:
            sup = conditions.depth_support.detach().cpu().numpy()[view_idx]
            # Conditioning pixels shown at GT geometry (magenta) so their image
            # coverage is visible independently of the SfM gauge.
            rr.log(
                f"{root}/gt/condition_pixels/view{view_idx}",
                rr.Points3D(viz_pts(gt_world[view_idx][sup & mask]),
                            colors=np.array([[255, 90, 255]], dtype=np.uint8),
                            radii=-3.0),
            )
        pred_points = pred_world[view_idx][mask]
        world_error = np.linalg.norm(pred_points - gt_points, axis=-1)
        rr.log(
            f"{root}/pred/pointmap_error/view{view_idx}",
            rr.Points3D(viz_pts(pred_points),
                        colors=error_colors(world_error * _viz_s, max_error=ERROR_REL_MAX), radii=-2.5),
        )
        rr.log(
            f"{root}/pred/to_gt_error_lines/view{view_idx}",
            rr.LineStrips3D(
                np.stack([viz_pts(pred_points), viz_pts(gt_points)], axis=1),
                colors=np.array([[40, 230, 60]], dtype=np.uint8),
                radii=-0.5,
            ),
        )
