from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from ggpt_evaluation.metrics import _apply_sim3d_to_points, _camera_poses_c2w_after_sim3d
from ggpt_evaluation.utils.gt_overlap import gt_overlap_count_to_color as _gt_overlap_count_to_color
from ggpt_evaluation.utils.io import create_error_map, get_errormap_max



def _rr_scalar_compat(rr, value: float):
    """Scalar archetype across rerun versions (Scalar removed in >= 0.23)."""
    if hasattr(rr, "Scalar"):
        return rr.Scalar(float(value))
    return rr.Scalars(float(value))

def _sfm_score_to_color(scores: np.ndarray, base_color: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    s = scores.astype(np.float32)
    finite = np.isfinite(s)
    if finite.any() is False:
        return np.tile(base_color[None, :], (scores.shape[0], 1)).astype(np.uint8)
    smin = float(np.nanmin(s[finite]))
    smax = float(np.nanmax(s[finite]))
    if np.isfinite(smin) is False or np.isfinite(smax) is False or smax <= smin:
        norm = np.full_like(s, 0.8, dtype=np.float32)
    else:
        norm = (s - smin) / (smax - smin)
        norm = np.clip(norm, 0.0, 1.0)
    lut = np.clip((norm * 255.0).round(), 0.0, 255.0).astype(np.uint8)
    vivid_bgr = cv2.applyColorMap(lut.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    return vivid_bgr[:, ::-1].astype(np.uint8)


_DENSE_DLT_STAT_SPECS: tuple[tuple[str, str], ...] = (
    ("match_score_mean", "match_score_mean"),
    ("match_cycle_inv1p", "cycle_inv1p"),
    ("dlt_reproj_inv1p", "reproj_inv1p"),
    ("dlt_track_length_ratio", "track_length_ratio"),
)


def _dense_dlt_bin_palette_rgb() -> np.ndarray:
    levels = np.linspace(255, 0, 10, dtype=np.uint8)
    palette_bgr = cv2.applyColorMap(levels.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(10, 3)
    return palette_bgr[:, ::-1].astype(np.uint8)


def _quantize_unit_scores_to_rgb(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    s = np.clip(scores.astype(np.float32), 0.0, 1.0)
    finite = np.isfinite(s)
    colors = np.tile(np.array([64, 64, 64], dtype=np.uint8)[None, :], (s.shape[0], 1))
    if finite.any():
        bins = np.floor((1.0 - s[finite]) * 10.0 + 1e-6).astype(np.int32)
        bins = np.clip(bins, 0, 9)
        colors[finite] = _dense_dlt_bin_palette_rgb()[bins]
    return colors


def _dense_dlt_color_legend_rgb() -> np.ndarray:
    row_h = 28
    swatch_w = 48
    text_x = swatch_w + 12
    legend_bgr = np.full((10 * row_h, 360, 3), 245, dtype=np.uint8)
    palette_rgb = _dense_dlt_bin_palette_rgb()
    for bin_idx in range(10):
        y0 = bin_idx * row_h
        y1 = y0 + row_h
        legend_bgr[y0:y1, :swatch_w] = palette_rgb[bin_idx][::-1]
        hi = 1.0 - 0.1 * bin_idx
        lo = max(0.0, hi - 0.1)
        if bin_idx == 0:
            label = f"[{hi:0.1f}, {lo:0.1f})"
        elif bin_idx == 9:
            label = f"[{hi:0.1f}, {lo:0.1f}]"
        else:
            label = f"[{hi:0.1f}, {lo:0.1f})"
        cv2.putText(
            legend_bgr,
            f"bin {bin_idx + 1}: {label}",
            (text_x, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
    return legend_bgr[:, :, ::-1].copy()


def _empty_points3d_np() -> np.ndarray:
    return np.zeros((0, 3), dtype=np.float32)


def log_camera_poses_to_rerun(
        rr: Any,
        *,
        base_path: str,
        images_u8: np.ndarray,
        intrinsics: torch.Tensor,
        extrinsics_w2c: torch.Tensor,
        sim3d_mat: torch.Tensor | None,
        center_color: np.ndarray,
) -> None:
    if images_u8.ndim != 4 or images_u8.shape[-1] != 3:
        raise ValueError(f"images_u8 must be [V,H,W,3], got {tuple(images_u8.shape)}")
    intr_t = intrinsics.detach().cpu().float()
    c2w_t = _camera_poses_c2w_after_sim3d(
        extrinsics_w2c=extrinsics_w2c,
        sim3d_mat=sim3d_mat,
    )
    if intr_t.shape[0] != images_u8.shape[0] or c2w_t.shape[0] != images_u8.shape[0]:
        raise ValueError(
            f"camera log view mismatch: images={images_u8.shape[0]} intr={intr_t.shape[0]} c2w={c2w_t.shape[0]}"
        )
    height = int(images_u8.shape[1])
    width = int(images_u8.shape[2])
    centers = c2w_t[:, :3, 3].detach().cpu().numpy()
    colors = np.tile(center_color.reshape(1, 3), (centers.shape[0], 1))
    rr.log(f"{base_path}/centers", rr.Points3D(centers, colors=colors, radii=0.02))
    for v in range(images_u8.shape[0]):
        view_path = f"{base_path}/view_{v:02d}"
        rr.log(f"{view_path}/rgb", rr.Image(images_u8[v]))
        rr.log(
            view_path,
            rr.Pinhole(
                image_from_camera=intr_t[v].detach().cpu().numpy(),
                width=width,
                height=height,
            ),
        )
        rr.log(
            view_path,
            rr.Transform3D(
                translation=c2w_t[v, :3, 3].detach().cpu().numpy(),
                mat3x3=c2w_t[v, :3, :3].detach().cpu().numpy(),
            ),
        )


def _log_dense_dlt_stat_clouds(
        rr: Any,
        *,
        dlt_points: torch.Tensor | None,
        dlt_mask: torch.Tensor | None,
        dlt_score_variants: dict[str, torch.Tensor] | None,
        pred_extrinsics_sim3d: torch.Tensor | None,
        radii: float,
) -> None:
    rr.log("ggpt_eval/sfm_points_dense_dlt_stats/colors", rr.Image(_dense_dlt_color_legend_rgb()))
    base_path = "ggpt_eval/sfm_points_dense_dlt_stats"
    empty = rr.Points3D(_empty_points3d_np())
    for entity_name, _ in _DENSE_DLT_STAT_SPECS:
        rr.log(f"{base_path}/{entity_name}", empty)
    if not isinstance(dlt_points, torch.Tensor) or not isinstance(dlt_mask, torch.Tensor):
        return
    if dlt_points.ndim != 4 or dlt_mask.ndim != 3 or dlt_points.shape[:3] != dlt_mask.shape:
        return
    if not isinstance(dlt_score_variants, dict):
        return
    dlt_pts_t = dlt_points.detach().float()
    dlt_mask_t = dlt_mask.detach().bool()
    finite_t = torch.isfinite(dlt_pts_t).all(dim=-1)
    keep_t = dlt_mask_t & finite_t
    if bool(keep_t.any()) is False:
        return
    aligned_pts_t = _apply_sim3d_to_points(dlt_pts_t[keep_t].reshape(-1, 3), pred_extrinsics_sim3d)
    finite_pts = torch.isfinite(aligned_pts_t).all(dim=1)
    aligned_pts_t = aligned_pts_t[finite_pts]
    if aligned_pts_t.shape[0] == 0:
        return
    aligned_pts_np = aligned_pts_t.detach().cpu().numpy().astype(np.float32, copy=False)
    for entity_name, source_name in _DENSE_DLT_STAT_SPECS:
        values = dlt_score_variants.get(source_name)
        if not isinstance(values, torch.Tensor):
            continue
        if values.ndim != 3 or values.shape != dlt_mask_t.shape:
            continue
        score_t = values.detach().float()[keep_t].reshape(-1)
        if score_t.shape[0] != finite_pts.shape[0]:
            score_t = score_t[: int(finite_pts.shape[0])]
        score_t = score_t[finite_pts[: int(score_t.shape[0])]]
        if score_t.shape[0] != aligned_pts_np.shape[0]:
            n = min(int(score_t.shape[0]), int(aligned_pts_np.shape[0]))
            if n == 0:
                continue
            pts_np = aligned_pts_np[:n]
            score_np = score_t[:n].detach().cpu().numpy()
        else:
            pts_np = aligned_pts_np
            score_np = score_t.detach().cpu().numpy()
        rr.log(
            f"{base_path}/{entity_name}",
            rr.Points3D(
                pts_np,
                colors=_quantize_unit_scores_to_rgb(score_np),
                radii=radii,
            ),
        )


def log_ggpt_eval_old_style(
        rr: Any,
        *,
        errormap_rgb: np.ndarray | None,
        pred_aligned: torch.Tensor,
        gt_points: torch.Tensor,
        eval_mask: torch.Tensor,
        images: torch.Tensor,
        rmses: torch.Tensor,
        unit_char: str,
        auc_thresholds: Sequence[float],
        align_mask: torch.Tensor,
        gt_overlap_counts: torch.Tensor | None,
        sfm_points_world: torch.Tensor | None,
        sfm_points_score: torch.Tensor | None,
        sfm_points_dense_dlt: torch.Tensor | None,
        dlt_points: torch.Tensor | None,
        dlt_mask: torch.Tensor | None,
        dlt_score_variants: dict[str, torch.Tensor] | None,
        intrinsics_view_analysis_sets: dict[str, Any] | None,
        gt_intrinsics: torch.Tensor,
        gt_extrinsics_w2c: torch.Tensor,
        pred_intrinsics: torch.Tensor | None,
        pred_extrinsics_w2c: torch.Tensor | None,
        pred_extrinsics_sim3d: torch.Tensor | None,
        perf_line: str | None,
) -> None:
    if errormap_rgb is not None:
        rr.log("ggpt_eval/errormap_2d", rr.Image(errormap_rgb))

    pred_pts = pred_aligned[eval_mask].reshape(-1, 3).detach().cpu().numpy()
    gt_pts = gt_points[eval_mask].reshape(-1, 3).detach().cpu().numpy()
    rgb = (images[eval_mask].reshape(-1, 3).detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    pred_rgb_mask = torch.isfinite(pred_aligned).all(dim=-1)
    pred_rgb_pts = pred_aligned[pred_rgb_mask].reshape(-1, 3).detach().cpu().numpy()
    pred_rgb_colors = (
        (images[pred_rgb_mask].reshape(-1, 3).detach().cpu().numpy() * 255.0)
        .clip(0, 255)
        .astype(np.uint8)
    )
    err = rmses.detach().cpu().numpy()
    err_map, _ = create_error_map(
        err,
        min_val=0,
        max_val=get_errormap_max(default=10.0),
        cmap="jet",
        unit=unit_char,
    )
    rr.log("ggpt_eval/pred", rr.Points3D(pred_pts, colors=err_map))
    if pred_rgb_pts.shape[0] > 0:
        rr.log("ggpt_eval/pred_rgb", rr.Points3D(pred_rgb_pts, colors=pred_rgb_colors))
    else:
        rr.log("ggpt_eval/pred_rgb", rr.Points3D(_empty_points3d_np()))
    rr.log("ggpt_eval/gt", rr.Points3D(gt_pts, colors=rgb))

    umeyama_used_flat = align_mask[eval_mask].reshape(-1).detach().cpu().numpy().astype(bool)
    if pred_pts.shape[0] > 0 and umeyama_used_flat.shape[0] == pred_pts.shape[0]:
        umeyama_colors = np.zeros((pred_pts.shape[0], 3), dtype=np.uint8)
        umeyama_colors[umeyama_used_flat] = np.array([255, 255, 255], dtype=np.uint8)
        umeyama_colors[~umeyama_used_flat] = np.array([0, 0, 0], dtype=np.uint8)
        rr.log("ggpt_eval/pred_umeyama_mask", rr.Points3D(pred_pts, colors=umeyama_colors, radii=0.008))
    else:
        rr.log("ggpt_eval/pred_umeyama_mask", rr.Points3D(_empty_points3d_np()))

    if pred_pts.shape[0] > 0 and gt_pts.shape[0] == pred_pts.shape[0]:
        pred_to_gt_lines = np.stack([pred_pts, gt_pts], axis=1).astype(np.float32, copy=False)
        pred_to_gt_colors = np.tile(np.array([0, 255, 0], dtype=np.uint8)[None, :], (pred_to_gt_lines.shape[0], 1))
        rr.log("ggpt_eval/pred_to_gt_lines", rr.LineStrips3D(pred_to_gt_lines, colors=pred_to_gt_colors, radii=0.0005))
    else:
        rr.log("ggpt_eval/pred_to_gt_lines", rr.LineStrips3D(np.zeros((0, 2, 3), dtype=np.float32)))

    sfm_radius = 0.008
    if gt_overlap_counts is not None:
        cnt = gt_overlap_counts[eval_mask].reshape(-1).detach().cpu().numpy().astype(np.int32)
        rr.log("ggpt_eval/gt_overlap", rr.Points3D(gt_pts, colors=_gt_overlap_count_to_color(cnt)))
        view_count = int(gt_points.shape[0])
        for view_idx in range(view_count):
            mask_v = eval_mask[view_idx]
            overlap_path = f"ggpt_eval/gt_overlap/view_{view_idx:02d}"
            if bool(mask_v.any()):
                gt_pts_v = gt_points[view_idx][mask_v].reshape(-1, 3).detach().cpu().numpy()
                cnt_v = gt_overlap_counts[view_idx][mask_v].reshape(-1).detach().cpu().numpy().astype(np.int32)
                rr.log(overlap_path, rr.Points3D(gt_pts_v, colors=_gt_overlap_count_to_color(cnt_v)))
            else:
                rr.log(overlap_path, rr.Points3D(_empty_points3d_np()))
    else:
        for view_idx in range(int(images.shape[0])):
            rr.log(f"ggpt_eval/gt_overlap/view_{view_idx:02d}", rr.Points3D(_empty_points3d_np()))

    if isinstance(sfm_points_world, torch.Tensor):
        sfm_pts_t = _apply_sim3d_to_points(sfm_points_world.detach().float().reshape(-1, 3), pred_extrinsics_sim3d)
        if isinstance(sfm_points_score, torch.Tensor):
            sfm_score_t = sfm_points_score.detach().float().reshape(-1)
            n = min(int(sfm_pts_t.shape[0]), int(sfm_score_t.shape[0]))
            sfm_pts_t = sfm_pts_t[:n]
            sfm_score_t = sfm_score_t[:n]
        else:
            sfm_score_t = None
        finite_t = torch.isfinite(sfm_pts_t).all(dim=1)
        sfm_pts_t = sfm_pts_t[finite_t]
        if sfm_score_t is not None:
            sfm_score_t = sfm_score_t[finite_t]
        sfm_pts_np = sfm_pts_t.detach().cpu().numpy()
        if sfm_pts_np.shape[0] > 0:
            if sfm_score_t is not None:
                sfm_colors = _sfm_score_to_color(
                    sfm_score_t.detach().cpu().numpy(),
                    base_color=np.array([200, 255, 80], dtype=np.uint8),
                )
            else:
                sfm_colors = np.tile(np.array([255, 180, 20], dtype=np.uint8)[None, :], (sfm_pts_np.shape[0], 1))
            rr.log("ggpt_eval/sfm_points", rr.Points3D(sfm_pts_np, colors=sfm_colors, radii=sfm_radius))
        else:
            rr.log("ggpt_eval/sfm_points", rr.Points3D(_empty_points3d_np()))
    else:
        rr.log("ggpt_eval/sfm_points", rr.Points3D(_empty_points3d_np()))

    if isinstance(sfm_points_dense_dlt, torch.Tensor):
        sfm_dlt_t = _apply_sim3d_to_points(sfm_points_dense_dlt.detach().float().reshape(-1, 3), pred_extrinsics_sim3d)
        finite_dlt = torch.isfinite(sfm_dlt_t).all(dim=1)
        sfm_dlt_t = sfm_dlt_t[finite_dlt]
        sfm_dlt_np = sfm_dlt_t.detach().cpu().numpy()
        if sfm_dlt_np.shape[0] > 0:
            dlt_colors = np.tile(np.array([95, 135, 95], dtype=np.uint8)[None, :], (sfm_dlt_np.shape[0], 1))
            rr.log("ggpt_eval/sfm_points_dense_dlt", rr.Points3D(sfm_dlt_np, colors=dlt_colors, radii=sfm_radius))
            dlt_cov = 0.0
            if isinstance(dlt_points, torch.Tensor) and isinstance(dlt_mask, torch.Tensor):
                dlt_pts_e = dlt_points.detach().float()
                dlt_mask_e = dlt_mask.detach().bool()
                if dlt_pts_e.ndim == 4 and dlt_mask_e.ndim == 3 and dlt_pts_e.shape[:3] == dlt_mask_e.shape and tuple(
                        dlt_mask_e.shape) == tuple(eval_mask.shape):
                    finite_e = torch.isfinite(dlt_pts_e).all(dim=-1)
                    cov_num = int((dlt_mask_e & eval_mask & finite_e).sum().item())
                    cov_den = max(1, int(eval_mask.sum().item()))
                    dlt_cov = 100.0 * float(cov_num) / float(cov_den)
            rr.log("ggpt_eval/sfm_points_dense_dlt_coverage_pct", _rr_scalar_compat(rr, float(dlt_cov)))
        else:
            rr.log("ggpt_eval/sfm_points_dense_dlt", rr.Points3D(_empty_points3d_np()))
            rr.log("ggpt_eval/sfm_points_dense_dlt_coverage_pct", _rr_scalar_compat(rr, 0.0))
    else:
        rr.log("ggpt_eval/sfm_points_dense_dlt", rr.Points3D(_empty_points3d_np()))
        rr.log("ggpt_eval/sfm_points_dense_dlt_coverage_pct", _rr_scalar_compat(rr, 0.0))

    _log_dense_dlt_stat_clouds(
        rr,
        dlt_points=dlt_points,
        dlt_mask=dlt_mask,
        dlt_score_variants=dlt_score_variants,
        pred_extrinsics_sim3d=pred_extrinsics_sim3d,
        radii=sfm_radius,
    )

    sfm_to_pred_lines_np = np.zeros((0, 2, 3), dtype=np.float32)
    sfm_to_gt_lines_np = np.zeros((0, 2, 3), dtype=np.float32)
    if isinstance(dlt_points, torch.Tensor) and isinstance(dlt_mask, torch.Tensor):
        dlt_pts_e = dlt_points.detach().float()
        dlt_mask_e = dlt_mask.detach().bool()
        if dlt_pts_e.ndim == 4 and dlt_mask_e.ndim == 3 and dlt_pts_e.shape[:3] == dlt_mask_e.shape and tuple(
                dlt_mask_e.shape) == tuple(eval_mask.shape):
            finite_sfm = torch.isfinite(dlt_pts_e).all(dim=-1)
            finite_pred = torch.isfinite(pred_aligned).all(dim=-1)
            finite_gt = torch.isfinite(gt_points).all(dim=-1)
            keep_pred = dlt_mask_e & eval_mask & finite_sfm & finite_pred
            keep_gt = dlt_mask_e & eval_mask & finite_sfm & finite_gt
            if bool(keep_pred.any()):
                sfm_pred_pts = _apply_sim3d_to_points(dlt_pts_e[keep_pred].reshape(-1, 3), pred_extrinsics_sim3d)
                pred_corr_pts = pred_aligned[keep_pred].reshape(-1, 3).detach().cpu().numpy()
                sfm_to_pred_lines_np = np.stack(
                    [
                        sfm_pred_pts.detach().cpu().numpy().astype(np.float32, copy=False),
                        pred_corr_pts.astype(np.float32, copy=False),
                    ],
                    axis=1,
                )
            if bool(keep_gt.any()):
                sfm_gt_pts = _apply_sim3d_to_points(dlt_pts_e[keep_gt].reshape(-1, 3), pred_extrinsics_sim3d)
                gt_corr_pts = gt_points[keep_gt].reshape(-1, 3).detach().cpu().numpy()
                sfm_to_gt_lines_np = np.stack(
                    [
                        sfm_gt_pts.detach().cpu().numpy().astype(np.float32, copy=False),
                        gt_corr_pts.astype(np.float32, copy=False),
                    ],
                    axis=1,
                )
    rr.log("ggpt_eval/sfm_to_pred_lines", rr.LineStrips3D(sfm_to_pred_lines_np, colors=np.tile(
        np.array([255, 255, 255], dtype=np.uint8)[None, :], (sfm_to_pred_lines_np.shape[0], 1)), radii=0.0005))
    rr.log("ggpt_eval/sfm_to_gt_lines", rr.LineStrips3D(sfm_to_gt_lines_np,
                                                        colors=np.tile(np.array([255, 0, 255], dtype=np.uint8)[None, :],
                                                                       (sfm_to_gt_lines_np.shape[0], 1)), radii=0.0005))

    keep_auc_t = min(auc_thresholds, key=lambda x: abs(float(x) - 5.0))
    for t in auc_thresholds:
        if abs(float(t) - float(keep_auc_t)) > 1e-9:
            continue
        correct = err <= float(t)
        colors = np.zeros((err.shape[0], 3), dtype=np.uint8)
        colors[correct] = np.array([0, 255, 0], dtype=np.uint8)
        colors[~correct] = np.array([255, 0, 0], dtype=np.uint8)
        rr.log(f"ggpt_eval/pred_accurate_auc@{t:02d}{unit_char}", rr.Points3D(pred_pts, colors=colors))

    imgs_rr = (images[:4].detach().cpu().numpy() * 255.0).astype(np.uint8)
    for i in range(imgs_rr.shape[0]):
        rr.log(f"ggpt_eval/input/img_{i + 1:02d}", rr.Image(imgs_rr[i]))

    for ref_name in ("intrinsics_gt", "intrinsics_estfxy", "intrinsics_sfm"):
        rr.log(f"ggpt_eval/{ref_name}", rr.Clear(recursive=True))
        if intrinsics_view_analysis_sets is None:
            continue
        view_analyses = intrinsics_view_analysis_sets.get(ref_name)
        if view_analyses is None:
            continue
        for view_idx, view_analysis in enumerate(view_analyses):
            base_path = f"ggpt_eval/{ref_name}/view_{view_idx:02d}"
            for key, value in view_analysis.items():
                if "_overlay" not in key:
                    continue
                if not isinstance(value, np.ndarray) or value.ndim != 3 or value.shape[-1] != 3:
                    continue
                rr.log(f"{base_path}/{key}", rr.Image(value))
            stats_v = view_analysis["stats"]
            for stat_key in ("all/reproj_px/median", "all/fx_abs_rel_pct/median", "all/fy_abs_rel_pct/median",
                             "support/reproj_px/median", "outside_support/reproj_px/median"):
                stat_val = stats_v.get(stat_key)
                if stat_val is None or not np.isfinite(stat_val):
                    continue
                rr.log(f"{base_path}/{stat_key.replace('/', '_')}", _rr_scalar_compat(rr, float(stat_val)))

    imgs_all_rr = (images.detach().cpu().numpy() * 255.0).astype(np.uint8)
    log_camera_poses_to_rerun(
        rr,
        base_path="ggpt_eval/cameras_gt",
        images_u8=imgs_all_rr,
        intrinsics=gt_intrinsics,
        extrinsics_w2c=gt_extrinsics_w2c,
        sim3d_mat=None,
        center_color=np.array([80, 160, 255], dtype=np.uint8),
    )
    if pred_intrinsics is not None and pred_extrinsics_w2c is not None:
        log_camera_poses_to_rerun(
            rr,
            base_path="ggpt_eval/cameras_pred_aligned",
            images_u8=imgs_all_rr,
            intrinsics=pred_intrinsics,
            extrinsics_w2c=pred_extrinsics_w2c,
            sim3d_mat=pred_extrinsics_sim3d,
            center_color=np.array([255, 160, 60], dtype=np.uint8),
        )
        gt_centers_np = _camera_poses_c2w_after_sim3d(extrinsics_w2c=gt_extrinsics_w2c, sim3d_mat=None)[
            :, :3, 3].detach().cpu().numpy().astype(np.float32, copy=False)
        pred_centers_np = \
        _camera_poses_c2w_after_sim3d(extrinsics_w2c=pred_extrinsics_w2c, sim3d_mat=pred_extrinsics_sim3d)[
            :, :3, 3].detach().cpu().numpy().astype(np.float32, copy=False)
        centers_pred_to_gt_lines_np = np.zeros((0, 2, 3), dtype=np.float32)
        if gt_centers_np.shape == pred_centers_np.shape and gt_centers_np.ndim == 2 and gt_centers_np.shape[1] == 3:
            centers_pred_to_gt_lines_np = np.stack([pred_centers_np, gt_centers_np], axis=1)
        rr.log("ggpt_eval/cameras_pred_aligned/centers_pred_to_gt_lines", rr.LineStrips3D(centers_pred_to_gt_lines_np,
                                                                                          colors=np.tile(
                                                                                              np.array([255, 105, 180],
                                                                                                       dtype=np.uint8)[
                                                                                                  None, :],
                                                                                              (
                                                                                                  centers_pred_to_gt_lines_np.shape[
                                                                                                      0], 1)),
                                                                                          radii=0.0025))

    if perf_line is not None:
        rr.log("ggpt_eval/details/performance", rr.TextLog(perf_line))


def save_scene_rrd_chunk(
        *,
        rr: Any,
        output_dir: str | None,
        stream_rerun: bool,
        dataset_name: str,
        seq_name: str,
        model_name: str,
) -> None:
    if output_dir is None or stream_rerun:
        return
    rr_chunks_dir = Path(output_dir) / "ggpt_eval_chunks" / str(dataset_name)
    rr_chunks_dir.mkdir(parents=True, exist_ok=True)
    rr_chunk_path = rr_chunks_dir / f"ggpt_eval__{dataset_name}__{seq_name}__{model_name}.rrd"
    rr.save(str(rr_chunk_path))
