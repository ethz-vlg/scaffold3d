from __future__ import annotations

from typing import Any, Dict, List
import matplotlib.pyplot as plt
import numpy as np
import roma
import torch

from dust3r.utils.geometry import geotrf, xy_grid


def _as_torch_float(x: Any, *, ndim: int | None = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        out = x.detach().cpu().float()
    elif isinstance(x, np.ndarray):
        out = torch.from_numpy(x).float()
    else:
        out = torch.as_tensor(x).detach().cpu().float()
    if ndim is not None and out.ndim != ndim:
        raise AssertionError(f"expected ndim={ndim}, got {tuple(out.shape)}")
    return out


def _as_torch_bool(x: Any | None, *, shape: tuple[int, ...] | None = None) -> torch.Tensor | None:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        out = x.detach().cpu().bool()
    elif isinstance(x, np.ndarray):
        out = torch.from_numpy(x).bool()
    else:
        out = torch.as_tensor(x).detach().cpu().bool()
    if shape is not None and tuple(out.shape) != tuple(shape):
        raise AssertionError(f"bad mask shape: {tuple(out.shape)} vs {tuple(shape)}")
    return out


def pointmap_world_to_camera(
        points_world: torch.Tensor | np.ndarray,
        extrinsics_w2c: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    pts = _as_torch_float(points_world)
    ext = _as_torch_float(extrinsics_w2c)
    if pts.ndim not in (3, 4) or pts.shape[-1] != 3:
        raise AssertionError(f"points_world must be [H,W,3] or [V,H,W,3], got {tuple(pts.shape)}")
    if ext.ndim not in (2, 3):
        raise AssertionError(f"extrinsics_w2c must be [3,4]/[4,4] or [V,3,4]/[V,4,4], got {tuple(ext.shape)}")
    return geotrf(ext, pts)


def estimate_intrinsics_from_camera_pointmap(
        points_cam: torch.Tensor | np.ndarray,
        intrinsics_ref: torch.Tensor | np.ndarray,
        *,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        vote_offset_min_px: float = 4.0,
        eps: float = 1e-8,
) -> torch.Tensor:
    pts = _as_torch_float(points_cam, ndim=3)
    K_ref = _as_torch_float(intrinsics_ref, ndim=2)
    if tuple(K_ref.shape) != (3, 3):
        raise AssertionError(f"intrinsics_ref must be [3,3], got {tuple(K_ref.shape)}")
    H, W, _ = pts.shape
    grid = xy_grid(W, H, device=pts.device)
    X = pts[..., 0]
    Y = pts[..., 1]
    Z = pts[..., 2]
    cx = float(K_ref[0, 2].item())
    cy = float(K_ref[1, 2].item())
    valid_mask_t = _as_torch_bool(valid_mask, shape=(H, W))

    finite = torch.isfinite(pts).all(dim=-1)
    base_valid = finite & (Z.abs() > eps)
    if valid_mask_t is not None:
        base_valid = base_valid & valid_mask_t
    fx_valid = base_valid & (X.abs() > eps) & ((grid[..., 0] - cx).abs() >= float(vote_offset_min_px))
    fy_valid = base_valid & (Y.abs() > eps) & ((grid[..., 1] - cy).abs() >= float(vote_offset_min_px))

    fx_votes = torch.full((H, W), float("nan"), dtype=torch.float32, device=pts.device)
    fy_votes = torch.full((H, W), float("nan"), dtype=torch.float32, device=pts.device)
    fx_votes[fx_valid] = ((grid[..., 0][fx_valid] - cx) * Z[fx_valid]) / X[fx_valid]
    fy_votes[fy_valid] = ((grid[..., 1][fy_valid] - cy) * Z[fy_valid]) / Y[fy_valid]

    fx_val = float(torch.nanmedian(fx_votes.view(-1)).item())
    fy_val = float(torch.nanmedian(fy_votes.view(-1)).item())
    K_est = K_ref.clone()
    K_est[0, 0] = fx_val
    K_est[1, 1] = fy_val
    return K_est


def estimate_self_pose_from_pair(
        cross_pts_src: torch.Tensor | np.ndarray,
        target_self_pts: torch.Tensor | np.ndarray,
        cross_conf_hw: torch.Tensor | np.ndarray,
        target_self_conf_hw: torch.Tensor | np.ndarray,
        *,
        max_points: int = 8192,
        eps: float = 1e-8,
) -> torch.Tensor | None:
    src_pts = _as_torch_float(cross_pts_src, ndim=3)
    tgt_pts = _as_torch_float(target_self_pts, ndim=3)
    src_conf = _as_torch_float(cross_conf_hw, ndim=2)
    tgt_conf = _as_torch_float(target_self_conf_hw, ndim=2)
    if src_pts.shape != tgt_pts.shape:
        raise AssertionError(f"pointmap shape mismatch: {tuple(src_pts.shape)} vs {tuple(tgt_pts.shape)}")
    if src_conf.shape != tuple(src_pts.shape[:2]):
        raise AssertionError(f"cross_conf_hw shape mismatch: {tuple(src_conf.shape)} vs {tuple(src_pts.shape[:2])}")
    if tgt_conf.shape != tuple(tgt_pts.shape[:2]):
        raise AssertionError(f"target_self_conf_hw shape mismatch: {tuple(tgt_conf.shape)} vs {tuple(tgt_pts.shape[:2])}")

    weights = torch.minimum(src_conf, tgt_conf)
    valid = (
        torch.isfinite(src_pts).all(dim=-1)
        & torch.isfinite(tgt_pts).all(dim=-1)
        & torch.isfinite(weights)
        & (weights > 0)
        & (src_pts[..., 2].abs() > float(eps))
        & (tgt_pts[..., 2].abs() > float(eps))
    )
    if int(valid.sum().item()) < 3:
        return None

    src = src_pts[valid].reshape(-1, 3)
    tgt = tgt_pts[valid].reshape(-1, 3)
    w = weights[valid].reshape(-1)
    if int(max_points) > 0 and int(w.numel()) > int(max_points):
        keep = torch.topk(w, k=int(max_points), largest=True, sorted=False).indices
        src = src[keep]
        tgt = tgt[keep]
        w = w[keep]

    with torch.no_grad():
        try:
            R, T, s = roma.rigid_points_registration(
                src.detach(),
                tgt.detach(),
                weights=w.detach(),
                compute_scaling=True,
            )
        except RuntimeError:
            return None

    target_from_source = torch.eye(4, dtype=torch.float32)
    target_from_source[:3, :3] = R.float() * s.float()
    target_from_source[:3, 3] = T.reshape(-1).float()
    return target_from_source


def estimate_camera_pointmap_scale_from_reference(
        points_cam: torch.Tensor | np.ndarray,
        points_ref_cam: torch.Tensor | np.ndarray,
        *,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        eps: float = 1e-8,
) -> float | None:
    pts = _as_torch_float(points_cam, ndim=3)
    ref = _as_torch_float(points_ref_cam, ndim=3)
    if pts.shape != ref.shape:
        raise AssertionError(f"pointmap shape mismatch: {tuple(pts.shape)} vs {tuple(ref.shape)}")
    valid_mask_t = _as_torch_bool(valid_mask, shape=tuple(pts.shape[:2]))

    pts_norm = pts.norm(dim=-1)
    ref_norm = ref.norm(dim=-1)
    valid = (
        torch.isfinite(pts).all(dim=-1)
        & torch.isfinite(ref).all(dim=-1)
        & (pts_norm > float(eps))
        & (ref_norm > float(eps))
    )
    if valid_mask_t is not None:
        valid = valid & valid_mask_t
    if int(valid.sum().item()) < 3:
        return None

    scale = torch.nanmedian((pts_norm[valid] / ref_norm[valid]).reshape(-1))
    if not torch.isfinite(scale):
        return None
    return float(scale.item())


def scaled_similarity_transform(
        target_from_source: torch.Tensor | np.ndarray,
        *,
        source_scale: float | None,
        target_scale: float | None,
) -> torch.Tensor:
    # TODO(future): this GT/SfM-pose audit helper is still heuristic/untrusted.
    # The relative-pose image overlays that use it are for debugging only, and there is still some
    # unresolved convention/scale ambiguity in the GT/SfM audit path compared to the self-pose path.
    tf = _as_torch_float(target_from_source)
    if tf.ndim != 2 or tf.shape != (4, 4):
        raise AssertionError(f"target_from_source must be [4,4], got {tuple(tf.shape)}")
    out = tf.clone()
    if target_scale is not None and np.isfinite(float(target_scale)):
        out[:3, 3] = out[:3, 3] * float(target_scale)
    if (
            source_scale is not None
            and target_scale is not None
            and np.isfinite(float(source_scale))
            and np.isfinite(float(target_scale))
            and abs(float(source_scale)) > 1e-8
    ):
        out[:3, :3] = out[:3, :3] * (float(target_scale) / float(source_scale))
    return out


def estimate_multiview_intrinsics_from_world_pointmaps(
        *,
        points_world: torch.Tensor | np.ndarray,
        extrinsics_w2c: torch.Tensor | np.ndarray,
        intrinsics_ref: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    pts_cam = pointmap_world_to_camera(points_world, extrinsics_w2c)
    pts_cam_t = _as_torch_float(pts_cam, ndim=4)
    intr_ref_t = _as_torch_float(intrinsics_ref, ndim=3)
    if pts_cam_t.shape[0] != intr_ref_t.shape[0]:
        raise AssertionError(f"view count mismatch: {tuple(pts_cam_t.shape)} vs {tuple(intr_ref_t.shape)}")
    out = []
    for v in range(int(pts_cam_t.shape[0])):
        out.append(estimate_intrinsics_from_camera_pointmap(pts_cam_t[v], intr_ref_t[v]))
    return torch.stack(out, dim=0)


def _masked_quantile(values: np.ndarray, mask: np.ndarray, q: float, default: float) -> float:
    keep = mask & np.isfinite(values)
    if not np.any(keep):
        return float(default)
    return float(np.nanquantile(values[keep], q))


def _masked_stats(values: np.ndarray, mask: np.ndarray, prefix: str) -> Dict[str, float]:
    keep = mask & np.isfinite(values)
    if not np.any(keep):
        return {
            f"{prefix}/count": 0.0,
            f"{prefix}/median": float("nan"),
            f"{prefix}/mean": float("nan"),
            f"{prefix}/p90": float("nan"),
        }
    vals = values[keep].astype(np.float64, copy=False)
    return {
        f"{prefix}/count": float(vals.shape[0]),
        f"{prefix}/median": float(np.nanmedian(vals)),
        f"{prefix}/mean": float(np.nanmean(vals)),
        f"{prefix}/p90": float(np.nanquantile(vals, 0.90)),
    }


def analyze_camera_frame_pointmap(
        points_cam: torch.Tensor | np.ndarray,
        intrinsics: torch.Tensor | np.ndarray,
        *,
        support_mask: torch.Tensor | np.ndarray | None = None,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        vote_offset_min_px: float = 4.0,
        eps: float = 1e-8,
) -> Dict[str, Any]:
    pts = _as_torch_float(points_cam, ndim=3)
    K = _as_torch_float(intrinsics, ndim=2)
    if tuple(K.shape) != (3, 3):
        raise AssertionError(f"intrinsics must be [3,3], got {tuple(K.shape)}")
    H, W, _ = pts.shape
    valid_mask_t = _as_torch_bool(valid_mask, shape=(H, W))
    support_mask_t = _as_torch_bool(support_mask, shape=(H, W))

    grid = xy_grid(W, H, device=pts.device)
    u = grid[..., 0]
    v = grid[..., 1]
    fx_ref = float(K[0, 0].item())
    fy_ref = float(K[1, 1].item())
    cx = float(K[0, 2].item())
    cy = float(K[1, 2].item())

    X = pts[..., 0]
    Y = pts[..., 1]
    Z = pts[..., 2]
    finite = torch.isfinite(pts).all(dim=-1)
    base_valid = finite & (Z.abs() > eps)
    if valid_mask_t is not None:
        base_valid = base_valid & valid_mask_t

    u_hat = fx_ref * X / Z + cx
    v_hat = fy_ref * Y / Z + cy
    reproj_err = torch.full((H, W), float("nan"), dtype=torch.float32)
    reproj_err[base_valid] = torch.sqrt((u_hat[base_valid] - u[base_valid]).square() + (v_hat[base_valid] - v[base_valid]).square())

    fx_valid = base_valid & (X.abs() > eps) & ((u - cx).abs() >= float(vote_offset_min_px))
    fy_valid = base_valid & (Y.abs() > eps) & ((v - cy).abs() >= float(vote_offset_min_px))

    fx_vote = torch.full((H, W), float("nan"), dtype=torch.float32)
    fy_vote = torch.full((H, W), float("nan"), dtype=torch.float32)
    fx_vote[fx_valid] = ((u[fx_valid] - cx) * Z[fx_valid]) / X[fx_valid]
    fy_vote[fy_valid] = ((v[fy_valid] - cy) * Z[fy_valid]) / Y[fy_valid]

    fx_rel_pct = torch.full((H, W), float("nan"), dtype=torch.float32)
    fy_rel_pct = torch.full((H, W), float("nan"), dtype=torch.float32)
    if abs(fx_ref) > eps:
        fx_rel_pct[fx_valid] = 100.0 * (fx_vote[fx_valid] / float(fx_ref) - 1.0)
    if abs(fy_ref) > eps:
        fy_rel_pct[fy_valid] = 100.0 * (fy_vote[fy_valid] / float(fy_ref) - 1.0)

    fx_abs_rel_pct = fx_rel_pct.abs()
    fy_abs_rel_pct = fy_rel_pct.abs()

    reproj_np = reproj_err.cpu().numpy().astype(np.float32, copy=False)
    fx_rel_np = fx_rel_pct.cpu().numpy().astype(np.float32, copy=False)
    fy_rel_np = fy_rel_pct.cpu().numpy().astype(np.float32, copy=False)
    fx_abs_rel_np = fx_abs_rel_pct.cpu().numpy().astype(np.float32, copy=False)
    fy_abs_rel_np = fy_abs_rel_pct.cpu().numpy().astype(np.float32, copy=False)
    fx_vote_np = fx_vote.cpu().numpy().astype(np.float32, copy=False)
    fy_vote_np = fy_vote.cpu().numpy().astype(np.float32, copy=False)
    base_valid_np = base_valid.cpu().numpy().astype(bool, copy=False)
    fx_valid_np = fx_valid.cpu().numpy().astype(bool, copy=False)
    fy_valid_np = fy_valid.cpu().numpy().astype(bool, copy=False)
    support_np = None if support_mask_t is None else support_mask_t.cpu().numpy().astype(bool, copy=False)
    outside_support_np = None if support_np is None else (base_valid_np & ~support_np)

    stats: Dict[str, float] = {
        "ref/fx": fx_ref,
        "ref/fy": fy_ref,
        "ref/cx": cx,
        "ref/cy": cy,
        "all/pred_valid_count": float(base_valid_np.sum()),
        "all/fx_vote_valid_count": float(fx_valid_np.sum()),
        "all/fy_vote_valid_count": float(fy_valid_np.sum()),
    }
    stats.update(_masked_stats(reproj_np, base_valid_np, "all/reproj_px"))
    stats.update(_masked_stats(fx_rel_np, fx_valid_np, "all/fx_rel_pct"))
    stats.update(_masked_stats(fy_rel_np, fy_valid_np, "all/fy_rel_pct"))
    stats.update(_masked_stats(fx_abs_rel_np, fx_valid_np, "all/fx_abs_rel_pct"))
    stats.update(_masked_stats(fy_abs_rel_np, fy_valid_np, "all/fy_abs_rel_pct"))
    if np.any(fx_valid_np):
        stats["all/fx_vote_median"] = float(np.nanmedian(fx_vote_np[fx_valid_np]))
    else:
        stats["all/fx_vote_median"] = float("nan")
    if np.any(fy_valid_np):
        stats["all/fy_vote_median"] = float(np.nanmedian(fy_vote_np[fy_valid_np]))
    else:
        stats["all/fy_vote_median"] = float("nan")

    if support_np is not None:
        support_reproj = base_valid_np & support_np
        support_fx = fx_valid_np & support_np
        support_fy = fy_valid_np & support_np
        stats["support/count"] = float(support_np.sum())
        stats.update(_masked_stats(reproj_np, support_reproj, "support/reproj_px"))
        stats.update(_masked_stats(fx_rel_np, support_fx, "support/fx_rel_pct"))
        stats.update(_masked_stats(fy_rel_np, support_fy, "support/fy_rel_pct"))
        stats.update(_masked_stats(fx_abs_rel_np, support_fx, "support/fx_abs_rel_pct"))
        stats.update(_masked_stats(fy_abs_rel_np, support_fy, "support/fy_abs_rel_pct"))

        outside_fx = fx_valid_np & outside_support_np
        outside_fy = fy_valid_np & outside_support_np
        stats["outside_support/count"] = float(outside_support_np.sum())
        stats.update(_masked_stats(reproj_np, outside_support_np, "outside_support/reproj_px"))
        stats.update(_masked_stats(fx_rel_np, outside_fx, "outside_support/fx_rel_pct"))
        stats.update(_masked_stats(fy_rel_np, outside_fy, "outside_support/fy_rel_pct"))
        stats.update(_masked_stats(fx_abs_rel_np, outside_fx, "outside_support/fx_abs_rel_pct"))
        stats.update(_masked_stats(fy_abs_rel_np, outside_fy, "outside_support/fy_abs_rel_pct"))

    return {
        "stats": stats,
        "reproj_err_px": reproj_np,
        "fx_rel_pct": fx_rel_np,
        "fy_rel_pct": fy_rel_np,
        "fx_vote": fx_vote_np,
        "fy_vote": fy_vote_np,
        "base_valid": base_valid_np,
        "fx_valid": fx_valid_np,
        "fy_valid": fy_valid_np,
        "support_mask": support_np,
    }


def scalar_map_to_rgb(
        values: np.ndarray,
        *,
        valid_mask: np.ndarray | None,
        cmap: str,
        vmin: float,
        vmax: float,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    out = np.zeros(arr.shape + (3,), dtype=np.uint8)
    if valid_mask is None:
        valid = np.isfinite(arr)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    if not np.any(valid):
        return out
    denom = max(float(vmax) - float(vmin), 1e-12)
    norm = np.clip((arr - float(vmin)) / denom, 0.0, 1.0)
    rgb = (plt.get_cmap(cmap)(np.nan_to_num(norm, nan=0.0))[..., :3] * 255.0).astype(np.uint8)
    out[valid] = rgb[valid]
    return out


def blend_heatmap_on_rgb(
        rgb_u8: np.ndarray,
        heat_u8: np.ndarray,
        *,
        valid_mask: np.ndarray,
        alpha: float = 0.60,
) -> np.ndarray:
    base = np.asarray(rgb_u8, dtype=np.uint8).copy()
    if base.ndim != 3 or base.shape[-1] != 3:
        raise AssertionError(f"rgb_u8 must be [H,W,3], got {tuple(base.shape)}")
    heat = np.asarray(heat_u8, dtype=np.uint8)
    if heat.shape != base.shape:
        raise AssertionError(f"heat_u8 shape mismatch: {tuple(heat.shape)} vs {tuple(base.shape)}")
    mask = np.asarray(valid_mask, dtype=bool)
    out = base.astype(np.float32)
    out[mask] = (1.0 - float(alpha)) * out[mask] + float(alpha) * heat.astype(np.float32)[mask]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def support_mask_to_rgb(support_mask: np.ndarray | None, *, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape + (3,), dtype=np.uint8)
    if support_mask is None:
        return out
    support = np.asarray(support_mask, dtype=bool)
    out[support] = np.array([80, 255, 120], dtype=np.uint8)
    return out


def _pct_tag(limit_pct: float) -> str:
    v = float(limit_pct)
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}p"
    return f"{v:g}p".replace(".", "d")


def _px_tag(limit_px: float) -> str:
    v = float(limit_px)
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}px"
    return f"{v:g}px".replace(".", "d")


def build_intrinsics_consistency_visuals(
        *,
        points_cam: torch.Tensor | np.ndarray,
        intrinsics: torch.Tensor | np.ndarray,
        rgb_u8: np.ndarray | None = None,
        support_mask: torch.Tensor | np.ndarray | None = None,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        vote_offset_min_px: float = 4.0,
) -> Dict[str, Any]:
    analysis = analyze_camera_frame_pointmap(
        points_cam,
        intrinsics,
        support_mask=support_mask,
        valid_mask=valid_mask,
        vote_offset_min_px=float(vote_offset_min_px),
    )
    visuals: Dict[str, Any] = {
        **analysis,
    }
    fx_fy_limits = [2.0, 5.0, 20.0]
    reproj_limits = [1.0, 5.0, 20.0]
    for lim in fx_fy_limits:
        tag = _pct_tag(lim)
        fx_rgb = scalar_map_to_rgb(
            analysis["fx_rel_pct"],
            valid_mask=analysis["fx_valid"],
            cmap="coolwarm",
            vmin=-float(lim),
            vmax=float(lim),
        )
        fy_rgb = scalar_map_to_rgb(
            analysis["fy_rel_pct"],
            valid_mask=analysis["fy_valid"],
            cmap="coolwarm",
            vmin=-float(lim),
            vmax=float(lim),
        )
        visuals[f"fx_rel_rgb_{tag}"] = fx_rgb
        visuals[f"fy_rel_rgb_{tag}"] = fy_rgb
        if rgb_u8 is not None:
            visuals[f"fx_rel_overlay_{tag}"] = blend_heatmap_on_rgb(rgb_u8, fx_rgb, valid_mask=analysis["fx_valid"])
            visuals[f"fy_rel_overlay_{tag}"] = blend_heatmap_on_rgb(rgb_u8, fy_rgb, valid_mask=analysis["fy_valid"])

    for lim in reproj_limits:
        tag = _px_tag(lim)
        reproj_rgb = scalar_map_to_rgb(
            analysis["reproj_err_px"],
            valid_mask=analysis["base_valid"],
            cmap="turbo",
            vmin=0.0,
            vmax=float(lim),
        )
        visuals[f"reproj_rgb_{tag}"] = reproj_rgb
        if rgb_u8 is not None:
            visuals[f"reproj_overlay_{tag}"] = blend_heatmap_on_rgb(
                rgb_u8,
                reproj_rgb,
                valid_mask=analysis["base_valid"],
            )

    return visuals


def analyze_multiview_world_pointmaps(
        *,
        points_world: torch.Tensor | np.ndarray,
        extrinsics_w2c: torch.Tensor | np.ndarray,
        intrinsics: torch.Tensor | np.ndarray,
        rgb_images_u8: np.ndarray | None = None,
        support_mask: torch.Tensor | np.ndarray | None = None,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        vote_offset_min_px: float = 4.0,
        build_visuals: bool = False,
) -> List[Dict[str, Any]]:
    pts_cam = pointmap_world_to_camera(points_world, extrinsics_w2c)
    pts_cam_t = _as_torch_float(pts_cam, ndim=4)
    intr_t = _as_torch_float(intrinsics, ndim=3)
    V = int(pts_cam_t.shape[0])
    support_t = _as_torch_bool(support_mask, shape=tuple(pts_cam_t.shape[:3])) if support_mask is not None else None
    valid_t = _as_torch_bool(valid_mask, shape=tuple(pts_cam_t.shape[:3])) if valid_mask is not None else None
    rgb_np = None if rgb_images_u8 is None else np.asarray(rgb_images_u8, dtype=np.uint8)
    out: List[Dict[str, Any]] = []
    for v in range(V):
        if build_visuals:
            out.append(
                build_intrinsics_consistency_visuals(
                    points_cam=pts_cam_t[v],
                    intrinsics=intr_t[v],
                    rgb_u8=None if rgb_np is None else rgb_np[v],
                    support_mask=None if support_t is None else support_t[v],
                    valid_mask=None if valid_t is None else valid_t[v],
                    vote_offset_min_px=float(vote_offset_min_px),
                )
            )
        else:
            out.append(
                analyze_camera_frame_pointmap(
                    pts_cam_t[v],
                    intr_t[v],
                    support_mask=None if support_t is None else support_t[v],
                    valid_mask=None if valid_t is None else valid_t[v],
                    vote_offset_min_px=float(vote_offset_min_px),
                )
            )
    return out


def summarize_multiview_intrinsics_consistency(view_analyses: List[Dict[str, Any]]) -> Dict[str, float]:
    if len(view_analyses) == 0:
        return {}
    keys = [
        "all/reproj_px/median",
        "all/reproj_px/p90",
        "all/fx_abs_rel_pct/median",
        "all/fy_abs_rel_pct/median",
        "support/reproj_px/median",
        "support/fx_abs_rel_pct/median",
        "support/fy_abs_rel_pct/median",
        "outside_support/reproj_px/median",
        "outside_support/fx_abs_rel_pct/median",
        "outside_support/fy_abs_rel_pct/median",
    ]
    out: Dict[str, float] = {}
    for key in keys:
        vals = []
        for view_analysis in view_analyses:
            val = view_analysis["stats"].get(key)
            if val is None:
                continue
            if np.isfinite(val):
                vals.append(float(val))
        if len(vals) > 0:
            out[f"intrinsics_self/{key}"] = float(np.mean(vals))
    return out
