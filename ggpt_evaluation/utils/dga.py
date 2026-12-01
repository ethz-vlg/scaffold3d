from __future__ import annotations

import contextlib
import os
import zlib
from typing import Any, Dict

import torch

import dust3r.cloud_opt.init_im_poses as init_fun
from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
from dust3r.cloud_opt.commons import cosine_schedule, linear_schedule
from dust3r.cloud_opt.modular_optimizer import ModularPointCloudOptimizer
from dust3r.optim_factory import adjust_learning_rate_by_lr
from dust3r.utils.geometry import inv, normalize_centered_intrinsics_to_opencv


def stable_dga_seed(*parts: Any) -> int:
    text = "::".join(str(part) for part in parts)
    return int(zlib.crc32(text.encode("utf-8")) & 0x7FFFFFFF)


@contextlib.contextmanager
def deterministic_dga_rng(seed: int | None, *, device: torch.device | str | None = None):
    if seed is None:
        yield
        return
    dev = torch.device(device) if device is not None else None
    cuda_devices = None
    if dev is not None and dev.type == "cuda":
        cuda_devices = [torch.cuda.current_device() if dev.index is None else int(dev.index)]
    # Cloud-opt creates random latent depth/pose parameters before MST or
    # fixed-camera initialization. Keep that randomness local to the scene so
    # eval scores do not depend on the order in which scenes were processed.
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed) & 0x7FFFFFFF)
        yield


def _ensure_w2c_4x4(extrinsics: torch.Tensor) -> torch.Tensor:
    if not isinstance(extrinsics, torch.Tensor):
        raise TypeError(f"extrinsics must be a tensor, got {type(extrinsics)}")
    if extrinsics.ndim != 3:
        raise AssertionError(f"extrinsics must be [V,3,4] or [V,4,4], got {tuple(extrinsics.shape)}")
    if extrinsics.shape[1:] == (4, 4):
        return extrinsics.detach().cpu().float()
    if extrinsics.shape[1:] == (3, 4):
        out = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(extrinsics.shape[0], 1, 1)
        out[:, :3, :] = extrinsics.detach().cpu().float()
        return out
    raise AssertionError(f"extrinsics must be [V,3,4] or [V,4,4], got {tuple(extrinsics.shape)}")


def _as_edge_point_tensor(x: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(x)}")
    if x.ndim == 4:
        if x.shape[0] != 1:
            raise AssertionError(f"{name} must have batch size 1, got {tuple(x.shape)}")
        x = x[0]
    if x.ndim != 3 or x.shape[-1] != 3:
        raise AssertionError(f"{name} must be [H,W,3], got {tuple(x.shape)}")
    return x.detach().cpu().float()


def _as_edge_conf_tensor(x: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(x)}")
    if x.ndim == 4:
        if x.shape[0] != 1:
            raise AssertionError(f"{name} must have batch size 1, got {tuple(x.shape)}")
        x = x[0]
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2:
        raise AssertionError(f"{name} must be [H,W] or [H,W,1], got {tuple(x.shape)}")
    return x.detach().cpu().float()


def _opencv_to_cloud_opt_intrinsics(intrinsics: torch.Tensor) -> torch.Tensor:
    if not isinstance(intrinsics, torch.Tensor):
        raise TypeError(f"intrinsics must be a tensor, got {type(intrinsics)}")
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise AssertionError(f"intrinsics must be [V,3,3], got {tuple(intrinsics.shape)}")
    out = intrinsics.detach().cpu().float().clone()
    out[:, 0, 2] += 0.5
    out[:, 1, 2] += 0.5
    return out


def _apply_support_to_conf(conf: torch.Tensor, support_mask: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return conf
    if conf.shape != support_mask.shape:
        raise AssertionError(f"support/conf shape mismatch: {tuple(support_mask.shape)} vs {tuple(conf.shape)}")
    support = support_mask.detach().cpu().bool()
    out = conf.detach().cpu().float().clone()
    if mode == "zero":
        out[~support] = 0.0
        return out
    if mode == "min":
        inside = out[support & torch.isfinite(out)]
        floor = float(inside.min().item()) if inside.numel() > 0 else 0.0
        out[~support] = floor
        return out
    raise AssertionError(f"Unsupported conf support mode: {mode!r}")


def _build_dust3r_output_from_pair_preds(
        *,
        pair_preds: Dict[tuple[int, int], Dict[str, torch.Tensor]],
        dlt_mask_internal: torch.Tensor | None,
        conf_guidance_mode: str,
) -> Dict[str, Any]:
    if len(pair_preds) == 0:
        raise AssertionError("DGA requires non-empty pair_preds.")
    if dlt_mask_internal is not None:
        if dlt_mask_internal.ndim != 3:
            raise AssertionError(f"dlt_mask_internal must be [V,H,W], got {tuple(dlt_mask_internal.shape)}")
        dlt_mask_internal = dlt_mask_internal.detach().cpu().bool()

    edge_i = []
    edge_j = []
    pred1_pts = []
    pred2_pts = []
    pred1_conf = []
    pred2_conf = []
    for i, j in sorted(pair_preds.keys()):
        pair = pair_preds[(i, j)]
        edge_i.extend([int(i), int(j)])
        edge_j.extend([int(j), int(i)])

        pred1_pts.append(_as_edge_point_tensor(pair["X11"], f"pair[{(i, j)}].X11"))
        pred2_pts.append(_as_edge_point_tensor(pair["X21"], f"pair[{(i, j)}].X21"))
        conf11 = _as_edge_conf_tensor(pair["C11"], f"pair[{(i, j)}].C11")
        conf21 = _as_edge_conf_tensor(pair["C21"], f"pair[{(i, j)}].C21")
        if dlt_mask_internal is not None:
            conf11 = _apply_support_to_conf(conf11, dlt_mask_internal[int(i)], conf_guidance_mode)
            conf21 = _apply_support_to_conf(conf21, dlt_mask_internal[int(j)], conf_guidance_mode)
        pred1_conf.append(conf11)
        pred2_conf.append(conf21)

        pred1_pts.append(_as_edge_point_tensor(pair["X22"], f"pair[{(i, j)}].X22"))
        pred2_pts.append(_as_edge_point_tensor(pair["X12"], f"pair[{(i, j)}].X12"))
        conf22 = _as_edge_conf_tensor(pair["C22"], f"pair[{(i, j)}].C22")
        conf12 = _as_edge_conf_tensor(pair["C12"], f"pair[{(i, j)}].C12")
        if dlt_mask_internal is not None:
            conf22 = _apply_support_to_conf(conf22, dlt_mask_internal[int(j)], conf_guidance_mode)
            conf12 = _apply_support_to_conf(conf12, dlt_mask_internal[int(i)], conf_guidance_mode)
        pred1_conf.append(conf22)
        pred2_conf.append(conf12)

    return {
        "view1": {"idx": edge_i},
        "view2": {"idx": edge_j},
        "pred1": {
            "pts3d": torch.stack(pred1_pts, dim=0),
            "conf": torch.stack(pred1_conf, dim=0),
        },
        "pred2": {
            "pts3d_in_other_view": torch.stack(pred2_pts, dim=0),
            "conf": torch.stack(pred2_conf, dim=0),
        },
    }


def _compute_dlt_anchor_loss(
        scene: ModularPointCloudOptimizer,
        dlt_points_internal: torch.Tensor,
        dlt_mask_internal: torch.Tensor,
        dlt_scores_internal: torch.Tensor | None,
) -> torch.Tensor:
    pts3d = scene.get_pts3d()
    if len(pts3d) != int(dlt_points_internal.shape[0]):
        raise AssertionError(
            f"DLT anchor view count mismatch: {len(pts3d)} vs {tuple(dlt_points_internal.shape)}"
        )
    total = None
    weight_sum = None
    for v, pts_v in enumerate(pts3d):
        tgt_v = dlt_points_internal[v].to(device=pts_v.device, dtype=pts_v.dtype)
        msk_v = dlt_mask_internal[v].to(device=pts_v.device, dtype=torch.bool)
        score_v = None
        if dlt_scores_internal is not None:
            score_v = dlt_scores_internal[v].to(device=pts_v.device, dtype=pts_v.dtype)
        msk_v = msk_v & torch.isfinite(pts_v).all(dim=-1) & torch.isfinite(tgt_v).all(dim=-1)
        if score_v is not None:
            msk_v = msk_v & torch.isfinite(score_v)
        if bool(msk_v.any()) is False:
            continue
        diff = pts_v[msk_v] - tgt_v[msk_v]
        per = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
        if score_v is not None:
            w = torch.clamp(score_v[msk_v], min=0.0)
        else:
            w = torch.ones_like(per)
        if total is None:
            total = (per * w).sum()
            weight_sum = w.sum()
        else:
            total = total + (per * w).sum()
            weight_sum = weight_sum + w.sum()
    if total is None or weight_sum is None or float(weight_sum.item()) <= 0.0:
        return dlt_points_internal.new_tensor(0.0)
    return total / weight_sum.clamp_min(1e-12)


def _dga_debug_rrd_path() -> str | None:
    value = os.getenv("GGPT_DGA_DEBUG_RRD", "")
    value = str(value).strip()
    return value or None


def _dga_debug_every() -> int:
    return int(os.getenv("GGPT_DGA_DEBUG_EVERY", "20"))


def _dga_debug_schedule() -> str:
    return str(os.getenv("GGPT_DGA_DEBUG_SCHEDULE", "every")).strip().lower()


def _should_log_dga_debug_step(step: int, niter: int) -> bool:
    step = int(step)
    niter = int(niter)
    if step <= 0 or step >= niter:
        return True
    mode = _dga_debug_schedule()
    if mode in {"website_light", "web_light", "light"}:
        # Website RRDs need to stay small enough for the hosted Rerun viewer:
        # show the early convergence densely, then thin the stable tail.
        progress = float(step) / float(max(niter, 1))
        if progress <= 0.10:
            return True
        if progress <= 0.20:
            return step % 2 == 0
        return step % 10 == 0
    if mode in {"adaptive", "percent", "percent_dense_tail", "progressive"}:
        # Keep the beginning dense, then thin the tail by progress percentage.
        # For 300 DGA steps this logs 1..90, every 2nd until 180, then every 4th.
        progress = float(step) / float(max(niter, 1))
        if progress <= 0.30:
            return True
        if progress <= 0.60:
            return step % 2 == 0
        return step % 4 == 0
    if mode in {"triangular", "cumulative", "pleasant"}:
        # Log 0, 1, 3, 6, 10, 15, ... . This keeps the visually unstable
        # beginning dense while spacing later frames increasingly far apart.
        k = int(((8 * step + 1) ** 0.5 - 1) / 2)
        return k * (k + 1) // 2 == step
    return (step % _dga_debug_every()) == 0


def _dga_debug_max_points() -> int:
    return int(os.getenv("GGPT_DGA_DEBUG_MAX_POINTS", "50000"))


def _dga_debug_max_lines() -> int:
    return int(os.getenv("GGPT_DGA_DEBUG_MAX_LINES", str(_dga_debug_max_points())))


def _dga_debug_error_max_cm() -> float:
    return float(os.getenv("GGPT_DGA_DEBUG_ERROR_MAX_CM", "10.0"))


def _dga_debug_umeyama_max_error() -> float:
    return float(os.getenv("GGPT_DGA_DEBUG_UMEYAMA_MAX_ERROR", "0.03"))


def _align_debug_points_to_gt(
        points_internal: torch.Tensor,
        mask_internal: torch.Tensor,
        *,
        gt_points_internal: torch.Tensor,
        gt_mask_internal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ggpt_evaluation.metrics import umeyama_alignment

    pts = points_internal.detach().cpu().float()
    gt = gt_points_internal.detach().cpu().float()
    valid = (
            mask_internal.detach().cpu().bool()
            & gt_mask_internal.detach().cpu().bool()
            & torch.isfinite(pts).all(dim=-1)
            & torch.isfinite(gt).all(dim=-1)
    )
    if gt.shape != pts.shape or gt_mask_internal.shape != valid.shape:
        raise AssertionError(
            f"DGA debug GT shape mismatch: pred={tuple(pts.shape)} mask={tuple(valid.shape)} "
            f"gt={tuple(gt.shape)} gt_mask={tuple(gt_mask_internal.shape)}"
        )
    if int(valid.sum().item()) < 3:
        raise AssertionError(f"DGA debug Umeyama alignment needs at least 3 valid points, got {int(valid.sum().item())}.")
    aligned, sim3_mat = umeyama_alignment(
        B=gt,
        A=pts,
        mask=valid,
        max_error=_dga_debug_umeyama_max_error(),
    )
    return aligned.detach().cpu().float(), valid, sim3_mat.detach().cpu().float()


def _apply_sim3_to_points(points: torch.Tensor, sim3_mat: torch.Tensor | None) -> torch.Tensor:
    pts = points.detach().cpu().float()
    if sim3_mat is None:
        return pts
    sim3 = sim3_mat.detach().cpu().float()
    if sim3.shape != (3, 4):
        raise AssertionError(f"Expected Sim3 matrix [3,4], got {tuple(sim3.shape)}")
    pts_flat = pts.reshape(-1, 3)
    pts_h = torch.cat([pts_flat, torch.ones_like(pts_flat[:, :1])], dim=-1)
    out = torch.einsum("ij,nj->ni", sim3, pts_h)
    return out.reshape_as(pts)


def _apply_sim3_to_c2w(c2w: torch.Tensor, sim3_mat: torch.Tensor | None) -> torch.Tensor:
    if sim3_mat is None:
        return c2w
    sim3 = sim3_mat.detach().cpu().float()
    if sim3.shape != (3, 4):
        raise AssertionError(f"Expected Sim3 matrix [3,4], got {tuple(sim3.shape)}")
    a = sim3[:3, :3]
    t = sim3[:3, 3]
    scale = torch.det(a).abs().clamp_min(1e-12).pow(1.0 / 3.0)
    rot = a / scale
    out = c2w.detach().cpu().float().clone()
    out[:, :3, :3] = torch.einsum("ij,vjk->vik", rot, out[:, :3, :3])
    out[:, :3, 3] = torch.einsum("ij,vj->vi", a, out[:, :3, 3]) + t.view(1, 3)
    return out


def _dga_debug_error_rgb(errors_cm) -> torch.Tensor:
    from ggpt_evaluation.utils.io import create_error_map

    colors, _ = create_error_map(
        errors_cm[:, None],
        min_val=0.0,
        max_val=_dga_debug_error_max_cm(),
        cmap="jet",
        unit="cm",
    )
    return torch.from_numpy(colors.astype("uint8", copy=False))


def _collect_debug_points_with_error_colors(
        points_internal: torch.Tensor,
        mask_internal: torch.Tensor,
        conf_internal: torch.Tensor,
        *,
        max_points: int,
        gt_points_internal: torch.Tensor | None,
        gt_mask_internal: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    pts_all = points_internal.detach().cpu().float()
    valid = mask_internal.detach().cpu().bool() & torch.isfinite(pts_all).all(dim=-1)
    sim3_mat = None
    if gt_points_internal is not None and gt_mask_internal is not None:
        pts_aligned, valid, sim3_mat = _align_debug_points_to_gt(
            pts_all,
            valid,
            gt_points_internal=gt_points_internal,
            gt_mask_internal=gt_mask_internal,
        )
        gt = gt_points_internal.detach().cpu().float()
        pts = pts_aligned[valid]
        errors_cm = torch.linalg.norm(pts - gt[valid], dim=-1).numpy().astype("float32") * 100.0
        rgb = _dga_debug_error_rgb(errors_cm)
    else:
        pts = pts_all[valid]
        conf = conf_internal.detach().cpu().float()[valid]
        rgb_f = torch.stack([conf, conf, conf], dim=-1).clamp_min(0)
        rgb_f = rgb_f / rgb_f.max().clamp_min(1e-8)
        rgb = (rgb_f * 255.0).clamp(0, 255).to(torch.uint8)
    if int(max_points) > 0 and pts.shape[0] > int(max_points):
        keep = torch.linspace(0, pts.shape[0] - 1, int(max_points)).long()
        pts = pts[keep]
        rgb = rgb[keep]
    return pts.contiguous(), rgb.contiguous(), sim3_mat


def _collect_masked_debug_points(
        points: torch.Tensor,
        mask: torch.Tensor,
        max_points: int,
        scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    pts = points.detach().cpu().float().reshape(-1, 3)
    keep = mask.detach().cpu().bool().reshape(-1) & torch.isfinite(pts).all(dim=-1)
    score_out = None
    if scores is not None:
        score_flat = scores.detach().cpu().float().reshape(-1)
        keep = keep & torch.isfinite(score_flat)
        score_out = score_flat[keep]
    pts = pts[keep]
    if int(max_points) > 0 and pts.shape[0] > int(max_points):
        idx = torch.linspace(0, pts.shape[0] - 1, int(max_points)).long()
        pts = pts[idx]
        if score_out is not None:
            score_out = score_out[idx]
    return pts.contiguous(), None if score_out is None else score_out.contiguous()


def _collect_gtmasked_scaffold_debug_points(
        *,
        scaffold_points: torch.Tensor,
        scaffold_mask: torch.Tensor,
        gt_points: torch.Tensor,
        gt_mask: torch.Tensor,
        max_points: int,
        scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if scaffold_points.shape != gt_points.shape:
        raise AssertionError(
            f"scaffold/GT point shape mismatch: {tuple(scaffold_points.shape)} vs {tuple(gt_points.shape)}"
        )
    if scaffold_mask.shape != gt_mask.shape or scaffold_mask.shape != scaffold_points.shape[:3]:
        raise AssertionError(
            f"scaffold/GT mask shape mismatch: scaffold_mask={tuple(scaffold_mask.shape)} "
            f"gt_mask={tuple(gt_mask.shape)} points={tuple(scaffold_points.shape)}"
        )
    scaffold = scaffold_points.detach().cpu().float()
    gt = gt_points.detach().cpu().float()
    keep = (
            scaffold_mask.detach().cpu().bool()
            & gt_mask.detach().cpu().bool()
            & torch.isfinite(scaffold).all(dim=-1)
            & torch.isfinite(gt).all(dim=-1)
    )
    score_out = None
    if scores is not None:
        score_flat = scores.detach().cpu().float().reshape(-1)
        if tuple(scores.shape) != tuple(scaffold_mask.shape):
            raise AssertionError(f"scaffold score shape mismatch: {tuple(scores.shape)} vs {tuple(scaffold_mask.shape)}")
        keep_flat = keep.reshape(-1) & torch.isfinite(score_flat)
        score_out = score_flat[keep_flat]
        scaffold_pts = scaffold.reshape(-1, 3)[keep_flat]
        gt_pts = gt.reshape(-1, 3)[keep_flat]
    else:
        scaffold_pts = scaffold[keep]
        gt_pts = gt[keep]
    if scaffold_pts.numel() == 0:
        return (
            torch.zeros((0, 3), dtype=torch.float32),
            None if score_out is None else torch.zeros((0,), dtype=torch.float32),
            torch.zeros((0, 3), dtype=torch.uint8),
        )
    errors_cm = torch.linalg.norm(scaffold_pts - gt_pts, dim=-1).numpy().astype("float32") * 100.0
    if int(max_points) > 0 and scaffold_pts.shape[0] > int(max_points):
        idx = torch.linspace(0, scaffold_pts.shape[0] - 1, int(max_points)).long()
        scaffold_pts = scaffold_pts[idx]
        errors_cm = errors_cm[idx.numpy()]
        if score_out is not None:
            score_out = score_out[idx]
    error_rgb = _dga_debug_error_rgb(errors_cm)
    return scaffold_pts.contiguous(), None if score_out is None else score_out.contiguous(), error_rgb.contiguous()


def _collect_pred_to_scaffold_lines(
        *,
        pred_points_internal: torch.Tensor,
        pred_mask_internal: torch.Tensor,
        dlt_points_internal: torch.Tensor,
        dlt_mask_internal: torch.Tensor,
        sim3_internal_to_log: torch.Tensor | None,
        max_lines: int,
) -> torch.Tensor:
    pred = _apply_sim3_to_points(pred_points_internal, sim3_internal_to_log)
    dlt = _apply_sim3_to_points(dlt_points_internal, sim3_internal_to_log)
    keep = (
            pred_mask_internal.detach().cpu().bool()
            & dlt_mask_internal.detach().cpu().bool()
            & torch.isfinite(pred).all(dim=-1)
            & torch.isfinite(dlt).all(dim=-1)
    )
    pred_pts = pred[keep].reshape(-1, 3)
    dlt_pts = dlt[keep].reshape(-1, 3)
    if int(max_lines) > 0 and pred_pts.shape[0] > int(max_lines):
        idx = torch.linspace(0, pred_pts.shape[0] - 1, int(max_lines)).long()
        pred_pts = pred_pts[idx]
        dlt_pts = dlt_pts[idx]
    if pred_pts.numel() == 0:
        return torch.zeros((0, 2, 3), dtype=torch.float32)
    return torch.stack([pred_pts, dlt_pts], dim=1).contiguous()


def _score_to_cyan_rgb(scores: torch.Tensor | None, n_points: int) -> torch.Tensor:
    if scores is None or scores.numel() == 0:
        return torch.tensor([90, 220, 255], dtype=torch.uint8).view(1, 3).repeat(int(n_points), 1)
    s = scores.detach().cpu().float().clamp_min(0)
    s = s / s.max().clamp_min(1e-8)
    rgb = torch.stack([
        55.0 + 90.0 * s,
        140.0 + 115.0 * s,
        torch.full_like(s, 255.0),
    ], dim=-1)
    return rgb.clamp(0, 255).to(torch.uint8)


def _log_dga_debug_cameras(
        rr: Any,
        out: Dict[str, torch.Tensor],
        *,
        image_hw: tuple[int, int] | None,
        sim3_internal_to_log: torch.Tensor | None = None,
        images_internal: torch.Tensor | None = None,
        static: bool = False,
) -> None:
    intr = out["camera_intrinsics_internal"].detach().cpu().float()
    c2w = _apply_sim3_to_c2w(inv(out["camera_extrinsics_w2c"].detach().cpu().float()), sim3_internal_to_log)
    centers = c2w[:, :3, 3].detach().cpu().numpy()
    colors = torch.tensor([[255, 206, 93]], dtype=torch.uint8).repeat(centers.shape[0], 1).numpy()
    rr.log("dga/cameras/centers", rr.Points3D(centers, colors=colors, radii=0.02), static=static)
    height, width = image_hw if image_hw is not None else (1, 1)
    images_u8 = None
    if images_internal is not None:
        images_u8 = images_internal.detach().cpu()
        if images_u8.ndim != 4 or images_u8.shape[-1] != 3:
            raise AssertionError(f"images_internal must be [V,H,W,3], got {tuple(images_u8.shape)}")
        if images_u8.dtype != torch.uint8:
            images_u8 = (images_u8.float().clamp(0.0, 1.0) * 255.0).round().clamp(0, 255).to(torch.uint8)
        if images_u8.shape[0] != intr.shape[0]:
            raise AssertionError(f"camera/image view mismatch: images={images_u8.shape[0]} intr={intr.shape[0]}")
        height = int(images_u8.shape[1])
        width = int(images_u8.shape[2])
    for view_idx in range(int(intr.shape[0])):
        view_path = f"dga/cameras/view_{view_idx:02d}"
        if images_u8 is not None:
            rr.log(f"{view_path}/rgb", rr.Image(images_u8[view_idx].numpy()))
        rr.log(
            view_path,
            rr.Pinhole(
                image_from_camera=intr[view_idx].numpy(),
                width=int(width),
                height=int(height),
            ),
            static=static,
        )
        rr.log(
            view_path,
            rr.Transform3D(
                translation=c2w[view_idx, :3, 3].numpy(),
                mat3x3=c2w[view_idx, :3, :3].numpy(),
            ),
            static=static,
        )


def _log_dga_debug_state(
        rr: Any,
        scene: ModularPointCloudOptimizer,
        step: int,
        loss_scene: torch.Tensor,
        loss_anchor: torch.Tensor | None,
        loss_total: torch.Tensor,
        dlt_points_internal: torch.Tensor | None = None,
        dlt_mask_internal: torch.Tensor | None = None,
        dlt_scores_internal: torch.Tensor | None = None,
        gt_points_internal: torch.Tensor | None = None,
        gt_mask_internal: torch.Tensor | None = None,
        images_internal: torch.Tensor | None = None,
        log_static: bool = False,
) -> None:
    if rr is None:
        return
    out = _scene_outputs_to_dict(scene)
    pts, rgb, point_sim3 = _collect_debug_points_with_error_colors(
        out["points_internal"],
        out["mask_internal"],
        out["conf_internal"],
        max_points=_dga_debug_max_points(),
        gt_points_internal=gt_points_internal,
        gt_mask_internal=gt_mask_internal,
    )
    rr.set_time_sequence("dga_step", int(step))
    rr.log("dga/meta", rr.TextDocument(
        f"step={int(step)} "
        f"loss_scene={float(loss_scene.detach().cpu().item()):.6f} "
        f"loss_anchor={0.0 if loss_anchor is None else float(loss_anchor.detach().cpu().item()):.6f} "
        f"loss_total={float(loss_total.detach().cpu().item()):.6f}"
    ))
    if pts.numel() > 0:
        rr.log("dga/points", rr.Points3D(pts.numpy(), colors=rgb.numpy()))
    if dlt_points_internal is not None and dlt_mask_internal is not None:
        lines = _collect_pred_to_scaffold_lines(
            pred_points_internal=out["points_internal"],
            pred_mask_internal=out["mask_internal"],
            dlt_points_internal=dlt_points_internal,
            dlt_mask_internal=dlt_mask_internal,
            sim3_internal_to_log=point_sim3,
            max_lines=_dga_debug_max_lines(),
        )
        if lines.numel() > 0:
            line_colors = torch.tensor([[0, 255, 80]], dtype=torch.uint8).repeat(lines.shape[0], 1)
            rr.log(
                "dga/pred_to_scaffold_lines",
                rr.LineStrips3D(lines.numpy(), colors=line_colors.numpy(), radii=0.0006),
            )
    image_hw = None
    if dlt_mask_internal is not None and dlt_mask_internal.ndim == 3:
        image_hw = (int(dlt_mask_internal.shape[1]), int(dlt_mask_internal.shape[2]))
    if log_static:
        static_sim3 = point_sim3
        static_dlt_points = dlt_points_internal
        static_dlt_mask = dlt_mask_internal
        if dlt_points_internal is not None and dlt_mask_internal is not None and static_sim3 is not None:
            static_dlt_points = _apply_sim3_to_points(dlt_points_internal, static_sim3)
            static_dlt_mask = dlt_mask_internal
        _log_dga_debug_cameras(
            rr,
            out,
            image_hw=image_hw,
            sim3_internal_to_log=static_sim3,
            images_internal=images_internal,
            static=True,
        )
    if log_static and static_dlt_points is not None and static_dlt_mask is not None:
        anchor_pts, anchor_scores = _collect_masked_debug_points(
            static_dlt_points,
            static_dlt_mask,
            _dga_debug_max_points(),
            scores=dlt_scores_internal,
        )
        if anchor_pts.numel() > 0:
            rr.log(
                "dga/scaffold_anchors",
                rr.Points3D(
                    anchor_pts.numpy(),
                    colors=_score_to_cyan_rgb(anchor_scores, int(anchor_pts.shape[0])).numpy(),
                    radii=0.006,
                ),
                static=True,
            )
        if gt_points_internal is not None and gt_mask_internal is not None:
            anchor_gt_pts, anchor_gt_scores, anchor_gt_error_rgb = _collect_gtmasked_scaffold_debug_points(
                scaffold_points=static_dlt_points,
                scaffold_mask=static_dlt_mask,
                gt_points=gt_points_internal,
                gt_mask=gt_mask_internal,
                max_points=_dga_debug_max_points(),
                scores=dlt_scores_internal,
            )
            if anchor_gt_pts.numel() > 0:
                rr.log(
                    "dga/scaffold_anchors__gtmasked",
                    rr.Points3D(
                        anchor_gt_pts.numpy(),
                        colors=_score_to_cyan_rgb(anchor_gt_scores, int(anchor_gt_pts.shape[0])).numpy(),
                        radii=0.006,
                    ),
                    static=True,
                )
                rr.log(
                    "dga/scaffold_errors__gtmasked",
                    rr.Points3D(
                        anchor_gt_pts.numpy(),
                        colors=anchor_gt_error_rgb.numpy(),
                        radii=0.006,
                    ),
                    static=True,
                )


def _run_scene_alignment_with_anchor(
        scene: ModularPointCloudOptimizer,
        *,
        dlt_points_internal: torch.Tensor,
        dlt_mask_internal: torch.Tensor,
        dlt_scores_internal: torch.Tensor | None,
        dlt_anchor_weight: float,
        niter: int,
        lr: float,
        schedule: str,
        lr_min: float,
        dga_debug_rr: Any,
        gt_points_internal: torch.Tensor | None = None,
        gt_mask_internal: torch.Tensor | None = None,
        images_internal: torch.Tensor | None = None,
        niter_pnp: int = 10,
) -> float:
    # Fixed-camera DGA should initialize the latent pointmaps from the already-fixed poses,
    # matching the historical H10 protocol; do not replace this with an MST bootstrap here.
    init_fun.init_from_known_poses(scene, min_conf_thr=scene.min_conf_thr, niter_PnP=int(niter_pnp))
    if os.getenv("GGPT_DGA_RELAX_CAMERAS", "").strip() in ("1", "true", "True"):
        # "Are the fixed SfM cameras limiting?": keep them as the initialization but let the
        # alignment refine them.  Must run after init_from_known_poses, which identifies known
        # poses by requires_grad == False and asserts that all of them are known.
        for _p in scene.im_poses:
            _p.requires_grad_(True)
        for _f in scene.im_focals:
            _f.requires_grad_(True)
    params = [p for p in scene.parameters() if p.requires_grad]
    if len(params) == 0:
        raise AssertionError("No trainable DGA parameters found.")
    optimizer = torch.optim.Adam(params, lr=float(lr), betas=(0.9, 0.9))
    loss = None
    if dga_debug_rr is not None:
        with torch.no_grad():
            loss_scene0 = scene()
            loss_anchor0 = _compute_dlt_anchor_loss(
                scene,
                dlt_points_internal=dlt_points_internal,
                dlt_mask_internal=dlt_mask_internal,
                dlt_scores_internal=dlt_scores_internal,
            )
            _log_dga_debug_state(
                dga_debug_rr,
                scene=scene,
                step=0,
                loss_scene=loss_scene0,
                loss_anchor=loss_anchor0,
                loss_total=loss_scene0 + float(dlt_anchor_weight) * loss_anchor0,
                dlt_points_internal=dlt_points_internal,
                dlt_mask_internal=dlt_mask_internal,
                dlt_scores_internal=dlt_scores_internal,
                gt_points_internal=gt_points_internal,
                gt_mask_internal=gt_mask_internal,
                images_internal=images_internal,
                log_static=True,
            )
    for cur_iter in range(int(niter)):
        t = 0.0 if int(niter) <= 1 else float(cur_iter) / float(int(niter) - 1)
        if schedule == "cosine":
            cur_lr = cosine_schedule(t, float(lr), float(lr_min))
        elif schedule == "linear":
            cur_lr = linear_schedule(t, float(lr), float(lr_min))
        else:
            raise AssertionError(f"Unsupported DGA schedule: {schedule!r}")
        adjust_learning_rate_by_lr(optimizer, cur_lr)
        optimizer.zero_grad()
        loss_scene = scene()
        loss_anchor = _compute_dlt_anchor_loss(
            scene,
            dlt_points_internal=dlt_points_internal,
            dlt_mask_internal=dlt_mask_internal,
            dlt_scores_internal=dlt_scores_internal,
        )
        loss = loss_scene + float(dlt_anchor_weight) * loss_anchor
        loss.backward()
        optimizer.step()
        if dga_debug_rr is not None and _should_log_dga_debug_step(cur_iter + 1, int(niter)):
            with torch.no_grad():
                _log_dga_debug_state(
                    dga_debug_rr,
                    scene=scene,
                    step=int(cur_iter + 1),
                    loss_scene=loss_scene,
                    loss_anchor=loss_anchor,
                    loss_total=loss,
                    dlt_points_internal=dlt_points_internal,
                    dlt_mask_internal=dlt_mask_internal,
                    dlt_scores_internal=dlt_scores_internal,
                    gt_points_internal=gt_points_internal,
                    gt_mask_internal=gt_mask_internal,
                )
    if loss is None:
        raise AssertionError("DGA anchor optimization did not run any iterations.")
    return float(loss.detach().cpu().item())


def _run_scene_alignment_no_anchor(
        scene: ModularPointCloudOptimizer,
        *,
        niter: int,
        lr: float,
        schedule: str,
        lr_min: float,
        dga_debug_rr: Any,
        gt_points_internal: torch.Tensor | None = None,
        gt_mask_internal: torch.Tensor | None = None,
        images_internal: torch.Tensor | None = None,
        niter_pnp: int = 10,
) -> float:
    init_fun.init_from_known_poses(scene, min_conf_thr=scene.min_conf_thr, niter_PnP=int(niter_pnp))
    if os.getenv("GGPT_DGA_RELAX_CAMERAS", "").strip() in ("1", "true", "True"):
        # "Are the fixed SfM cameras limiting?": keep them as the initialization but let the
        # alignment refine them.  Must run after init_from_known_poses, which identifies known
        # poses by requires_grad == False and asserts that all of them are known.
        for _p in scene.im_poses:
            _p.requires_grad_(True)
        for _f in scene.im_focals:
            _f.requires_grad_(True)
    params = [p for p in scene.parameters() if p.requires_grad]
    if len(params) == 0:
        raise AssertionError("No trainable DGA parameters found.")
    optimizer = torch.optim.Adam(params, lr=float(lr), betas=(0.9, 0.9))
    loss = None
    if dga_debug_rr is not None:
        with torch.no_grad():
            loss0 = scene()
            _log_dga_debug_state(
                dga_debug_rr,
                scene=scene,
                step=0,
                loss_scene=loss0,
                loss_anchor=None,
                loss_total=loss0,
                gt_points_internal=gt_points_internal,
                gt_mask_internal=gt_mask_internal,
                images_internal=images_internal,
                log_static=True,
            )
    for cur_iter in range(int(niter)):
        t = 0.0 if int(niter) <= 1 else float(cur_iter) / float(int(niter) - 1)
        if schedule == "cosine":
            cur_lr = cosine_schedule(t, float(lr), float(lr_min))
        elif schedule == "linear":
            cur_lr = linear_schedule(t, float(lr), float(lr_min))
        else:
            raise AssertionError(f"Unsupported DGA schedule: {schedule!r}")
        adjust_learning_rate_by_lr(optimizer, cur_lr)
        optimizer.zero_grad()
        loss = scene()
        loss.backward()
        optimizer.step()
        if dga_debug_rr is not None and _should_log_dga_debug_step(cur_iter + 1, int(niter)):
            with torch.no_grad():
                _log_dga_debug_state(
                    dga_debug_rr,
                    scene=scene,
                    step=int(cur_iter + 1),
                    loss_scene=loss,
                    loss_anchor=None,
                    loss_total=loss,
                    gt_points_internal=gt_points_internal,
                    gt_mask_internal=gt_mask_internal,
                )
    if loss is None:
        raise AssertionError("DGA optimization did not run any iterations.")
    return float(loss.detach().cpu().item())


def _run_scene_alignment_from_mst_no_anchor(
        scene: ModularPointCloudOptimizer,
        *,
        niter: int,
        lr: float,
        schedule: str,
        lr_min: float,
        dga_debug_rr: Any,
        gt_points_internal: torch.Tensor | None = None,
        gt_mask_internal: torch.Tensor | None = None,
        images_internal: torch.Tensor | None = None,
        niter_pnp: int = 10,
) -> float:
    init_fun.init_minimum_spanning_tree(scene, niter_PnP=int(niter_pnp))
    params = [p for p in scene.parameters() if p.requires_grad]
    if len(params) == 0:
        raise AssertionError("No trainable DGA parameters found.")
    optimizer = torch.optim.Adam(params, lr=float(lr), betas=(0.9, 0.9))
    loss = None
    if dga_debug_rr is not None:
        with torch.no_grad():
            loss0 = scene()
            _log_dga_debug_state(
                dga_debug_rr,
                scene=scene,
                step=0,
                loss_scene=loss0,
                loss_anchor=None,
                loss_total=loss0,
                gt_points_internal=gt_points_internal,
                gt_mask_internal=gt_mask_internal,
                images_internal=images_internal,
                log_static=True,
            )
    for cur_iter in range(int(niter)):
        t = 0.0 if int(niter) <= 1 else float(cur_iter) / float(int(niter) - 1)
        if schedule == "cosine":
            cur_lr = cosine_schedule(t, float(lr), float(lr_min))
        elif schedule == "linear":
            cur_lr = linear_schedule(t, float(lr), float(lr_min))
        else:
            raise AssertionError(f"Unsupported DGA schedule: {schedule!r}")
        adjust_learning_rate_by_lr(optimizer, cur_lr)
        optimizer.zero_grad()
        loss = scene()
        loss.backward()
        optimizer.step()
        if dga_debug_rr is not None and _should_log_dga_debug_step(cur_iter + 1, int(niter)):
            with torch.no_grad():
                _log_dga_debug_state(
                    dga_debug_rr,
                    scene=scene,
                    step=int(cur_iter + 1),
                    loss_scene=loss,
                    loss_anchor=None,
                    loss_total=loss,
                    gt_points_internal=gt_points_internal,
                    gt_mask_internal=gt_mask_internal,
                )
    if loss is None:
        raise AssertionError("DGA optimization did not run any iterations.")
    return float(loss.detach().cpu().item())


def _run_scene_alignment_from_mst_with_anchor(
        scene: ModularPointCloudOptimizer,
        *,
        dlt_points_internal: torch.Tensor,
        dlt_mask_internal: torch.Tensor,
        dlt_scores_internal: torch.Tensor | None,
        dlt_anchor_weight: float,
        niter: int,
        lr: float,
        schedule: str,
        lr_min: float,
        dga_debug_rr: Any,
        gt_points_internal: torch.Tensor | None = None,
        gt_mask_internal: torch.Tensor | None = None,
        images_internal: torch.Tensor | None = None,
        niter_pnp: int = 10,
) -> float:
    init_fun.init_minimum_spanning_tree(scene, niter_PnP=int(niter_pnp))
    params = [p for p in scene.parameters() if p.requires_grad]
    if len(params) == 0:
        raise AssertionError("No trainable DGA parameters found.")
    optimizer = torch.optim.Adam(params, lr=float(lr), betas=(0.9, 0.9))
    loss = None
    if dga_debug_rr is not None:
        with torch.no_grad():
            loss_scene0 = scene()
            loss_anchor0 = _compute_dlt_anchor_loss(
                scene,
                dlt_points_internal=dlt_points_internal,
                dlt_mask_internal=dlt_mask_internal,
                dlt_scores_internal=dlt_scores_internal,
            )
            _log_dga_debug_state(
                dga_debug_rr,
                scene=scene,
                step=0,
                loss_scene=loss_scene0,
                loss_anchor=loss_anchor0,
                loss_total=loss_scene0 + float(dlt_anchor_weight) * loss_anchor0,
                dlt_points_internal=dlt_points_internal,
                dlt_mask_internal=dlt_mask_internal,
                dlt_scores_internal=dlt_scores_internal,
                gt_points_internal=gt_points_internal,
                gt_mask_internal=gt_mask_internal,
                images_internal=images_internal,
                log_static=True,
            )
    for cur_iter in range(int(niter)):
        t = 0.0 if int(niter) <= 1 else float(cur_iter) / float(int(niter) - 1)
        if schedule == "cosine":
            cur_lr = cosine_schedule(t, float(lr), float(lr_min))
        elif schedule == "linear":
            cur_lr = linear_schedule(t, float(lr), float(lr_min))
        else:
            raise AssertionError(f"Unsupported DGA schedule: {schedule!r}")
        adjust_learning_rate_by_lr(optimizer, cur_lr)
        optimizer.zero_grad()
        loss_scene = scene()
        loss_anchor = _compute_dlt_anchor_loss(
            scene,
            dlt_points_internal=dlt_points_internal,
            dlt_mask_internal=dlt_mask_internal,
            dlt_scores_internal=dlt_scores_internal,
        )
        loss = loss_scene + float(dlt_anchor_weight) * loss_anchor
        loss.backward()
        optimizer.step()
        if dga_debug_rr is not None and _should_log_dga_debug_step(cur_iter + 1, int(niter)):
            with torch.no_grad():
                _log_dga_debug_state(
                    dga_debug_rr,
                    scene=scene,
                    step=int(cur_iter + 1),
                    loss_scene=loss_scene,
                    loss_anchor=loss_anchor,
                    loss_total=loss,
                    dlt_points_internal=dlt_points_internal,
                    dlt_mask_internal=dlt_mask_internal,
                    dlt_scores_internal=dlt_scores_internal,
                    gt_points_internal=gt_points_internal,
                    gt_mask_internal=gt_mask_internal,
                )
    if loss is None:
        raise AssertionError("DGA anchor optimization did not run any iterations.")
    return float(loss.detach().cpu().item())


def _scene_outputs_to_dict(scene: ModularPointCloudOptimizer) -> Dict[str, torch.Tensor]:
    points = torch.stack([p.detach().cpu().float() for p in scene.get_pts3d()], dim=0)
    conf = torch.stack([c.detach().cpu().float() for c in scene.get_conf(mode="none")], dim=0)
    optimizer_mask = torch.stack([m.detach().cpu().bool() for m in scene.get_masks()], dim=0)
    finite_valid = torch.isfinite(points).all(dim=-1) & torch.isfinite(conf)
    fixed_valid = optimizer_mask & finite_valid
    conf = conf.clone()
    conf[~finite_valid] = 0

    intrinsics_cloudopt = scene.get_intrinsics().detach().cpu().float()
    intrinsics_internal = intrinsics_cloudopt.clone()
    for view_idx, shape_v in enumerate(scene.imshapes):
        height_v = int(shape_v[0])
        width_v = int(shape_v[1])
        intrinsics_internal[view_idx] = normalize_centered_intrinsics_to_opencv(
            intrinsics_cloudopt[view_idx],
            height_v,
            width_v,
        )

    camera_extrinsics_w2c = inv(scene.get_im_poses().detach().cpu().float())
    if fixed_valid.any():
        dense_points = points[fixed_valid].reshape(-1, 3).contiguous()
        dense_scores = conf[fixed_valid].reshape(-1).contiguous()
    else:
        dense_points = torch.zeros((0, 3), dtype=torch.float32)
        dense_scores = torch.zeros((0,), dtype=torch.float32)

    return {
        "points_internal": points,
        # Public DGA predictions are dense pointmaps. The optimizer mask is a
        # confidence/visibility diagnostic and should not shrink Umeyama support.
        "mask_internal": finite_valid,
        "optimizer_mask_internal": fixed_valid,
        "conf_internal": conf,
        "camera_extrinsics_w2c": camera_extrinsics_w2c,
        "camera_intrinsics_internal": intrinsics_internal,
        "dense_points": dense_points,
        "dense_scores": dense_scores,
    }


def run_dga_free_cameras(
        *,
        pair_preds: Dict[tuple[int, int], Dict[str, torch.Tensor]],
        dlt_mask_internal: torch.Tensor | None = None,
        dlt_points_internal: torch.Tensor | None = None,
        dlt_scores_internal: torch.Tensor | None = None,
        debug_gt_points_internal: torch.Tensor | None = None,
        debug_gt_mask_internal: torch.Tensor | None = None,
        debug_images_internal: torch.Tensor | None = None,
        conf_guidance_mode: str = "none",
        dlt_anchor_weight: float = 0.0,
        dga_seed: int | None = None,
        device: torch.device,
        verbose: bool,
) -> Dict[str, torch.Tensor]:
    if dlt_mask_internal is not None:
        if dlt_mask_internal.ndim != 3:
            raise AssertionError(f"dlt_mask_internal must be [V,H,W], got {tuple(dlt_mask_internal.shape)}")
        dlt_mask_internal = dlt_mask_internal.detach().cpu().bool()
    if dlt_points_internal is not None:
        if dlt_points_internal.ndim != 4 or dlt_points_internal.shape[-1] != 3:
            raise AssertionError(f"dlt_points_internal must be [V,H,W,3], got {tuple(dlt_points_internal.shape)}")
        dlt_points_internal = dlt_points_internal.detach().cpu().float()
    if dlt_scores_internal is not None:
        if dlt_scores_internal.ndim != 3:
            raise AssertionError(f"dlt_scores_internal must be [V,H,W], got {tuple(dlt_scores_internal.shape)}")
        dlt_scores_internal = dlt_scores_internal.detach().cpu().float()
    if debug_gt_points_internal is not None:
        if debug_gt_points_internal.ndim != 4 or debug_gt_points_internal.shape[-1] != 3:
            raise AssertionError(f"debug_gt_points_internal must be [V,H,W,3], got {tuple(debug_gt_points_internal.shape)}")
        debug_gt_points_internal = debug_gt_points_internal.detach().cpu().float()
    if debug_gt_mask_internal is not None:
        if debug_gt_mask_internal.ndim != 3:
            raise AssertionError(f"debug_gt_mask_internal must be [V,H,W], got {tuple(debug_gt_mask_internal.shape)}")
        debug_gt_mask_internal = debug_gt_mask_internal.detach().cpu().bool()
    if debug_images_internal is not None:
        if debug_images_internal.ndim != 4 or debug_images_internal.shape[-1] != 3:
            raise AssertionError(f"debug_images_internal must be [V,H,W,3], got {tuple(debug_images_internal.shape)}")
        debug_images_internal = debug_images_internal.detach().cpu()

    dust3r_output = _build_dust3r_output_from_pair_preds(
        pair_preds=pair_preds,
        dlt_mask_internal=dlt_mask_internal,
        conf_guidance_mode=conf_guidance_mode,
    )

    dga_debug_rr = None
    dga_debug_rr_path = _dga_debug_rrd_path()
    if dga_debug_rr_path is not None:
        import rerun as rr
        parent = os.path.dirname(dga_debug_rr_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        rr.init("ggpt_dga_debug", spawn=False, recording_id=f"ggpt_dga_debug__{os.getpid()}")
        dga_debug_rr = rr

    with deterministic_dga_rng(dga_seed, device=device), torch.enable_grad():
        scene = global_aligner(
            dust3r_output,
            device,
            mode=GlobalAlignerMode.ModularPointCloudOptimizer,
            fx_and_fy=True,
            optimize_pp=False,
            verbose=bool(verbose),
        )
        niter = int(os.getenv("GGPT_DGA_NITER", "300"))
        lr = float(os.getenv("GGPT_DGA_LR", "0.01"))
        schedule = str(os.getenv("GGPT_DGA_SCHEDULE", "cosine"))
        lr_min = float(os.getenv("GGPT_DGA_LR_MIN", "1e-6"))
        niter_pnp = int(os.getenv("GGPT_DGA_NITER_PNP", "10"))
        if float(dlt_anchor_weight) > 0.0:
            if dlt_points_internal is None or dlt_mask_internal is None:
                raise AssertionError("DLT anchor requires dlt_points_internal and dlt_mask_internal.")
            loss = _run_scene_alignment_from_mst_with_anchor(
                scene,
                dlt_points_internal=dlt_points_internal,
                dlt_mask_internal=dlt_mask_internal,
                dlt_scores_internal=dlt_scores_internal,
                dlt_anchor_weight=float(dlt_anchor_weight),
                niter=niter,
                lr=lr,
                schedule=schedule,
                lr_min=lr_min,
                dga_debug_rr=dga_debug_rr,
                gt_points_internal=debug_gt_points_internal,
                gt_mask_internal=debug_gt_mask_internal,
                images_internal=debug_images_internal,
                niter_pnp=niter_pnp,
            )
        else:
            if dga_debug_rr is not None:
                loss = _run_scene_alignment_from_mst_no_anchor(
                    scene,
                    niter=niter,
                    lr=lr,
                    schedule=schedule,
                    lr_min=lr_min,
                    dga_debug_rr=dga_debug_rr,
                    gt_points_internal=debug_gt_points_internal,
                    gt_mask_internal=debug_gt_mask_internal,
                    images_internal=debug_images_internal,
                    niter_pnp=niter_pnp,
                )
            else:
                # The stock cloud-opt path already performs MST initialization internally.
                scene.compute_global_alignment(
                    init="mst",
                    niter=niter,
                    lr=lr,
                    schedule=schedule,
                    lr_min=lr_min,
                    niter_PnP=niter_pnp,
                )
                loss = float(scene().detach().cpu().item())
        out = _scene_outputs_to_dict(scene)
        out["loss"] = float(loss)
    if dga_debug_rr is not None:
        dga_debug_rr.save(dga_debug_rr_path)
    return out


def run_dga_with_fixed_cameras(
        *,
        pair_preds: Dict[tuple[int, int], Dict[str, torch.Tensor]],
        fixed_camera_extrinsics_w2c: torch.Tensor,
        fixed_camera_intrinsics: torch.Tensor,
        dlt_mask_internal: torch.Tensor | None = None,
        dlt_points_internal: torch.Tensor | None = None,
        dlt_scores_internal: torch.Tensor | None = None,
        debug_gt_points_internal: torch.Tensor | None = None,
        debug_gt_mask_internal: torch.Tensor | None = None,
        debug_images_internal: torch.Tensor | None = None,
        conf_guidance_mode: str = "none",
        dlt_anchor_weight: float = 0.0,
        dga_seed: int | None = None,
        device: torch.device,
        verbose: bool,
) -> Dict[str, torch.Tensor]:
    if fixed_camera_intrinsics.ndim != 3 or fixed_camera_intrinsics.shape[1:] != (3, 3):
        raise AssertionError(f"fixed_camera_intrinsics must be [V,3,3], got {tuple(fixed_camera_intrinsics.shape)}")
    fixed_camera_intrinsics_out = fixed_camera_intrinsics.detach().cpu().float().clone()
    fixed_camera_intrinsics_cloudopt = _opencv_to_cloud_opt_intrinsics(fixed_camera_intrinsics)
    fixed_camera_extrinsics_w2c_out = fixed_camera_extrinsics_w2c.detach().cpu().float().clone()
    fixed_camera_extrinsics_w2c_4x4 = _ensure_w2c_4x4(fixed_camera_extrinsics_w2c)

    if dlt_mask_internal is not None:
        if dlt_mask_internal.ndim != 3:
            raise AssertionError(f"dlt_mask_internal must be [V,H,W], got {tuple(dlt_mask_internal.shape)}")
        dlt_mask_internal = dlt_mask_internal.detach().cpu().bool()
    if dlt_points_internal is not None:
        if dlt_points_internal.ndim != 4 or dlt_points_internal.shape[-1] != 3:
            raise AssertionError(f"dlt_points_internal must be [V,H,W,3], got {tuple(dlt_points_internal.shape)}")
        dlt_points_internal = dlt_points_internal.detach().cpu().float()
    if dlt_scores_internal is not None:
        if dlt_scores_internal.ndim != 3:
            raise AssertionError(f"dlt_scores_internal must be [V,H,W], got {tuple(dlt_scores_internal.shape)}")
        dlt_scores_internal = dlt_scores_internal.detach().cpu().float()
    if debug_gt_points_internal is not None:
        if debug_gt_points_internal.ndim != 4 or debug_gt_points_internal.shape[-1] != 3:
            raise AssertionError(f"debug_gt_points_internal must be [V,H,W,3], got {tuple(debug_gt_points_internal.shape)}")
        debug_gt_points_internal = debug_gt_points_internal.detach().cpu().float()
    if debug_gt_mask_internal is not None:
        if debug_gt_mask_internal.ndim != 3:
            raise AssertionError(f"debug_gt_mask_internal must be [V,H,W], got {tuple(debug_gt_mask_internal.shape)}")
        debug_gt_mask_internal = debug_gt_mask_internal.detach().cpu().bool()
    if debug_images_internal is not None:
        if debug_images_internal.ndim != 4 or debug_images_internal.shape[-1] != 3:
            raise AssertionError(f"debug_images_internal must be [V,H,W,3], got {tuple(debug_images_internal.shape)}")
        debug_images_internal = debug_images_internal.detach().cpu()

    dust3r_output = _build_dust3r_output_from_pair_preds(
        pair_preds=pair_preds,
        dlt_mask_internal=dlt_mask_internal,
        conf_guidance_mode=conf_guidance_mode,
    )

    dga_debug_rr = None
    dga_debug_rr_path = _dga_debug_rrd_path()
    if dga_debug_rr_path is not None:
        import rerun as rr
        parent = os.path.dirname(dga_debug_rr_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        rr.init("ggpt_dga_debug", spawn=False, recording_id=f"ggpt_dga_debug__{os.getpid()}")
        dga_debug_rr = rr

    with deterministic_dga_rng(dga_seed, device=device), torch.enable_grad():
        scene = global_aligner(
            dust3r_output,
            device,
            mode=GlobalAlignerMode.ModularPointCloudOptimizer,
            fx_and_fy=True,
            optimize_pp=False,
            verbose=bool(verbose),
        )
        niter_pnp = int(os.getenv("GGPT_DGA_NITER_PNP", "10"))
        fixed_c2w = inv(fixed_camera_extrinsics_w2c_4x4)
        scene.preset_pose(fixed_c2w)
        scene.preset_intrinsics(fixed_camera_intrinsics_cloudopt)
        niter = int(os.getenv("GGPT_DGA_NITER", "300"))
        lr = float(os.getenv("GGPT_DGA_LR", "0.01"))
        schedule = str(os.getenv("GGPT_DGA_SCHEDULE", "cosine"))
        lr_min = float(os.getenv("GGPT_DGA_LR_MIN", "1e-6"))
        if float(dlt_anchor_weight) > 0.0:
            if dlt_points_internal is None or dlt_mask_internal is None:
                raise AssertionError("DLT anchor requires dlt_points_internal and dlt_mask_internal.")
            loss = _run_scene_alignment_with_anchor(
                scene,
                dlt_points_internal=dlt_points_internal,
                dlt_mask_internal=dlt_mask_internal,
                dlt_scores_internal=dlt_scores_internal,
                dlt_anchor_weight=float(dlt_anchor_weight),
                niter=niter,
                lr=lr,
                schedule=schedule,
                lr_min=lr_min,
                dga_debug_rr=dga_debug_rr,
                gt_points_internal=debug_gt_points_internal,
                gt_mask_internal=debug_gt_mask_internal,
                images_internal=debug_images_internal,
                niter_pnp=niter_pnp,
            )
        else:
            loss = _run_scene_alignment_no_anchor(
                scene,
                niter=niter,
                lr=lr,
                schedule=schedule,
                lr_min=lr_min,
                dga_debug_rr=dga_debug_rr,
                gt_points_internal=debug_gt_points_internal,
                gt_mask_internal=debug_gt_mask_internal,
                images_internal=debug_images_internal,
                niter_pnp=niter_pnp,
            )
    if dga_debug_rr is not None:
        dga_debug_rr.save(dga_debug_rr_path)
    out = _scene_outputs_to_dict(scene)
    out["camera_extrinsics_w2c"] = fixed_camera_extrinsics_w2c_out
    out["camera_intrinsics_internal"] = fixed_camera_intrinsics_out
    out["loss"] = float(loss)
    return out
