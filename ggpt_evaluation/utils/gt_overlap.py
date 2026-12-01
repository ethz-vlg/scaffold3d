from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _ensure_w2c_4x4(extrinsics_w2c: torch.Tensor) -> torch.Tensor:
    extr = torch.as_tensor(extrinsics_w2c).detach().cpu().float()
    if extr.ndim != 3:
        raise ValueError(f"extrinsics must be [V,3,4] or [V,4,4], got {tuple(extr.shape)}")
    if extr.shape[1:] == (4, 4):
        return extr
    if extr.shape[1:] != (3, 4):
        raise ValueError(f"extrinsics must be [V,3,4] or [V,4,4], got {tuple(extr.shape)}")
    tail = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=extr.dtype).view(1, 1, 4).expand(extr.shape[0], -1, -1)
    return torch.cat([extr, tail], dim=1)


def _ensure_intrinsics_3x3(intrinsics: torch.Tensor) -> torch.Tensor:
    intr = torch.as_tensor(intrinsics).detach().cpu().float()
    if intr.ndim != 3 or intr.shape[1:] != (3, 3):
        raise ValueError(f"intrinsics must be [V,3,3], got {tuple(intr.shape)}")
    return intr


def _depth_from_world_points(points_world: torch.Tensor, extrinsics_w2c: torch.Tensor) -> torch.Tensor:
    pts = torch.as_tensor(points_world).detach().cpu().float()
    w2c = _ensure_w2c_4x4(extrinsics_w2c).to(pts.device)
    cam = torch.einsum("vij,vhwj->vhwi", w2c[:, :3, :3], pts) + w2c[:, None, None, :3, 3]
    return cam[..., 2]


def compute_gt_overlap_counts(
        gt_points_world: torch.Tensor,
        gt_intrinsics: torch.Tensor,
        gt_extrinsics_w2c: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        gt_depths: torch.Tensor | None = None,
        support_kernel_size: int = 5,
        depth_rel_tol: float = 0.10,
        depth_abs_tol: float = 0.02,
        min_valid_weight: float = 0.5,
) -> torch.Tensor:
    if gt_points_world.ndim != 4 or gt_points_world.shape[-1] != 3:
        raise ValueError(f"gt_points_world must be [V,H,W,3], got {tuple(gt_points_world.shape)}")
    if valid_mask.ndim != 3:
        raise ValueError(f"valid_mask must be [V,H,W], got {tuple(valid_mask.shape)}")

    gt_w2c = _ensure_w2c_4x4(gt_extrinsics_w2c).to(gt_points_world.device).float()
    gt_K = _ensure_intrinsics_3x3(gt_intrinsics).to(gt_points_world.device).float()
    pts = gt_points_world.float()
    if gt_depths is None:
        depths = _depth_from_world_points(pts, gt_w2c).to(pts.device)
    else:
        depths = torch.as_tensor(gt_depths).detach().to(pts.device).float()
        if depths.ndim != 3 or depths.shape != pts.shape[:3]:
            raise ValueError(
                f"gt_depths must be [V,H,W] matching gt_points_world, got {tuple(depths.shape)} vs {tuple(pts.shape[:3])}"
            )
    valid = valid_mask.bool() & torch.isfinite(pts).all(dim=-1) & torch.isfinite(depths) & (depths > 1e-5)

    V, H, W, _ = pts.shape
    if int(support_kernel_size) <= 0 or int(support_kernel_size) % 2 == 0:
        raise ValueError(f"support_kernel_size must be a positive odd integer, got {support_kernel_size}")
    pad = int(support_kernel_size) // 2

    counts = valid.to(torch.int16)
    valid_support = F.max_pool2d(
        valid.float().unsqueeze(1),
        kernel_size=int(support_kernel_size),
        stride=1,
        padding=pad,
    ).squeeze(1)
    depth_fill = torch.full_like(depths, -1e9)
    depth_for_max = torch.where(valid, depths, depth_fill)
    local_max_depth = F.max_pool2d(
        depth_for_max.unsqueeze(1),
        kernel_size=int(support_kernel_size),
        stride=1,
        padding=pad,
    ).squeeze(1)
    local_max_depth = torch.where(valid_support > 0.0, local_max_depth, torch.zeros_like(local_max_depth))

    def _sample_depth_and_valid(
            depth_map: torch.Tensor,
            support_map: torch.Tensor,
            u_px: torch.Tensor,
            v_px: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if u_px.numel() == 0:
            return depth_map.new_zeros((0,)), support_map.new_zeros((0,), dtype=torch.bool)

        if W > 1:
            x_norm = (u_px / float(W - 1)) * 2.0 - 1.0
        else:
            x_norm = torch.zeros_like(u_px)
        if H > 1:
            y_norm = (v_px / float(H - 1)) * 2.0 - 1.0
        else:
            y_norm = torch.zeros_like(v_px)
        grid = torch.stack([x_norm, y_norm], dim=-1).view(1, -1, 1, 2).to(depth_map.device, depth_map.dtype)

        depth_4d = depth_map.view(1, 1, H, W)
        support_4d = support_map.float().view(1, 1, H, W)
        sampled_valid_weight = F.grid_sample(
            support_4d,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        ).view(-1)
        sampled_depth = F.grid_sample(
            depth_4d,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        ).view(-1)
        sampled_valid = (
                torch.isfinite(sampled_depth)
                & torch.isfinite(sampled_valid_weight)
                & (sampled_valid_weight >= float(min_valid_weight))
        )
        return sampled_depth, sampled_valid

    for src in range(V):
        src_valid_flat = valid[src].reshape(-1)
        if not bool(src_valid_flat.any()):
            continue
        src_pts_flat = pts[src].reshape(-1, 3)
        src_counts_flat = counts[src].reshape(-1)
        for tgt in range(V):
            if tgt == src:
                continue

            Rt = gt_w2c[tgt, :3, :3]
            tt = gt_w2c[tgt, :3, 3]
            cam = src_pts_flat @ Rt.T + tt
            z = cam[:, 2]
            proj_ok = torch.isfinite(z) & (z > 1e-6)
            if not bool(proj_ok.any()):
                continue

            x = cam[:, 0] / z
            y = cam[:, 1] / z
            fx = gt_K[tgt, 0, 0]
            fy = gt_K[tgt, 1, 1]
            cx = gt_K[tgt, 0, 2]
            cy = gt_K[tgt, 1, 2]
            u = fx * x + cx
            v = fy * y + cy
            in_bounds = (u >= 0.0) & (u <= float(W - 1)) & (v >= 0.0) & (v <= float(H - 1))

            vis = src_valid_flat & proj_ok & in_bounds
            if not bool(vis.any()):
                continue

            vis_ids = torch.nonzero(vis, as_tuple=False).squeeze(1)
            u_vis = u[vis_ids]
            v_vis = v[vis_ids]
            z_tgt, tgt_valid_obs = _sample_depth_and_valid(
                depth_map=local_max_depth[tgt],
                support_map=valid_support[tgt],
                u_px=u_vis,
                v_px=v_vis,
            )
            z_src = z[vis_ids]

            # Intentional optimistic overlap policy for sparse GT:
            # if the reprojection lands in-bounds but the target view has no local GT support,
            # treat it as overlapped rather than rejecting it. This biases overlap slightly
            # upward, but that is preferable here because false "1-view" labels would
            # contaminate the monocular bucket with genuinely multi-view-visible regions.
            obs = ~tgt_valid_obs
            if bool(tgt_valid_obs.any()):
                tol = torch.maximum(
                    torch.full_like(z_tgt, float(depth_abs_tol)),
                    z_tgt.abs() * float(depth_rel_tol),
                )
                depth_ok = torch.isfinite(z_src) & torch.isfinite(z_tgt) & (z_src <= (z_tgt + tol))
                obs = obs | (tgt_valid_obs & depth_ok)
            if bool(obs.any()):
                src_counts_flat[vis_ids[obs]] = src_counts_flat[vis_ids[obs]] + 1

    return counts.to(torch.int32)


def gt_overlap_count_to_color(counts: np.ndarray) -> np.ndarray:
    c = counts.astype(np.int32)
    colors = np.zeros((c.shape[0], 3), dtype=np.uint8)
    colors[c <= 1] = np.array([165, 70, 70], dtype=np.uint8)  # muted red
    colors[c == 2] = np.array([80, 145, 80], dtype=np.uint8)  # muted green
    colors[c == 3] = np.array([85, 120, 190], dtype=np.uint8)  # muted blue
    colors[c >= 4] = np.array([165, 130, 70], dtype=np.uint8)  # muted amber
    return colors
