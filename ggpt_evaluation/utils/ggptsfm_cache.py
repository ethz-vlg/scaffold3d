from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


def to_cam44(extrinsics: torch.Tensor) -> torch.Tensor:
    if extrinsics.shape == (4, 4):
        return extrinsics
    if extrinsics.shape == (3, 4):
        out = torch.eye(4, dtype=extrinsics.dtype, device=extrinsics.device)
        out[:3, :] = extrinsics
        return out
    raise AssertionError(f"bad extrinsics shape: {tuple(extrinsics.shape)}")


def project_world_points(
        pts_world: torch.Tensor,
        w2c: torch.Tensor,
        K: torch.Tensor,
        h: int,
        w: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if pts_world.numel() == 0:
        return torch.zeros((0, 2), dtype=torch.float32), torch.zeros((0,), dtype=torch.bool)
    w2c44 = to_cam44(w2c.float())
    pts_h = torch.cat(
        [pts_world.float(), torch.ones((pts_world.shape[0], 1), dtype=torch.float32)],
        dim=1,
    )
    pts_cam_h = (w2c44 @ pts_h.T).T
    pts_cam = pts_cam_h[:, :3]
    z = pts_cam[:, 2]
    valid = torch.isfinite(pts_cam).all(dim=1) & (z > 1e-8)
    uv_h = (K.float() @ pts_cam.T).T
    uv = uv_h[:, :2] / uv_h[:, 2:3].clamp_min(1e-8)
    valid = valid & torch.isfinite(uv).all(dim=1)
    uv_round = uv.round()
    valid = (
            valid
            & (uv[:, 0] >= 0)
            & (uv[:, 1] >= 0)
            & (uv[:, 0] < float(w))
            & (uv[:, 1] < float(h))
            & (uv_round[:, 0] >= 0)
            & (uv_round[:, 1] >= 0)
            & (uv_round[:, 0] < float(w))
            & (uv_round[:, 1] < float(h))
    )
    return uv.float(), valid


def _scale_proj2d_between_hw(
        proj2d: torch.Tensor,
        src_h: int,
        src_w: int,
        dst_h: int,
        dst_w: int,
) -> torch.Tensor:
    if proj2d.ndim != 2 or proj2d.shape[1] != 2:
        raise AssertionError(f"bad proj2d shape: {tuple(proj2d.shape)}")
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        raise AssertionError(f"invalid hw: src={(src_h, src_w)} dst={(dst_h, dst_w)}")
    if src_h == dst_h and src_w == dst_w:
        return proj2d.float()
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    out = proj2d.float().clone()
    out[:, 0] = (out[:, 0] + 0.5) * sx - 0.5
    out[:, 1] = (out[:, 1] + 0.5) * sy - 0.5
    return out


def _valid_proj2d_in_hw(proj2d: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if proj2d.ndim != 2 or proj2d.shape[1] != 2:
        raise AssertionError(f"bad proj2d shape: {tuple(proj2d.shape)}")
    if proj2d.numel() == 0:
        return torch.zeros((0,), dtype=torch.bool)
    uv_round = proj2d.round()
    valid = torch.isfinite(proj2d).all(dim=1)
    valid = (
            valid
            & (proj2d[:, 0] >= 0)
            & (proj2d[:, 1] >= 0)
            & (proj2d[:, 0] < float(w))
            & (proj2d[:, 1] < float(h))
            & (uv_round[:, 0] >= 0)
            & (uv_round[:, 1] >= 0)
            & (uv_round[:, 0] < float(w))
            & (uv_round[:, 1] < float(h))
    )
    return valid


def empty_cache_entry(
        w2c: torch.Tensor,
        K: torch.Tensor,
        view_idx: int,
        *,
        score_default_key: Optional[str] = None,
        score_variant_keys: Tuple[str, ...] = (),
) -> Dict[str, torch.Tensor]:
    entry = {
        "pts3d": torch.zeros((0, 3), dtype=torch.float32),
        "proj2d": torch.zeros((0, 2), dtype=torch.float32),
        "score": torch.zeros((0,), dtype=torch.float32),
        "cam_from_world": to_cam44(w2c).detach().cpu().float(),
        "camera_intrinsics": K.detach().cpu().float(),
        "view_idx": int(view_idx),
    }
    if score_default_key is not None:
        entry["score_default_key"] = str(score_default_key)
    if len(score_variant_keys) > 0:
        entry["score_variants"] = {
            str(name): torch.zeros((0,), dtype=torch.float32)
            for name in score_variant_keys
            if str(name) != str(score_default_key)
        }
    return entry


def build_sparse_cache(
        sfm_points_world: torch.Tensor,
        sfm_points_score: torch.Tensor,
        score_default_key: str,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        true_shapes: torch.Tensor,
        score_variants: Optional[Dict[str, torch.Tensor]] = None,
) -> List[Dict[str, torch.Tensor]]:
    if true_shapes.ndim != 2 or true_shapes.shape[1] != 2:
        raise AssertionError(f"bad true_shapes shape: {tuple(true_shapes.shape)}")
    if extrinsics.shape[0] != true_shapes.shape[0]:
        raise AssertionError(
            f"extrinsics/true_shapes mismatch: {tuple(extrinsics.shape)} vs {tuple(true_shapes.shape)}")
    if intrinsics.shape[0] != true_shapes.shape[0]:
        raise AssertionError(
            f"intrinsics/true_shapes mismatch: {tuple(intrinsics.shape)} vs {tuple(true_shapes.shape)}")
    pts_world = sfm_points_world.detach().cpu().float().reshape(-1, 3)
    score = sfm_points_score.detach().cpu().float().reshape(-1)
    n = min(int(pts_world.shape[0]), int(score.shape[0]))
    pts_world = pts_world[:n]
    score = score[:n]
    prepared_variants: Dict[str, torch.Tensor] = {}
    if score_variants is not None:
        for name, values in score_variants.items():
            vv = values.detach().cpu().float().reshape(-1)
            if int(vv.shape[0]) < n:
                raise AssertionError(
                    f"sparse score variant {name!r} shorter than points/score: {tuple(vv.shape)} vs {(n,)}"
                )
            prepared_variants[str(name)] = vv[:n]
    finite = torch.isfinite(pts_world).all(dim=1)
    pts_world = pts_world[finite]
    score = score[finite]
    for name in list(prepared_variants.keys()):
        prepared_variants[name] = prepared_variants[name][finite]
    score_variant_keys = tuple(sorted(prepared_variants.keys()))
    cache: List[Dict[str, torch.Tensor]] = []
    for v in range(int(extrinsics.shape[0])):
        true_h = int(true_shapes[v, 0].item())
        true_w = int(true_shapes[v, 1].item())
        w2c = to_cam44(extrinsics[v].detach().cpu().float())
        K = intrinsics[v].detach().cpu().float()
        if pts_world.numel() == 0:
            cache.append(
                empty_cache_entry(
                    w2c,
                    K,
                    v,
                    score_default_key=score_default_key,
                    score_variant_keys=score_variant_keys,
                )
            )
            continue
        proj2d, valid = project_world_points(pts_world, w2c, K, true_h, true_w)
        if valid.any() is False:
            cache.append(
                empty_cache_entry(
                    w2c,
                    K,
                    v,
                    score_default_key=score_default_key,
                    score_variant_keys=score_variant_keys,
                )
            )
            continue
        entry = {
            "pts3d": pts_world[valid].contiguous(),
            "proj2d": proj2d[valid].contiguous(),
            "score": score[valid].contiguous(),
            "score_default_key": str(score_default_key),
            "cam_from_world": w2c.contiguous(),
            "camera_intrinsics": K.contiguous(),
            "view_idx": int(v),
        }
        if len(score_variant_keys) > 0:
            entry["score_variants"] = {
                name: prepared_variants[name][valid].contiguous()
                for name in score_variant_keys
                if name != str(score_default_key)
            }
        cache.append(entry)
    return cache


def build_dlt_cache(
        dlt_points: torch.Tensor,
        dlt_mask: torch.Tensor,
        dlt_scores: torch.Tensor,
        score_default_key: str,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        true_shapes: torch.Tensor,
        score_variants: Optional[Dict[str, torch.Tensor]] = None,
) -> List[Dict[str, torch.Tensor]]:
    if dlt_points.ndim != 4 or dlt_points.shape[-1] != 3:
        raise AssertionError(f"bad dlt_points shape: {tuple(dlt_points.shape)}")
    if dlt_mask.ndim != 3 or dlt_mask.shape != dlt_points.shape[:3]:
        raise AssertionError(f"bad dlt_mask shape: {tuple(dlt_mask.shape)} vs {tuple(dlt_points.shape)}")
    if dlt_scores.ndim != 3 or dlt_scores.shape != dlt_points.shape[:3]:
        raise AssertionError(f"bad dlt_scores shape: {tuple(dlt_scores.shape)} vs {tuple(dlt_points.shape)}")
    if true_shapes.shape != (dlt_points.shape[0], 2):
        raise AssertionError(f"bad true_shapes shape: {tuple(true_shapes.shape)}")
    if extrinsics.shape[0] != dlt_points.shape[0]:
        raise AssertionError(f"extrinsics/dlt_points mismatch: {tuple(extrinsics.shape)} vs {tuple(dlt_points.shape)}")
    if intrinsics.shape[0] != dlt_points.shape[0]:
        raise AssertionError(f"intrinsics/dlt_points mismatch: {tuple(intrinsics.shape)} vs {tuple(dlt_points.shape)}")
    prepared_variants: Dict[str, torch.Tensor] = {}
    if score_variants is not None:
        for name, values in score_variants.items():
            if values.ndim != 3 or values.shape != dlt_points.shape[:3]:
                raise AssertionError(
                    f"bad dlt score variant {name!r} shape: {tuple(values.shape)} vs {tuple(dlt_points.shape[:3])}"
                )
            prepared_variants[str(name)] = values.detach().cpu().float()
    score_variant_keys = tuple(sorted(prepared_variants.keys()))
    cache: List[Dict[str, torch.Tensor]] = []
    for v in range(int(dlt_points.shape[0])):
        true_h = int(true_shapes[v, 0].item())
        true_w = int(true_shapes[v, 1].item())
        pts = dlt_points[v].detach().cpu().float()
        mask = dlt_mask[v].detach().cpu().bool()
        score_map = dlt_scores[v].detach().cpu().float()
        src_h, src_w = int(pts.shape[0]), int(pts.shape[1])
        w2c = to_cam44(extrinsics[v].detach().cpu().float())
        K = intrinsics[v].detach().cpu().float()
        mask = mask & torch.isfinite(pts).all(dim=-1)
        if mask.any() is False:
            cache.append(
                empty_cache_entry(
                    w2c,
                    K,
                    v,
                    score_default_key=score_default_key,
                    score_variant_keys=score_variant_keys,
                )
            )
            continue
        ys, xs = torch.where(mask)
        proj2d = torch.stack([xs.float(), ys.float()], dim=1)
        proj2d = _scale_proj2d_between_hw(proj2d, src_h, src_w, true_h, true_w)
        pts3d = pts[mask].reshape(-1, 3).contiguous()
        score = score_map[mask].reshape(-1).contiguous()
        valid = _valid_proj2d_in_hw(proj2d, true_h, true_w)
        if valid.any() is False:
            cache.append(
                empty_cache_entry(
                    w2c,
                    K,
                    v,
                    score_default_key=score_default_key,
                    score_variant_keys=score_variant_keys,
                )
            )
            continue
        pts3d = pts3d[valid].contiguous()
        proj2d = proj2d[valid].contiguous()
        score = score[valid].contiguous()
        entry = {
            "pts3d": pts3d,
            "proj2d": proj2d,
            "score": score,
            "score_default_key": str(score_default_key),
            "cam_from_world": w2c.contiguous(),
            "camera_intrinsics": K.contiguous(),
            "view_idx": int(v),
        }
        if len(score_variant_keys) > 0:
            entry["score_variants"] = {
                name: prepared_variants[name][v][mask].reshape(-1)[valid].contiguous()
                for name in score_variant_keys
                if name != str(score_default_key)
            }
        cache.append(entry)
    return cache
