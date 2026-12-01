#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

from __future__ import annotations

from collections import deque

import numpy as np


PAIR_DTYPE = np.dtype(
    [
        ("scene_id", np.int32),
        ("im1_id", np.int32),
        ("im2_id", np.int32),
        ("score", np.float32),
        ("overlap", np.float32),
        ("baseline_m", np.float32),
    ]
)


def _camera_center_from_cam2world(cam2world: np.ndarray) -> np.ndarray:
    cam2world = np.asarray(cam2world, dtype=np.float32)
    assert cam2world.shape == (4, 4), f"cam2world must be 4x4, got {cam2world.shape}"
    return cam2world[:3, 3].copy()


def _sample_valid_depth_points(depth: np.ndarray, n_points: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(depth) & (depth > 0.0)
    ys, xs = np.where(valid)
    assert ys.size > 0, "no valid depth points"

    n_points = int(n_points)
    assert n_points > 0, f"n_points must be >0, got {n_points}"

    if ys.size > n_points:
        chosen = rng.choice(ys.size, size=n_points, replace=False)
        ys = ys[chosen]
        xs = xs[chosen]

    zs = depth[ys, xs].astype(np.float32)
    return xs.astype(np.float32), ys.astype(np.float32), zs


def _unproject_to_camera(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float32)
    assert K.shape == (3, 3), f"K must be 3x3, got {K.shape}"

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    assert fx > 0.0, f"fx must be >0, got {fx}"
    assert fy > 0.0, f"fy must be >0, got {fy}"

    X = (xs - cx) * zs / fx
    Y = (ys - cy) * zs / fy
    return np.stack([X, Y, zs], axis=1).astype(np.float32)


def _transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    T = np.asarray(T, dtype=np.float32)
    assert points.ndim == 2 and points.shape[1] == 3, f"points must be Nx3, got {points.shape}"
    assert T.shape == (4, 4), f"T must be 4x4, got {T.shape}"

    R = T[:3, :3]
    t = T[:3, 3]
    return (points @ R.T + t[None, :]).astype(np.float32)


def overlap_ratio_symmetric(
    depth_i: np.ndarray,
    K_i: np.ndarray,
    cam2world_i: np.ndarray,
    depth_j: np.ndarray,
    K_j: np.ndarray,
    cam2world_j: np.ndarray,
    rng: np.random.Generator,
    points_per_frame: int = 4096,
    depth_tolerance_m: float = 0.10,
    depth_tolerance_rel: float = 0.02,
) -> float:
    depth_i = np.asarray(depth_i, dtype=np.float32)
    depth_j = np.asarray(depth_j, dtype=np.float32)
    assert depth_i.ndim == 2, f"depth_i must be HxW, got {depth_i.shape}"
    assert depth_j.ndim == 2, f"depth_j must be HxW, got {depth_j.shape}"

    def _one_direction(src_depth, src_K, src_pose, dst_depth, dst_K, dst_pose) -> float:
        try:
            xs, ys, zs = _sample_valid_depth_points(src_depth, int(points_per_frame), rng)
        except AssertionError:
            return 0.0

        pts_src_cam = _unproject_to_camera(xs, ys, zs, src_K)
        pts_world = _transform_points(pts_src_cam, src_pose)

        dst_world2cam = np.linalg.inv(np.asarray(dst_pose, dtype=np.float32)).astype(np.float32)
        pts_dst_cam = _transform_points(pts_world, dst_world2cam)

        z = pts_dst_cam[:, 2]
        valid = np.isfinite(z) & (z > 1e-6)
        if not valid.any():
            return 0.0

        fx = float(dst_K[0, 0])
        fy = float(dst_K[1, 1])
        cx = float(dst_K[0, 2])
        cy = float(dst_K[1, 2])

        u = np.zeros_like(z, dtype=np.float32)
        v = np.zeros_like(z, dtype=np.float32)
        u[valid] = fx * (pts_dst_cam[valid, 0] / z[valid]) + cx
        v[valid] = fy * (pts_dst_cam[valid, 1] / z[valid]) + cy

        H, W = dst_depth.shape
        in_bounds = (
            valid
            & np.isfinite(u)
            & np.isfinite(v)
            & (u >= 0.0)
            & (u <= float(W - 1))
            & (v >= 0.0)
            & (v <= float(H - 1))
        )
        if not in_bounds.any():
            return 0.0

        ui = np.rint(u[in_bounds]).astype(np.int32)
        vi = np.rint(v[in_bounds]).astype(np.int32)
        proj_z = z[in_bounds]
        dst_z = dst_depth[vi, ui]

        dst_valid = np.isfinite(dst_z) & (dst_z > 0.0)
        if not dst_valid.any():
            return 0.0

        proj_z = proj_z[dst_valid]
        dst_z = dst_z[dst_valid]
        abs_err = np.abs(proj_z - dst_z)

        tol = np.maximum(float(depth_tolerance_m), float(depth_tolerance_rel) * np.maximum(dst_z, 1e-6))
        inlier = abs_err <= tol

        denom = float(xs.shape[0])
        if denom <= 0.0:
            return 0.0
        return float(inlier.sum()) / denom

    ov_ij = _one_direction(depth_i, K_i, cam2world_i, depth_j, K_j, cam2world_j)
    ov_ji = _one_direction(depth_j, K_j, cam2world_j, depth_i, K_i, cam2world_i)
    return float(0.5 * (ov_ij + ov_ji))


def _largest_connected_component(num_nodes: int, edges: list[tuple[int, int]]) -> set[int]:
    if num_nodes <= 0:
        return set()

    adj = [[] for _ in range(num_nodes)]
    for a, b in edges:
        if a == b:
            continue
        adj[a].append(b)
        adj[b].append(a)

    visited = np.zeros(num_nodes, dtype=bool)
    best = set()

    for start in range(num_nodes):
        if visited[start]:
            continue
        comp = set()
        q = deque([start])
        visited[start] = True
        while q:
            x = q.popleft()
            comp.add(x)
            for y in adj[x]:
                if not visited[y]:
                    visited[y] = True
                    q.append(y)
        if len(comp) > len(best):
            best = comp

    return best


def _prune_min_degree(num_nodes: int, edges: list[tuple[int, int]], min_degree: int) -> set[int]:
    if min_degree <= 0:
        return set(range(num_nodes))

    alive = np.ones(num_nodes, dtype=bool)
    changed = True
    while changed:
        changed = False
        deg = np.zeros(num_nodes, dtype=np.int32)
        for a, b in edges:
            if alive[a] and alive[b]:
                deg[a] += 1
                deg[b] += 1
        to_kill = np.where(alive & (deg < int(min_degree)))[0]
        if to_kill.size > 0:
            alive[to_kill] = False
            changed = True
    return set(np.where(alive)[0].tolist())


def build_pairs_for_scene(
    scene_id: int,
    global_image_ids: list[int],
    poses_cam2world: list[np.ndarray],
    intrinsics: list[np.ndarray],
    depthmaps: list[np.ndarray],
    rng: np.random.Generator,
    pair_min_offset: int,
    pair_max_offset: int,
    min_baseline_m: float,
    max_baseline_m: float,
    min_overlap_ratio: float,
    max_overlap_ratio: float,
    points_per_frame: int,
    min_neighbors_per_frame: int,
) -> np.ndarray:
    n = len(global_image_ids)
    assert n == len(poses_cam2world), "poses_cam2world length mismatch"
    assert n == len(intrinsics), "intrinsics length mismatch"
    assert n == len(depthmaps), "depthmaps length mismatch"

    assert pair_min_offset >= 1, f"pair_min_offset must be >=1, got {pair_min_offset}"
    assert pair_max_offset >= pair_min_offset, (
        f"pair_max_offset must be >= pair_min_offset, got {pair_max_offset} < {pair_min_offset}"
    )
    assert min_baseline_m >= 0.0, f"min_baseline_m must be >=0, got {min_baseline_m}"
    assert max_baseline_m >= 0.0, f"max_baseline_m must be >=0, got {max_baseline_m}"
    if max_baseline_m > 0.0:
        assert max_baseline_m >= min_baseline_m, (
            f"max_baseline_m must be >= min_baseline_m, got {max_baseline_m} < {min_baseline_m}"
        )
    assert min_overlap_ratio >= 0.0, f"min_overlap_ratio must be >=0, got {min_overlap_ratio}"
    assert min_overlap_ratio <= 1.0, f"min_overlap_ratio must be <=1, got {min_overlap_ratio}"
    assert max_overlap_ratio >= 0.0, f"max_overlap_ratio must be >=0, got {max_overlap_ratio}"
    assert max_overlap_ratio <= 1.0, f"max_overlap_ratio must be <=1, got {max_overlap_ratio}"
    if max_overlap_ratio > 0.0:
        assert max_overlap_ratio >= min_overlap_ratio, (
            f"max_overlap_ratio must be >= min_overlap_ratio, got {max_overlap_ratio} < {min_overlap_ratio}"
        )

    pair_rows = []
    local_edges = []

    for i in range(n):
        c_i = _camera_center_from_cam2world(poses_cam2world[i])
        for j in range(i + 1, n):
            offset = j - i
            if offset < pair_min_offset:
                continue
            if offset > pair_max_offset:
                continue

            c_j = _camera_center_from_cam2world(poses_cam2world[j])
            baseline = float(np.linalg.norm(c_i - c_j))
            if baseline < float(min_baseline_m):
                continue
            if max_baseline_m > 0.0:
                if baseline > float(max_baseline_m):
                    continue

            overlap = overlap_ratio_symmetric(
                depth_i=depthmaps[i],
                K_i=intrinsics[i],
                cam2world_i=poses_cam2world[i],
                depth_j=depthmaps[j],
                K_j=intrinsics[j],
                cam2world_j=poses_cam2world[j],
                rng=rng,
                points_per_frame=int(points_per_frame),
            )
            if overlap < float(min_overlap_ratio):
                continue
            if max_overlap_ratio > 0.0:
                if overlap > float(max_overlap_ratio):
                    continue

            score = float(baseline * overlap)
            if score <= 0.0:
                continue

            local_edges.append((i, j))
            pair_rows.append(
                (
                    np.int32(scene_id),
                    np.int32(global_image_ids[i]),
                    np.int32(global_image_ids[j]),
                    np.float32(score),
                    np.float32(overlap),
                    np.float32(baseline),
                )
            )

    if len(pair_rows) == 0:
        return np.zeros((0,), dtype=PAIR_DTYPE)

    alive_lcc = _largest_connected_component(n, local_edges)
    alive_degree = _prune_min_degree(n, local_edges, int(min_neighbors_per_frame))

    keep_local = alive_lcc.intersection(alive_degree)
    if len(keep_local) == 0:
        return np.zeros((0,), dtype=PAIR_DTYPE)

    out_rows = []
    for row, (i, j) in zip(pair_rows, local_edges):
        if i in keep_local and j in keep_local:
            out_rows.append(row)

    if len(out_rows) == 0:
        return np.zeros((0,), dtype=PAIR_DTYPE)

    return np.asarray(out_rows, dtype=PAIR_DTYPE)


def subsample_pairs_scene_balanced(
    pairs_array: np.ndarray,
    max_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    pairs_array = np.asarray(pairs_array)
    assert pairs_array.ndim == 1, f"pairs_array must be 1D, got {pairs_array.shape}"
    assert pairs_array.dtype.names is not None, "pairs_array must be structured"
    assert "scene_id" in pairs_array.dtype.names, "pairs_array missing scene_id"
    assert "score" in pairs_array.dtype.names, "pairs_array missing score"

    max_samples = int(max_samples)
    assert max_samples > 0, f"max_samples must be >0, got {max_samples}"
    if len(pairs_array) <= max_samples:
        return pairs_array

    scene_ids = np.unique(pairs_array["scene_id"].astype(np.int32))
    per_scene_indices = {}
    for scene_id in scene_ids.tolist():
        scene_mask = pairs_array["scene_id"].astype(np.int32) == int(scene_id)
        scene_indices = np.where(scene_mask)[0]
        assert scene_indices.size > 0, f"empty scene indices for scene_id={scene_id}"
        order = np.argsort(-pairs_array["score"][scene_indices].astype(np.float64))
        per_scene_indices[int(scene_id)] = scene_indices[order].astype(np.int64).tolist()

    scene_ptr = {int(scene_id): 0 for scene_id in per_scene_indices.keys()}
    selected = []
    selected_set = set()

    while len(selected) < max_samples:
        available_scene_ids = []
        for scene_id, scene_rows in per_scene_indices.items():
            ptr = int(scene_ptr[scene_id])
            if ptr < len(scene_rows):
                available_scene_ids.append(int(scene_id))
        if len(available_scene_ids) == 0:
            break

        if len(available_scene_ids) > 1:
            perm = rng.permutation(len(available_scene_ids))
            ordered_scene_ids = [available_scene_ids[int(k)] for k in perm]
        else:
            ordered_scene_ids = available_scene_ids

        for scene_id in ordered_scene_ids:
            ptr = int(scene_ptr[scene_id])
            row_idx = int(per_scene_indices[scene_id][ptr])
            scene_ptr[scene_id] = ptr + 1
            if row_idx in selected_set:
                continue
            selected.append(row_idx)
            selected_set.add(row_idx)
            if len(selected) >= max_samples:
                break

    if len(selected) < max_samples:
        all_indices = np.arange(len(pairs_array), dtype=np.int64)
        remaining = [int(i) for i in all_indices.tolist() if int(i) not in selected_set]
        if len(remaining) > 0:
            remaining_arr = np.asarray(remaining, dtype=np.int64)
            rem_order = np.argsort(-pairs_array["score"][remaining_arr].astype(np.float64))
            for order_idx in rem_order.tolist():
                row_idx = int(remaining_arr[int(order_idx)])
                if row_idx in selected_set:
                    continue
                selected.append(row_idx)
                selected_set.add(row_idx)
                if len(selected) >= max_samples:
                    break

    assert len(selected) >= max_samples, (
        f"could not subsample to max_samples={max_samples}: selected={len(selected)}"
    )
    selected = np.asarray(selected[:max_samples], dtype=np.int64)
    return pairs_array[selected]
