#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import os.path as osp
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2

try:
    import path_to_root  # noqa
except ModuleNotFoundError:
    from . import path_to_root  # noqa

from dust3r.utils.camera_intrinsics import (
    assert_centered_principal_point,
    normalize_centered_intrinsics_to_opencv,
)


INTRINSICS_CONVENTION = "opencv_centered"


class InvalidCameraSplitError(RuntimeError):
    pass

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--omniworld_dir", required=True)
    parser.add_argument("--output_dir", default="data/omniworld_game_processed")
    parser.add_argument("--metadata_filename", default="omniworld_game_samples.npz")
    parser.add_argument("--source_subset", type=str, default="OmniWorld-Game")
    parser.add_argument("--scene_uids", type=str, default="")
    parser.add_argument("--split_indices", type=str, default="")
    parser.add_argument("--metadata_csv", type=str, default="")
    parser.add_argument("--depth_root_override", type=str, default="")
    parser.add_argument("--depth_dir_name", type=str, default="depth")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--max_uids", type=int, default=0)
    parser.add_argument("--max_splits_per_uid", type=int, default=0)
    parser.add_argument("--max_frames_per_split", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--z_far_m", type=float, default=72.0)

    parser.add_argument("--skip_missing_depth", type=int, default=0)
    parser.add_argument("--skip_invalid_camera_splits", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _normalize_csv_arg(raw: str) -> list[str]:
    raw = str(raw).strip()
    if len(raw) == 0:
        return []
    return [x.strip() for x in raw.split(",") if len(x.strip()) > 0]


def _normalize_int_csv_arg(raw: str) -> list[int]:
    values = _normalize_csv_arg(raw)
    return [int(x) for x in values]


def _subset_indices(n: int, max_n: int) -> np.ndarray:
    assert n > 0, f"n must be >0, got {n}"
    if max_n <= 0 or n <= max_n:
        return np.arange(n, dtype=np.int32)
    return np.linspace(0, n - 1, max_n, dtype=np.int32)


def _discover_scene_dirs(root: str) -> list[tuple[str, str]]:
    root = osp.abspath(root)
    assert osp.isdir(root), f"missing directory: {root}"

    out = []
    for cur_root, dirnames, filenames in os.walk(root):
        if "split_info.json" in filenames:
            uid = osp.basename(cur_root.rstrip("/"))
            out.append((uid, cur_root))
            dirnames[:] = []

    assert len(out) > 0, (
        f"no OmniWorld extracted scenes found under {root}; expected scene folders with split_info.json"
    )

    uid_to_dir = {}
    for uid, scene_dir in out:
        assert uid not in uid_to_dir, (
            f"duplicate OmniWorld scene uid={uid!r}: {uid_to_dir[uid]} vs {scene_dir}"
        )
        uid_to_dir[uid] = scene_dir
    return sorted(uid_to_dir.items(), key=lambda x: x[0])


def _load_metric_scale_csv(path: str) -> dict[str, float]:
    path = str(path).strip()
    if len(path) == 0:
        return {}
    assert osp.isfile(path), f"missing metadata_csv: {path}"

    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert "UID" in reader.fieldnames, f"metadata_csv missing UID column: {path}"
        assert "Metric Scale" in reader.fieldnames, (
            f"metadata_csv missing 'Metric Scale' column: {path}"
        )
        for row in reader:
            uid = str(row["UID"]).strip()
            if len(uid) == 0:
                continue
            out[uid] = float(row["Metric Scale"])
    return out


def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    qnorm = float(np.linalg.norm(quat_wxyz))
    assert qnorm > 0.0, "zero-norm quaternion"
    qw, qx, qy, qz = quat_wxyz / qnorm
    return np.asarray(
        [
            [1.0 - 2.0 * qy * qy - 2.0 * qz * qz, 2.0 * qx * qy - 2.0 * qw * qz, 2.0 * qz * qx + 2.0 * qw * qy],
            [2.0 * qx * qy + 2.0 * qw * qz, 1.0 - 2.0 * qx * qx - 2.0 * qz * qz, 2.0 * qy * qz - 2.0 * qw * qx],
            [2.0 * qz * qx - 2.0 * qw * qy, 2.0 * qy * qz + 2.0 * qw * qx, 1.0 - 2.0 * qx * qx - 2.0 * qy * qy],
        ],
        dtype=np.float32,
    )


def _load_split_info(scene_dir: str) -> dict:
    path = osp.join(scene_dir, "split_info.json")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert "split" in payload, f"missing split field in {path}"
    return payload


def _load_camera_poses(scene_dir: str, split_idx: int, metric_scale: float | None) -> tuple[np.ndarray, np.ndarray, list[int]]:
    split_info = _load_split_info(scene_dir)
    raw_frame_ids = split_info["split"][int(split_idx)]
    frame_ids = [int(x) for x in raw_frame_ids]
    frame_count = len(frame_ids)
    assert frame_count > 1, f"{scene_dir}: split {split_idx} has fewer than 2 frames"

    cam_path = osp.join(scene_dir, "camera", f"split_{int(split_idx)}.json")
    assert osp.isfile(cam_path), f"missing camera json: {cam_path}"
    with open(cam_path, "r", encoding="utf-8") as f:
        cam = json.load(f)

    focals = np.asarray(cam["focals"], dtype=np.float32).reshape(-1)
    cx = np.asarray(cam["cx"], dtype=np.float32).reshape(-1)
    cy = np.asarray(cam["cy"], dtype=np.float32).reshape(-1)
    quat_wxyz = np.asarray(cam["quats"], dtype=np.float32)
    trans = np.asarray(cam["trans"], dtype=np.float32)

    if focals.shape[0] == 1:
        focals = np.repeat(focals, frame_count)
    if cx.shape[0] == 1:
        cx = np.repeat(cx, frame_count)
    if cy.shape[0] == 1:
        cy = np.repeat(cy, frame_count)

    assert focals.shape[0] == frame_count, (
        f"{cam_path}: focals length {focals.shape[0]} != frame_count {frame_count}"
    )
    assert cx.shape[0] == frame_count, f"{cam_path}: cx length {cx.shape[0]} != frame_count {frame_count}"
    assert cy.shape[0] == frame_count, f"{cam_path}: cy length {cy.shape[0]} != frame_count {frame_count}"
    assert quat_wxyz.shape == (frame_count, 4), (
        f"{cam_path}: quats shape {quat_wxyz.shape} != ({frame_count}, 4)"
    )
    assert trans.shape == (frame_count, 3), (
        f"{cam_path}: trans shape {trans.shape} != ({frame_count}, 3)"
    )
    bad_focals = (~np.isfinite(focals)) | (focals <= np.float32(1.0))
    if np.any(bad_focals):
        first_bad = int(np.flatnonzero(bad_focals)[0])
        raise InvalidCameraSplitError(
            f"{cam_path}: invalid focal(s) "
            f"min={float(np.min(focals)):.6g} max={float(np.max(focals)):.6g} "
            f"first_bad_idx={first_bad} first_bad_value={float(focals[first_bad]):.6g} "
            f"input_size={cam.get('input_size')!r}"
        )

    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, ...], frame_count, axis=0)
    intrinsics[:, 0, 0] = focals
    intrinsics[:, 1, 1] = focals
    intrinsics[:, 0, 2] = cx
    intrinsics[:, 1, 2] = cy

    world_to_camera = np.repeat(np.eye(4, dtype=np.float32)[None, ...], frame_count, axis=0)
    for idx in range(frame_count):
        world_to_camera[idx, :3, :3] = _quat_wxyz_to_rotmat(quat_wxyz[idx])
        world_to_camera[idx, :3, 3] = trans[idx]

    if metric_scale is not None:
        cam_to_world = np.linalg.inv(world_to_camera).astype(np.float32)
        cam_to_world[:, :3, 3] *= float(metric_scale)
        world_to_camera = np.linalg.inv(cam_to_world).astype(np.float32)

    return intrinsics.astype(np.float32), world_to_camera.astype(np.float32), frame_ids


def _load_depth_png(
    depth_path: str,
    metric_scale: float | None,
    z_far_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    assert osp.isfile(depth_path), f"missing depth png: {depth_path}"
    depthmap = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    assert depthmap is not None, f"failed to read depth png: {depth_path}"
    if depthmap.ndim == 3:
        depthmap = depthmap[..., 0]
    depthmap = np.asarray(depthmap, dtype=np.float32)
    depthmap = depthmap / np.float32(65535.0)

    near_mask = depthmap < np.float32(0.0015)
    far_mask = depthmap > np.float32(65500.0 / 65535.0)
    near = np.float32(1.0)
    far = np.float32(1000.0)
    denom = far - depthmap * (far - near)
    valid_denom = np.isfinite(denom) & (np.abs(denom) > np.float32(1e-8))

    decoded = np.zeros_like(depthmap, dtype=np.float32)
    decoded[valid_denom] = depthmap[valid_denom] / denom[valid_denom] / np.float32(0.004)

    valid = ~(near_mask | far_mask) & valid_denom & np.isfinite(decoded) & (decoded > 0.0)
    if metric_scale is not None:
        decoded[valid] *= np.float32(metric_scale)
    if float(z_far_m) > 0.0:
        valid &= decoded <= np.float32(z_far_m)
    decoded[~valid] = np.float32(0.0)
    return decoded.astype(np.float32), valid.astype(bool)


def _depth_scene_dir(scene_dir: str, depth_root_override: str) -> str:
    if len(str(depth_root_override).strip()) == 0:
        return scene_dir
    return osp.join(osp.abspath(depth_root_override), osp.basename(scene_dir.rstrip("/")))


def _normalize_intrinsics_to_repo_convention(
    intrinsics: np.ndarray,
    image_height: int,
    image_width: int,
) -> np.ndarray:
    K = normalize_centered_intrinsics_to_opencv(
        np.asarray(intrinsics, dtype=np.float32),
        int(image_height),
        int(image_width),
        tol_px=0.75,
    ).astype(np.float32)
    assert_centered_principal_point(
        K,
        int(image_height),
        int(image_width),
        convention="opencv",
        tol_px=1e-3,
        name="OmniWorld intrinsics",
    )
    return K


def _remove_preprocessed_split(output_dir: str, scene_name: str) -> None:
    split_dir = osp.join(output_dir, scene_name)
    if osp.isdir(split_dir):
        shutil.rmtree(split_dir)


def _process_one_scene(
    scene_uid: str,
    scene_dir: str,
    output_dir: str,
    split_indices: list[int],
    max_splits_per_uid: int,
    frame_stride: int,
    max_frames_per_split: int,
    metric_scale: float | None,
    depth_root_override: str,
    depth_dir_name: str,
    skip_missing_depth: bool,
    skip_invalid_camera_splits: bool,
    z_far_m: float,
) -> list[dict]:
    split_info = _load_split_info(scene_dir)
    num_splits = len(split_info["split"])
    available_split_indices = list(range(num_splits))
    if len(split_indices) > 0:
        requested = sorted(set(int(x) for x in split_indices))
        for idx in requested:
            assert 0 <= idx < num_splits, (
                f"{scene_uid}: requested split_idx={idx} out of range for num_splits={num_splits}"
            )
        available_split_indices = requested

    if int(max_splits_per_uid) > 0 and len(available_split_indices) > int(max_splits_per_uid):
        keep = _subset_indices(len(available_split_indices), int(max_splits_per_uid))
        available_split_indices = [available_split_indices[int(i)] for i in keep.tolist()]

    results = []
    scene_depth_dir = osp.join(_depth_scene_dir(scene_dir, depth_root_override), str(depth_dir_name))
    scene_color_dir = osp.join(scene_dir, "color")
    assert osp.isdir(scene_color_dir), f"{scene_uid}: missing color dir: {scene_color_dir}"
    assert osp.isdir(osp.join(scene_dir, "camera")), f"{scene_uid}: missing camera dir"
    available_rgb_ids = {
        int(osp.splitext(name)[0])
        for name in os.listdir(scene_color_dir)
        if name.endswith(".png")
    }
    available_depth_ids = set()
    if osp.isdir(scene_depth_dir):
        available_depth_ids = {
            int(osp.splitext(name)[0])
            for name in os.listdir(scene_depth_dir)
            if name.endswith(".png")
        }

    for split_idx in available_split_indices:
        scene_name = f"{scene_uid}/split_{int(split_idx):04d}"
        try:
            intrinsics_all, world_to_camera_all, frame_ids_all = _load_camera_poses(
                scene_dir=scene_dir,
                split_idx=int(split_idx),
                metric_scale=metric_scale,
            )
        except InvalidCameraSplitError as exc:
            if not bool(skip_invalid_camera_splits):
                raise
            print(f"[omniworld] exclude_invalid_camera_split scene={scene_name} reason={exc}")
            _remove_preprocessed_split(output_dir, scene_name)
            results.append(
                {
                    "excluded": True,
                    "scene_name": scene_name,
                    "reason": str(exc),
                }
            )
            continue
        assert len(frame_ids_all) == intrinsics_all.shape[0] == world_to_camera_all.shape[0]

        keep_frame_idx = np.asarray(
            [
                idx
                for idx, frame_id in enumerate(frame_ids_all)
                if int(frame_id) in available_rgb_ids and int(frame_id) in available_depth_ids
            ],
            dtype=np.int32,
        )
        dropped_unavailable = int(len(frame_ids_all) - keep_frame_idx.size)
        if dropped_unavailable > 0:
            print(
                f"[omniworld] {scene_uid} split={int(split_idx)} "
                f"dropped_unavailable={dropped_unavailable}/{len(frame_ids_all)}"
            )
        if int(frame_stride) > 1:
            keep_frame_idx = keep_frame_idx[:: int(frame_stride)]
        if int(max_frames_per_split) > 0 and keep_frame_idx.size > int(max_frames_per_split):
            subset = _subset_indices(int(keep_frame_idx.size), int(max_frames_per_split))
            keep_frame_idx = keep_frame_idx[subset]
        if keep_frame_idx.size <= 1:
            if dropped_unavailable > 0:
                print(
                    f"[omniworld] {scene_uid} split={int(split_idx)} "
                    f"skipped_after_filtering remaining_frames={int(keep_frame_idx.size)}"
                )
                continue
            raise AssertionError(
                f"{scene_uid}: split {split_idx} has fewer than 2 frames after downsampling"
            )

        scene_image_keys = []
        scene_frame_ids = []

        for local_order_idx in keep_frame_idx.tolist():
            frame_id = int(frame_ids_all[int(local_order_idx)])
            rgb_path = osp.join(scene_color_dir, f"{frame_id:06d}.png")
            depth_path = osp.join(scene_depth_dir, f"{frame_id:06d}.png")

            if not osp.isfile(rgb_path):
                raise FileNotFoundError(f"{scene_uid}: missing rgb png: {rgb_path}")
            if not osp.isfile(depth_path):
                if bool(skip_missing_depth):
                    continue
                raise FileNotFoundError(f"{scene_uid}: missing depth png: {depth_path}")

            image_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
            assert image_bgr is not None, f"{scene_uid}: failed to read rgb png: {rgb_path}"
            depth_m, _ = _load_depth_png(
                depth_path,
                metric_scale=metric_scale,
                z_far_m=float(z_far_m),
            )

            image_height, image_width = image_bgr.shape[:2]
            K_full = _normalize_intrinsics_to_repo_convention(
                intrinsics_all[int(local_order_idx)],
                image_height=image_height,
                image_width=image_width,
            )
            world_to_camera = np.asarray(world_to_camera_all[int(local_order_idx)], dtype=np.float32)
            cam_to_world = np.linalg.inv(world_to_camera).astype(np.float32)

            image_key = f"{scene_name}/frame_{frame_id:06d}"
            out_img = osp.join(output_dir, image_key + ".jpg")
            out_dep = osp.join(output_dir, image_key + ".exr")
            out_npz = osp.join(output_dir, image_key + ".npz")
            os.makedirs(osp.dirname(out_img), exist_ok=True)

            npz_is_current = False
            if osp.isfile(out_npz):
                try:
                    with np.load(out_npz) as existing_npz:
                        prev_conv = (
                            str(existing_npz["intrinsics_convention"])
                            if "intrinsics_convention" in existing_npz.files
                            else ""
                        )
                        prev_K = (
                            np.asarray(existing_npz["intrinsics"], dtype=np.float32)
                            if "intrinsics" in existing_npz.files
                            else None
                        )
                        prev_c2w = (
                            np.asarray(existing_npz["cam2world"], dtype=np.float32)
                            if "cam2world" in existing_npz.files
                            else None
                        )
                        prev_split_idx = (
                            int(existing_npz["split_idx"])
                            if "split_idx" in existing_npz.files
                            else None
                        )
                        prev_frame_id = (
                            int(existing_npz["frame_id"])
                            if "frame_id" in existing_npz.files
                            else None
                        )
                    npz_is_current = (
                        prev_conv == INTRINSICS_CONVENTION
                        and prev_K is not None
                        and prev_c2w is not None
                        and np.allclose(prev_K, K_full, atol=1e-6)
                        and np.allclose(prev_c2w, cam_to_world, atol=1e-6)
                        and prev_split_idx == int(split_idx)
                        and prev_frame_id == int(frame_id)
                    )
                except Exception:
                    npz_is_current = False

            if not osp.isfile(out_img):
                ok_img = cv2.imwrite(out_img, image_bgr)
                assert ok_img, f"{scene_uid}: failed to write rgb image: {out_img}"
            if not osp.isfile(out_dep):
                ok_dep = cv2.imwrite(out_dep, depth_m.astype(np.float32))
                assert ok_dep, f"{scene_uid}: failed to write depth exr: {out_dep}"
            if not npz_is_current:
                np.savez_compressed(
                    out_npz,
                    intrinsics=K_full.astype(np.float32),
                    cam2world=cam_to_world.astype(np.float32),
                    split_idx=np.int32(split_idx),
                    frame_id=np.int32(frame_id),
                    intrinsics_convention=np.asarray(INTRINSICS_CONVENTION, dtype=np.str_),
                )

            scene_image_keys.append(image_key)
            scene_frame_ids.append(frame_id)

        if len(scene_image_keys) < 2:
            if bool(skip_missing_depth):
                continue
            raise AssertionError(
                f"{scene_uid}: split {split_idx} has fewer than 2 valid frames after loading"
            )

        results.append(
            {
                "scene_name": scene_name,
                "split_idx": np.int32(split_idx),
                "image_keys": list(scene_image_keys),
                "frame_ids": np.asarray(scene_frame_ids, dtype=np.int32),
            }
        )

    return results


def main(args):
    assert int(args.num_workers) > 0, f"num_workers must be >0, got {args.num_workers}"
    assert int(args.frame_stride) > 0, f"frame_stride must be >0, got {args.frame_stride}"
    assert int(args.max_uids) >= 0, f"max_uids must be >=0, got {args.max_uids}"
    assert int(args.max_splits_per_uid) >= 0, (
        f"max_splits_per_uid must be >=0, got {args.max_splits_per_uid}"
    )
    assert int(args.max_frames_per_split) >= 0, (
        f"max_frames_per_split must be >=0, got {args.max_frames_per_split}"
    )
    assert int(args.max_samples) >= 0, f"max_samples must be >=0, got {args.max_samples}"
    assert float(args.z_far_m) >= 0.0, f"z_far_m must be >=0, got {args.z_far_m}"
    assert int(args.skip_missing_depth) in (0, 1), (
        f"skip_missing_depth must be 0/1, got {args.skip_missing_depth}"
    )
    assert int(args.skip_invalid_camera_splits) in (0, 1), (
        f"skip_invalid_camera_splits must be 0/1, got {args.skip_invalid_camera_splits}"
    )

    output_dir = osp.abspath(args.output_dir)
    if osp.isdir(output_dir):
        existing = os.listdir(output_dir)
        if len(existing) > 0:
            assert bool(args.overwrite), (
                f"output_dir is not empty: {output_dir}; pass --overwrite to allow writing"
            )
    os.makedirs(output_dir, exist_ok=True)

    scene_entries = _discover_scene_dirs(args.omniworld_dir)
    selected_uids = set(_normalize_csv_arg(args.scene_uids))
    if len(selected_uids) > 0:
        scene_entries = [x for x in scene_entries if x[0] in selected_uids]
        assert len(scene_entries) > 0, (
            f"scene_uids filter removed all scenes: {sorted(selected_uids)}"
        )
    if int(args.max_uids) > 0 and len(scene_entries) > int(args.max_uids):
        scene_entries = scene_entries[: int(args.max_uids)]

    metric_scale_by_uid = _load_metric_scale_csv(args.metadata_csv)
    split_indices = _normalize_int_csv_arg(args.split_indices)

    if len(metric_scale_by_uid) > 0:
        missing_metric_scale = [uid for uid, _ in scene_entries if uid not in metric_scale_by_uid]
        assert len(missing_metric_scale) == 0, (
            f"metadata_csv is missing metric scales for {len(missing_metric_scale)} selected scene(s), "
            f"for example: {missing_metric_scale[:8]}"
        )

    print(
        f"[omniworld] preprocessing uids={len(scene_entries)} workers={int(args.num_workers)} "
        f"subset={args.source_subset} metric_scale={'yes' if len(metric_scale_by_uid) > 0 else 'no'} "
        f"z_far_m={float(args.z_far_m):.1f} output={output_dir}"
    )

    futures = []
    scene_results = []
    excluded_invalid_splits = []
    with ProcessPoolExecutor(max_workers=int(args.num_workers)) as ex:
        for scene_uid, scene_dir in scene_entries:
            metric_scale = metric_scale_by_uid.get(scene_uid, None)
            fut = ex.submit(
                _process_one_scene,
                scene_uid,
                scene_dir,
                output_dir,
                split_indices,
                int(args.max_splits_per_uid),
                int(args.frame_stride),
                int(args.max_frames_per_split),
                metric_scale,
                str(args.depth_root_override).strip(),
                str(args.depth_dir_name).strip(),
                bool(int(args.skip_missing_depth)),
                bool(int(args.skip_invalid_camera_splits)),
                float(args.z_far_m),
            )
            futures.append(fut)

        for fut in tqdm(as_completed(futures), total=len(futures), desc="OmniWorld scenes"):
            for item in fut.result():
                if bool(item.get("excluded", False)):
                    excluded_invalid_splits.append(
                        {
                            "scene_name": str(item["scene_name"]),
                            "reason": str(item["reason"]),
                        }
                    )
                else:
                    scene_results.append(item)

    assert len(scene_results) > 0, "no processed OmniWorld scenes were produced"
    scene_results = sorted(scene_results, key=lambda x: x["scene_name"])

    if int(args.max_samples) > 0:
        keep = _subset_indices(len(scene_results), int(args.max_samples))
        scene_results = [scene_results[int(i)] for i in keep.tolist()]
        assert len(scene_results) == int(args.max_samples), (
            f"requested max_samples={args.max_samples}, got {len(scene_results)}"
        )

    scenes = []
    images = []
    sample_scene_id = []
    sample_scene_name = []
    sample_split_idx = []
    sample_num_views = []
    sample_frame_ids_list = []
    sample_image_ids_list = []

    for scene_id, result in enumerate(scene_results):
        scene_name = str(result["scene_name"])
        local_image_keys = list(result["image_keys"])
        local_frame_ids = np.asarray(result["frame_ids"], dtype=np.int32)
        split_idx = int(result["split_idx"])
        assert len(local_image_keys) >= 2, f"{scene_name}: fewer than 2 local images"
        assert local_frame_ids.shape == (len(local_image_keys),), (
            f"{scene_name}: frame_ids shape mismatch {local_frame_ids.shape}"
        )

        scenes.append(scene_name)
        base_gid = int(len(images))
        for image_key in local_image_keys:
            images.append(str(image_key))

        n_views = len(local_image_keys)
        sample_scene_id.append(np.int32(scene_id))
        sample_scene_name.append(scene_name)
        sample_split_idx.append(np.int32(split_idx))
        sample_num_views.append(np.int32(n_views))
        sample_frame_ids_list.append(local_frame_ids)
        sample_image_ids_list.append(
            np.arange(base_gid, base_gid + n_views, dtype=np.int32)
        )

    n_samples = len(sample_num_views)
    assert n_samples > 0, "no OmniWorld split samples were produced"
    max_views_global = int(max(int(x) for x in sample_num_views))
    sample_image_ids = np.full((n_samples, max_views_global), -1, dtype=np.int32)
    sample_frame_ids = np.full((n_samples, max_views_global), -1, dtype=np.int32)
    for sample_idx in range(n_samples):
        nv = int(sample_num_views[sample_idx])
        sample_image_ids[sample_idx, :nv] = sample_image_ids_list[sample_idx]
        sample_frame_ids[sample_idx, :nv] = sample_frame_ids_list[sample_idx]

    out_meta = osp.join(output_dir, str(args.metadata_filename))
    np.savez_compressed(
        out_meta,
        scenes=np.asarray(scenes, dtype=np.str_),
        images=np.asarray(images, dtype=np.str_),
        sample_scene_id=np.asarray(sample_scene_id, dtype=np.int32),
        sample_scene_name=np.asarray(sample_scene_name, dtype=np.str_),
        sample_split_idx=np.asarray(sample_split_idx, dtype=np.int32),
        sample_num_views=np.asarray(sample_num_views, dtype=np.int32),
        sample_image_ids=sample_image_ids,
        sample_frame_ids=sample_frame_ids,
        is_metric_scale=np.bool_(len(metric_scale_by_uid) > 0),
        max_supported_num_views=np.int32(max_views_global),
        sampling_style=np.asarray("sequence_local_window", dtype=np.str_),
        sampling_max_distance=np.int32(24),
        z_far_m=np.float32(args.z_far_m),
        source_subset=np.asarray(str(args.source_subset), dtype=np.str_),
        depth_source=np.asarray("official_uint16_inverse_or_external_depth_root", dtype=np.str_),
    )

    print(f"[omniworld] wrote {out_meta}")
    out_excluded = osp.join(output_dir, "excluded_invalid_camera_splits.json")
    with open(out_excluded, "w", encoding="utf-8") as f:
        json.dump(excluded_invalid_splits, f, indent=2, sort_keys=True)
    print(f"[omniworld] wrote {out_excluded} count={len(excluded_invalid_splits)}")
    print(
        f"[omniworld] scenes={len(scenes)} images={len(images)} "
        f"samples={n_samples} output_dir={output_dir}"
    )


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args)
