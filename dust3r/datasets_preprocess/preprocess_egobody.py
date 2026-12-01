#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Preprocessing code for EgoBody (multi-view static-frame samples).
#
# Key design decisions:
# - Sample key is (recording, synchronized frame_id), never temporal trajectory windows.
# - Candidate views come from distinct physical cameras at that same frame_id.
# - Large-baseline policy is enforced with overlap constraints and connected-graph checks.
# - Outputs include explicit per-sample diagnostics (baseline/overlap matrices + graph stats).
#
# Processed format (compatible with dust3r/datasets/egobody.py):
#   <output_dir>/<recording>/<sub_x>/frame_YYYYY.jpg
#   <output_dir>/<recording>/<sub_x>/frame_YYYYY.exr
#   <output_dir>/<recording>/<sub_x>/frame_YYYYY.npz   (intrinsics, cam2world)
#   <output_dir>/egobody_pairs.npz                      (global metadata + diagnostics)
# --------------------------------------------------------

import argparse
import datetime as dt
import json
import os
import os.path as osp
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2

# Make repo modules importable when script is executed as a file.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import path_to_root  # noqa: F401
except ModuleNotFoundError:
    from . import path_to_root  # noqa: F401

PAIR_DTYPE = np.dtype(
    [
        ("sample_id", np.int32),
        ("recording_id", np.int32),
        ("im1_id", np.int32),
        ("im2_id", np.int32),
        ("score", np.float32),
        ("baseline_m", np.float32),
        ("overlap_ratio", np.float32),
    ]
)

SUB_TO_CAM_ID = {
    "master": 12,
    "sub_1": 11,
    "sub_2": 13,
    "sub_3": 14,
    "sub_4": 15,
}

CAM_SUBS_SUPPORTED = ("master", "sub_1", "sub_2", "sub_3", "sub_4")

COLOR_ENTRY_RE = re.compile(r"^kinect_color/(recording_[^/]+)/(master|sub_\d+)/frame_(\d+)\.jpg$")
DEPTH_ENTRY_RE = re.compile(r"^kinect_depth/(recording_[^/]+)/(master|sub_\d+)/frame_(\d+)\.png$")


@dataclass(frozen=True)
class CameraParams:
    K_color: np.ndarray
    dist_color: np.ndarray
    K_depth: np.ndarray
    dist_depth: np.ndarray
    T_depth_to_color: np.ndarray


@dataclass(frozen=True)
class RecordingCalibration:
    T_12_to_world: np.ndarray
    T_cam_to_12_raw: dict


@dataclass(frozen=True)
class PoseModeProbeResult:
    mode_name: str
    median_depth_consistency: float
    mean_depth_consistency: float
    median_overlap: float
    mean_overlap: float
    num_pairs: int


@dataclass(frozen=True)
class AcceptedEgoBodyView:
    image_key: str
    sub: str
    sub_id: int
    cam_id: int
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    cam2world: np.ndarray
    view_dir: np.ndarray


@dataclass(frozen=True)
class AcceptedEgoBodySample:
    recording: str
    recording_split: str
    source_scene_name: str
    frame_id: int
    pose_mode_name: str
    views: tuple[AcceptedEgoBodyView, ...]
    baseline_matrix: np.ndarray
    overlap_matrix: np.ndarray
    graph_min_degree: int
    graph_edge_count: int
    graph_density: float
    graph_connected: bool


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--egobody_dir", required=True)
    parser.add_argument("--output_dir", default="data/egobody_processed")
    parser.add_argument(
        "--split",
        choices=("train", "val", "trainval", "test", "all"),
        default="train",
    )
    parser.add_argument("--recordings", type=str, default="")

    parser.add_argument("--target_width", type=int, default=960)
    parser.add_argument("--target_height", type=int, default=540)
    parser.add_argument("--depth_scale_m", type=float, default=1.25e-4)

    parser.add_argument("--min_cameras", type=int, default=4)
    parser.add_argument("--max_cameras", type=int, default=10)
    parser.add_argument("--selection_num_views_min", type=int, default=4)
    parser.add_argument("--selection_num_views_max", type=int, default=10)

    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_samples_per_recording", type=int, default=0)
    parser.add_argument("--tiny_subset_num_samples", type=int, default=0)

    parser.add_argument("--min_valid_pixels_per_view", type=int, default=2048)
    parser.add_argument("--overlap_points_per_view", type=int, default=4096)
    parser.add_argument("--min_overlap_ratio", type=float, default=0.05)
    parser.add_argument("--max_overlap_ratio", type=float, default=0.98)
    parser.add_argument("--min_baseline_m", type=float, default=0.35)
    parser.add_argument("--max_baseline_m", type=float, default=0.0)
    parser.add_argument("--min_neighbors_in_graph", type=int, default=2)

    parser.add_argument("--pose_mode_probe_points", type=int, default=2048)
    parser.add_argument("--pose_mode_probe_frames", type=int, default=3)
    parser.add_argument("--pose_mode_min_overlap", type=float, default=0.03)
    parser.add_argument("--pose_mode_min_depth_consistency", type=float, default=0.20)
    parser.add_argument(
        "--pose_mode",
        type=str,
        choices=("source_to_12", "inverse_source_to_12", "auto"),
        default="source_to_12",
    )
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--metadata_filename", type=str, default="egobody_pairs.npz")
    parser.add_argument("--keep_worker_metadata", action="store_true")

    return parser


def _parse_recordings_arg(recordings_arg):
    text = str(recordings_arg).strip()
    if text == "":
        return None
    out = [x.strip() for x in text.split(",") if x.strip()]
    assert len(out) > 0, "--recordings provided but empty after parsing"
    return set(out)


def _required_files(root):
    needed = {
        "kinect_color_zip": osp.join(root, "kinect_color.zip"),
        "kinect_depth_zip": osp.join(root, "kinect_depth.zip"),
        "kinect_cam_params_zip": osp.join(root, "kinect_cam_params.zip"),
        "calibrations_zip": osp.join(root, "calibrations.zip"),
        "data_info_csv": osp.join(root, "data_info_release.csv"),
        "data_splits_csv": osp.join(root, "data_splits.csv"),
    }
    for name, path in needed.items():
        assert osp.isfile(path), f"missing required EgoBody file ({name}): {path}"
    return needed


def _decode_json_from_zip(zip_obj, path):
    try:
        raw = zip_obj.read(path)
    except KeyError as exc:
        raise FileNotFoundError(f"missing entry in zip: {path}") from exc
    return json.loads(raw)


def _build_frame_index(zip_obj, regex):
    rec_to_sub_to_frames = {}
    for entry in zip_obj.namelist():
        match = regex.match(entry)
        if match is None:
            continue
        recording = match.group(1)
        sub = match.group(2)
        frame_id = int(match.group(3))
        if recording not in rec_to_sub_to_frames:
            rec_to_sub_to_frames[recording] = {}
        if sub not in rec_to_sub_to_frames[recording]:
            rec_to_sub_to_frames[recording][sub] = []
        rec_to_sub_to_frames[recording][sub].append(frame_id)

    assert len(rec_to_sub_to_frames) > 0, "empty frame index from zip"

    for recording in rec_to_sub_to_frames:
        for sub in rec_to_sub_to_frames[recording]:
            vals = sorted(rec_to_sub_to_frames[recording][sub])
            assert len(vals) > 0, f"recording {recording} has empty frame list for {sub}"
            rec_to_sub_to_frames[recording][sub] = vals

    return rec_to_sub_to_frames


def _load_split_map(csv_path):
    split_map = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        assert header == ["train", "val", "test"], f"unexpected split csv header: {header}"
        for line in f:
            line = line.strip()
            if line == "":
                continue
            train_name, val_name, test_name = line.split(",")
            if train_name != "":
                assert train_name not in split_map, f"duplicate recording in splits: {train_name}"
                split_map[train_name] = "train"
            if val_name != "":
                assert val_name not in split_map, f"duplicate recording in splits: {val_name}"
                split_map[val_name] = "val"
            if test_name != "":
                assert test_name not in split_map, f"duplicate recording in splits: {test_name}"
                split_map[test_name] = "test"
    assert len(split_map) > 0, f"failed to parse splits from {csv_path}"
    return split_map


def _load_recording_ranges(csv_path):
    import csv

    info_by_recording = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = [
            "scene_name",
            "body_idx_0",
            "body_idx_1",
            "start_frame",
            "end_frame",
            "body_idx_fpv",
            "recording_name",
        ]
        assert reader.fieldnames == expected, f"unexpected data_info header: {reader.fieldnames}"

        for row in reader:
            recording = row["recording_name"].strip()
            start_frame = int(row["start_frame"])
            end_frame = int(row["end_frame"])
            assert start_frame <= end_frame, (
                f"bad frame range for {recording}: start={start_frame} end={end_frame}"
            )
            assert recording not in info_by_recording, f"duplicate recording in data_info: {recording}"
            info_by_recording[recording] = {
                "scene_name": row["scene_name"].strip(),
                "start_frame": start_frame,
                "end_frame": end_frame,
            }

    assert len(info_by_recording) > 0, f"failed to parse recording ranges from {csv_path}"
    return info_by_recording


def _load_camera_params(cam_zip):
    params = {}
    for sub in CAM_SUBS_SUPPORTED:
        cam_name = f"kinect_{sub}"
        color_path = f"kinect_cam_params/{cam_name}/Color.json"
        ir_path = f"kinect_cam_params/{cam_name}/IR.json"

        color_json = _decode_json_from_zip(cam_zip, color_path)
        ir_json = _decode_json_from_zip(cam_zip, ir_path)

        assert "camera_mtx" in color_json, f"missing camera_mtx in {color_path}"
        assert "k" in color_json, f"missing k in {color_path}"
        assert "ext_color2depth" in color_json, f"missing ext_color2depth in {color_path}"
        assert "camera_mtx" in ir_json, f"missing camera_mtx in {ir_path}"
        assert "k" in ir_json, f"missing k in {ir_path}"
        assert "ext_depth2color" in ir_json, f"missing ext_depth2color in {ir_path}"

        K_color = np.asarray(color_json["camera_mtx"], dtype=np.float32)
        dist_color = np.asarray(color_json["k"], dtype=np.float32).reshape(-1)
        K_depth = np.asarray(ir_json["camera_mtx"], dtype=np.float32)
        dist_depth = np.asarray(ir_json["k"], dtype=np.float32).reshape(-1)
        T_color_to_depth = np.asarray(color_json["ext_color2depth"], dtype=np.float32)
        T_depth_to_color = np.asarray(ir_json["ext_depth2color"], dtype=np.float32)

        assert K_color.shape == (3, 3), f"bad color intrinsics shape for {sub}: {K_color.shape}"
        assert K_depth.shape == (3, 3), f"bad depth intrinsics shape for {sub}: {K_depth.shape}"
        assert dist_color.size >= 5, f"bad color distortion shape for {sub}: {dist_color.shape}"
        assert dist_depth.size >= 5, f"bad depth distortion shape for {sub}: {dist_depth.shape}"
        assert T_color_to_depth.shape == (4, 4), f"bad ext_color2depth shape for {sub}: {T_color_to_depth.shape}"
        assert T_depth_to_color.shape == (4, 4), f"bad ext_depth2color shape for {sub}: {T_depth_to_color.shape}"
        T_depth_to_color_from_color = np.linalg.inv(T_color_to_depth).astype(np.float32)
        assert np.allclose(T_depth_to_color_from_color, T_depth_to_color, atol=1e-3, rtol=1e-3), (
            f"inconsistent depth/color extrinsics for {sub}"
        )

        params[sub] = CameraParams(
            K_color=K_color,
            dist_color=dist_color,
            K_depth=K_depth,
            dist_depth=dist_depth,
            T_depth_to_color=T_depth_to_color,
        )

    return params


def _load_recording_calibration(calib_zip, recording, subs):
    prefix = f"calibrations/{recording}/cal_trans/"
    world_prefix = prefix + "kinect12_to_world/"

    world_entries = [
        name
        for name in calib_zip.namelist()
        if name.startswith(world_prefix) and name.endswith(".json")
    ]
    assert len(world_entries) == 1, (
        f"recording {recording} must have exactly one kinect12_to_world json, got {len(world_entries)}"
    )
    T_12_to_world = np.asarray(
        _decode_json_from_zip(calib_zip, world_entries[0])["trans"],
        dtype=np.float32,
    )
    assert T_12_to_world.shape == (4, 4), (
        f"bad kinect12_to_world shape for {recording}: {T_12_to_world.shape}"
    )

    T_cam_to_12_raw = {}
    for sub in subs:
        if sub == "master":
            T_cam_to_12_raw[sub] = np.eye(4, dtype=np.float32)
            continue
        cam_id = SUB_TO_CAM_ID[sub]
        rel_name = f"kinect_{cam_id}to12_color.json"
        entry = prefix + rel_name
        raw = _decode_json_from_zip(calib_zip, entry)
        assert "trans" in raw, f"missing trans in {entry}"
        T_raw = np.asarray(raw["trans"], dtype=np.float32)
        assert T_raw.shape == (4, 4), f"bad transform shape in {entry}: {T_raw.shape}"
        T_cam_to_12_raw[sub] = T_raw

    return RecordingCalibration(T_12_to_world=T_12_to_world, T_cam_to_12_raw=T_cam_to_12_raw)


def _decode_color_rgb(color_zip, recording, sub, frame_id):
    path = f"kinect_color/{recording}/{sub}/frame_{frame_id:05d}.jpg"
    try:
        raw = color_zip.read(path)
    except KeyError as exc:
        raise FileNotFoundError(f"missing color frame in zip: {path}") from exc

    img_bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_bgr is not None, f"failed decoding jpeg: {path}"
    assert img_bgr.ndim == 3 and img_bgr.shape[2] == 3, f"bad color image shape for {path}: {img_bgr.shape}"
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def _decode_depth_raw(depth_zip, recording, sub, frame_id):
    path = f"kinect_depth/{recording}/{sub}/frame_{frame_id:05d}.png"
    try:
        raw = depth_zip.read(path)
    except KeyError as exc:
        raise FileNotFoundError(f"missing depth frame in zip: {path}") from exc

    depth = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert depth is not None, f"failed decoding depth png: {path}"
    assert depth.ndim == 2, f"bad depth shape for {path}: {depth.shape}"
    assert depth.dtype == np.uint16, f"bad depth dtype for {path}: {depth.dtype}"
    return depth


def _align_depth_to_color(
    depth_raw_u16,
    camera_params,
    color_height,
    color_width,
    depth_scale_m,
    color_intrinsics=None,
):
    assert depth_raw_u16.ndim == 2, f"depth must be 2D, got {depth_raw_u16.shape}"
    assert color_height > 0 and color_width > 0
    assert depth_scale_m > 0.0

    K_depth = camera_params.K_depth
    dist_depth = camera_params.dist_depth
    if color_intrinsics is None:
        K_color = camera_params.K_color
    else:
        K_color = np.asarray(color_intrinsics, dtype=np.float32)
        assert K_color.shape == (3, 3), f"bad color intrinsics shape: {K_color.shape}"
    dist_color = camera_params.dist_color
    T_depth_to_color = camera_params.T_depth_to_color

    valid = (depth_raw_u16 > 0) & (depth_raw_u16 < np.uint16(65535))
    ys, xs = np.nonzero(valid)

    depth_color = np.zeros((color_height, color_width), dtype=np.float32)
    if xs.size == 0:
        return depth_color

    z = depth_raw_u16[ys, xs].astype(np.float32) * np.float32(depth_scale_m)
    uv_depth = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1).reshape(1, -1, 2)
    uv_depth_undist = cv2.undistortPoints(uv_depth, K_depth, dist_depth).reshape(-1, 2).astype(np.float32)
    x_d = uv_depth_undist[:, 0] * z
    y_d = uv_depth_undist[:, 1] * z

    pts_depth = np.stack([x_d, y_d, z], axis=1).astype(np.float32)
    pts_depth_h = np.concatenate([pts_depth, np.ones((pts_depth.shape[0], 1), dtype=np.float32)], axis=1)
    pts_color_h = (T_depth_to_color @ pts_depth_h.T).T
    pts_color = pts_color_h[:, :3]

    z_c = pts_color[:, 2].astype(np.float32)
    valid_z = z_c > 1e-6
    if not np.any(valid_z):
        return depth_color

    pts_color = pts_color[valid_z]
    z_c = z_c[valid_z]

    uv_color, _ = cv2.projectPoints(
        pts_color,
        np.zeros((3,), dtype=np.float32),
        np.zeros((3,), dtype=np.float32),
        K_color,
        dist_color,
    )
    uv_color = uv_color.reshape(-1, 2)
    u = np.round(uv_color[:, 0]).astype(np.int32)
    v = np.round(uv_color[:, 1]).astype(np.int32)

    in_bounds = (
        (u >= 0)
        & (u < color_width)
        & (v >= 0)
        & (v < color_height)
    )
    if not np.any(in_bounds):
        return depth_color

    u = u[in_bounds]
    v = v[in_bounds]
    z_c = z_c[in_bounds]

    flat_idx = v * color_width + u
    zbuf = np.full((color_height * color_width,), np.inf, dtype=np.float32)
    np.minimum.at(zbuf, flat_idx, z_c)

    depth_color = zbuf.reshape(color_height, color_width)
    depth_color[~np.isfinite(depth_color)] = 0.0
    return depth_color


def _resize_color_and_intrinsics(color_rgb, color_intrinsics, target_resolution):
    assert color_rgb.ndim == 3 and color_rgb.shape[2] == 3, f"bad color image shape: {color_rgb.shape}"
    assert color_intrinsics.shape == (3, 3), f"bad color intrinsics shape: {color_intrinsics.shape}"

    target_w = int(target_resolution[0])
    target_h = int(target_resolution[1])
    assert target_w > 0 and target_h > 0, f"bad target resolution: {target_resolution}"

    src_h, src_w = color_rgb.shape[:2]
    sx = float(target_w) / float(src_w)
    sy = float(target_h) / float(src_h)
    assert sx > 0.0 and sy > 0.0

    if target_w < src_w or target_h < src_h:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR
    rgb_resized = cv2.resize(color_rgb, (target_w, target_h), interpolation=interp)
    assert rgb_resized.shape[:2] == (target_h, target_w)

    K_resized = np.asarray(color_intrinsics, dtype=np.float32).copy()
    K_resized[0, 0] *= np.float32(sx)
    K_resized[1, 1] *= np.float32(sy)
    K_resized[0, 2] *= np.float32(sx)
    K_resized[1, 2] *= np.float32(sy)
    assert K_resized.shape == (3, 3)
    return rgb_resized, K_resized


def _target_resolution_for_image(image_shape, target_width, target_height):
    h, w = image_shape[:2]
    if w >= h:
        return (int(target_width), int(target_height))
    return (int(target_height), int(target_width))


def _build_cam2world_map(calibration, mode_name):
    assert mode_name in ("source_to_12", "inverse_source_to_12")

    out = {}
    for sub, T_cam_to_12_raw in calibration.T_cam_to_12_raw.items():
        if mode_name == "source_to_12":
            T_cam_to_12 = T_cam_to_12_raw
        else:
            T_cam_to_12 = np.linalg.inv(T_cam_to_12_raw).astype(np.float32)

        cam2world = calibration.T_12_to_world @ T_cam_to_12
        cam2world = np.asarray(cam2world, dtype=np.float32)
        assert cam2world.shape == (4, 4), f"bad cam2world shape for {sub}: {cam2world.shape}"
        out[sub] = cam2world

    return out


def _sample_world_points(depthmap, intrinsics, cam2world, points_per_view):
    assert depthmap.ndim == 2, f"depthmap must be 2D, got {depthmap.shape}"
    assert intrinsics.shape == (3, 3), f"intrinsics must be (3,3), got {intrinsics.shape}"
    assert cam2world.shape == (4, 4), f"cam2world must be (4,4), got {cam2world.shape}"
    assert points_per_view > 0

    valid = np.isfinite(depthmap) & (depthmap > 0)
    valid_flat = np.flatnonzero(valid.reshape(-1))
    if valid_flat.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if valid_flat.size > points_per_view:
        step = max(1, valid_flat.size // points_per_view)
        valid_flat = valid_flat[::step]
        if valid_flat.size > points_per_view:
            valid_flat = valid_flat[:points_per_view]

    h, w = depthmap.shape
    ys, xs = np.unravel_index(valid_flat, (h, w))
    z = depthmap[ys, xs].astype(np.float32)

    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    assert fx > 0.0 and fy > 0.0, f"invalid intrinsics fx/fy: {fx}, {fy}"

    x = (xs.astype(np.float32) - np.float32(cx)) * z / np.float32(fx)
    y = (ys.astype(np.float32) - np.float32(cy)) * z / np.float32(fy)
    pts_cam = np.stack([x, y, z], axis=1).astype(np.float32)

    rot = cam2world[:3, :3].astype(np.float32)
    trans = cam2world[:3, 3].astype(np.float32)
    pts_world = pts_cam @ rot.T + trans[None, :]
    assert pts_world.ndim == 2 and pts_world.shape[1] == 3
    return pts_world


def _projected_inbounds_ratio(points_world, intrinsics, cam2world, width, height):
    assert intrinsics.shape == (3, 3)
    assert cam2world.shape == (4, 4)
    assert points_world.ndim == 2 and points_world.shape[1] == 3
    assert width > 0 and height > 0

    if points_world.shape[0] == 0:
        return 0.0

    world2cam = np.linalg.inv(cam2world).astype(np.float32)
    rot = world2cam[:3, :3]
    trans = world2cam[:3, 3]
    pts_cam = points_world @ rot.T + trans[None, :]

    z = pts_cam[:, 2]
    valid_z = z > 1e-6
    if not np.any(valid_z):
        return 0.0

    pts_cam = pts_cam[valid_z]
    proj = pts_cam @ intrinsics.T
    u = proj[:, 0] / proj[:, 2]
    v = proj[:, 1] / proj[:, 2]

    in_bounds = (
        (u >= 0.0)
        & (u < float(width))
        & (v >= 0.0)
        & (v < float(height))
    )
    return float(in_bounds.sum()) / float(points_world.shape[0])


def _symmetric_overlap_ratio(
    pts_world_i,
    K_i,
    cam2world_i,
    width_i,
    height_i,
    pts_world_j,
    K_j,
    cam2world_j,
    width_j,
    height_j,
):
    overlap_ij = _projected_inbounds_ratio(pts_world_i, K_j, cam2world_j, width_j, height_j)
    overlap_ji = _projected_inbounds_ratio(pts_world_j, K_i, cam2world_i, width_i, height_i)
    return min(overlap_ij, overlap_ji)


def _depth_consistency_ratio(
    points_world,
    intrinsics,
    cam2world,
    depthmap,
    rel_tol=0.10,
    abs_tol_m=0.08,
):
    assert points_world.ndim == 2 and points_world.shape[1] == 3
    assert intrinsics.shape == (3, 3)
    assert cam2world.shape == (4, 4)
    assert depthmap.ndim == 2
    assert rel_tol > 0.0
    assert abs_tol_m > 0.0

    if points_world.shape[0] == 0:
        return 0.0

    world2cam = np.linalg.inv(cam2world).astype(np.float32)
    rot = world2cam[:3, :3]
    trans = world2cam[:3, 3]
    pts_cam = points_world @ rot.T + trans[None, :]
    z = pts_cam[:, 2]
    valid_z = z > 1e-6
    if not np.any(valid_z):
        return 0.0

    pts_cam = pts_cam[valid_z]
    z = z[valid_z]

    proj = pts_cam @ intrinsics.T
    u = proj[:, 0] / proj[:, 2]
    v = proj[:, 1] / proj[:, 2]
    u_i = np.rint(u).astype(np.int32)
    v_i = np.rint(v).astype(np.int32)

    h, w = depthmap.shape
    in_bounds = (
        (u_i >= 0)
        & (u_i < w)
        & (v_i >= 0)
        & (v_i < h)
    )
    if not np.any(in_bounds):
        return 0.0

    u_i = u_i[in_bounds]
    v_i = v_i[in_bounds]
    z = z[in_bounds]
    z_tgt = depthmap[v_i, u_i]
    valid_tgt = np.isfinite(z_tgt) & (z_tgt > 0.0)
    if not np.any(valid_tgt):
        return 0.0

    z = z[valid_tgt]
    z_tgt = z_tgt[valid_tgt]
    abs_err = np.abs(z - z_tgt)
    rel_err = abs_err / np.maximum(z_tgt, 1e-6)
    ok = (rel_err < rel_tol) | (abs_err < abs_tol_m)
    return float(ok.sum()) / float(ok.shape[0])


def _is_connected(adjacency):
    assert adjacency.ndim == 2 and adjacency.shape[0] == adjacency.shape[1]
    n = adjacency.shape[0]
    if n == 0:
        return False

    visited = np.zeros((n,), dtype=bool)
    stack = [0]
    visited[0] = True

    while len(stack) > 0:
        cur = stack.pop()
        neighbors = np.flatnonzero(adjacency[cur])
        for nxt in neighbors:
            if visited[nxt]:
                continue
            visited[nxt] = True
            stack.append(int(nxt))

    return bool(visited.all())


def _build_graph_stats(overlap_matrix, baseline_matrix, args):
    n = overlap_matrix.shape[0]
    assert overlap_matrix.shape == (n, n)
    assert baseline_matrix.shape == (n, n)

    valid_overlap = (overlap_matrix >= np.float32(args.min_overlap_ratio)) & (
        overlap_matrix <= np.float32(args.max_overlap_ratio)
    )

    valid_baseline = baseline_matrix >= np.float32(args.min_baseline_m)
    if args.max_baseline_m > 0.0:
        valid_baseline = valid_baseline & (baseline_matrix <= np.float32(args.max_baseline_m))

    adjacency = valid_overlap & valid_baseline
    np.fill_diagonal(adjacency, False)

    degrees = adjacency.sum(axis=1).astype(np.int32)
    edge_count = int(adjacency.sum() // 2)
    denom = max(1, n * (n - 1) // 2)
    density = float(edge_count) / float(denom)
    connected = _is_connected(adjacency)

    return {
        "adjacency": adjacency,
        "degrees": degrees,
        "edge_count": edge_count,
        "density": density,
        "connected": connected,
    }


def _resolve_pose_mode_for_recording(
    recording,
    subs,
    probe_frames,
    calibration,
    camera_params,
    color_zip,
    depth_zip,
    args,
):
    assert len(subs) >= 2
    assert len(probe_frames) > 0

    mode_candidates = ["source_to_12", "inverse_source_to_12"]
    mode_results = []

    for mode_name in mode_candidates:
        cam2world_by_sub = _build_cam2world_map(calibration, mode_name)

        overlap_values = []
        depth_consistency_values = []
        for frame_id in probe_frames:
            depth_by_sub = {}
            K_by_sub = {}
            wh_by_sub = {}

            for sub in subs:
                color_rgb = _decode_color_rgb(color_zip, recording, sub, frame_id)
                depth_raw = _decode_depth_raw(depth_zip, recording, sub, frame_id)

                if args.target_width > 0:
                    target_resolution = _target_resolution_for_image(
                        color_rgb.shape,
                        args.target_width,
                        args.target_height,
                    )
                    rgb_resized, K_color = _resize_color_and_intrinsics(
                        color_rgb=color_rgb,
                        color_intrinsics=camera_params[sub].K_color,
                        target_resolution=target_resolution,
                    )
                else:
                    rgb_resized = np.asarray(color_rgb, dtype=np.uint8)
                    K_color = np.asarray(camera_params[sub].K_color, dtype=np.float32).copy()
                h_out, w_out = rgb_resized.shape[:2]
                depth_color = _align_depth_to_color(
                    depth_raw_u16=depth_raw,
                    camera_params=camera_params[sub],
                    color_height=h_out,
                    color_width=w_out,
                    depth_scale_m=args.depth_scale_m,
                    color_intrinsics=K_color,
                )

                depth_by_sub[sub] = np.asarray(depth_color, dtype=np.float32)
                K_by_sub[sub] = np.asarray(K_color, dtype=np.float32)
                h_out, w_out = depth_by_sub[sub].shape
                wh_by_sub[sub] = (w_out, h_out)

            for i in range(len(subs)):
                for j in range(i + 1, len(subs)):
                    sub_i = subs[i]
                    sub_j = subs[j]

                    pts_i = _sample_world_points(
                        depthmap=depth_by_sub[sub_i],
                        intrinsics=K_by_sub[sub_i],
                        cam2world=cam2world_by_sub[sub_i],
                        points_per_view=args.pose_mode_probe_points,
                    )
                    pts_j = _sample_world_points(
                        depthmap=depth_by_sub[sub_j],
                        intrinsics=K_by_sub[sub_j],
                        cam2world=cam2world_by_sub[sub_j],
                        points_per_view=args.pose_mode_probe_points,
                    )

                    w_i, h_i = wh_by_sub[sub_i]
                    w_j, h_j = wh_by_sub[sub_j]
                    overlap = _symmetric_overlap_ratio(
                        pts_world_i=pts_i,
                        K_i=K_by_sub[sub_i],
                        cam2world_i=cam2world_by_sub[sub_i],
                        width_i=w_i,
                        height_i=h_i,
                        pts_world_j=pts_j,
                        K_j=K_by_sub[sub_j],
                        cam2world_j=cam2world_by_sub[sub_j],
                        width_j=w_j,
                        height_j=h_j,
                    )
                    overlap_values.append(float(overlap))

                    consistency_ij = _depth_consistency_ratio(
                        points_world=pts_i,
                        intrinsics=K_by_sub[sub_j],
                        cam2world=cam2world_by_sub[sub_j],
                        depthmap=depth_by_sub[sub_j],
                    )
                    consistency_ji = _depth_consistency_ratio(
                        points_world=pts_j,
                        intrinsics=K_by_sub[sub_i],
                        cam2world=cam2world_by_sub[sub_i],
                        depthmap=depth_by_sub[sub_i],
                    )
                    depth_consistency_values.append(float(min(consistency_ij, consistency_ji)))

        assert len(overlap_values) > 0, f"no probe overlap values for recording {recording}"
        assert len(depth_consistency_values) > 0, f"no probe depth consistency values for recording {recording}"
        mode_results.append(
            PoseModeProbeResult(
                mode_name=mode_name,
                median_depth_consistency=float(np.median(depth_consistency_values)),
                mean_depth_consistency=float(np.mean(depth_consistency_values)),
                median_overlap=float(np.median(overlap_values)),
                mean_overlap=float(np.mean(overlap_values)),
                num_pairs=len(overlap_values),
            )
        )

    mode_results = sorted(
        mode_results,
        key=lambda x: (
            x.median_depth_consistency,
            x.mean_depth_consistency,
            x.median_overlap,
            x.mean_overlap,
        ),
        reverse=True,
    )
    best = mode_results[0]
    assert best.median_depth_consistency >= args.pose_mode_min_depth_consistency, (
        f"recording {recording}: unresolved pose mode, best median depth consistency="
        f"{best.median_depth_consistency:.4f} is below threshold {args.pose_mode_min_depth_consistency:.4f}"
    )

    return best, mode_results


def _save_processed_view(
    output_dir,
    recording,
    sub,
    frame_id,
    rgb,
    depth,
    intrinsics,
    cam2world,
):
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert depth.ndim == 2
    assert intrinsics.shape == (3, 3)
    assert cam2world.shape == (4, 4)

    rel_stem = osp.join(recording, sub, f"frame_{frame_id:05d}")
    out_stem = osp.join(output_dir, rel_stem)
    out_dir = osp.dirname(out_stem)
    os.makedirs(out_dir, exist_ok=True)

    img_path = out_stem + ".jpg"
    depth_path = out_stem + ".exr"
    meta_path = out_stem + ".npz"

    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok_img = cv2.imwrite(img_path, rgb_bgr)
    assert ok_img, f"failed writing image: {img_path}"

    ok_depth = cv2.imwrite(depth_path, depth.astype(np.float32))
    assert ok_depth, f"failed writing depth exr: {depth_path}"

    np.savez(
        meta_path,
        intrinsics=intrinsics.astype(np.float32),
        cam2world=cam2world.astype(np.float32),
    )

    return rel_stem


def _recording_common_frames(recording, subs, color_index, depth_index, frame_start, frame_end):
    assert recording in color_index, f"recording missing in color index: {recording}"
    assert recording in depth_index, f"recording missing in depth index: {recording}"

    common = None
    for sub in subs:
        assert sub in color_index[recording], f"recording {recording} missing color sub {sub}"
        assert sub in depth_index[recording], f"recording {recording} missing depth sub {sub}"

        color_frames = set(color_index[recording][sub])
        depth_frames = set(depth_index[recording][sub])
        both = color_frames.intersection(depth_frames)
        assert len(both) > 0, f"recording {recording} sub {sub} has zero shared color/depth frames"

        both = {f for f in both if frame_start <= f <= frame_end}
        if common is None:
            common = both
        else:
            common = common.intersection(both)

    assert common is not None and len(common) > 0, (
        f"recording {recording} has no synchronized frames in [{frame_start}, {frame_end}]"
    )

    return sorted(common)


def _camera_centers_and_dirs(cam2world_by_sub, subs):
    centers = []
    dirs = []
    for sub in subs:
        pose = cam2world_by_sub[sub]
        center = pose[:3, 3].astype(np.float32)
        forward = pose[:3, 2].astype(np.float32)
        norm = np.linalg.norm(forward)
        assert norm > 0.0, f"zero forward-vector norm for {sub}"
        forward = forward / norm
        centers.append(center)
        dirs.append(forward)
    centers = np.stack(centers, axis=0)
    dirs = np.stack(dirs, axis=0)
    return centers, dirs


def _pairwise_baseline_matrix(camera_centers):
    n = camera_centers.shape[0]
    mat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(camera_centers[i] - camera_centers[j]))
            mat[i, j] = np.float32(d)
            mat[j, i] = np.float32(d)
    return mat


def _collect_probe_frames(common_frames, num_probe):
    assert len(common_frames) > 0
    assert num_probe >= 1

    if len(common_frames) <= num_probe:
        return list(common_frames)

    idxs = np.linspace(0, len(common_frames) - 1, num_probe)
    idxs = np.round(idxs).astype(np.int64)

    out = []
    seen = set()
    for idx in idxs.tolist():
        frame_id = int(common_frames[idx])
        if frame_id in seen:
            continue
        out.append(frame_id)
        seen.add(frame_id)
    assert len(out) > 0
    return out


def _should_take_recording(recording, split_map, split_arg, recordings_filter):
    if recordings_filter is not None:
        if recording not in recordings_filter:
            return False

    if split_arg == "all":
        return True

    assert recording in split_map, f"recording {recording} missing from split csv"
    if split_arg == "trainval":
        return split_map[recording] in ("train", "val")
    return split_map[recording] == split_arg


def _list_selected_egobody_recordings(args):
    required = _required_files(args.egobody_dir)
    split_map = _load_split_map(required["data_splits_csv"])
    recordings_filter = _parse_recordings_arg(args.recordings)

    color_zip = zipfile.ZipFile(required["kinect_color_zip"], "r")
    depth_zip = zipfile.ZipFile(required["kinect_depth_zip"], "r")
    try:
        color_index = _build_frame_index(color_zip, COLOR_ENTRY_RE)
        depth_index = _build_frame_index(depth_zip, DEPTH_ENTRY_RE)
    finally:
        color_zip.close()
        depth_zip.close()

    all_recordings = sorted(set(color_index.keys()).intersection(depth_index.keys()))
    assert len(all_recordings) > 0, "no overlapping recordings in color/depth archives"

    selected_recordings = []
    for recording in all_recordings:
        if not _should_take_recording(recording, split_map, args.split, recordings_filter):
            continue
        selected_recordings.append(recording)

    assert len(selected_recordings) > 0, (
        f"no recordings selected after split/filtering (split={args.split}, recordings={args.recordings!r})"
    )
    return selected_recordings


def iter_accepted_egobody_raw_samples(
    args,
    required_num_views,
    selected_recordings=None,
    max_samples_total=0,
    max_samples_per_recording=0,
    recording_target_frames=None,
):
    assert required_num_views >= 2, f"required_num_views must be >= 2, got {required_num_views}"
    assert max_samples_total >= 0, f"max_samples_total must be >= 0, got {max_samples_total}"
    assert max_samples_per_recording >= 0, (
        f"max_samples_per_recording must be >= 0, got {max_samples_per_recording}"
    )

    required = _required_files(args.egobody_dir)
    split_map = _load_split_map(required["data_splits_csv"])
    range_map = _load_recording_ranges(required["data_info_csv"])
    recordings_filter = _parse_recordings_arg(args.recordings)

    color_zip = zipfile.ZipFile(required["kinect_color_zip"], "r")
    depth_zip = zipfile.ZipFile(required["kinect_depth_zip"], "r")
    cam_zip = zipfile.ZipFile(required["kinect_cam_params_zip"], "r")
    calib_zip = zipfile.ZipFile(required["calibrations_zip"], "r")
    try:
        color_index = _build_frame_index(color_zip, COLOR_ENTRY_RE)
        depth_index = _build_frame_index(depth_zip, DEPTH_ENTRY_RE)
        camera_params = _load_camera_params(cam_zip)

        if selected_recordings is None:
            selected_recordings = []
            for recording in sorted(set(color_index.keys()).intersection(depth_index.keys())):
                if not _should_take_recording(recording, split_map, args.split, recordings_filter):
                    continue
                selected_recordings.append(recording)
        assert len(selected_recordings) > 0, "iter_accepted_egobody_raw_samples got zero selected recordings"

        accepted_total = 0
        for recording in selected_recordings:
            per_recording_count = 0
            if recording not in range_map:
                raise RuntimeError(f"recording {recording} missing in data_info_release.csv")

            available_subs = sorted(
                set(color_index[recording].keys())
                .intersection(depth_index[recording].keys())
                .intersection(set(CAM_SUBS_SUPPORTED))
            )
            if len(available_subs) < args.min_cameras:
                continue
            if len(available_subs) > args.max_cameras:
                available_subs = available_subs[: args.max_cameras]
            if len(available_subs) < required_num_views:
                continue

            frame_start = int(range_map[recording]["start_frame"])
            frame_end = int(range_map[recording]["end_frame"])
            common_frames = _recording_common_frames(
                recording=recording,
                subs=available_subs,
                color_index=color_index,
                depth_index=depth_index,
                frame_start=frame_start,
                frame_end=frame_end,
            )
            common_frames = common_frames[:: args.frame_stride]
            assert len(common_frames) > 0, (
                f"recording {recording} lost all frames after stride={args.frame_stride}"
            )
            if recording_target_frames is not None and recording in recording_target_frames:
                target_frame = int(recording_target_frames[recording])
                common_frames = sorted(common_frames, key=lambda fid: (abs(int(fid) - target_frame), int(fid)))

            calibration = _load_recording_calibration(calib_zip, recording, available_subs)
            probe_frames = _collect_probe_frames(common_frames, args.pose_mode_probe_frames)
            best_mode, mode_results = _resolve_pose_mode_for_recording(
                recording=recording,
                subs=available_subs,
                probe_frames=probe_frames,
                calibration=calibration,
                camera_params=camera_params,
                color_zip=color_zip,
                depth_zip=depth_zip,
                args=args,
            )
            mode_by_name = {x.mode_name: x for x in mode_results}
            if args.pose_mode == "auto":
                selected_mode = best_mode
            else:
                assert args.pose_mode in mode_by_name, (
                    f"pose mode {args.pose_mode} missing in probe results"
                )
                selected_mode = mode_by_name[args.pose_mode]
                assert selected_mode.median_overlap >= args.pose_mode_min_overlap, (
                    f"recording {recording}: requested pose mode {args.pose_mode} failed "
                    f"median overlap check ({selected_mode.median_overlap:.4f} < {args.pose_mode_min_overlap:.4f})"
                )
                assert selected_mode.median_depth_consistency >= args.pose_mode_min_depth_consistency, (
                    f"recording {recording}: requested pose mode {args.pose_mode} failed "
                    "median depth-consistency check "
                    f"({selected_mode.median_depth_consistency:.4f} < {args.pose_mode_min_depth_consistency:.4f})"
                )

            cam2world_by_sub = _build_cam2world_map(calibration, selected_mode.mode_name)
            centers, _dirs = _camera_centers_and_dirs(cam2world_by_sub, available_subs)
            baseline_matrix_const = _pairwise_baseline_matrix(centers).astype(np.float32)

            for frame_id in common_frames:
                if max_samples_total > 0 and accepted_total >= max_samples_total:
                    return
                if max_samples_per_recording > 0 and per_recording_count >= max_samples_per_recording:
                    break

                rgb_by_sub = {}
                depth_by_sub = {}
                K_by_sub = {}
                view_dir_by_sub = {}

                low_valid_this_frame = False
                for sub in available_subs:
                    color_rgb = _decode_color_rgb(color_zip, recording, sub, frame_id)
                    depth_raw = _decode_depth_raw(depth_zip, recording, sub, frame_id)

                    if args.target_width > 0:
                        target_resolution = _target_resolution_for_image(
                            color_rgb.shape,
                            args.target_width,
                            args.target_height,
                        )
                        rgb_resized, K_resized = _resize_color_and_intrinsics(
                            color_rgb=color_rgb,
                            color_intrinsics=camera_params[sub].K_color,
                            target_resolution=target_resolution,
                        )
                    else:
                        rgb_resized = np.asarray(color_rgb, dtype=np.uint8)
                        K_resized = np.asarray(camera_params[sub].K_color, dtype=np.float32).copy()

                    h_out, w_out = rgb_resized.shape[:2]
                    depth_resized = _align_depth_to_color(
                        depth_raw_u16=depth_raw,
                        camera_params=camera_params[sub],
                        color_height=h_out,
                        color_width=w_out,
                        depth_scale_m=args.depth_scale_m,
                        color_intrinsics=K_resized,
                    )

                    rgb_resized = np.asarray(rgb_resized, dtype=np.uint8)
                    depth_resized = np.asarray(depth_resized, dtype=np.float32)
                    K_resized = np.asarray(K_resized, dtype=np.float32)
                    assert rgb_resized.ndim == 3 and rgb_resized.shape[2] == 3
                    assert depth_resized.ndim == 2
                    assert K_resized.shape == (3, 3)
                    assert rgb_resized.shape[:2] == depth_resized.shape

                    valid_pixels = int(((depth_resized > 0) & np.isfinite(depth_resized)).sum())
                    if valid_pixels < args.min_valid_pixels_per_view:
                        low_valid_this_frame = True
                        break

                    pose = cam2world_by_sub[sub]
                    forward = pose[:3, 2].astype(np.float32)
                    forward_norm = np.linalg.norm(forward)
                    assert forward_norm > 0.0

                    rgb_by_sub[sub] = rgb_resized
                    depth_by_sub[sub] = depth_resized
                    K_by_sub[sub] = K_resized
                    view_dir_by_sub[sub] = forward / forward_norm

                if low_valid_this_frame:
                    continue

                n_views = len(available_subs)
                overlap_matrix = np.zeros((n_views, n_views), dtype=np.float32)
                np.fill_diagonal(overlap_matrix, 1.0)

                pts_cache = {}
                for sub in available_subs:
                    pts_cache[sub] = _sample_world_points(
                        depthmap=depth_by_sub[sub],
                        intrinsics=K_by_sub[sub],
                        cam2world=cam2world_by_sub[sub],
                        points_per_view=args.overlap_points_per_view,
                    )

                for i, sub_i in enumerate(available_subs):
                    h_i, w_i = depth_by_sub[sub_i].shape
                    for j in range(i + 1, n_views):
                        sub_j = available_subs[j]
                        h_j, w_j = depth_by_sub[sub_j].shape
                        overlap = _symmetric_overlap_ratio(
                            pts_world_i=pts_cache[sub_i],
                            K_i=K_by_sub[sub_i],
                            cam2world_i=cam2world_by_sub[sub_i],
                            width_i=w_i,
                            height_i=h_i,
                            pts_world_j=pts_cache[sub_j],
                            K_j=K_by_sub[sub_j],
                            cam2world_j=cam2world_by_sub[sub_j],
                            width_j=w_j,
                            height_j=h_j,
                        )
                        overlap_matrix[i, j] = np.float32(overlap)
                        overlap_matrix[j, i] = np.float32(overlap)

                graph_stats = _build_graph_stats(overlap_matrix, baseline_matrix_const, args)
                min_degree = int(graph_stats["degrees"].min())
                if (not graph_stats["connected"]) or min_degree < args.min_neighbors_in_graph:
                    continue

                views = []
                for sub in available_subs:
                    views.append(
                        AcceptedEgoBodyView(
                            image_key=f"{recording}/{sub}/frame_{frame_id:05d}",
                            sub=sub,
                            sub_id=int(_view_sub_index(sub)),
                            cam_id=int(SUB_TO_CAM_ID[sub]),
                            rgb=rgb_by_sub[sub],
                            depth=depth_by_sub[sub],
                            intrinsics=K_by_sub[sub],
                            cam2world=cam2world_by_sub[sub],
                            view_dir=view_dir_by_sub[sub],
                        )
                    )

                yield AcceptedEgoBodySample(
                    recording=recording,
                    recording_split=split_map.get(recording, "unknown"),
                    source_scene_name=str(range_map[recording]["scene_name"]),
                    frame_id=int(frame_id),
                    pose_mode_name=selected_mode.mode_name,
                    views=tuple(views),
                    baseline_matrix=baseline_matrix_const.copy(),
                    overlap_matrix=overlap_matrix.astype(np.float32),
                    graph_min_degree=min_degree,
                    graph_edge_count=int(graph_stats["edge_count"]),
                    graph_density=float(graph_stats["density"]),
                    graph_connected=bool(graph_stats["connected"]),
                )
                accepted_total += 1
                per_recording_count += 1
    finally:
        color_zip.close()
        depth_zip.close()
        cam_zip.close()
        calib_zip.close()


def _view_sub_index(sub):
    if sub == "master":
        return 0
    assert sub.startswith("sub_"), f"bad sub label: {sub}"
    return int(sub.split("_")[1])


def _split_even_chunks(items, num_chunks):
    assert isinstance(items, list), f"items must be list, got {type(items)}"
    assert num_chunks >= 1, f"num_chunks must be >=1, got {num_chunks}"
    assert len(items) > 0, "cannot split empty list"
    assert num_chunks <= len(items), (
        f"num_chunks ({num_chunks}) cannot exceed item count ({len(items)})"
    )

    out = []
    base = len(items) // num_chunks
    rem = len(items) % num_chunks
    cursor = 0
    for k in range(num_chunks):
        count = base
        if k < rem:
            count += 1
        chunk = items[cursor: cursor + count]
        assert len(chunk) > 0, f"empty chunk at k={k}"
        out.append(chunk)
        cursor += count

    assert cursor == len(items), "chunking cursor mismatch"
    return out


def _scalar_from_npz_entry(x):
    arr = np.asarray(x)
    if arr.ndim == 0:
        return arr.item()
    if arr.size == 1:
        return arr.reshape(-1)[0].item()
    raise AssertionError(f"expected scalar npz entry, got shape {arr.shape}")


def _merge_egobody_worker_metadata(worker_meta_paths, output_meta_path):
    assert len(worker_meta_paths) > 0, "no worker metadata paths to merge"

    const_ref = None
    const_float_keys = {
        "min_overlap_ratio",
        "max_overlap_ratio",
        "min_baseline_m",
        "max_baseline_m",
        "pose_mode_min_depth_consistency",
        "depth_scale_m",
    }
    const_int_keys = {
        "min_neighbors_in_graph",
        "min_valid_pixels_per_view",
        "overlap_points_per_view",
        "target_width",
        "target_height",
        "selection_num_views_min",
        "selection_num_views_max",
        "is_metric_scale",
    }
    const_str_keys = {"split"}
    scalar_keys = list(const_float_keys | const_int_keys | const_str_keys)

    recordings_all = []
    recording_split_all = []
    recordings_seen = set()

    images_all = []
    images_seen = set()
    image_recording_id_blocks = []
    image_frame_id_blocks = []
    image_sub_id_blocks = []
    image_cam_id_blocks = []

    sample_recording_id_blocks = []
    sample_frame_id_blocks = []
    sample_scene_name_blocks = []
    sample_num_views_blocks = []
    sample_image_ids_blocks = []
    sample_sub_ids_blocks = []
    sample_baselines_blocks = []
    sample_overlaps_blocks = []
    sample_dirs_blocks = []
    sample_graph_min_degree_blocks = []
    sample_graph_edge_count_blocks = []
    sample_graph_density_blocks = []
    sample_graph_connected_blocks = []
    sample_pose_mode_blocks = []

    pairs_blocks = []
    max_views_global = 0
    total_samples = 0
    total_images = 0

    for meta_path in worker_meta_paths:
        assert osp.isfile(meta_path), f"missing worker metadata file: {meta_path}"
        with np.load(meta_path, allow_pickle=False) as data:
            for k in scalar_keys:
                assert k in data, f"missing scalar key '{k}' in {meta_path}"

            cur_const = {}
            for k in scalar_keys:
                cur_const[k] = _scalar_from_npz_entry(data[k])

            if const_ref is None:
                const_ref = cur_const
            else:
                for k in scalar_keys:
                    if k in const_float_keys:
                        v_ref = float(const_ref[k])
                        v_cur = float(cur_const[k])
                        assert np.isclose(v_ref, v_cur), (
                            f"worker metadata mismatch for {k}: {v_ref} vs {v_cur}"
                        )
                    elif k in const_int_keys:
                        v_ref = int(const_ref[k])
                        v_cur = int(cur_const[k])
                        assert v_ref == v_cur, f"worker metadata mismatch for {k}: {v_ref} vs {v_cur}"
                    elif k in const_str_keys:
                        v_ref = str(const_ref[k])
                        v_cur = str(cur_const[k])
                        assert v_ref == v_cur, f"worker metadata mismatch for {k}: {v_ref} vs {v_cur}"
                    else:
                        raise AssertionError(f"unexpected scalar key category for {k}")

            recordings = np.asarray(data["recordings"], dtype=np.str_)
            recording_split = np.asarray(data["recording_split"], dtype=np.str_)
            images = np.asarray(data["images"], dtype=np.str_)

            image_recording_id = np.asarray(data["image_recording_id"], dtype=np.int32)
            image_frame_id = np.asarray(data["image_frame_id"], dtype=np.int32)
            image_sub_id = np.asarray(data["image_sub_id"], dtype=np.int16)
            image_cam_id = np.asarray(data["image_cam_id"], dtype=np.int16)

            sample_recording_id = np.asarray(data["sample_recording_id"], dtype=np.int32)
            sample_frame_id = np.asarray(data["sample_frame_id"], dtype=np.int32)
            sample_scene_name = np.asarray(data["sample_scene_name"], dtype=np.str_)
            sample_num_views = np.asarray(data["sample_num_views"], dtype=np.int16)
            sample_image_ids = np.asarray(data["sample_image_ids"], dtype=np.int32)
            sample_sub_ids = np.asarray(data["sample_sub_ids"], dtype=np.int16)
            sample_baselines = np.asarray(data["sample_baselines"], dtype=np.float32)
            sample_overlaps = np.asarray(data["sample_overlaps"], dtype=np.float32)
            sample_view_dirs = np.asarray(data["sample_view_dirs"], dtype=np.float32)
            sample_graph_min_degree = np.asarray(data["sample_graph_min_degree"], dtype=np.int16)
            sample_graph_edge_count = np.asarray(data["sample_graph_edge_count"], dtype=np.int16)
            sample_graph_density = np.asarray(data["sample_graph_density"], dtype=np.float32)
            sample_graph_connected = np.asarray(data["sample_graph_connected"], dtype=np.bool_)
            sample_pose_mode = np.asarray(data["sample_pose_mode"], dtype=np.int8)
            pairs = np.asarray(data["pairs"], dtype=PAIR_DTYPE)

            n_recordings = int(recordings.shape[0])
            n_images = int(images.shape[0])
            n_samples = int(sample_num_views.shape[0])

            assert recording_split.shape[0] == n_recordings, (
                f"recording split length mismatch in {meta_path}: "
                f"{recording_split.shape[0]} vs {n_recordings}"
            )
            assert image_recording_id.shape[0] == n_images
            assert image_frame_id.shape[0] == n_images
            assert image_sub_id.shape[0] == n_images
            assert image_cam_id.shape[0] == n_images
            assert sample_recording_id.shape[0] == n_samples
            assert sample_frame_id.shape[0] == n_samples
            assert sample_scene_name.shape[0] == n_samples
            assert sample_image_ids.shape[0] == n_samples
            assert sample_sub_ids.shape == sample_image_ids.shape
            assert sample_baselines.shape[0] == n_samples
            assert sample_overlaps.shape == sample_baselines.shape
            assert sample_view_dirs.shape[0] == n_samples
            assert sample_graph_min_degree.shape[0] == n_samples
            assert sample_graph_edge_count.shape[0] == n_samples
            assert sample_graph_density.shape[0] == n_samples
            assert sample_graph_connected.shape[0] == n_samples
            assert sample_pose_mode.shape[0] == n_samples

            assert sample_image_ids.shape[1] == sample_baselines.shape[1], (
                f"sample_image_ids/sample_baselines width mismatch in {meta_path}"
            )
            assert sample_baselines.shape[1] == sample_baselines.shape[2], (
                f"sample_baselines not square in {meta_path}: {sample_baselines.shape}"
            )
            assert sample_view_dirs.shape[1] == sample_image_ids.shape[1]
            assert sample_view_dirs.shape[2] == 3

            rec_offset = len(recordings_all)
            img_offset = total_images
            sample_offset = total_samples

            for rec_name in recordings.tolist():
                assert rec_name not in recordings_seen, f"duplicate recording across workers: {rec_name}"
                recordings_seen.add(rec_name)

            for im_key in images.tolist():
                assert im_key not in images_seen, f"duplicate image key across workers: {im_key}"
                images_seen.add(im_key)

            recordings_all.extend(recordings.tolist())
            recording_split_all.extend(recording_split.tolist())
            images_all.extend(images.tolist())

            image_recording_id_blocks.append(image_recording_id + np.int32(rec_offset))
            image_frame_id_blocks.append(image_frame_id)
            image_sub_id_blocks.append(image_sub_id)
            image_cam_id_blocks.append(image_cam_id)

            sample_recording_id_blocks.append(sample_recording_id + np.int32(rec_offset))
            sample_frame_id_blocks.append(sample_frame_id)
            sample_scene_name_blocks.append(sample_scene_name)
            sample_num_views_blocks.append(sample_num_views)

            sample_image_ids_shifted = sample_image_ids.copy()
            valid_im = sample_image_ids_shifted >= 0
            sample_image_ids_shifted[valid_im] = sample_image_ids_shifted[valid_im] + np.int32(img_offset)

            sample_image_ids_blocks.append(sample_image_ids_shifted)
            sample_sub_ids_blocks.append(sample_sub_ids)
            sample_baselines_blocks.append(sample_baselines)
            sample_overlaps_blocks.append(sample_overlaps)
            sample_dirs_blocks.append(sample_view_dirs)
            sample_graph_min_degree_blocks.append(sample_graph_min_degree)
            sample_graph_edge_count_blocks.append(sample_graph_edge_count)
            sample_graph_density_blocks.append(sample_graph_density)
            sample_graph_connected_blocks.append(sample_graph_connected)
            sample_pose_mode_blocks.append(sample_pose_mode)

            pairs_shifted = pairs.copy()
            if pairs_shifted.shape[0] > 0:
                pairs_shifted["sample_id"] = pairs_shifted["sample_id"] + np.int32(sample_offset)
                pairs_shifted["recording_id"] = pairs_shifted["recording_id"] + np.int32(rec_offset)
                pairs_shifted["im1_id"] = pairs_shifted["im1_id"] + np.int32(img_offset)
                pairs_shifted["im2_id"] = pairs_shifted["im2_id"] + np.int32(img_offset)
            pairs_blocks.append(pairs_shifted)

            max_views_global = max(max_views_global, sample_image_ids.shape[1])
            total_samples += n_samples
            total_images += n_images

    assert const_ref is not None, "missing merged scalar metadata"
    assert total_samples > 0, "merged worker outputs have zero samples"
    assert total_images > 0, "merged worker outputs have zero images"
    assert max_views_global >= 1

    n_samples = total_samples
    sample_image_ids = np.full((n_samples, max_views_global), -1, dtype=np.int32)
    sample_sub_ids = np.full((n_samples, max_views_global), -1, dtype=np.int16)
    sample_baselines = np.zeros((n_samples, max_views_global, max_views_global), dtype=np.float32)
    sample_overlaps = np.zeros((n_samples, max_views_global, max_views_global), dtype=np.float32)
    sample_dirs = np.zeros((n_samples, max_views_global, 3), dtype=np.float32)

    cursor = 0
    for block_id in range(len(sample_num_views_blocks)):
        cur_n = int(sample_num_views_blocks[block_id].shape[0])
        cur_v = int(sample_image_ids_blocks[block_id].shape[1])
        sample_image_ids[cursor: cursor + cur_n, :cur_v] = sample_image_ids_blocks[block_id]
        sample_sub_ids[cursor: cursor + cur_n, :cur_v] = sample_sub_ids_blocks[block_id]
        sample_baselines[cursor: cursor + cur_n, :cur_v, :cur_v] = sample_baselines_blocks[block_id]
        sample_overlaps[cursor: cursor + cur_n, :cur_v, :cur_v] = sample_overlaps_blocks[block_id]
        sample_dirs[cursor: cursor + cur_n, :cur_v, :] = sample_dirs_blocks[block_id]
        cursor += cur_n
    assert cursor == n_samples, "sample cursor mismatch during merge"

    pairs = np.concatenate(pairs_blocks, axis=0)
    assert pairs.ndim == 1, "merged pairs must be 1D structured array"

    os.makedirs(osp.dirname(output_meta_path), exist_ok=True)
    np.savez(
        output_meta_path,
        created_at=np.array(dt.datetime.now().isoformat(timespec="seconds")),
        split=np.array(str(const_ref["split"])),
        recordings=np.asarray(recordings_all, dtype=np.str_),
        recording_split=np.asarray(recording_split_all, dtype=np.str_),
        images=np.asarray(images_all, dtype=np.str_),
        image_recording_id=np.concatenate(image_recording_id_blocks, axis=0).astype(np.int32),
        image_frame_id=np.concatenate(image_frame_id_blocks, axis=0).astype(np.int32),
        image_sub_id=np.concatenate(image_sub_id_blocks, axis=0).astype(np.int16),
        image_cam_id=np.concatenate(image_cam_id_blocks, axis=0).astype(np.int16),
        sample_recording_id=np.concatenate(sample_recording_id_blocks, axis=0).astype(np.int32),
        sample_frame_id=np.concatenate(sample_frame_id_blocks, axis=0).astype(np.int32),
        sample_scene_name=np.concatenate(sample_scene_name_blocks, axis=0).astype(np.str_),
        sample_num_views=np.concatenate(sample_num_views_blocks, axis=0).astype(np.int16),
        sample_image_ids=sample_image_ids,
        sample_sub_ids=sample_sub_ids,
        sample_baselines=sample_baselines,
        sample_overlaps=sample_overlaps,
        sample_view_dirs=sample_dirs,
        sample_graph_min_degree=np.concatenate(sample_graph_min_degree_blocks, axis=0).astype(np.int16),
        sample_graph_edge_count=np.concatenate(sample_graph_edge_count_blocks, axis=0).astype(np.int16),
        sample_graph_density=np.concatenate(sample_graph_density_blocks, axis=0).astype(np.float32),
        sample_graph_connected=np.concatenate(sample_graph_connected_blocks, axis=0).astype(np.bool_),
        sample_pose_mode=np.concatenate(sample_pose_mode_blocks, axis=0).astype(np.int8),
        pairs=pairs,
        min_overlap_ratio=np.float32(const_ref["min_overlap_ratio"]),
        max_overlap_ratio=np.float32(const_ref["max_overlap_ratio"]),
        min_baseline_m=np.float32(const_ref["min_baseline_m"]),
        max_baseline_m=np.float32(const_ref["max_baseline_m"]),
        min_neighbors_in_graph=np.int16(const_ref["min_neighbors_in_graph"]),
        pose_mode_min_depth_consistency=np.float32(const_ref["pose_mode_min_depth_consistency"]),
        min_valid_pixels_per_view=np.int32(const_ref["min_valid_pixels_per_view"]),
        overlap_points_per_view=np.int32(const_ref["overlap_points_per_view"]),
        depth_scale_m=np.float32(const_ref["depth_scale_m"]),
        target_width=np.int32(const_ref["target_width"]),
        target_height=np.int32(const_ref["target_height"]),
        selection_num_views_min=np.int16(const_ref["selection_num_views_min"]),
        selection_num_views_max=np.int16(const_ref["selection_num_views_max"]),
        max_supported_num_views=np.int16(max_views_global),
        is_metric_scale=np.bool_(bool(int(const_ref["is_metric_scale"]))),
    )


def _run_parallel_preprocess(args, selected_recordings):
    assert args.num_workers >= 2
    assert len(selected_recordings) > 0
    assert args.max_samples == 0, (
        "parallel preprocessing does not support --max_samples > 0; "
        "use --num_workers=1 for capped runs"
    )
    assert args.tiny_subset_num_samples == 0, (
        "parallel preprocessing does not support --tiny_subset_num_samples > 0; "
        "use --num_workers=1 for tiny runs"
    )
    assert args.num_workers <= len(selected_recordings), (
        f"num_workers ({args.num_workers}) exceeds selected recordings ({len(selected_recordings)})"
    )

    chunks = _split_even_chunks(selected_recordings, args.num_workers)
    script_path = str(Path(__file__).resolve())
    worker_meta_paths = []
    worker_log_paths = []
    worker_processes = []

    for worker_id, rec_chunk in enumerate(chunks):
        assert len(rec_chunk) > 0, f"empty recording chunk for worker {worker_id}"
        worker_meta_name = f"egobody_pairs.worker_{worker_id:03d}.npz"
        worker_meta_path = osp.join(args.output_dir, worker_meta_name)
        worker_log_path = osp.join(args.output_dir, f"preprocess_worker_{worker_id:03d}.log")

        worker_cmd = [
            sys.executable,
            script_path,
            "--egobody_dir",
            str(args.egobody_dir),
            "--output_dir",
            str(args.output_dir),
            "--split",
            str(args.split),
            "--recordings",
            ",".join(rec_chunk),
            "--target_width",
            str(args.target_width),
            "--target_height",
            str(args.target_height),
            "--depth_scale_m",
            str(args.depth_scale_m),
            "--min_cameras",
            str(args.min_cameras),
            "--max_cameras",
            str(args.max_cameras),
            "--selection_num_views_min",
            str(args.selection_num_views_min),
            "--selection_num_views_max",
            str(args.selection_num_views_max),
            "--frame_stride",
            str(args.frame_stride),
            "--max_samples",
            "0",
            "--max_samples_per_recording",
            str(args.max_samples_per_recording),
            "--tiny_subset_num_samples",
            "0",
            "--min_valid_pixels_per_view",
            str(args.min_valid_pixels_per_view),
            "--overlap_points_per_view",
            str(args.overlap_points_per_view),
            "--min_overlap_ratio",
            str(args.min_overlap_ratio),
            "--max_overlap_ratio",
            str(args.max_overlap_ratio),
            "--min_baseline_m",
            str(args.min_baseline_m),
            "--max_baseline_m",
            str(args.max_baseline_m),
            "--min_neighbors_in_graph",
            str(args.min_neighbors_in_graph),
            "--pose_mode_probe_points",
            str(args.pose_mode_probe_points),
            "--pose_mode_probe_frames",
            str(args.pose_mode_probe_frames),
            "--pose_mode_min_overlap",
            str(args.pose_mode_min_overlap),
            "--pose_mode_min_depth_consistency",
            str(args.pose_mode_min_depth_consistency),
            "--pose_mode",
            str(args.pose_mode),
            "--num_workers",
            "1",
            "--metadata_filename",
            worker_meta_name,
        ]

        log_f = open(worker_log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(worker_cmd, stdout=log_f, stderr=subprocess.STDOUT)
        worker_processes.append((worker_id, proc, log_f))
        worker_meta_paths.append(worker_meta_path)
        worker_log_paths.append(worker_log_path)

    empty_shard_marker = "AssertionError: preprocess produced zero accepted EgoBody samples"
    empty_shard_workers = []
    hard_failed = []
    successful_worker_meta_paths = []
    for worker_id, proc, log_f in worker_processes:
        ret = proc.wait()
        log_f.close()
        worker_meta_path = worker_meta_paths[worker_id]
        worker_log_path = worker_log_paths[worker_id]

        if ret == 0:
            assert osp.isfile(worker_meta_path), (
                f"worker {worker_id} finished successfully but metadata is missing: {worker_meta_path}"
            )
            successful_worker_meta_paths.append(worker_meta_path)
            continue

        assert osp.isfile(worker_log_path), (
            f"worker {worker_id} failed with ret={ret} and missing log file: {worker_log_path}"
        )
        with open(worker_log_path, "r", encoding="utf-8") as f:
            worker_log_text = f.read()
        if empty_shard_marker in worker_log_text:
            empty_shard_workers.append((worker_id, ret))
            continue
        hard_failed.append((worker_id, ret))

    assert len(successful_worker_meta_paths) > 0, (
        "parallel EgoBody preprocess produced zero successful worker shards; "
        f"empty_shards={len(empty_shard_workers)}"
    )
    assert len(hard_failed) == 0, (
        "parallel EgoBody preprocess worker failure: "
        + ", ".join([f"worker={wid} ret={ret} log={worker_log_paths[wid]}" for wid, ret in hard_failed])
    )

    if len(empty_shard_workers) > 0:
        print(
            "[Egobody] skipped empty worker shards: "
            + ", ".join([f"worker={wid} ret={ret}" for wid, ret in empty_shard_workers]),
            flush=True,
        )

    merged_meta_path = osp.join(args.output_dir, args.metadata_filename)
    _merge_egobody_worker_metadata(successful_worker_meta_paths, merged_meta_path)

    if not args.keep_worker_metadata:
        for p in successful_worker_meta_paths:
            if osp.isfile(p):
                os.remove(p)

    print("[Egobody] parallel preprocess done.", flush=True)
    print(f"[Egobody] merged metadata: {merged_meta_path}", flush=True)
    print("[Egobody] worker logs:", flush=True)
    for p in worker_log_paths:
        print(f"  - {p}", flush=True)


def main(args):
    assert args.target_width > 0 and args.target_height > 0
    assert args.depth_scale_m > 0.0
    assert args.min_cameras >= 2
    assert args.max_cameras >= args.min_cameras
    assert args.selection_num_views_min >= 2
    assert args.selection_num_views_max >= args.selection_num_views_min
    assert args.selection_num_views_min >= 4, "selection_num_views_min must be >= 4 for EgoBody static multi-view"
    assert args.min_neighbors_in_graph >= 1
    assert args.frame_stride >= 1
    assert args.max_samples >= 0
    assert args.max_samples_per_recording >= 0
    assert args.tiny_subset_num_samples >= 0
    assert args.min_valid_pixels_per_view >= 1
    assert args.overlap_points_per_view > 0
    assert 0.0 <= args.min_overlap_ratio <= 1.0
    assert 0.0 <= args.max_overlap_ratio <= 1.0
    assert args.max_overlap_ratio >= args.min_overlap_ratio
    assert args.min_baseline_m >= 0.0
    assert args.max_baseline_m >= 0.0
    if args.max_baseline_m > 0.0:
        assert args.max_baseline_m >= args.min_baseline_m
    assert args.pose_mode_probe_points > 0
    assert args.pose_mode_probe_frames >= 1
    assert args.pose_mode_min_overlap >= 0.0
    assert args.pose_mode_min_depth_consistency > 0.0
    assert args.pose_mode_min_depth_consistency <= 1.0
    assert args.pose_mode in ("source_to_12", "inverse_source_to_12", "auto")
    assert args.num_workers >= 1, f"num_workers must be >= 1, got {args.num_workers}"
    assert isinstance(args.metadata_filename, str) and args.metadata_filename != "", (
        "metadata_filename must be non-empty"
    )
    assert args.metadata_filename.endswith(".npz"), (
        f"metadata_filename must end with .npz, got {args.metadata_filename}"
    )

    os.makedirs(args.output_dir, exist_ok=True)

    print("[Egobody] indexing color/depth archives ...", flush=True)
    selected_recordings = _list_selected_egobody_recordings(args)
    print(f"[Egobody] selected recordings before camera filter: {len(selected_recordings)}", flush=True)

    if args.num_workers > 1:
        _run_parallel_preprocess(args, selected_recordings)
        return

    recordings = []
    recording_splits = []
    image_keys = []
    image_recording_ids = []
    image_frame_ids = []
    image_sub_ids = []
    image_cam_ids = []
    image_key_to_id = {}
    recording_to_id = {}

    sample_image_ids_list = []
    sample_sub_ids_list = []
    sample_recording_ids = []
    sample_frame_ids = []
    sample_num_views = []
    sample_baseline_matrices = []
    sample_overlap_matrices = []
    sample_view_dirs = []
    sample_graph_min_degree = []
    sample_graph_edge_count = []
    sample_graph_density = []
    sample_graph_connected = []
    sample_pose_mode = []
    sample_scene_names = []

    pair_rows = []
    accepted_samples = 0

    target_total_samples = args.max_samples
    if args.tiny_subset_num_samples > 0:
        if target_total_samples == 0:
            target_total_samples = args.tiny_subset_num_samples
        else:
            target_total_samples = min(target_total_samples, args.tiny_subset_num_samples)

    sample_iter = tqdm(
        iter_accepted_egobody_raw_samples(
            args,
            required_num_views=args.selection_num_views_min,
            selected_recordings=selected_recordings,
            max_samples_total=target_total_samples,
            max_samples_per_recording=args.max_samples_per_recording,
        ),
        desc="[Egobody] accepted samples",
        leave=True,
    )
    for sample in sample_iter:
        rec_id = recording_to_id.get(sample.recording)
        if rec_id is None:
            rec_id = len(recordings)
            recording_to_id[sample.recording] = rec_id
            recordings.append(sample.recording)
            recording_splits.append(sample.recording_split)

        view_image_ids = []
        view_sub_ids = []
        view_dirs = []
        for view in sample.views:
            rel_stem = osp.join(sample.recording, view.sub, f"frame_{sample.frame_id:05d}")
            if rel_stem in image_key_to_id:
                image_id = image_key_to_id[rel_stem]
            else:
                rel_stem_saved = _save_processed_view(
                    output_dir=args.output_dir,
                    recording=sample.recording,
                    sub=view.sub,
                    frame_id=sample.frame_id,
                    rgb=view.rgb,
                    depth=view.depth,
                    intrinsics=view.intrinsics,
                    cam2world=view.cam2world,
                )
                assert rel_stem_saved == rel_stem

                image_id = len(image_keys)
                image_key_to_id[rel_stem] = image_id
                image_keys.append(rel_stem)
                image_recording_ids.append(rec_id)
                image_frame_ids.append(int(sample.frame_id))
                image_sub_ids.append(int(view.sub_id))
                image_cam_ids.append(int(view.cam_id))

            view_image_ids.append(int(image_id))
            view_sub_ids.append(int(view.sub_id))
            view_dirs.append(view.view_dir)

        n_views = len(sample.views)
        sample_id = accepted_samples
        sample_image_ids_list.append(view_image_ids)
        sample_sub_ids_list.append(view_sub_ids)
        sample_recording_ids.append(rec_id)
        sample_frame_ids.append(int(sample.frame_id))
        sample_num_views.append(int(n_views))
        sample_baseline_matrices.append(sample.baseline_matrix.astype(np.float32))
        sample_overlap_matrices.append(sample.overlap_matrix.astype(np.float32))
        sample_view_dirs.append(np.stack(view_dirs, axis=0).astype(np.float32))
        sample_graph_min_degree.append(int(sample.graph_min_degree))
        sample_graph_edge_count.append(int(sample.graph_edge_count))
        sample_graph_density.append(float(sample.graph_density))
        sample_graph_connected.append(bool(sample.graph_connected))
        sample_pose_mode.append(0 if sample.pose_mode_name == "source_to_12" else 1)
        sample_scene_names.append(sample.source_scene_name)

        for i in range(n_views):
            for j in range(i + 1, n_views):
                overlap = float(sample.overlap_matrix[i, j])
                baseline = float(sample.baseline_matrix[i, j])
                pair_rows.append(
                    (
                        np.int32(sample_id),
                        np.int32(rec_id),
                        np.int32(view_image_ids[i]),
                        np.int32(view_image_ids[j]),
                        np.float32(overlap),
                        np.float32(baseline),
                        np.float32(overlap),
                    )
                )

        accepted_samples += 1
        sample_iter.set_postfix(samples=accepted_samples, recording=sample.recording, mode=sample.pose_mode_name)

    assert accepted_samples > 0, "preprocess produced zero accepted EgoBody samples"
    assert len(image_keys) > 0, "preprocess produced zero images"

    max_views = max(sample_num_views)
    assert max_views >= args.selection_num_views_min, (
        f"max available views per sample ({max_views}) is below required minimum {args.selection_num_views_min}"
    )

    n_samples = len(sample_num_views)
    n_images = len(image_keys)

    sample_image_ids = np.full((n_samples, max_views), -1, dtype=np.int32)
    sample_sub_ids = np.full((n_samples, max_views), -1, dtype=np.int16)
    sample_baselines = np.zeros((n_samples, max_views, max_views), dtype=np.float32)
    sample_overlaps = np.zeros((n_samples, max_views, max_views), dtype=np.float32)
    sample_dirs = np.zeros((n_samples, max_views, 3), dtype=np.float32)

    for s in range(n_samples):
        nv = sample_num_views[s]
        sample_image_ids[s, :nv] = np.asarray(sample_image_ids_list[s], dtype=np.int32)
        sample_sub_ids[s, :nv] = np.asarray(sample_sub_ids_list[s], dtype=np.int16)
        sample_baselines[s, :nv, :nv] = sample_baseline_matrices[s]
        sample_overlaps[s, :nv, :nv] = sample_overlap_matrices[s]
        sample_dirs[s, :nv, :] = sample_view_dirs[s]

    pair_array = np.asarray(pair_rows, dtype=PAIR_DTYPE)
    assert pair_array.ndim == 1, "pairs array must be 1D structured"

    out_npz = osp.join(args.output_dir, args.metadata_filename)
    np.savez(
        out_npz,
        created_at=np.array(dt.datetime.now().isoformat(timespec="seconds")),
        split=np.array(args.split),
        recordings=np.asarray(recordings, dtype=np.str_),
        recording_split=np.asarray(recording_splits, dtype=np.str_),
        images=np.asarray(image_keys, dtype=np.str_),
        image_recording_id=np.asarray(image_recording_ids, dtype=np.int32),
        image_frame_id=np.asarray(image_frame_ids, dtype=np.int32),
        image_sub_id=np.asarray(image_sub_ids, dtype=np.int16),
        image_cam_id=np.asarray(image_cam_ids, dtype=np.int16),
        sample_recording_id=np.asarray(sample_recording_ids, dtype=np.int32),
        sample_frame_id=np.asarray(sample_frame_ids, dtype=np.int32),
        sample_scene_name=np.asarray(sample_scene_names, dtype=np.str_),
        sample_num_views=np.asarray(sample_num_views, dtype=np.int16),
        sample_image_ids=sample_image_ids,
        sample_sub_ids=sample_sub_ids,
        sample_baselines=sample_baselines,
        sample_overlaps=sample_overlaps,
        sample_view_dirs=sample_dirs,
        sample_graph_min_degree=np.asarray(sample_graph_min_degree, dtype=np.int16),
        sample_graph_edge_count=np.asarray(sample_graph_edge_count, dtype=np.int16),
        sample_graph_density=np.asarray(sample_graph_density, dtype=np.float32),
        sample_graph_connected=np.asarray(sample_graph_connected, dtype=np.bool_),
        sample_pose_mode=np.asarray(sample_pose_mode, dtype=np.int8),
        pairs=pair_array,
        min_overlap_ratio=np.float32(args.min_overlap_ratio),
        max_overlap_ratio=np.float32(args.max_overlap_ratio),
        min_baseline_m=np.float32(args.min_baseline_m),
        max_baseline_m=np.float32(args.max_baseline_m),
        min_neighbors_in_graph=np.int16(args.min_neighbors_in_graph),
        pose_mode_min_depth_consistency=np.float32(args.pose_mode_min_depth_consistency),
        min_valid_pixels_per_view=np.int32(args.min_valid_pixels_per_view),
        overlap_points_per_view=np.int32(args.overlap_points_per_view),
        depth_scale_m=np.float32(args.depth_scale_m),
        target_width=np.int32(args.target_width),
        target_height=np.int32(args.target_height),
        selection_num_views_min=np.int16(args.selection_num_views_min),
        selection_num_views_max=np.int16(args.selection_num_views_max),
        max_supported_num_views=np.int16(max_views),
        is_metric_scale=np.bool_(True),
    )

    print("[Egobody] preprocess done.", flush=True)
    print(f"[Egobody] output metadata: {out_npz}", flush=True)
    print(f"[Egobody] recordings kept: {len(recordings)}", flush=True)
    print(f"[Egobody] images written: {n_images}", flush=True)
    print(f"[Egobody] samples accepted: {n_samples}", flush=True)
    print(f"[Egobody] pairs saved: {len(pair_array)}", flush=True)


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args)
