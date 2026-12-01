#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

import argparse
import os
import os.path as osp
import re
import tarfile
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2

try:
    import path_to_root  # noqa
except ModuleNotFoundError:
    from . import path_to_root  # noqa

from dust3r.datasets_preprocess.pair_graph_utils import (
    PAIR_DTYPE,
    build_pairs_for_scene,
    subsample_pairs_scene_balanced,
)


@dataclass
class FrameRecord:
    frame_id: int
    image_key: str
    intrinsics: np.ndarray
    cam2world: np.ndarray
    depth: np.ndarray


INTR_RE = re.compile(r"^(\d+)\s+(\d+)\s+([\deE+\-.]+)\s+([\deE+\-.]+)\s+([\deE+\-.]+)\s+([\deE+\-.]+)$")


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--virtualkitti2_dir", required=True)
    parser.add_argument("--output_dir", default="data/virtualkitti2_processed")
    parser.add_argument("--camera_id", type=int, default=0)
    parser.add_argument("--scene_names", type=str, default="")
    parser.add_argument("--weather_names", type=str, default="")
    parser.add_argument("--max_scenes", type=int, default=0)
    parser.add_argument("--max_frames_per_scene", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--tiny_subset", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--pair_min_offset", type=int, default=3)
    parser.add_argument("--pair_max_offset", type=int, default=30)
    parser.add_argument("--min_baseline_m", type=float, default=0.20)
    parser.add_argument("--max_baseline_m", type=float, default=0.0)
    parser.add_argument("--min_overlap_ratio", type=float, default=0.20)
    parser.add_argument("--max_overlap_ratio", type=float, default=1.0)
    parser.add_argument("--overlap_points_per_frame", type=int, default=4096)
    parser.add_argument("--min_neighbors_per_frame", type=int, default=2)

    parser.add_argument("--depth_invalid_value", type=float, default=65535.0)
    parser.add_argument("--depth_scale", type=float, default=0.01)
    return parser


def _read_tar_text(tar_file: tarfile.TarFile, member_name: str) -> str:
    member = tar_file.getmember(member_name)
    assert member is not None, f"missing tar member: {member_name}"
    fobj = tar_file.extractfile(member)
    assert fobj is not None, f"failed to read tar member: {member_name}"
    return fobj.read().decode("utf-8")


def _read_tar_image(tar_file: tarfile.TarFile, member_name: str, imread_flag: int) -> np.ndarray:
    member = tar_file.getmember(member_name)
    assert member is not None, f"missing tar member: {member_name}"
    fobj = tar_file.extractfile(member)
    assert fobj is not None, f"failed to read tar member: {member_name}"
    data = np.frombuffer(fobj.read(), dtype=np.uint8)
    out = cv2.imdecode(data, imread_flag)
    assert out is not None, f"cv2.imdecode failed for {member_name}"
    return out


def _parse_intrinsics_table(raw_txt: str, camera_id: int) -> dict[int, np.ndarray]:
    rows = raw_txt.splitlines()
    assert len(rows) >= 2, "intrinsic.txt must contain header and rows"

    out = {}
    for row in rows[1:]:
        row = row.strip()
        if len(row) == 0:
            continue
        m = INTR_RE.match(row)
        assert m is not None, f"bad intrinsic row: {row}"
        frame = int(m.group(1))
        cam = int(m.group(2))
        if cam != camera_id:
            continue
        fx = float(m.group(3))
        fy = float(m.group(4))
        cx = float(m.group(5))
        cy = float(m.group(6))

        K = np.eye(3, dtype=np.float32)
        K[0, 0] = np.float32(fx)
        K[1, 1] = np.float32(fy)
        K[0, 2] = np.float32(cx)
        K[1, 2] = np.float32(cy)
        out[frame] = K

    assert len(out) > 0, f"no intrinsics found for camera_id={camera_id}"
    return out


def _parse_extrinsics_table(raw_txt: str, camera_id: int) -> dict[int, np.ndarray]:
    rows = raw_txt.splitlines()
    assert len(rows) >= 2, "extrinsic.txt must contain header and rows"

    out = {}
    for row in rows[1:]:
        row = row.strip()
        if len(row) == 0:
            continue
        toks = row.split()
        assert len(toks) == 18, f"bad extrinsic row (expected 18 tokens): {row}"

        frame = int(toks[0])
        cam = int(toks[1])
        if cam != camera_id:
            continue

        vals = np.asarray([float(x) for x in toks[2:]], dtype=np.float32)
        cam_from_world = vals.reshape(4, 4)
        cam2world = np.linalg.inv(cam_from_world).astype(np.float32)
        out[frame] = cam2world

    assert len(out) > 0, f"no extrinsics found for camera_id={camera_id}"
    return out


def _normalize_csv_arg(raw: str) -> set[str]:
    raw = str(raw).strip()
    if len(raw) == 0:
        return set()
    return {x.strip() for x in raw.split(",") if len(x.strip()) > 0}


def _list_scene_weather_pairs(textgt_tar: tarfile.TarFile) -> list[tuple[str, str]]:
    pairs = set()
    for member in textgt_tar.getmembers():
        if not member.isfile():
            continue
        name = member.name
        if not name.endswith("/intrinsic.txt"):
            continue
        parts = name.split("/")
        assert len(parts) >= 3, f"unexpected textgt path: {name}"
        scene = parts[0]
        weather = parts[1]
        pairs.add((scene, weather))
    out = sorted(pairs)
    assert len(out) > 0, "no scene/weather pairs found in textgt archive"
    return out


def _subset_indices(n: int, max_n: int) -> np.ndarray:
    assert n > 0, f"n must be >0, got {n}"
    if max_n <= 0:
        return np.arange(n, dtype=np.int32)
    if n <= max_n:
        return np.arange(n, dtype=np.int32)
    return np.linspace(0, n - 1, max_n, dtype=np.int32)


def main(args):
    rng = np.random.default_rng(int(args.seed))

    assert int(args.camera_id) in (0, 1), f"camera_id must be 0 or 1, got {args.camera_id}"
    assert args.depth_scale > 0.0, f"depth_scale must be >0, got {args.depth_scale}"

    raw_root = osp.abspath(args.virtualkitti2_dir)
    assert osp.isdir(raw_root), f"missing virtualkitti2_dir: {raw_root}"

    archive_root = raw_root
    if osp.isdir(osp.join(raw_root, "raw_archives")):
        archive_root = osp.join(raw_root, "raw_archives")

    rgb_tar_path = osp.join(archive_root, "vkitti_2.0.3_rgb.tar")
    depth_tar_path = osp.join(archive_root, "vkitti_2.0.3_depth.tar")
    textgt_tar_path = osp.join(archive_root, "vkitti_2.0.3_textgt.tar.gz")

    assert osp.isfile(rgb_tar_path), f"missing rgb archive: {rgb_tar_path}"
    assert osp.isfile(depth_tar_path), f"missing depth archive: {depth_tar_path}"
    assert osp.isfile(textgt_tar_path), f"missing textgt archive: {textgt_tar_path}"

    output_dir = osp.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    selected_scenes = _normalize_csv_arg(args.scene_names)
    selected_weather = _normalize_csv_arg(args.weather_names)

    if args.tiny_subset:
        if args.max_scenes <= 0:
            args.max_scenes = 2
        if args.max_frames_per_scene <= 0:
            args.max_frames_per_scene = 24
        if args.max_samples <= 0:
            args.max_samples = 50

    scenes_list = []
    images_list = []
    all_pairs = []

    global_image_id = 0
    scene_id = 0

    with tarfile.open(rgb_tar_path, "r") as rgb_tar, tarfile.open(depth_tar_path, "r") as depth_tar, tarfile.open(textgt_tar_path, "r:gz") as textgt_tar:
        scene_weather_list = _list_scene_weather_pairs(textgt_tar)

        for scene_name, weather_name in tqdm(scene_weather_list, desc="VKITTI2 scenes"):
            if len(selected_scenes) > 0:
                if scene_name not in selected_scenes:
                    continue
            if len(selected_weather) > 0:
                if weather_name not in selected_weather:
                    continue

            scene_weather_key = f"{scene_name}/{weather_name}"
            intrinsic_member = f"{scene_name}/{weather_name}/intrinsic.txt"
            extrinsic_member = f"{scene_name}/{weather_name}/extrinsic.txt"

            try:
                intrinsic_txt = _read_tar_text(textgt_tar, intrinsic_member)
                extrinsic_txt = _read_tar_text(textgt_tar, extrinsic_member)
            except KeyError as exc:
                raise AssertionError(f"missing required textgt file for {scene_weather_key}: {exc}") from exc

            intr_by_frame = _parse_intrinsics_table(intrinsic_txt, int(args.camera_id))
            pose_by_frame = _parse_extrinsics_table(extrinsic_txt, int(args.camera_id))

            common_frames = sorted(set(intr_by_frame.keys()).intersection(set(pose_by_frame.keys())))
            assert len(common_frames) > 0, f"no common intrinsics/extrinsics frames for {scene_weather_key}"

            if args.max_frames_per_scene > 0:
                keep_idx = _subset_indices(len(common_frames), int(args.max_frames_per_scene))
                common_frames = [common_frames[i] for i in keep_idx.tolist()]

            frame_records = []
            scene_global_ids = []
            scene_intr = []
            scene_pose = []
            scene_depth = []

            for frame_id in common_frames:
                rgb_member = f"{scene_name}/{weather_name}/frames/rgb/Camera_{int(args.camera_id)}/rgb_{int(frame_id):05d}.jpg"
                depth_member = f"{scene_name}/{weather_name}/frames/depth/Camera_{int(args.camera_id)}/depth_{int(frame_id):05d}.png"

                try:
                    rgb = _read_tar_image(rgb_tar, rgb_member, cv2.IMREAD_COLOR)
                    depth_raw = _read_tar_image(depth_tar, depth_member, cv2.IMREAD_UNCHANGED)
                except KeyError:
                    continue

                assert rgb.ndim == 3 and rgb.shape[2] == 3, f"bad rgb shape {rgb.shape} for {rgb_member}"
                assert depth_raw.ndim == 2, f"bad depth shape {depth_raw.shape} for {depth_member}"
                assert depth_raw.dtype == np.uint16, (
                    f"VKITTI2 depth must be uint16 in {depth_member}, got {depth_raw.dtype}"
                )

                K = intr_by_frame[frame_id].copy()
                cam2world = pose_by_frame[frame_id].copy()

                depth = depth_raw.astype(np.float32)
                invalid = depth >= float(args.depth_invalid_value)
                depth[invalid] = 0.0
                depth = depth * float(args.depth_scale)
                depth[~np.isfinite(depth)] = 0.0
                depth[depth < 0.0] = 0.0

                image_key = f"{scene_name}/{weather_name}/frame_{int(frame_id):05d}_cam{int(args.camera_id)}"
                out_img = osp.join(output_dir, image_key + ".jpg")
                out_dep = osp.join(output_dir, image_key + ".exr")
                out_npz = osp.join(output_dir, image_key + ".npz")
                os.makedirs(osp.dirname(out_img), exist_ok=True)

                ok_img = cv2.imwrite(out_img, rgb)
                assert ok_img, f"failed to write image: {out_img}"
                ok_dep = cv2.imwrite(out_dep, depth.astype(np.float32))
                assert ok_dep, f"failed to write depth EXR: {out_dep}"
                np.savez_compressed(out_npz, intrinsics=K.astype(np.float32), cam2world=cam2world.astype(np.float32))

                rec = FrameRecord(
                    frame_id=int(frame_id),
                    image_key=image_key,
                    intrinsics=K.astype(np.float32),
                    cam2world=cam2world.astype(np.float32),
                    depth=depth.astype(np.float32),
                )
                frame_records.append(rec)

                images_list.append(image_key)
                scene_global_ids.append(global_image_id)
                scene_intr.append(rec.intrinsics)
                scene_pose.append(rec.cam2world)
                scene_depth.append(rec.depth)
                global_image_id += 1

            if len(frame_records) < 2:
                continue

            scene_pairs = build_pairs_for_scene(
                scene_id=scene_id,
                global_image_ids=scene_global_ids,
                poses_cam2world=scene_pose,
                intrinsics=scene_intr,
                depthmaps=scene_depth,
                rng=rng,
                pair_min_offset=int(args.pair_min_offset),
                pair_max_offset=int(args.pair_max_offset),
                min_baseline_m=float(args.min_baseline_m),
                max_baseline_m=float(args.max_baseline_m),
                min_overlap_ratio=float(args.min_overlap_ratio),
                max_overlap_ratio=float(args.max_overlap_ratio),
                points_per_frame=int(args.overlap_points_per_frame),
                min_neighbors_per_frame=int(args.min_neighbors_per_frame),
            )

            if len(scene_pairs) == 0:
                continue

            all_pairs.extend(scene_pairs.tolist())
            scenes_list.append(scene_weather_key)
            scene_id += 1

            if args.max_scenes > 0 and scene_id >= int(args.max_scenes):
                break

    assert len(images_list) > 0, "no processed images were produced"
    assert len(all_pairs) > 0, "no valid pairs were produced"

    pairs_array = np.asarray(all_pairs, dtype=PAIR_DTYPE)
    assert pairs_array.ndim == 1, f"pairs_array must be 1D, got {pairs_array.shape}"

    if args.max_samples > 0:
        pairs_array = subsample_pairs_scene_balanced(
            pairs_array=pairs_array,
            max_samples=int(args.max_samples),
            rng=rng,
        )
        assert len(pairs_array) == int(args.max_samples), (
            f"requested max_samples={args.max_samples}, but only {len(pairs_array)} pairs available"
        )

    out_meta = osp.join(output_dir, "virtualkitti2_pairs.npz")
    np.savez_compressed(
        out_meta,
        scenes=np.asarray(scenes_list, dtype=np.str_),
        images=np.asarray(images_list, dtype=np.str_),
        pairs=pairs_array,
        is_metric_scale=np.bool_(True),
        max_supported_num_views=np.int32(16),
        pair_score_desc=np.asarray("baseline_m*overlap"),
    )

    print(f"[virtualkitti2] wrote {out_meta}")
    print(f"[virtualkitti2] scenes={len(scenes_list)} images={len(images_list)} pairs={len(pairs_array)}")


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(args)
