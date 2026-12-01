# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed EgoBody static multi-view samples.
# See datasets_preprocess/preprocess_egobody.py
# --------------------------------------------------------
import os.path as osp

import numpy as np

from dust3r.datasets.base.multi_view_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2


def _as_int_scalar(x):
    arr = np.asarray(x)
    if arr.ndim == 0:
        return int(arr.item())
    if arr.size == 1:
        return int(arr.reshape(-1)[0])
    raise AssertionError(f"expected scalar, got shape {arr.shape}")


class EgoBody(BaseMultiViewDataset):
    def __init__(
        self,
        *args,
        ROOT,
        split="train",
        min_valid_pixels=1,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.split = split

        super().__init__(*args, split=split, min_valid_pixels=min_valid_pixels, **kwargs)
        self._load_data()
        self.is_metric_scale = bool(self.egobody_is_metric_scale)

        self.scenes = self.sample_indices

    def _load_data(self):
        meta_path = osp.join(self.ROOT, "egobody_pairs.npz")
        if not osp.isfile(meta_path):
            raise FileNotFoundError(f"missing metadata file: {meta_path}")

        with np.load(meta_path, allow_pickle=False) as data:
            required = [
                "recordings",
                "recording_split",
                "images",
                "image_recording_id",
                "image_frame_id",
                "image_sub_id",
                "image_cam_id",
                "sample_recording_id",
                "sample_frame_id",
                "sample_scene_name",
                "sample_num_views",
                "sample_image_ids",
                "sample_sub_ids",
                "sample_pose_mode",
                "pairs",
                "max_supported_num_views",
                "is_metric_scale",
            ]
            for key in required:
                if key not in data:
                    raise KeyError(f"missing key '{key}' in {meta_path}")

            self.recordings = data["recordings"].astype(str)
            self.recording_split = data["recording_split"].astype(str)
            self.images = data["images"].astype(str)

            self.image_recording_id = data["image_recording_id"].astype(np.int32)
            self.image_frame_id = data["image_frame_id"].astype(np.int32)
            self.image_sub_id = data["image_sub_id"].astype(np.int16)
            self.image_cam_id = data["image_cam_id"].astype(np.int16)

            self.sample_recording_id = data["sample_recording_id"].astype(np.int32)
            self.sample_frame_id = data["sample_frame_id"].astype(np.int32)
            self.sample_scene_name = data["sample_scene_name"].astype(str)
            self.sample_num_views = data["sample_num_views"].astype(np.int16)
            self.sample_image_ids = data["sample_image_ids"].astype(np.int32)
            self.sample_sub_ids = data["sample_sub_ids"].astype(np.int16)
            self.sample_pose_mode = data["sample_pose_mode"].astype(np.int8)

            self.pairs = data["pairs"]

            self.meta_max_supported_num_views = _as_int_scalar(data["max_supported_num_views"])
            self.egobody_is_metric_scale = bool(_as_int_scalar(data["is_metric_scale"]))

        n_samples = int(self.sample_num_views.shape[0])
        if n_samples == 0:
            raise RuntimeError("EgoBody metadata has zero samples")

        if self.sample_image_ids.shape[0] != n_samples:
            raise AssertionError(
                f"sample_image_ids first dim mismatch: {self.sample_image_ids.shape} vs {n_samples}"
            )
        if self.sample_sub_ids.shape != self.sample_image_ids.shape:
            raise AssertionError("sample_sub_ids shape mismatch")

        if len(self.images) == 0:
            raise RuntimeError("EgoBody metadata has zero images")

        if self.split in (None, "all"):
            sample_mask = np.ones((n_samples,), dtype=bool)
        else:
            if self.split not in ("train", "val", "test", "trainval"):
                raise ValueError(f"bad split={self.split!r}")
            rec_split = np.asarray(self.recording_split, dtype=str)
            if self.split == "trainval":
                rec_ok = (rec_split == "train") | (rec_split == "val")
            else:
                rec_ok = rec_split == self.split
            if rec_ok.shape[0] != self.recordings.shape[0]:
                raise AssertionError("recording_split length mismatch")
            sample_mask = rec_ok[self.sample_recording_id]

        self.sample_indices = np.flatnonzero(sample_mask).astype(np.int64)

        if self.sample_indices.size == 0:
            raise RuntimeError(f"EgoBody split {self.split!r} has zero samples")

    def __len__(self):
        return int(self.sample_indices.shape[0])

    def get_stats(self):
        return (
            f"{len(self)} synchronized-frame samples from {len(self.recordings)} recordings "
            f"(max_views={self.meta_max_supported_num_views})"
        )

    def _get_views(self, idx, resolution, num_views, rng):
        sample_idx = int(self.sample_indices[idx])
        n = int(self.sample_num_views[sample_idx])

        if num_views < 2:
            raise AssertionError(f"EgoBody requires num_views>=2, got {num_views}")
        if num_views > self.meta_max_supported_num_views:
            raise AssertionError(
                f"requested num_views={num_views} exceeds metadata limit {self.meta_max_supported_num_views}"
            )
        if n < num_views:
            raise AssertionError(
                f"sample {sample_idx} has only {n} candidate views, requested {num_views}"
            )

        if num_views == n:
            selected_local = list(range(n))
        else:
            selected_local = rng.choice(n, size=num_views, replace=False)
            selected_local = np.sort(np.asarray(selected_local, dtype=np.int64)).tolist()

        views = []
        for local_idx in selected_local:
            image_id = int(self.sample_image_ids[sample_idx, local_idx])
            if image_id < 0:
                raise AssertionError(f"sample {sample_idx} has invalid image_id at local view {local_idx}")
            view = self._load_view(
                image_id,
                sample_idx=sample_idx,
                local_idx=local_idx,
                resolution=resolution,
                load_rng=rng,
            )
            if self.min_valid_pixels > 0:
                num_valid = self._count_valid_pixels(view)
                if num_valid < self.min_valid_pixels:
                    raise AssertionError(
                        f"sample {sample_idx} view {local_idx} has only {num_valid} valid pixels "
                        f"(< min_valid_pixels={self.min_valid_pixels})"
                    )
            views.append(view)

        return views

    def _load_view(self, cand_idx, *, sample_idx, local_idx, resolution, load_rng):
        del local_idx

        if cand_idx < 0 or cand_idx >= len(self.images):
            raise AssertionError(f"bad image index {cand_idx} for sample {sample_idx}")

        image_key = self.images[cand_idx]
        image_path = osp.join(self.ROOT, image_key + ".jpg")
        depth_path = osp.join(self.ROOT, image_key + ".exr")
        meta_path = osp.join(self.ROOT, image_key + ".npz")

        if not osp.isfile(image_path):
            raise FileNotFoundError(f"missing EgoBody RGB image: {image_path}")
        if not osp.isfile(depth_path):
            raise FileNotFoundError(f"missing EgoBody depth map: {depth_path}")
        if not osp.isfile(meta_path):
            raise FileNotFoundError(f"missing EgoBody camera metadata: {meta_path}")

        image = imread_cv2(image_path)
        depthmap = imread_cv2(depth_path)

        depthmap = np.asarray(depthmap, dtype=np.float32)
        if depthmap.ndim == 3:
            depthmap = depthmap[..., 0]

        if depthmap.ndim != 2:
            raise AssertionError(f"bad depth shape in {depth_path}: {depthmap.shape}")

        if not np.isfinite(depthmap).all():
            raise AssertionError(f"non-finite depth values in {depth_path}")

        with np.load(meta_path, allow_pickle=False) as cam_data:
            if "intrinsics" not in cam_data:
                raise KeyError(f"missing intrinsics in {meta_path}")
            if "cam2world" not in cam_data:
                raise KeyError(f"missing cam2world in {meta_path}")
            intrinsics = np.asarray(cam_data["intrinsics"], dtype=np.float32)
            camera_pose = np.asarray(cam_data["cam2world"], dtype=np.float32)

        if intrinsics.shape != (3, 3):
            raise AssertionError(f"bad intrinsics shape in {meta_path}: {intrinsics.shape}")
        if camera_pose.shape != (4, 4):
            raise AssertionError(f"bad cam2world shape in {meta_path}: {camera_pose.shape}")

        image, depthmap, intrinsics = self._crop_resize_if_necessary(
            image,
            depthmap,
            intrinsics,
            resolution,
            load_rng,
            info=(self.ROOT, image_key),
        )

        rel_parts = image_key.split("/")
        if len(rel_parts) < 3:
            raise AssertionError(f"bad image key format: {image_key}")

        recording = rel_parts[0]
        sub_name = rel_parts[1]
        frame_stem = rel_parts[2]

        return {
            "img": image,
            "depthmap": depthmap,
            "camera_pose": camera_pose,
            "camera_intrinsics": intrinsics,
            "dataset": "EgoBody",
            "label": recording,
            "instance": f"{sub_name}/{frame_stem}",
        }
