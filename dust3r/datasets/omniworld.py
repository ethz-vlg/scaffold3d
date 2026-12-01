import os.path as osp

import numpy as np

from dust3r.datasets.base.multi_view_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2


def _to_str_array(values):
    out = []
    for value in values:
        if isinstance(value, bytes):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return np.asarray(out, dtype=object)


class OmniWorld(BaseMultiViewDataset):
    def __init__(
        self,
        *args,
        ROOT,
        split=None,
        metadata_filename="omniworld_samples.npz",
        dataset_name="OmniWorld",
        min_valid_pixels=1,
        max_distance=24,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.metadata_filename = str(metadata_filename)
        self.dataset_name = str(dataset_name)
        self.max_distance = int(max_distance)
        assert self.max_distance > 0, f"max_distance must be >0, got {self.max_distance}"

        self.max_supported_num_views = None
        self.is_metric_scale = False
        super().__init__(*args, split=split, min_valid_pixels=min_valid_pixels, **kwargs)
        self._load_data()

    def _load_data(self):
        metadata_path = osp.join(self.ROOT, self.metadata_filename)
        assert osp.isfile(metadata_path), f"missing metadata file: {metadata_path}"

        with np.load(metadata_path, allow_pickle=False) as data:
            required = [
                "scenes",
                "images",
                "sample_scene_id",
                "sample_num_views",
                "sample_image_ids",
            ]
            for key in required:
                assert key in data, f"missing {key} in {metadata_path}"

            self.all_scenes = _to_str_array(data["scenes"])
            self.all_images = _to_str_array(data["images"])
            self.sample_scene_id = np.asarray(data["sample_scene_id"], dtype=np.int32)
            self.sample_num_views = np.asarray(data["sample_num_views"], dtype=np.int32)
            self.sample_image_ids = np.asarray(data["sample_image_ids"], dtype=np.int32)

            if "sample_scene_name" in data:
                self.sample_scene_name = _to_str_array(data["sample_scene_name"])
            else:
                self.sample_scene_name = self.all_scenes[self.sample_scene_id]

            if "sample_split_idx" in data:
                self.sample_split_idx = np.asarray(data["sample_split_idx"], dtype=np.int32)
            else:
                self.sample_split_idx = np.full(self.sample_num_views.shape, -1, dtype=np.int32)

            if "sample_frame_ids" in data:
                self.sample_frame_ids = np.asarray(data["sample_frame_ids"], dtype=np.int32)
            else:
                self.sample_frame_ids = np.full_like(self.sample_image_ids, -1, dtype=np.int32)

            if "max_supported_num_views" in data:
                self.max_supported_num_views = int(np.asarray(data["max_supported_num_views"]).item())
            if "is_metric_scale" in data:
                self.is_metric_scale = bool(np.asarray(data["is_metric_scale"]).item())

        assert self.all_scenes.ndim == 1, f"scenes must be 1D, got {self.all_scenes.shape}"
        assert self.all_images.ndim == 1, f"images must be 1D, got {self.all_images.shape}"
        assert len(self.all_scenes) > 0, "no scenes in metadata"
        assert len(self.all_images) > 0, "no images in metadata"

        n_samples = int(self.sample_num_views.shape[0])
        assert n_samples > 0, "no samples in metadata"
        assert self.sample_scene_id.shape == (n_samples,), (
            f"sample_scene_id shape mismatch: {self.sample_scene_id.shape} vs {(n_samples,)}"
        )
        assert self.sample_image_ids.shape[0] == n_samples, (
            f"sample_image_ids first dim mismatch: {self.sample_image_ids.shape} vs {n_samples}"
        )
        assert self.sample_frame_ids.shape == self.sample_image_ids.shape, (
            f"sample_frame_ids shape mismatch: {self.sample_frame_ids.shape} vs {self.sample_image_ids.shape}"
        )
        assert self.sample_scene_name.shape == (n_samples,), (
            f"sample_scene_name shape mismatch: {self.sample_scene_name.shape} vs {(n_samples,)}"
        )

        if self.max_supported_num_views is not None:
            assert self.max_supported_num_views >= 2, (
                f"max_supported_num_views must be >=2, got {self.max_supported_num_views}"
            )
            for num_views in self._num_views:
                assert num_views <= self.max_supported_num_views, (
                    f"requested num_views={num_views} exceeds max_supported_num_views={self.max_supported_num_views}"
                )

        if self.split not in (None, "train", "trainval", "train_val", "train+val", "all"):
            raise ValueError(
                f"{self.dataset_name} has no explicit split metadata; "
                f"use split=None/train/trainval/all, got {self.split!r}"
            )

        self.sample_indices = np.arange(n_samples, dtype=np.int64)
        self.scenes = self.sample_scene_name

    def __len__(self):
        return int(self.sample_indices.shape[0])

    def get_stats(self):
        max_views = (
            self.max_supported_num_views
            if self.max_supported_num_views is not None
            else int(self.sample_num_views.max())
        )
        return (
            f"{len(self)} split samples from {len(self.all_scenes)} scenes "
            f"(max_views={max_views}, max_distance={self.max_distance})"
        )

    def _sample_local_view_indices(self, n, num_views, rng):
        assert n >= num_views, f"sample has only {n} candidate views, requested {num_views}"

        anchor = int(rng.integers(0, n))
        radius = max(1, int(self.max_distance / 8 * num_views))
        start = max(0, anchor - radius)
        end = min(n - 1, start + 2 * radius)
        start = max(0, end - 2 * radius)

        window = np.arange(start, end + 1, dtype=np.int32)
        assert window.size > 0, f"empty temporal window for n={n}, anchor={anchor}, radius={radius}"

        chosen = [anchor]
        others = window[window != anchor]
        need = int(num_views) - 1
        if need <= 0:
            return chosen

        if others.size < need:
            others = np.arange(n, dtype=np.int32)
            others = others[others != anchor]

        assert others.size >= need, (
            f"sample has only {others.size + 1} unique candidate views, requested {num_views}"
        )
        perm = rng.permutation(int(others.size))
        chosen.extend(int(others[int(i)]) for i in perm[:need])
        return chosen

    def _get_views(self, idx, resolution, num_views, rng):
        sample_idx = int(self.sample_indices[idx])
        scene_name = str(self.sample_scene_name[sample_idx])
        n = int(self.sample_num_views[sample_idx])

        last_error = None
        for _ in range(16):
            selected_local = self._sample_local_view_indices(n, num_views, rng)
            views = []
            try:
                for local_idx in selected_local:
                    image_id = int(self.sample_image_ids[sample_idx, local_idx])
                    assert image_id >= 0, (
                        f"{self.dataset_name} scene {scene_name}: invalid image_id at local_idx={local_idx}"
                    )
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
                                f"{self.dataset_name} scene {scene_name}: local_idx={local_idx} "
                                f"has only {num_valid} valid pixels "
                                f"(< min_valid_pixels={self.min_valid_pixels})"
                            )
                    views.append(view)
                return views
            except Exception as exc:  # noqa: BLE001
                last_error = exc

        assert last_error is not None
        raise RuntimeError(
            f"{self.dataset_name} scene {scene_name}: failed to sample {num_views} views "
            f"after 16 attempts; last error: {last_error}"
        ) from last_error

    def _load_view(self, cand_idx, *, sample_idx, local_idx, resolution, load_rng):
        del local_idx

        if cand_idx < 0 or cand_idx >= len(self.all_images):
            raise AssertionError(f"bad image index {cand_idx} for sample {sample_idx}")

        image_key = self.all_images[cand_idx]
        image_path = osp.join(self.ROOT, image_key + ".jpg")
        depth_path = osp.join(self.ROOT, image_key + ".exr")
        meta_path = osp.join(self.ROOT, image_key + ".npz")

        assert osp.isfile(image_path), f"missing image file: {image_path}"
        assert osp.isfile(depth_path), f"missing depth file: {depth_path}"
        assert osp.isfile(meta_path), f"missing metadata file: {meta_path}"

        image = imread_cv2(image_path)
        depthmap = np.asarray(imread_cv2(depth_path), dtype=np.float32)
        with np.load(meta_path, allow_pickle=False) as camera_params:
            assert "intrinsics" in camera_params, f"missing intrinsics in {meta_path}"
            assert "cam2world" in camera_params, f"missing cam2world in {meta_path}"
            intrinsics = np.asarray(camera_params["intrinsics"], dtype=np.float32)
            camera_pose = np.asarray(camera_params["cam2world"], dtype=np.float32)

        assert intrinsics.shape == (3, 3), f"bad intrinsics shape in {meta_path}: {intrinsics.shape}"
        assert camera_pose.shape == (4, 4), f"bad cam2world shape in {meta_path}: {camera_pose.shape}"

        if depthmap.ndim == 3:
            depthmap = depthmap[..., 0]
        assert depthmap.ndim == 2, f"bad depth shape in {depth_path}: {depthmap.shape}"
        depthmap[~np.isfinite(depthmap)] = 0.0
        depthmap[depthmap < 0.0] = 0.0

        image, depthmap, intrinsics = self._crop_resize_if_necessary(
            image,
            depthmap,
            intrinsics,
            resolution,
            load_rng,
            info=(self.ROOT, image_key),
        )

        label = osp.dirname(image_key)
        instance = osp.basename(image_key)
        return dict(
            img=image,
            depthmap=depthmap,
            camera_pose=camera_pose,
            camera_intrinsics=intrinsics,
            dataset=self.dataset_name,
            label=label,
            instance=instance,
        )


class OmniWorldGame(OmniWorld):
    def __init__(
        self,
        *args,
        ROOT,
        split=None,
        metadata_filename="omniworld_game_samples.npz",
        **kwargs,
    ):
        super().__init__(
            *args,
            ROOT=ROOT,
            split=split,
            metadata_filename=metadata_filename,
            dataset_name="OmniWorldGame",
            **kwargs,
        )
