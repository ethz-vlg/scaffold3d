# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for GGPT extracted evaluation datasets.
# Compatible with datasets used in ggpt_evaluation/ggpt_eval.py.
# --------------------------------------------------------
import glob
import os
import os.path as osp

import numpy as np

from dust3r.datasets.base.multi_view_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2
from dust3r.utils.geometry import normalize_centered_intrinsics_to_opencv
from ggpt_evaluation.dataset_specs import DATASETS as GGPT_EVAL_SPECS


def _pairwise_baseline_matrix(camera_centers):
    assert camera_centers.ndim == 2 and camera_centers.shape[1] == 3
    n = int(camera_centers.shape[0])
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(camera_centers[i] - camera_centers[j]))
            out[i, j] = np.float32(d)
            out[j, i] = np.float32(d)
    return out


class GGPTEval(BaseMultiViewDataset):
    def __init__(
        self,
        *args,
        ROOT,
        dataset_key,
        split="test",
        min_valid_pixels=1,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.dataset_key = str(dataset_key)
        if self.dataset_key not in GGPT_EVAL_SPECS:
            valid = ", ".join(sorted(GGPT_EVAL_SPECS.keys()))
            raise ValueError(f"unknown dataset_key={self.dataset_key!r}; valid keys: {valid}")

        self.rel_root = GGPT_EVAL_SPECS[self.dataset_key].rel_root
        self.dataset_root = osp.join(self.ROOT, self.rel_root)
        if not osp.isdir(self.dataset_root):
            raise FileNotFoundError(
                f"GGPT dataset root missing for key={self.dataset_key!r}: {self.dataset_root}"
            )

        super().__init__(*args, split=split, min_valid_pixels=min_valid_pixels, **kwargs)
        self._load_data()

    def _load_data(self):
        if self.split not in (None, "test", "all"):
            raise ValueError(
                f"GGPTEval supports split in (None, 'test', 'all'), got {self.split!r}"
            )

        scene_names = sorted(
            [
                name
                for name in os.listdir(self.dataset_root)
                if osp.isdir(osp.join(self.dataset_root, name))
            ]
        )
        if len(scene_names) == 0:
            raise RuntimeError(f"no scenes found in {self.dataset_root}")

        self._scene_infos = []
        for scene_name in scene_names:
            scene_root = osp.join(self.dataset_root, scene_name)
            extr_path = osp.join(scene_root, "extrinsics.npy")
            intr_path = osp.join(scene_root, "intrinsics.npy")
            if not osp.isfile(extr_path):
                raise FileNotFoundError(f"missing extrinsics for scene {scene_name}: {extr_path}")
            if not osp.isfile(intr_path):
                raise FileNotFoundError(f"missing intrinsics for scene {scene_name}: {intr_path}")

            extrinsics = np.load(extr_path).astype(np.float32)
            intrinsics = np.load(intr_path).astype(np.float32)
            if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4):
                raise AssertionError(
                    f"bad extrinsics shape for scene {scene_name}: {extrinsics.shape}"
                )
            if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
                raise AssertionError(
                    f"bad intrinsics shape for scene {scene_name}: {intrinsics.shape}"
                )
            n_views = int(extrinsics.shape[0])
            if n_views < 2:
                raise AssertionError(
                    f"scene {scene_name} has too few views: {n_views}"
                )
            if intrinsics.shape[0] != n_views:
                raise AssertionError(
                    f"intrinsics/extrinsics count mismatch in scene {scene_name}: "
                    f"{intrinsics.shape[0]} vs {n_views}"
                )

            image_paths = sorted(glob.glob(osp.join(scene_root, "images", "*.jpg")))
            depth_paths = sorted(glob.glob(osp.join(scene_root, "depths", "*.npy")))
            if len(image_paths) != n_views:
                raise AssertionError(
                    f"image count mismatch in scene {scene_name}: "
                    f"{len(image_paths)} vs extrinsics {n_views}"
                )
            if len(depth_paths) != n_views:
                raise AssertionError(
                    f"depth count mismatch in scene {scene_name}: "
                    f"{len(depth_paths)} vs extrinsics {n_views}"
                )

            image_names = []
            depth_names = []
            for i in range(n_views):
                img_name = osp.basename(image_paths[i])
                dep_name = osp.basename(depth_paths[i])
                exp_img = f"{i:06d}.jpg"
                exp_dep = f"{i:06d}.npy"
                if img_name != exp_img:
                    raise AssertionError(
                        f"unexpected image name in scene {scene_name}: {img_name} != {exp_img}"
                    )
                if dep_name != exp_dep:
                    raise AssertionError(
                        f"unexpected depth name in scene {scene_name}: {dep_name} != {exp_dep}"
                    )
                image_names.append(img_name)
                depth_names.append(dep_name)

            cam2world = np.linalg.inv(extrinsics).astype(np.float32)
            centers = cam2world[:, :3, 3]
            baselines = _pairwise_baseline_matrix(centers)

            self._scene_infos.append(
                {
                    "scene_name": scene_name,
                    "scene_root": scene_root,
                    "num_views": n_views,
                    "intrinsics": intrinsics,
                    "cam2world": cam2world,
                    "image_names": image_names,
                    "depth_names": depth_names,
                    "baselines": baselines,
                }
            )

        self.scenes = np.arange(len(self._scene_infos), dtype=np.int64)

    def __len__(self):
        return int(self.scenes.shape[0])

    def get_stats(self):
        return (
            f"{len(self)} scenes from GGPT/{self.dataset_key} "
            f"at {self.dataset_root}"
        )

    def _select_view_indices(self, scene_info, num_views, rng):
        n = int(scene_info["num_views"])
        if num_views > n:
            raise AssertionError(
                f"requested num_views={num_views}, but scene {scene_info['scene_name']} has only {n}"
            )
        if num_views == n:
            return list(range(n))

        baselines = scene_info["baselines"]
        if baselines.shape != (n, n):
            raise AssertionError(
                f"bad baseline matrix shape for {scene_info['scene_name']}: {baselines.shape}"
            )

        bl = baselines.copy()
        np.fill_diagonal(bl, -np.inf)
        flat = int(np.argmax(bl))
        i0, j0 = np.unravel_index(flat, bl.shape)
        if i0 == j0:
            raise AssertionError(
                f"failed to find non-diagonal baseline start pair for {scene_info['scene_name']}"
            )

        selected = [int(i0), int(j0)]
        selected_set = set(selected)

        while len(selected) < num_views:
            best_cand = None
            best_score = -np.inf
            for cand in range(n):
                if cand in selected_set:
                    continue
                dvals = baselines[cand, selected].astype(np.float32)
                min_d = float(np.min(dvals))
                mean_d = float(np.mean(dvals))
                tie = float(rng.random()) * 1e-6
                score = 2.0 * min_d + 1.0 * mean_d + tie
                if score > best_score:
                    best_score = score
                    best_cand = int(cand)
            if best_cand is None:
                raise AssertionError(
                    f"failed to select next view for scene {scene_info['scene_name']}"
                )
            selected.append(best_cand)
            selected_set.add(best_cand)

        return selected

    def _get_views(self, idx, resolution, num_views, rng):
        scene_idx = int(self.scenes[idx])
        scene_info = self._scene_infos[scene_idx]
        selected = self._select_view_indices(scene_info, num_views, rng)

        views = []
        for local_idx in selected:
            view = self._load_view(
                local_idx,
                scene_info=scene_info,
                resolution=resolution,
                load_rng=rng,
            )
            if self.min_valid_pixels > 0:
                num_valid = self._count_valid_pixels(view)
                if num_valid < self.min_valid_pixels:
                    raise AssertionError(
                        f"scene {scene_info['scene_name']} view {local_idx} has only {num_valid} valid pixels "
                        f"(< min_valid_pixels={self.min_valid_pixels})"
                    )
            views.append(view)
        return views

    def _load_view(self, cand_idx, *, scene_info, resolution, load_rng):
        scene_root = scene_info["scene_root"]
        image_name = scene_info["image_names"][cand_idx]
        depth_name = scene_info["depth_names"][cand_idx]
        image_path = osp.join(scene_root, "images", image_name)
        depth_path = osp.join(scene_root, "depths", depth_name)

        if not osp.isfile(image_path):
            raise FileNotFoundError(f"missing image: {image_path}")
        if not osp.isfile(depth_path):
            raise FileNotFoundError(f"missing depth: {depth_path}")

        image = imread_cv2(image_path)
        depthmap = np.load(depth_path).astype(np.float32)
        if depthmap.ndim != 2:
            raise AssertionError(f"bad depth shape in {depth_path}: {depthmap.shape}")
        if not np.isfinite(depthmap).all():
            raise AssertionError(f"non-finite depth in {depth_path}")

        intrinsics = np.asarray(scene_info["intrinsics"][cand_idx], dtype=np.float32)
        camera_pose = np.asarray(scene_info["cam2world"][cand_idx], dtype=np.float32)
        if intrinsics.shape != (3, 3):
            raise AssertionError(
                f"bad intrinsics shape for scene {scene_info['scene_name']} view {cand_idx}: {intrinsics.shape}"
            )
        intrinsics = normalize_centered_intrinsics_to_opencv(
            intrinsics,
            image.shape[0],
            image.shape[1],
        )
        if camera_pose.shape != (4, 4):
            raise AssertionError(
                f"bad camera pose shape for scene {scene_info['scene_name']} view {cand_idx}: {camera_pose.shape}"
            )

        image, depthmap, intrinsics = self._crop_resize_if_necessary(
            image,
            depthmap,
            intrinsics,
            resolution,
            load_rng,
            info=(self.dataset_root, scene_info["scene_name"], image_name),
        )

        return {
            "img": image,
            "depthmap": depthmap,
            "camera_pose": camera_pose,
            "camera_intrinsics": intrinsics,
            "dataset": f"GGPT/{self.dataset_key}",
            "label": scene_info["scene_name"],
            "instance": image_name.replace(".jpg", ""),
        }
