# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed Co3d_v2
# dataset at https://github.com/facebookresearch/co3d - Creative Commons Attribution-NonCommercial 4.0 International
# See datasets_preprocess/preprocess_co3d.py
# --------------------------------------------------------
import itertools
import json
import os
import os.path as osp
from collections import deque

import cv2
import numpy as np

from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from dust3r.utils.geometry import depthmap_to_absolute_camera_coordinates
from dust3r.utils.image import imread_cv2


class Co3d(BaseStereoViewDataset):
    def __init__(self, mask_bg=True, *args, ROOT, debug_rerun=False, debug_rerun_dir=None,
                 debug_rerun_nrandom=30, debug_rerun_max=10, min_valid_pixels=512, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        assert mask_bg in (True, False, 'rand')
        self.mask_bg = mask_bg
        self.dataset_label = 'Co3d_v2'
        self.debug_rerun = debug_rerun or (os.environ.get("CO3D_RERUN", "0") == "1")
        self.debug_rerun_dir = debug_rerun_dir or os.environ.get("CO3D_RERUN_DIR", None)
        self.debug_rerun_nrandom = int(os.environ.get("CO3D_RERUN_N", debug_rerun_nrandom))
        self.debug_rerun_max = int(os.environ.get("CO3D_RERUN_MAX", debug_rerun_max))
        self._debug_rerun_count = 0
        self.min_valid_pixels = min_valid_pixels
        assert self.min_valid_pixels >= 0

        # load all scenes
        with open(osp.join(self.ROOT, f'selected_seqs_{self.split}.json'), 'r') as f:
            self.scenes = json.load(f)
            self.scenes = {k: v for k, v in self.scenes.items() if len(v) > 0}
            self.scenes = {(k, k2): v2 for k, v in self.scenes.items()
                           for k2, v2 in v.items()}
        self.scene_list = list(self.scenes.keys())

        # for each scene, we have 100 images ==> 360 degrees (so 25 frames ~= 90 degrees)
        # we prepare all combinations such that i-j = +/- [5, 10, .., 90] degrees
        self.combinations = [(i, j)
                             for i, j in itertools.combinations(range(100), 2)
                             if 0 < abs(i - j) <= 30 and abs(i - j) % 5 == 0]

        self.invalidate = {scene: {} for scene in self.scene_list}
        if self.debug_rerun and self.debug_rerun_dir is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.debug_rerun_dir = osp.join(os.getcwd(), "logs", "co3d_rerun", timestamp)

    def __len__(self):
        return len(self.scene_list) * len(self.combinations)

    def _get_metadatapath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, 'images', f'frame{view_idx:06n}.npz')

    def _get_impath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, 'images', f'frame{view_idx:06n}.jpg')

    def _get_depthpath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, 'depths', f'frame{view_idx:06n}.jpg.geometric.png')

    def _get_maskpath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, 'masks', f'frame{view_idx:06n}.png')

    def _read_depthmap(self, depthpath, input_metadata):
        depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
        depthmap = (depthmap.astype(np.float32) / 65535) * np.nan_to_num(input_metadata['maximum_depth'])
        return depthmap

    def _get_views(self, idx, resolution, num_views, rng):
        # choose a scene
        obj, instance = self.scene_list[idx // len(self.combinations)]
        # obj, instance = "cup", "40_1883_5758"  # this datapoint has low ratios of valid points for some views
        # obj, instance = "carrot", "392_47805_94988"  # this datapoint does not have enough views with >2048 valid
        image_pool = self.scenes[obj, instance]
        im1_idx, im2_idx = self.combinations[idx % len(self.combinations)]

        # add a bit of randomness
        last = len(image_pool) - 1

        if resolution not in self.invalidate[obj, instance]:  # flag invalid images
            self.invalidate[obj, instance][resolution] = [False for _ in range(len(image_pool))]

        # decide now if we mask the bg
        mask_bg = (self.mask_bg is True) or (self.mask_bg == 'rand' and rng.choice(2))

        # start from the original mast3r pair (with jitter)
        base_idxs = [max(0, min(im_idx + rng.integers(-4, 5), last)) for im_idx in [im2_idx, im1_idx]]
        selected = [int(x) for x in base_idxs]
        selected_set = set(selected)

        # sample additional views by jumping +/- offset from a randomly chosen already-selected view
        # offsets in "frame units" (100 -> 360deg). 12~43deg, 16~58deg, 20~72deg.
        min_off = int(getattr(self, "mv_min_off", 12))
        max_off = int(getattr(self, "mv_max_off", 20))
        min_sep = int(getattr(self, "mv_min_sep", 6))  # keep them from collapsing; 6~22deg

        L = len(image_pool)

        def circ_dist(a, b):
            d = abs(int(a) - int(b))
            return min(d, L - d)

        def propose_new():
            base = int(rng.choice(selected))
            off = int(rng.integers(min_off, max_off + 1))
            sign = -1 if rng.integers(2) == 0 else 1
            return (base + sign * off) % L

        tries = 0
        while len(selected) < num_views:
            tries += 1
            if tries > 2000:
                # give up on strictness; fall back to any unused index
                cand = int(rng.integers(0, L))
            else:
                cand = propose_new()

            if cand in selected_set:
                continue

            # optional: enforce separation from all selected
            if any(circ_dist(cand, s) < min_sep for s in selected):
                # if we're stuck, relax a bit
                if tries % 200 == 0:
                    min_sep = max(0, min_sep - 1)
                    min_off = max(1, min_off - 1)
                continue

            selected.append(cand)
            selected_set.add(cand)

        retries = 0
        max_retries = 10 + len(image_pool) * 2
        relax_at = max_retries // 2
        relaxed_min_valid = False
        views = []
        imgs_idxs = deque(selected)
        while len(imgs_idxs) > 0:  # some images (few) have zero depth
            im_idx = imgs_idxs.pop()

            if self.invalidate[obj, instance][resolution][im_idx]:
                # search for a valid image
                random_direction = 2 * rng.choice(2) - 1
                for offset in range(1, len(image_pool)):
                    tentative_im_idx = (im_idx + (random_direction * offset)) % len(image_pool)
                    if not self.invalidate[obj, instance][resolution][tentative_im_idx]:
                        im_idx = tentative_im_idx
                        break

            view_idx = image_pool[im_idx]

            impath = self._get_impath(obj, instance, view_idx)
            depthpath = self._get_depthpath(obj, instance, view_idx)

            # load camera params
            metadata_path = self._get_metadatapath(obj, instance, view_idx)
            input_metadata = np.load(metadata_path)
            camera_pose = input_metadata['camera_pose'].astype(np.float32)
            intrinsics = input_metadata['camera_intrinsics'].astype(np.float32)

            # load image and depth
            rgb_image = imread_cv2(impath)
            depthmap = self._read_depthmap(depthpath, input_metadata)

            if mask_bg:
                # load object mask
                maskpath = self._get_maskpath(obj, instance, view_idx)
                maskmap = imread_cv2(maskpath, cv2.IMREAD_UNCHANGED).astype(np.float32)
                maskmap = (maskmap / 255.0) > 0.1

                # update the depthmap with mask
                depthmap *= maskmap

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
            )

            if not relaxed_min_valid and retries >= relax_at:
                relaxed_min_valid = True
                self.invalidate[obj, instance][resolution] = [False for _ in range(len(image_pool))]

            min_valid_pixels = 0 if relaxed_min_valid else self.min_valid_pixels
            num_valid = (depthmap > 0.0).sum()
            if num_valid <= min_valid_pixels:
                # problem, invalidate image and retry
                self.invalidate[obj, instance][resolution][im_idx] = True
                imgs_idxs.append(im_idx)
                retries += 1
                if retries == max_retries:
                    raise RuntimeError(f"Too many retries for scene {obj}/{instance} at resolution {resolution}")
                continue

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                camera_pose=camera_pose,
                camera_intrinsics=intrinsics,
                dataset=self.dataset_label,
                label=osp.join(obj, instance),
                instance=osp.split(impath)[1],
            ))

        if self.debug_rerun and self._debug_rerun_count < self.debug_rerun_max:
            self._debug_rerun_count += 1
            self._log_debug_rerun(idx, obj, instance, views, image_pool, resolution, rng)

        assert len(views) == num_views
        return views

    def _load_single_view(self, obj, instance, view_idx, resolution, rng, mask_bg):
        impath = self._get_impath(obj, instance, view_idx)
        depthpath = self._get_depthpath(obj, instance, view_idx)
        metadata_path = self._get_metadatapath(obj, instance, view_idx)
        input_metadata = np.load(metadata_path)
        camera_pose = input_metadata['camera_pose'].astype(np.float32)
        intrinsics = input_metadata['camera_intrinsics'].astype(np.float32)

        rgb_image = imread_cv2(impath)
        depthmap = self._read_depthmap(depthpath, input_metadata)

        if mask_bg:
            maskpath = self._get_maskpath(obj, instance, view_idx)
            maskmap = imread_cv2(maskpath, cv2.IMREAD_UNCHANGED).astype(np.float32)
            maskmap = (maskmap / 255.0) > 0.1
            depthmap *= maskmap

        rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
            rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
        )

        return dict(
            img=rgb_image,
            depthmap=depthmap,
            camera_pose=camera_pose,
            camera_intrinsics=intrinsics,
            dataset=self.dataset_label,
            label=osp.join(obj, instance),
            instance=osp.split(impath)[1],
        )

    def _log_debug_rerun(self, idx, obj, instance, views, image_pool, resolution, rng):
        try:
            import rerun as rr
        except Exception as exc:
            print(f"Warning: rerun not available, skipping Co3D debug logging: {exc}")
            return

        try:
            from torch.utils.data import get_worker_info
            worker_info = get_worker_info()
            if worker_info is not None and worker_info.id != 0:
                return
        except Exception:
            pass

        os.makedirs(self.debug_rerun_dir, exist_ok=True)
        rrd_path = osp.join(self.debug_rerun_dir, f"co3d_debug_{obj}_{instance}_idx{idx:06d}.rrd")

        rr.init("mast3r", recording_id="v0.16")

        # rr.connect_tcp()

        def log_view(group, view_idx, view, radii=0.002):
            rgb = np.array(view["img"])
            depth = view["depthmap"]
            intr = view["camera_intrinsics"]
            pose = view["camera_pose"]
            pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(depth, intr, pose)
            valid = valid_mask & np.isfinite(pts3d).all(axis=-1)

            cam_path = f"{group}/cams/view-{view_idx}"
            pc_path = f"{group}/pc/view-{view_idx}"

            rr.log(cam_path + "/rgb", rr.Image(rgb))
            rr.log(cam_path, rr.Pinhole(image_from_camera=intr, width=rgb.shape[1], height=rgb.shape[0]))
            rr.log(cam_path, rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]))
            if valid.any():
                rr.log(
                    pc_path,
                    rr.Points3D(
                        pts3d[valid],
                        colors=rgb[valid].reshape(-1, 3),
                        radii=radii,
                    ),
                )

        for v, view in enumerate(views):
            log_view("selected", v, view)

        rng_debug = np.random.default_rng()
        rng_debug.bit_generator.state = rng.bit_generator.state
        n_random = min(self.debug_rerun_nrandom, len(image_pool))
        if n_random > 0:
            random_view_idxs = rng_debug.choice(image_pool, size=n_random, replace=False)
            for v, view_idx in enumerate(random_view_idxs):
                seed = int(rng_debug.integers(0, 2 ** 31 - 1))
                rng_nomask = np.random.default_rng(seed)
                rng_mask = np.random.default_rng(seed)
                view_nomask = self._load_single_view(obj, instance, view_idx, resolution, rng_nomask, mask_bg=False)
                view_mask = self._load_single_view(obj, instance, view_idx, resolution, rng_mask, mask_bg=True)
                log_view("random_nomask", v, view_nomask)
                log_view("random_mask", v, view_mask)

        rr.save(rrd_path)
        print(f">> saved co3d debug rerun to {rrd_path}")


if __name__ == "__main__":
    from dust3r.datasets.base.base_stereo_view_dataset import view_name
    from dust3r.viz import SceneViz, auto_cam_size
    from dust3r.utils.image import rgb

    dataset = Co3d(split='train', ROOT="data/co3d_subset_processed", resolution=224, aug_crop=16)

    for idx in np.random.permutation(len(dataset)):
        views = dataset[idx]
        assert len(views) == 2
        print(view_name(views[0]), view_name(views[1]))
        viz = SceneViz()
        poses = [views[view_idx]['camera_pose'] for view_idx in [0, 1]]
        cam_size = max(auto_cam_size(poses), 0.001)
        for view_idx in [0, 1]:
            pts3d = views[view_idx]['pts3d']
            valid_mask = views[view_idx]['valid_mask']
            colors = rgb(views[view_idx]['img'])
            viz.add_pointcloud(pts3d, colors, valid_mask)
            viz.add_camera(pose_c2w=views[view_idx]['camera_pose'],
                           focal=views[view_idx]['camera_intrinsics'][0, 0],
                           color=(idx * 255, (1 - idx) * 255, 0),
                           image=colors,
                           cam_size=cam_size)
        viz.show()
