# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed WayMo
# dataset at https://github.com/waymo-research/waymo-open-dataset
# See datasets_preprocess/preprocess_waymo.py
# --------------------------------------------------------
import os.path as osp

import numpy as np

from dust3r.datasets.base.multi_view_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2


class Waymo(BaseMultiViewDataset):
    """ Dataset of outdoor street scenes, 5 images each time
    """

    def __init__(self, *args, ROOT, min_valid_pixels=1, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, min_valid_pixels=min_valid_pixels, **kwargs)
        self._load_data()

    def _load_data(self):
        with np.load(osp.join(self.ROOT, 'waymo_pairs.npz')) as data:
            self.scenes = data['scenes']
            self.frames = data['frames']
            self.inv_frames = {frame: i for i, frame in enumerate(data['frames'])}
            self.pairs = data['pairs']  # (array of (scene_id, img1_id, img2_id)
            assert self.pairs[:, 0].max() == len(self.scenes) - 1
        self._scene_to_frames = {}
        self._scene_to_neighbors = {}
        for scene_id, img1, img2 in self.pairs:
            scene_id = int(scene_id)
            img1 = int(img1)
            img2 = int(img2)
            if scene_id not in self._scene_to_frames:
                self._scene_to_frames[scene_id] = set()
                self._scene_to_neighbors[scene_id] = {}
            self._scene_to_frames[scene_id].add(int(img1))
            self._scene_to_frames[scene_id].add(int(img2))
            self._scene_to_neighbors[scene_id].setdefault(img1, set()).add(img2)
            self._scene_to_neighbors[scene_id].setdefault(img2, set()).add(img1)
        self._scene_to_frames = {scene_id: sorted(frames) for scene_id, frames in self._scene_to_frames.items()}

    def __len__(self):
        return len(self.pairs)

    def get_stats(self):
        return f'{len(self)} pairs from {len(self.scenes)} scenes'

    def _get_views(self, pair_idx, resolution, num_views, rng):
        seq, img1, img2 = self.pairs[pair_idx]
        seq_path = osp.join(self.ROOT, self.scenes[seq])

        seq = int(seq)
        base = [int(img1), int(img2)]
        neighbors = self._scene_to_neighbors.get(seq, {})
        pool_all = self._scene_to_frames[seq]

        return self._select_views_with_neighbors(
            base_ids=base,
            neighbors=neighbors,
            pool_all=pool_all,
            num_views=num_views,
            rng=rng,
            warn_name="Waymo",
            warn_id=f"scene {seq}",
            seq_path=seq_path,
            resolution=resolution,
            load_rng=rng,
        )

    def _load_view(self, cand_idx, *, seq_path, resolution, load_rng):
        impath = self.frames[cand_idx]
        image = imread_cv2(osp.join(seq_path, impath + ".jpg"))
        depthmap = imread_cv2(osp.join(seq_path, impath + ".exr"))
        camera_params = np.load(osp.join(seq_path, impath + ".npz"))

        intrinsics = np.float32(camera_params['intrinsics'])
        camera_pose = np.float32(camera_params['cam2world'])

        image, depthmap, intrinsics = self._crop_resize_if_necessary(
            image, depthmap, intrinsics, resolution, load_rng, info=(seq_path, impath))

        return dict(
            img=image,
            depthmap=depthmap,
            camera_pose=camera_pose,  # cam2world
            camera_intrinsics=intrinsics,
            dataset='Waymo',
            label=osp.relpath(seq_path, self.ROOT),
            instance=impath)


if __name__ == '__main__':
    from dust3r.datasets.base.base_stereo_view_dataset import view_name
    from dust3r.viz import SceneViz, auto_cam_size
    from dust3r.utils.image import rgb

    dataset = Waymo(split='train', ROOT="data/megadepth_processed", resolution=224, aug_crop=16)

    for idx in np.random.permutation(len(dataset)):
        views = dataset[idx]
        assert len(views) == 2
        print(idx, view_name(views[0]), view_name(views[1]))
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
