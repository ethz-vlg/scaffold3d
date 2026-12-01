# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed BlendedMVS
# dataset at https://github.com/YoYo000/BlendedMVS
# See datasets_preprocess/preprocess_blendedmvs.py
# --------------------------------------------------------
import os.path as osp

import numpy as np

from dust3r.datasets.base.multi_view_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2


class BlendedMVS(BaseMultiViewDataset):
    """ Dataset of outdoor street scenes, 5 images each time
    """

    def __init__(self, *args, ROOT, split=None, min_valid_pixels=1, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, min_valid_pixels=min_valid_pixels, **kwargs)
        self._load_data(split)

    def _load_data(self, split):
        pairs = np.load(osp.join(self.ROOT, 'blendedmvs_pairs.npy'))
        if split is None:
            selection = slice(None)
        if split == 'train':
            # select 90% of all scenes
            selection = (pairs['seq_low'] % 10) > 0
        if split == 'val':
            # select 10% of all scenes
            selection = (pairs['seq_low'] % 10) == 0
        self.pairs = pairs[selection]

        # list of all scenes
        self.scenes = np.unique(self.pairs['seq_low'])  # low is unique enough
        self._seq_to_indices = {}
        self._neighbors_graph = {}
        for pair in self.pairs:
            seqh, seql, img1, img2, _ = pair
            img1 = int(img1)
            img2 = int(img2)
            key = (int(seqh), int(seql))
            if key not in self._seq_to_indices:
                self._seq_to_indices[key] = set()
                self._neighbors_graph[key] = {}
            if img1 not in self._neighbors_graph[key]:
                self._neighbors_graph[key][img1] = set()
            if img2 not in self._neighbors_graph[key]:
                self._neighbors_graph[key][img2] = set()
            self._seq_to_indices[key].add(img1)
            self._seq_to_indices[key].add(img2)
            self._neighbors_graph[key][img1].add(img2)
            self._neighbors_graph[key][img2].add(img1)
        self._seq_to_indices = {key: sorted(indices) for key, indices in self._seq_to_indices.items()}

    def __len__(self):
        return len(self.pairs)

    def get_stats(self):
        return f'{len(self)} pairs from {len(self.scenes)} scenes'

    def _get_views(self, pair_idx, resolution, num_views, rng):
        seqh, seql, img1, img2, score = self.pairs[pair_idx]

        seq = f"{seqh:08x}{seql:016x}"
        seq_path = osp.join(self.ROOT, seq)

        key = (int(seqh), int(seql))
        base = [int(img1), int(img2)]
        neighbors = self._neighbors_graph.get(key, {})
        pool_all = self._seq_to_indices[key]

        views = self._select_views_with_neighbors(
            base_ids=base,
            neighbors=neighbors,
            pool_all=pool_all,
            num_views=num_views,
            rng=rng,
            warn_name="BlendedMVS",
            warn_id=f"seq {seq}",
            seq_path=seq_path,
            resolution=resolution,
            load_rng=rng,
        )

        return views

    def _load_view(self, cand_idx, *, seq_path, resolution, load_rng):
        impath = f"{int(cand_idx):08n}"
        image = imread_cv2(osp.join(seq_path, impath + ".jpg"))
        depthmap = imread_cv2(osp.join(seq_path, impath + ".exr"))
        camera_params = np.load(osp.join(seq_path, impath + ".npz"))
        intrinsics = np.float32(camera_params['intrinsics'])
        camera_pose = np.eye(4, dtype=np.float32)
        camera_pose[:3, :3] = camera_params['R_cam2world']
        camera_pose[:3, 3] = camera_params['t_cam2world']

        image, depthmap, intrinsics = self._crop_resize_if_necessary(
            image, depthmap, intrinsics, resolution, load_rng, info=(seq_path, impath))

        return dict(
            img=image,
            depthmap=depthmap,
            camera_pose=camera_pose,  # cam2world
            camera_intrinsics=intrinsics,
            dataset='BlendedMVS',
            label=osp.relpath(seq_path, self.ROOT),
            instance=impath,
        )


if __name__ == '__main__':
    from dust3r.datasets.base.base_stereo_view_dataset import view_name
    from dust3r.viz import SceneViz, auto_cam_size
    from dust3r.utils.image import rgb

    dataset = BlendedMVS(split='train', ROOT="data/blendedmvs_processed", resolution=224, aug_crop=16)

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
