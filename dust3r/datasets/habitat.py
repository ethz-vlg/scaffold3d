# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Dataloader for preprocessed habitat
# dataset at https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md
# See datasets_preprocess/habitat for more details
# --------------------------------------------------------
import os
import os.path as osp

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # noqa
import cv2  # noqa
import numpy as np
from PIL import Image
import json

from dust3r.datasets.base.multi_view_dataset import BaseMultiViewDataset


class Habitat(BaseMultiViewDataset):
    DEFAULT_MISSING_SCENE_KEYS_ALLOWLIST_FILENAME = "missing_scene_keys_allowlist.txt"
    DEFAULT_MISSING_SCENE_KEYS_ALLOWLIST = {
        "gibson/Highspire/433",
        "scannet/scene0277_00/228",
        "scannet/scene0022_00/97",
        "scannet/scene0655_00/310",
    }

    @staticmethod
    def _load_missing_scene_keys_allowlist(
        missing_scene_keys_allowlist_file=None,
        missing_scene_keys_allowlist=None,
    ):
        allow = set(Habitat.DEFAULT_MISSING_SCENE_KEYS_ALLOWLIST)
        if missing_scene_keys_allowlist is not None:
            if isinstance(missing_scene_keys_allowlist, str):
                values = [missing_scene_keys_allowlist]
            else:
                values = list(missing_scene_keys_allowlist)
            for one in values:
                text = str(one).strip().replace("\\", "/")
                if len(text) == 0:
                    continue
                allow.add(text)
        if missing_scene_keys_allowlist_file is not None:
            path = str(missing_scene_keys_allowlist_file).strip()
            if len(path) > 0:
                with open(path, "r") as f:
                    for line in f:
                        text = str(line).strip()
                        if len(text) == 0:
                            continue
                        if text.startswith("#"):
                            continue
                        allow.add(text.replace("\\", "/"))
        return allow

    def __init__(
        self,
        size,
        *args,
        ROOT,
        min_valid_pixels=1,
        missing_scene_keys_allowlist_file=None,
        missing_scene_keys_allowlist=None,
        **kwargs,
    ):
        self.ROOT = ROOT
        if missing_scene_keys_allowlist_file is None:
            default_path = osp.join(self.ROOT, self.DEFAULT_MISSING_SCENE_KEYS_ALLOWLIST_FILENAME)
            if osp.isfile(default_path):
                missing_scene_keys_allowlist_file = default_path
        super().__init__(*args, min_valid_pixels=min_valid_pixels, **kwargs)
        assert self.split is not None
        # loading list of scenes
        with open(osp.join(self.ROOT, f'Habitat_{size}_scenes_{self.split}.txt')) as f:
            self.scenes = [str(x).strip() for x in f.read().splitlines() if len(str(x).strip()) > 0]
        self._missing_scene_keys_allowlist = self._load_missing_scene_keys_allowlist(
            missing_scene_keys_allowlist_file=missing_scene_keys_allowlist_file,
            missing_scene_keys_allowlist=missing_scene_keys_allowlist,
        )
        if len(self._missing_scene_keys_allowlist) > 0:
            original_count = int(len(self.scenes))
            self.scenes = [
                scene for scene in self.scenes
                if scene.replace("\\", "/") not in self._missing_scene_keys_allowlist
            ]
            removed = int(original_count - len(self.scenes))
            print(
                f"Habitat: removed {removed} allowlisted problematic scene-keys "
                f"(kept {len(self.scenes)} / {original_count})"
            )
        assert len(self.scenes) > 0, "Habitat has zero scenes after allowlist filtering"
        self.instances = list(range(1, 5))

    def filter_scene(self, label, instance=None):
        if instance:
            subscene, instance = instance.split('_')
            label += '/' + subscene
            self.instances = [int(instance) - 1]
        valid = np.bool_([scene.startswith(label) for scene in self.scenes])
        assert sum(valid), 'no scene was selected for {label=} {instance=}'
        self.scenes = [scene for i, scene in enumerate(self.scenes) if valid[i]]

    def _get_views(self, idx, resolution, num_views, rng):
        scene = self.scenes[idx]
        data_path, key = osp.split(osp.join(self.ROOT, scene))
        neighbors = {0: set(self.instances)}
        for inst in self.instances:
            neighbors[inst] = {0}
        pool_all = [0] + list(self.instances)

        return self._select_views_with_neighbors(
            base_ids=[0],
            neighbors=neighbors,
            pool_all=pool_all,
            num_views=num_views,
            rng=rng,
            warn_name="Habitat",
            warn_id=scene,
            data_path=data_path,
            key=key,
            resolution=resolution,
            load_rng=rng,
        )

    def _load_view(self, cand_idx, *, data_path, key, resolution, load_rng):
        scene_key = osp.join(osp.relpath(data_path, self.ROOT), key).replace("\\", "/")
        for ii in range(int(cand_idx), int(cand_idx) + 5):
            try:
                image, depthmap, intrinsics, camera_pose = self._load_one_view(
                    data_path, key, ii % 5, resolution, load_rng)
            except FileNotFoundError as exc:
                if scene_key in self._missing_scene_keys_allowlist:
                    continue
                missing_path = str(getattr(exc, "filename", ""))
                raise FileNotFoundError(
                    f"Habitat missing expected file for scene-key '{scene_key}' "
                    f"(candidate_view={int(ii % 5) + 1}). "
                    f"Missing path: {missing_path}. "
                    "Add this scene-key to missing_scene_keys_allowlist only if this is a known preprocessing issue."
                ) from exc
            if np.isfinite(camera_pose).all():
                return dict(
                    img=image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,  # cam2world
                    camera_intrinsics=intrinsics,
                    dataset='Habitat',
                    label=osp.relpath(data_path, self.ROOT),
                    instance=f"{key}_{cand_idx}")
        return None

    def _load_one_view(self, data_path, key, view_index, resolution, rng):
        view_index += 1  # file indices starts at 1
        impath = osp.join(data_path, f"{key}_{view_index}.jpeg")
        image = Image.open(impath)

        depthmap_filename = osp.join(data_path, f"{key}_{view_index}_depth.exr")
        depthmap = cv2.imread(depthmap_filename, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)

        camera_params_filename = osp.join(data_path, f"{key}_{view_index}_camera_params.json")
        with open(camera_params_filename, 'r') as f:
            camera_params = json.load(f)

        intrinsics = np.float32(camera_params['camera_intrinsics'])
        camera_pose = np.eye(4, dtype=np.float32)
        camera_pose[:3, :3] = camera_params['R_cam2world']
        camera_pose[:3, 3] = camera_params['t_cam2world']

        image, depthmap, intrinsics = self._crop_resize_if_necessary(
            image, depthmap, intrinsics, resolution, rng, info=impath)
        return image, depthmap, intrinsics, camera_pose


if __name__ == "__main__":
    from dust3r.datasets.base.base_stereo_view_dataset import view_name
    from dust3r.viz import SceneViz, auto_cam_size
    from dust3r.utils.image import rgb

    dataset = Habitat(1_000_000, split='train', ROOT="data/habitat_processed",
                      resolution=224, aug_crop=16)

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
