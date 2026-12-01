import hashlib
import json
import os

import numpy as np
import torch

from dust3r.utils.geometry import normalize_centered_intrinsics_to_opencv


def string_to_filename(s: str) -> str:
    # Use SHA-256 and truncate for filename
    h = hashlib.sha256(s.encode()).hexdigest()
    return h[:16]  # 16 hex chars = 64 bits, usually enough to avoid collisions


class BaseDataset(torch.utils.data.Dataset):
    def __init__(self, name,
                 root, img_size=None, aspect_ratio=None,
                 sampled_file=None, sample_extracted=False,
                 example_num=None, load_depths=True, use_hash=True,
                 **kwargs):
        super().__init__()
        self.root = root
        self.name = name
        self.img_size, self.aspect_ratio = img_size, aspect_ratio
        assert self.img_size is None, (
            "BaseDataset legacy 2D preprocessing is removed. Pass img_size=None."
        )
        assert self.aspect_ratio is None, (
            "BaseDataset legacy 2D preprocessing is removed. Pass aspect_ratio=None."
        )
        self.load_depths = load_depths
        self.use_hash = use_hash
        self.sample_extracted = sample_extracted
        if sample_extracted == False:
            assert sampled_file is not None, "sampled_file should be provided if sample_extracted is False"
            self.sampled_list = json.load(open(sampled_file, 'r'))  # [[scene_name,[img_name1,...]]]
        else:
            self.sampled_list = []
            for scene_name in sorted(os.listdir(self.root)):
                if scene_name.startswith(".") or scene_name.startswith("_"):
                    continue
                scene_root = os.path.join(self.root, scene_name)
                if os.path.isdir(scene_root) is False:
                    continue
                images_root = os.path.join(scene_root, "images")
                if os.path.isdir(images_root) is False:
                    raise FileNotFoundError(f"missing images/ for extracted scene: {scene_root}")
                img_list = sorted(os.listdir(images_root))
                self.sampled_list.append([scene_name, img_list])
        if example_num is not None and example_num < len(self.sampled_list):
            selected_indices = np.linspace(0, len(self.sampled_list) - 1, example_num).astype(int).tolist()
            self.sampled_list = [self.sampled_list[i] for i in selected_indices]

    def __len__(self):
        return len(self.sampled_list)

    def read_img_pose(self, scene_name, img_name):
        raise NotImplementedError

    def read_scene_pose(self, scene_name):
        raise NotImplementedError

    def read_img_rgb(self, scene_name, img_name):
        raise NotImplementedError

    def read_img_depth(self, scene_name, img_name):
        raise NotImplementedError

    def get_all_seqnames(self):
        seqnames = []
        for scene_name, img_names in self.sampled_list:
            if self.sample_extracted:
                seqnames.append(scene_name)
            else:
                if self.use_hash:
                    to_hash = f'{scene_name}_{"-".join([imn.split(".")[0] for imn in img_names])}'
                    seqnames.append(f'{self.name}_{string_to_filename(to_hash)}')
                else:
                    seqnames.append(f'{scene_name}')
        return seqnames

    def __getitem__(self, idx):
        scene_name, img_names = self.sampled_list[idx]
        batch = {"img_names": img_names, "scene_name": self.name, "dataset_name": self.name,
                 'intr_convention': "opencv"}
        if self.sample_extracted:
            batch["seq_name"] = f'{scene_name}'
        else:
            if self.use_hash:
                to_hash = f'{scene_name}_{"-".join([imn.split(".")[0] for imn in img_names])}'
                batch["seq_name"] = f'{self.name}_{string_to_filename(to_hash)}'
            else:
                batch["seq_name"] = f'{scene_name}'

        batch.update({"images": [], "extrinsics": [], "intrinsics": []})  # depths also encode the valid masks
        if self.load_depths:
            batch['depths'] = []
        for iii, img_name in enumerate(img_names):
            image = self.read_img_rgb(scene_name, img_name)
            if self.load_depths:
                depth = self.read_img_depth(scene_name, img_name)
            else:
                depth = None
            scene_pose = self.read_scene_pose(scene_name)
            K = scene_pose[img_name]['K']
            batch["extrinsics"].append(scene_pose[img_name]['w2c'])

            height, width = image.shape[:2]
            K = normalize_centered_intrinsics_to_opencv(
                np.asarray(K, dtype=np.float32),
                height,
                width,
            )

            if 'height' in scene_pose[img_name]:
                assert height == scene_pose[img_name]['height'] and width == scene_pose[img_name][
                    'width'], f"Image size mismatch {height} {width} {scene_pose[img_name]['height']} {scene_pose[img_name]['width']}"

            if scene_pose[img_name]['intr_convention'] == 'opencv':
                pass
            else:
                raise NotImplementedError(
                    f"Intrinsics convention {scene_pose[img_name]['intr_convention']} not implemented")
            batch["images"].append(image)
            if self.load_depths:
                batch["depths"].append(depth)
            batch["intrinsics"].append(K)

        # Convert list of arrays to tensors
        batch["images"] = torch.from_numpy(np.stack(batch["images"])).float() / 255.0  # (N, H, W, 3) float32 in [0,1]
        if self.load_depths:
            batch["depths"] = torch.from_numpy(np.stack(batch["depths"]))  # (N,H,W)
            batch["point_masks"] = (batch["depths"] > 1e-5)  # (N,H,W) bool
        batch["extrinsics"] = torch.from_numpy(np.stack(batch["extrinsics"]).astype(np.float32))  # (N,4,4)
        batch["intrinsics"] = torch.from_numpy(np.stack(batch["intrinsics"]).astype(np.float32))  # (N,3,3)
        return batch
