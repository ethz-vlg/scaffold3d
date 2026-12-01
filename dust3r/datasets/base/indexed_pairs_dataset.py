# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

import argparse
import os
import os.path as osp

import numpy as np

from dust3r.datasets.base.multi_view_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2

_REQUIRED_PAIR_FIELDS = ("scene_id", "im1_id", "im2_id", "score")
_OPTIONAL_PAIR_FIELDS = ("overlap", "overlap_ratio", "symmetric_overlap_ratio", "baseline_m")


def _to_str_array(values):
    out = []
    for value in values:
        if isinstance(value, bytes):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return np.asarray(out, dtype=object)


def _scene_graphs_dir(root, metadata_filename):
    stem = osp.splitext(osp.basename(str(metadata_filename)))[0]
    return osp.join(str(root), f"{stem}__scene_graphs")


def _scene_graph_manifest_path(root, metadata_filename):
    return osp.join(_scene_graphs_dir(root, metadata_filename), "index.npz")


def _scene_graph_path(root, metadata_filename, scene_id):
    return osp.join(_scene_graphs_dir(root, metadata_filename), f"scene_{int(scene_id):06d}.npz")


def _scene_graph_build_command(root, metadata_filename):
    return (
        "python -m dust3r.datasets.base.indexed_pairs_dataset "
        f"--root '{root}' --metadata_filename '{metadata_filename}'"
    )


def _atomic_savez(path, **arrays):
    tmp_base = path + ".tmp"
    np.savez(tmp_base, **arrays)
    tmp_path = tmp_base + ".npz"
    os.replace(tmp_path, path)


def build_scene_graphs(root, metadata_filename, overwrite=False):
    metadata_path = osp.join(root, metadata_filename)
    assert osp.isfile(metadata_path), f"missing metadata file: {metadata_path}"

    with np.load(metadata_path, allow_pickle=False) as data:
        assert "scenes" in data, f"missing scenes in {metadata_path}"
        assert "images" in data, f"missing images in {metadata_path}"
        assert "pairs" in data, f"missing pairs in {metadata_path}"
        scenes = data["scenes"]
        images = data["images"]
        pairs = data["pairs"]

    assert scenes.ndim == 1, f"scenes must be 1D, got {scenes.shape}"
    assert images.ndim == 1, f"images must be 1D, got {images.shape}"
    assert pairs.dtype.names is not None, "pairs must be a structured array"

    missing_fields = [f for f in _REQUIRED_PAIR_FIELDS if f not in pairs.dtype.names]
    assert len(missing_fields) == 0, f"pairs missing fields: {missing_fields}"

    scene_ids = np.asarray(pairs["scene_id"], dtype=np.int32)
    assert scene_ids.ndim == 1, f"scene_id must be 1D, got {scene_ids.shape}"
    assert scene_ids.shape[0] == len(pairs), "scene_id length mismatch"
    assert len(scene_ids) > 0, "no pairs in metadata"
    assert int(scene_ids.min()) >= 0, f"scene_id must be >=0, got min={int(scene_ids.min())}"
    assert int(scene_ids.max()) < len(scenes), (
        f"scene_id out of range: max={int(scene_ids.max())}, num_scenes={len(scenes)}"
    )

    sorted_by_scene = True
    if len(scene_ids) > 1:
        sorted_by_scene = bool(np.all(scene_ids[:-1] <= scene_ids[1:]))
    if not sorted_by_scene:
        order = np.argsort(scene_ids, kind="mergesort")
        pairs = pairs[order]
        scene_ids = scene_ids[order]

    output_dir = _scene_graphs_dir(root, metadata_filename)
    manifest_path = _scene_graph_manifest_path(root, metadata_filename)
    if osp.isdir(output_dir) and osp.isfile(manifest_path) and not bool(overwrite):
        raise FileExistsError(
            f"scene graph cache already exists at {output_dir}; "
            f"use --overwrite to rebuild"
        )
    os.makedirs(output_dir, exist_ok=True)

    breaks = np.flatnonzero(scene_ids[1:] != scene_ids[:-1]) + 1
    starts = np.concatenate([np.asarray([0], dtype=np.int64), breaks.astype(np.int64)])
    ends = np.concatenate([breaks.astype(np.int64), np.asarray([len(scene_ids)], dtype=np.int64)])

    present_optional_fields = [f for f in _OPTIONAL_PAIR_FIELDS if f in pairs.dtype.names]
    out_scene_ids = []
    out_pair_counts = []
    n_chunks = len(starts)
    for chunk_idx in range(n_chunks):
        start = int(starts[chunk_idx])
        end = int(ends[chunk_idx])
        sid = int(scene_ids[start])
        scene_pairs = pairs[start:end]

        payload = {
            "im1_id": np.asarray(scene_pairs["im1_id"], dtype=np.int32),
            "im2_id": np.asarray(scene_pairs["im2_id"], dtype=np.int32),
            "score": np.asarray(scene_pairs["score"], dtype=np.float32),
        }
        for field in present_optional_fields:
            payload[field] = np.asarray(scene_pairs[field], dtype=np.float32)

        scene_path = _scene_graph_path(root, metadata_filename, sid)
        _atomic_savez(scene_path, **payload)
        out_scene_ids.append(sid)
        out_pair_counts.append(end - start)

        if chunk_idx == 0 or (chunk_idx + 1) % 100 == 0 or (chunk_idx + 1) == n_chunks:
            print(
                f"[indexed_pairs_dataset] wrote {chunk_idx + 1}/{n_chunks} scenes "
                f"({sum(out_pair_counts)} pairs)"
            )

    _atomic_savez(
        manifest_path,
        scene_ids=np.asarray(out_scene_ids, dtype=np.int32),
        pair_counts=np.asarray(out_pair_counts, dtype=np.int64),
        optional_fields=np.asarray(present_optional_fields, dtype="<U32"),
    )
    print(f"[indexed_pairs_dataset] done: {output_dir}")
    print(f"[indexed_pairs_dataset] command: {_scene_graph_build_command(root, metadata_filename)}")


class IndexedPairsDataset(BaseMultiViewDataset):
    def __init__(
        self,
        *args,
        ROOT,
        metadata_filename,
        dataset_name,
        split=None,
        val_scene=None,
        test_scene=None,
        min_valid_pixels=1,
        pair_min_overlap=0.0,
        pair_min_baseline_m=0.0,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.metadata_filename = str(metadata_filename)
        self.dataset_name = str(dataset_name)
        self.val_scene = val_scene
        self.test_scene = test_scene
        self.pair_min_overlap = float(pair_min_overlap)
        self.pair_min_baseline_m = float(pair_min_baseline_m)
        assert self.pair_min_overlap >= 0.0, (
            f"pair_min_overlap must be >=0, got {self.pair_min_overlap}"
        )
        assert self.pair_min_baseline_m >= 0.0, (
            f"pair_min_baseline_m must be >=0, got {self.pair_min_baseline_m}"
        )
        self.max_supported_num_views = None
        super().__init__(*args, split=split, min_valid_pixels=min_valid_pixels, **kwargs)
        self._load_data()

    def _resolve_selected_scene_ids(self):
        selected_scene_ids = np.arange(len(self.all_scenes), dtype=np.int32)

        if self.val_scene is not None or self.test_scene is not None:
            assert self.val_scene is not None, "val_scene must be set when split filtering is enabled"
            assert self.test_scene is not None, "test_scene must be set when split filtering is enabled"

            val_ids = np.where(self.all_scenes == str(self.val_scene))[0]
            test_ids = np.where(self.all_scenes == str(self.test_scene))[0]
            assert len(val_ids) == 1, (
                f"val_scene={self.val_scene!r} not found uniquely in scenes"
            )
            assert len(test_ids) == 1, (
                f"test_scene={self.test_scene!r} not found uniquely in scenes"
            )
            val_scene_id = int(val_ids[0])
            test_scene_id = int(test_ids[0])

            if self.split is None:
                selected_scene_ids = np.arange(len(self.all_scenes), dtype=np.int32)
            elif self.split == "train":
                selected_scene_ids = np.arange(len(self.all_scenes), dtype=np.int32)
                selected_scene_ids = selected_scene_ids[selected_scene_ids != val_scene_id]
                selected_scene_ids = selected_scene_ids[selected_scene_ids != test_scene_id]
            elif self.split in ("trainval", "train_val", "train+val"):
                selected_scene_ids = np.arange(len(self.all_scenes), dtype=np.int32)
                selected_scene_ids = selected_scene_ids[selected_scene_ids != test_scene_id]
            elif self.split == "val":
                selected_scene_ids = np.asarray([val_scene_id], dtype=np.int32)
            elif self.split == "test":
                selected_scene_ids = np.asarray([test_scene_id], dtype=np.int32)
            else:
                raise ValueError(
                    f"bad split={self.split!r}; expected None/train/trainval/val/test"
                )
        else:
            if self.split is not None:
                if self.split not in ("train", "trainval", "train_val", "train+val"):
                    raise ValueError(
                        f"dataset {self.dataset_name} has no split metadata; use split=None or split=train"
                    )
        return selected_scene_ids

    @staticmethod
    def _resolve_overlap_field(pairs):
        if "overlap" in pairs.dtype.names:
            return "overlap"
        if "overlap_ratio" in pairs.dtype.names:
            return "overlap_ratio"
        if "symmetric_overlap_ratio" in pairs.dtype.names:
            return "symmetric_overlap_ratio"
        return None

    @staticmethod
    def _edge_component_sizes(im1_id, im2_id):
        n_edges = int(im1_id.shape[0])
        if n_edges == 0:
            return np.zeros((0,), dtype=np.int32)

        edge_nodes = np.empty((n_edges * 2,), dtype=np.int64)
        edge_nodes[0::2] = np.asarray(im1_id, dtype=np.int64)
        edge_nodes[1::2] = np.asarray(im2_id, dtype=np.int64)
        _, inv = np.unique(edge_nodes, return_inverse=True)

        u = inv[0::2].astype(np.int32, copy=False)
        v = inv[1::2].astype(np.int32, copy=False)
        n_nodes = int(inv.max()) + 1

        parent = np.arange(n_nodes, dtype=np.int32)
        rank = np.zeros((n_nodes,), dtype=np.int8)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        for idx in range(n_edges):
            a = int(u[idx])
            b = int(v[idx])
            root_a = find(a)
            root_b = find(b)
            if root_a == root_b:
                continue
            if rank[root_a] < rank[root_b]:
                parent[root_a] = root_b
            elif rank[root_a] > rank[root_b]:
                parent[root_b] = root_a
            else:
                parent[root_b] = root_a
                rank[root_a] += 1

        roots = np.empty((n_nodes,), dtype=np.int32)
        for node in range(n_nodes):
            roots[node] = find(int(node))
        comp_sizes = np.bincount(roots, minlength=n_nodes).astype(np.int32, copy=False)
        return comp_sizes[roots[u]]

    def _load_data(self):
        metadata_path = osp.join(self.ROOT, self.metadata_filename)
        assert osp.isfile(metadata_path), f"missing metadata file: {metadata_path}"

        with np.load(metadata_path, allow_pickle=False) as data:
            assert "scenes" in data, f"missing scenes in {metadata_path}"
            assert "images" in data, f"missing images in {metadata_path}"
            assert "pairs" in data, f"missing pairs in {metadata_path}"
            self.all_scenes = _to_str_array(data["scenes"])
            self.all_images = _to_str_array(data["images"])
            self.pairs = data["pairs"]
            if "max_supported_num_views" in data:
                self.max_supported_num_views = int(np.asarray(data["max_supported_num_views"]).item())

        assert self.all_scenes.ndim == 1, f"scenes must be 1D, got {self.all_scenes.shape}"
        assert self.all_images.ndim == 1, f"images must be 1D, got {self.all_images.shape}"
        assert len(self.all_scenes) > 0, "no scenes in metadata"
        assert len(self.all_images) > 0, "no images in metadata"
        assert len(self.pairs) > 0, "no pairs in metadata"

        assert self.pairs.dtype.names is not None, "pairs must be structured"
        missing_fields = set(_REQUIRED_PAIR_FIELDS).difference(set(self.pairs.dtype.names))
        assert len(missing_fields) == 0, f"pairs missing fields: {sorted(missing_fields)}"

        if self.max_supported_num_views is not None:
            assert self.max_supported_num_views >= 2, (
                f"max_supported_num_views must be >=2, got {self.max_supported_num_views}"
            )
            for num_views in self._num_views:
                assert num_views <= self.max_supported_num_views, (
                    f"requested num_views={num_views} exceeds max_supported_num_views={self.max_supported_num_views}"
                )

        selected_scene_ids = self._resolve_selected_scene_ids()

        keep = np.isin(self.pairs["scene_id"], selected_scene_ids)
        assert keep.any(), f"split {self.split!r} has no pairs in {self.metadata_filename}"
        self.pairs = self.pairs[keep]

        pair_keep = np.ones((len(self.pairs),), dtype=bool)
        if self.pair_min_overlap > 0.0:
            overlap_field = self._resolve_overlap_field(self.pairs)
            assert overlap_field is not None, (
                f"{self.dataset_name}: pair_min_overlap={self.pair_min_overlap} requested, "
                f"but overlap field is missing in {self.metadata_filename}"
            )
            pair_keep &= self.pairs[overlap_field].astype(np.float32) >= np.float32(self.pair_min_overlap)

        if self.pair_min_baseline_m > 0.0:
            assert "baseline_m" in self.pairs.dtype.names, (
                f"{self.dataset_name}: pair_min_baseline_m={self.pair_min_baseline_m} requested, "
                f"but baseline_m is missing in {self.metadata_filename}"
            )
            pair_keep &= self.pairs["baseline_m"].astype(np.float32) >= np.float32(self.pair_min_baseline_m)

        assert pair_keep.any(), (
            f"{self.dataset_name}: no pairs left after pair filters "
            f"(pair_min_overlap={self.pair_min_overlap}, pair_min_baseline_m={self.pair_min_baseline_m})"
        )
        self.pairs = self.pairs[pair_keep]

        max_requested_views = int(max(self._num_views))
        if max_requested_views > 2:
            keep_connected = np.zeros((len(self.pairs),), dtype=bool)
            scene_to_pair_ids = {}
            scene_to_neighbors_tmp = {}
            for pair_idx, pair in enumerate(self.pairs):
                scene_id = int(pair["scene_id"])
                im1_id = int(pair["im1_id"])
                im2_id = int(pair["im2_id"])
                scene_to_pair_ids.setdefault(scene_id, []).append(int(pair_idx))
                neigh = scene_to_neighbors_tmp.setdefault(scene_id, {})
                neigh.setdefault(im1_id, set()).add(im2_id)
                neigh.setdefault(im2_id, set()).add(im1_id)

            for scene_id, pair_ids in scene_to_pair_ids.items():
                neighbors = scene_to_neighbors_tmp[scene_id]
                component_id = {}
                component_sizes = {}
                comp_counter = 0
                for node in neighbors.keys():
                    if node in component_id:
                        continue
                    stack = [int(node)]
                    nodes = []
                    while len(stack) > 0:
                        cur = int(stack.pop())
                        if cur in component_id:
                            continue
                        component_id[cur] = int(comp_counter)
                        nodes.append(cur)
                        for nxt in neighbors.get(cur, ()):
                            nxt = int(nxt)
                            if nxt not in component_id:
                                stack.append(nxt)
                    component_sizes[int(comp_counter)] = int(len(nodes))
                    comp_counter += 1

                for pair_idx in pair_ids:
                    pair = self.pairs[int(pair_idx)]
                    im1_id = int(pair["im1_id"])
                    im2_id = int(pair["im2_id"])
                    comp1 = int(component_id[im1_id])
                    comp2 = int(component_id[im2_id])
                    assert comp1 == comp2, (
                        f"{self.dataset_name}: edge endpoints in different components, "
                        f"scene_id={scene_id}, im1={im1_id}, im2={im2_id}"
                    )
                    if component_sizes[comp1] >= max_requested_views:
                        keep_connected[int(pair_idx)] = True

            assert keep_connected.any(), (
                f"{self.dataset_name}: no pairs left after component-size filter "
                f"for requested max num_views={max_requested_views}"
            )
            self.pairs = self.pairs[keep_connected]

        self._rebuild_scene_graphs_from_pairs()

    def _rebuild_scene_graphs_from_pairs(self):
        self.scenes = np.unique(self.pairs["scene_id"])

        self._scene_to_images = {}
        self._scene_to_neighbors = {}
        self._scene_to_pair_indices = {}
        for pair_idx, pair in enumerate(self.pairs):
            scene_id = int(pair["scene_id"])
            im1_id = int(pair["im1_id"])
            im2_id = int(pair["im2_id"])
            if scene_id not in self._scene_to_images:
                self._scene_to_images[scene_id] = set()
                self._scene_to_neighbors[scene_id] = {}
                self._scene_to_pair_indices[scene_id] = []
            self._scene_to_images[scene_id].add(im1_id)
            self._scene_to_images[scene_id].add(im2_id)
            self._scene_to_neighbors[scene_id].setdefault(im1_id, set()).add(im2_id)
            self._scene_to_neighbors[scene_id].setdefault(im2_id, set()).add(im1_id)
            self._scene_to_pair_indices[scene_id].append(int(pair_idx))

        self._scene_to_images = {
            scene_id: sorted(image_ids)
            for scene_id, image_ids in self._scene_to_images.items()
        }

    def _drop_scene_ids(self, skip_scene_ids):
        skip_scene_ids = [int(scene_id) for scene_id in skip_scene_ids]
        if len(skip_scene_ids) == 0:
            return 0

        keep_mask = ~np.isin(
            np.asarray(self.pairs["scene_id"], dtype=np.int32),
            np.asarray(skip_scene_ids, dtype=np.int32),
        )
        removed_pairs = int((~keep_mask).sum())
        if removed_pairs == 0:
            return 0

        self.pairs = self.pairs[keep_mask]
        assert len(self.pairs) > 0, f"{self.dataset_name} has zero pairs after scene filtering"
        self._rebuild_scene_graphs_from_pairs()
        return removed_pairs

    def __len__(self):
        return len(self.pairs)

    def get_stats(self):
        return f"{len(self)} pairs from {len(self.scenes)} scenes"

    def _get_views(self, pair_idx, resolution, num_views, rng):
        pair = self.pairs[pair_idx]
        scene_id = int(pair["scene_id"])
        scene_name = self.all_scenes[scene_id]

        scene_pair_indices = list(self._scene_to_pair_indices[scene_id])
        candidate_pair_indices = [int(pair_idx)]
        extra_pair_indices = [x for x in scene_pair_indices if int(x) != int(pair_idx)]
        if len(extra_pair_indices) > 0:
            perm = rng.permutation(len(extra_pair_indices))
            for perm_idx in perm:
                candidate_pair_indices.append(int(extra_pair_indices[int(perm_idx)]))

        max_attempts = min(len(candidate_pair_indices), 64)
        assert max_attempts > 0, f"{self.dataset_name} scene {scene_name}: no candidate pairs"

        last_error = None
        for candidate_pair_idx in candidate_pair_indices[:max_attempts]:
            candidate_pair = self.pairs[int(candidate_pair_idx)]
            im1_id = int(candidate_pair["im1_id"])
            im2_id = int(candidate_pair["im2_id"])
            try:
                return self._select_views_with_neighbors(
                    base_ids=[im1_id, im2_id],
                    neighbors=self._scene_to_neighbors[scene_id],
                    pool_all=self._scene_to_images[scene_id],
                    num_views=num_views,
                    rng=rng,
                    warn_name=self.dataset_name,
                    warn_id=f"scene {scene_name}",
                    resolution=resolution,
                    load_rng=rng,
                )
            except RuntimeError as exc:
                last_error = exc

        assert last_error is not None, (
            f"{self.dataset_name} scene {scene_name}: failed but no RuntimeError was captured"
        )
        raise RuntimeError(
            f"{self.dataset_name} scene {scene_name}: failed to sample {num_views} connected views "
            f"after {max_attempts} pair attempts; last error: {last_error}"
        ) from last_error

    def _load_view(self, cand_idx, *, resolution, load_rng):
        image_key = self.all_images[int(cand_idx)]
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

        depthmap[~np.isfinite(depthmap)] = 0.0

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


def _parse_args():
    parser = argparse.ArgumentParser(description="Build per-scene pair graphs for IndexedPairsDataset.")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--metadata_filename", required=True, help="Metadata .npz filename under --root")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing scene graph cache if present",
    )
    return parser.parse_args()


def _main():
    args = _parse_args()
    build_scene_graphs(
        root=args.root,
        metadata_filename=args.metadata_filename,
        overwrite=bool(args.overwrite),
    )


if __name__ == "__main__":
    _main()
