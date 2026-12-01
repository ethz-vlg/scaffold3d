# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
from .arkitscenes import ARKitScenes  # noqa
from .base.batched_sampler import BatchedRandomSampler  # noqa
from .blendedmvs import BlendedMVS  # noqa
from .co3d import Co3d  # noqa
from .egobody import EgoBody  # noqa
from .ggpt_eval import GGPTEval  # noqa
from .habitat import Habitat  # noqa
from .megadepth import MegaDepth  # noqa
from .omniworld import OmniWorld, OmniWorldGame  # noqa
from .precomputed import PrecomputedDataset  # noqa
from .scannetpp import ScanNetpp  # noqa
from .staticthings3d import StaticThings3D  # noqa
from .utils.transforms import *
from .virtualkitti2 import VirtualKitti2  # noqa
from .waymo import Waymo  # noqa
from .wildrgbd import WildRGBD  # noqa


def custom_collate(batch):
    import torch
    from torch.utils.data._utils.collate import collate, default_collate_fn_map

    def _collate_tensor_no_shared_storage(batch, *, collate_fn_map=None):
        return torch.stack(batch, dim=0)

    collate_fn_map = dict(default_collate_fn_map)
    collate_fn_map[torch.Tensor] = _collate_tensor_no_shared_storage

    assert isinstance(batch, list) and len(batch) > 0

    # dataset returns (views, pair_corres)
    assert isinstance(batch[0], tuple) and len(batch[0]) == 2
    batch_views = [x[0] for x in batch]
    batch_pair_corres = [x[1] for x in batch]

    assert isinstance(batch_views[0], (list, tuple))
    V = len(batch_views[0])

    # 1) strip sfm_points + scaffold_cache so default_collate can stack everything else
    batch_wo = []
    sfm_points_per_view = [[] for _ in range(V)]  # list over views, each is list over batch
    scaffold_cache_per_view = [[] for _ in range(V)]
    for sample in batch_views:
        assert len(sample) == V
        sample_wo = []
        for v, view in enumerate(sample):
            view = dict(view)  # shallow copy
            sfm_points_per_view[v].append(view.pop("sfm_points", None))
            scaffold_cache_per_view[v].append(view.pop("scaffold_cache", None))
            sample_wo.append(view)
        batch_wo.append(sample_wo)

    collated = collate(batch_wo, collate_fn_map=collate_fn_map)  # collated is list[V] of dicts with tensors/lists

    # 2) compute a single Mmax across ALL views (and batch)
    Ms_all = []
    for v in range(V):
        for item in sfm_points_per_view[v]:
            if item is None:
                Ms_all.append(0)
            else:
                assert isinstance(item, dict) and "pts3d" in item and "proj2d" in item
                Ms_all.append(int(item["pts3d"].shape[0]))
    Mmax = max(Ms_all) if Ms_all else 0

    # 3) pad+stack sfm_points per view (variable M), using the shared Mmax
    # store as:
    #   view["sfm_points_pts3d"]: (B,Mmax,3) float32
    #   view["sfm_points_proj2d"]: (B,Mmax,2) float32
    #   view["sfm_points_mask"]: (B,Mmax) bool
    #   view["sfm_points_score"]: (B,Mmax) float32
    B = len(batch_views)
    for v in range(V):
        pts_list = sfm_points_per_view[v]

        if Mmax == 0:
            continue

        pts3d = torch.zeros((B, Mmax, 3), dtype=torch.float32)
        proj2d = torch.zeros((B, Mmax, 2), dtype=torch.float32)
        msk = torch.zeros((B, Mmax), dtype=torch.bool)
        score = torch.zeros((B, Mmax), dtype=torch.float32)
        norm_factor = torch.zeros(B, dtype=torch.float32)

        for b, item in enumerate(pts_list):
            if item is None or Mmax == 0:
                continue
            assert "score" in item, "sfm_points item must include score"
            m = int(item["pts3d"].shape[0])
            if m == 0:
                continue
            p = torch.as_tensor(item["pts3d"], dtype=torch.float32)
            q = torch.as_tensor(item["proj2d"], dtype=torch.float32)
            s = torch.as_tensor(item["score"], dtype=torch.float32)
            assert p.shape == (m, 3)
            assert q.shape == (m, 2)
            assert s.shape == (m,)
            pts3d[b, :m] = p
            proj2d[b, :m] = q
            msk[b, :m] = True
            score[b, :m] = s
            if "norm_factor" in item:
                nf = float(item["norm_factor"])
                norm_factor[b] = nf

        # attach to collated view dict
        collated[v]["sfm_points_pts3d"] = pts3d
        collated[v]["sfm_points_proj2d"] = proj2d
        collated[v]["sfm_points_mask"] = msk
        collated[v]["sfm_points_score"] = score
        collated[v]["sfm_points_norm_factor"] = norm_factor

    # 4) attach scaffold_cache per view (list of dicts) if present
    for v in range(V):
        cache_list = scaffold_cache_per_view[v]
        if any(item is not None for item in cache_list):
            collated[v]["scaffold_cache"] = cache_list

    # collate pair_corres as-is (dict with tuple keys; values can be tensors/arrays/tuples)
    # IMPORTANT: assumes keys are identical across samples (same set of (i,j) pairs).
    if all(x is None for x in batch_pair_corres):
        collated_pair_corres = None
    else:
        assert all(x is not None for x in batch_pair_corres), "pair_corres must be all-None or all-present"
        collated_pair_corres = collate(batch_pair_corres, collate_fn_map=collate_fn_map)

    return collated, collated_pair_corres


def get_data_loader(dataset, batch_size, num_workers=8, shuffle=True, drop_last=True, pin_mem=True):
    import torch
    from croco.utils.misc import get_world_size, get_rank

    # pytorch dataset
    if isinstance(dataset, str):
        dataset = eval(dataset)

    world_size = get_world_size()
    rank = get_rank()

    try:
        sampler = dataset.make_sampler(batch_size, shuffle=shuffle, world_size=world_size,
                                       rank=rank, drop_last=drop_last)
    except (AttributeError, NotImplementedError):
        # not avail for this dataset
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.DistributedSampler(
                dataset, num_replicas=world_size, rank=rank, shuffle=shuffle, drop_last=drop_last
            )
        elif shuffle:
            sampler = torch.utils.data.RandomSampler(dataset)
        else:
            sampler = torch.utils.data.SequentialSampler(dataset)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=drop_last,
        collate_fn=custom_collate,
    )

    return data_loader
