# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

from dust3r.datasets.base.indexed_pairs_dataset import IndexedPairsDataset


class VirtualKitti2(IndexedPairsDataset):
    def __init__(self, *args, ROOT, split=None, metadata_filename="virtualkitti2_pairs.npz", **kwargs):
        if "pair_min_overlap" not in kwargs:
            kwargs["pair_min_overlap"] = 0.24

        super().__init__(
            *args,
            ROOT=ROOT,
            split=split,
            metadata_filename=metadata_filename,
            dataset_name="VirtualKitti2",
            **kwargs,
        )
        self.is_metric_scale = True
