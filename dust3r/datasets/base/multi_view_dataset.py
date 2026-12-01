# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Shared helpers for multi-view datasets
# --------------------------------------------------------
import os
import warnings
from abc import abstractmethod

import numpy as np

from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset


class BaseMultiViewDataset(BaseStereoViewDataset):
    """Base class with helpers for multi-view datasets."""

    def __init__(self, *args, min_valid_pixels=1, **kwargs):
        self.min_valid_pixels = int(min_valid_pixels)
        super().__init__(*args, **kwargs)

    def _count_valid_pixels(self, view):
        depthmap = view.get("depthmap")
        if depthmap is None:
            return 0
        valid_pixels = np.isfinite(depthmap) & (depthmap > 0)
        return int(valid_pixels.sum())

    @abstractmethod
    def _load_view(self, candidate_index, **kwargs):
        pass

    def _select_views_with_neighbors(
        self,
        base_ids,
        neighbors,
        pool_all,
        num_views,
        rng,
        warn_name=None,
        warn_id=None,
        **load_kwargs,
    ):
        warn_ctx = f"{warn_name} {warn_id}".strip()
        warn_ctx = warn_ctx if warn_ctx else "dataset"

        selected = []
        selected_set = set()
        views = []
        invalid = set()
        warned_fallback = False

        seed_neighbors = set()
        for base in base_ids:
            seed_neighbors.update(neighbors.get(base, set()))

        while len(selected) < num_views:
            if not selected:
                base_pool = [b for b in base_ids if b not in invalid]
                pool = list(base_pool)
                if not pool:
                    pool = [v for v in seed_neighbors if v not in invalid]
            else:
                neighbor_pool = set()
                for s in selected:
                    neighbor_pool.update(neighbors.get(s, set()))
                neighbor_pool.difference_update(selected_set)
                pool = [v for v in neighbor_pool if v not in invalid]

            if not pool:
                if not warned_fallback and os.environ.get("RANK", "0") == "0":
                    warnings.warn(f"{warn_ctx}: fallback to full pool")
                    warned_fallback = True
                pool = [v for v in pool_all if v not in selected_set and v not in invalid]

            if not pool:
                remaining_valid = [v for v in pool_all if v not in invalid]
                if not remaining_valid:
                    raise RuntimeError(f"{warn_ctx}: all views invalid")
                raise RuntimeError(
                    f"{warn_ctx}: not enough valid views (need {num_views}, have {len(selected)})"
                )

            pool = list(pool)
            if len(pool) > 1:
                perm = rng.permutation(len(pool))
                pool = [pool[i] for i in perm]

            chosen = None
            for cand_id in pool:
                view = self._load_view(cand_id, **load_kwargs)
                if view is None:
                    invalid.add(cand_id)
                    continue
                if self.min_valid_pixels > 0 and self._count_valid_pixels(view) < self.min_valid_pixels:
                    invalid.add(cand_id)
                    continue
                chosen = (cand_id, view)
                break

            if chosen is None:
                continue

            cand_id, view = chosen
            selected.append(cand_id)
            selected_set.add(cand_id)
            views.append(view)

        return views
