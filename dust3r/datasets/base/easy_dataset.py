# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# A dataset base class that you can easily resize and combine.
# --------------------------------------------------------
import numpy as np

from dust3r.datasets.base.batched_sampler import BatchedRandomSampler


class EasyDataset:
    """ a dataset that you can easily resize and combine.
    Examples:
    ---------
        2 * dataset ==> duplicate each element 2x

        10 @ dataset ==> set the size to 10 (random sampling, duplicates if necessary)

        dataset1 + dataset2 ==> concatenate datasets
    """

    def __add__(self, other):
        return CatDataset([self, other])

    def __rmul__(self, factor):
        return MulDataset(factor, self)

    def __rmatmul__(self, factor):
        return ResizedDataset(factor, self)

    def set_epoch(self, epoch):
        pass  # nothing to do by default

    def make_sampler(self, batch_size, shuffle=True, world_size=1, rank=0, drop_last=True):
        if not (shuffle):
            raise NotImplementedError()  # cannot deal yet
        pool_size = len(self._resolution_num_views_pair)
        return BatchedRandomSampler(self, batch_size, pool_size, world_size=world_size, rank=rank,
                                    drop_last=drop_last)


class MulDataset(EasyDataset):
    """ Artifically augmenting the size of a dataset.
    """
    multiplicator: int

    def __init__(self, multiplicator, dataset):
        assert isinstance(multiplicator, int) and multiplicator > 0
        self.multiplicator = multiplicator
        self.dataset = dataset

    def __len__(self):
        return self.multiplicator * len(self.dataset)

    def __repr__(self):
        return f'{self.multiplicator}*{repr(self.dataset)}'

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, other = idx
            return self.dataset[idx // self.multiplicator, other]
        else:
            return self.dataset[idx // self.multiplicator]

    @property
    def _resolution_num_views_pair(self):
        return self.dataset._resolution_num_views_pair


class ResizedDataset(EasyDataset):
    """ Artifically changing the size of a dataset.
    """
    new_size: int

    def __init__(self, new_size, dataset):
        assert isinstance(new_size, int) and new_size > 0
        self.new_size = new_size
        self.dataset = dataset

    def __len__(self):
        return self.new_size

    def __repr__(self):
        size_str = str(self.new_size)
        for i in range((len(size_str) - 1) // 3):
            sep = -4 * i - 3
            size_str = size_str[:sep] + '_' + size_str[sep:]
        return f'{size_str} @ {repr(self.dataset)}'

    def set_epoch(self, epoch):
        # this random shuffle only depends on the epoch
        rng = np.random.default_rng(seed=epoch + 777)

        # shuffle all indices
        perm = rng.permutation(len(self.dataset))

        # rotary extension until target size is met
        shuffled_idxs = np.concatenate([perm] * (1 + (len(self) - 1) // len(self.dataset)))
        self._idxs_mapping = shuffled_idxs[:self.new_size]

        assert len(self._idxs_mapping) == self.new_size

    def __getitem__(self, idx):
        assert hasattr(self,
                       '_idxs_mapping'), 'You need to call dataset.set_epoch() to use ResizedDataset.__getitem__()'
        if isinstance(idx, tuple):
            idx, other = idx
            return self.dataset[self._idxs_mapping[idx], other]
        else:
            return self.dataset[self._idxs_mapping[idx]]

    @property
    def _resolution_num_views_pair(self):
        return self.dataset._resolution_num_views_pair


class CatDataset(EasyDataset):
    """ Concatenation of several datasets 
    """

    def __init__(self, datasets):
        for dataset in datasets:
            assert isinstance(dataset, EasyDataset)
        self.datasets = datasets
        self._cum_sizes = np.cumsum([len(dataset) for dataset in datasets])
        self._dataset_pair_to_local = []
        self._pair_to_compatible = {}
        self._pair_to_compatible_cum = {}
        self._resolution_num_views_pair_cached = []
        self._build_pair_support()

    def _build_pair_support(self):
        pair_order = []
        pair_seen = set()

        for dataset in self.datasets:
            local_map = {}
            for local_idx, pair in enumerate(dataset._resolution_num_views_pair):
                local_map[pair] = local_idx
                if pair not in pair_seen:
                    pair_seen.add(pair)
                    pair_order.append(pair)
            self._dataset_pair_to_local.append(local_map)

        self._resolution_num_views_pair_cached = pair_order

        for pair in self._resolution_num_views_pair_cached:
            compatible = []
            compatible_lens = []
            for db_idx, dataset in enumerate(self.datasets):
                if pair in self._dataset_pair_to_local[db_idx]:
                    compatible.append(db_idx)
                    compatible_lens.append(len(dataset))
            assert len(compatible) > 0, f"no dataset supports pair {pair}"
            self._pair_to_compatible[pair] = compatible
            self._pair_to_compatible_cum[pair] = np.cumsum(np.asarray(compatible_lens, dtype=np.int64))

    def _remap_for_pair(self, global_idx, pair):
        compatible = self._pair_to_compatible[pair]
        cum = self._pair_to_compatible_cum[pair]
        total = int(cum[-1])
        assert total > 0
        rem = int(global_idx) % total
        local_db_idx = int(np.searchsorted(cum, rem, side='right'))
        db_idx = compatible[local_db_idx]
        start = 0
        if local_db_idx > 0:
            start = int(cum[local_db_idx - 1])
        new_idx = rem - start
        local_pair_idx = self._dataset_pair_to_local[db_idx][pair]
        return db_idx, new_idx, local_pair_idx

    def __len__(self):
        return self._cum_sizes[-1]

    def __repr__(self):
        # remove uselessly long transform
        return ' + '.join(repr(dataset).replace(
            ',transform=Compose( ToTensor() Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))', '') for dataset in
                          self.datasets)

    def set_epoch(self, epoch):
        for dataset in self.datasets:
            dataset.set_epoch(epoch)

    def __getitem__(self, idx):
        other = None
        if isinstance(idx, tuple):
            idx, other = idx

        if not (0 <= idx < len(self)):
            raise IndexError()

        db_idx = np.searchsorted(self._cum_sizes, idx, 'right')
        dataset = self.datasets[db_idx]
        new_idx = idx - (self._cum_sizes[db_idx - 1] if db_idx > 0 else 0)

        if other is not None:
            pair = self._resolution_num_views_pair[other]
            local_map = self._dataset_pair_to_local[db_idx]
            if pair in local_map:
                local_pair_idx = local_map[pair]
            else:
                db_idx, new_idx, local_pair_idx = self._remap_for_pair(idx, pair)
                dataset = self.datasets[db_idx]
            new_idx = (new_idx, local_pair_idx)
        return dataset[new_idx]

    @property
    def _resolution_num_views_pair(self):
        return self._resolution_num_views_pair_cached
