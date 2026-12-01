# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# base class for implementing datasets
# --------------------------------------------------------
import copy
import os

import PIL.Image
import PIL.Image as Image
import matplotlib.pyplot as plt
import numpy as np
import torch

import dust3r.datasets.utils.cropping as cropping
from dust3r.datasets.base.base_stereo_view_dataset import (  # noqa
    BaseStereoViewDataset,
    assert_view_camera_intrinsics_centered,
    crop_bbox_around_principal_point,
    is_good_type,
    normalize_view_camera_intrinsics_to_opencv,
    view_name,
)
from dust3r.datasets.utils.transforms import ImgNorm
from dust3r.utils.geometry import depthmap_to_absolute_camera_coordinates, geotrf, depthmap_to_camera_coordinates
from mast3r.datasets.utils.cropping import (gen_random_crops, in2d_rect, crop_to_homography,
                                            extract_correspondences_from_pts3d_multiview)


class MASt3RBaseStereoViewDataset(BaseStereoViewDataset):
    def __init__(self, *,  # only keyword arguments
                 split=None,
                 resolution=None,  # square_size or (width, height) or list of [(width,height), ...]
                 num_views=None,
                 transform=ImgNorm,
                 aug_crop=False,
                 aug_swap=False,
                 aug_monocular=False,
                 aug_portrait_or_landscape=True,  # automatic choice between landscape/portrait when possible
                 how_to_get_to_landscape="rotate",
                 aug_rot90=False,
                 n_corres=0,
                 nneg=0,
                 n_tentative_crops=4,
                 seed=None):
        super().__init__(
            split=split,
            resolution=resolution,
            num_views=num_views,
            transform=transform,
            aug_crop=aug_crop,
            seed=seed,
        )
        self.is_metric_scale = False  # by default a dataset is not metric scale, subclasses can overwrite this

        self.aug_swap = aug_swap
        self.aug_monocular = aug_monocular
        self.aug_portrait_or_landscape = aug_portrait_or_landscape
        assert how_to_get_to_landscape in ("rotate", "transpose")
        self.how_to_get_to_landscape = how_to_get_to_landscape
        self.aug_rot90 = aug_rot90

        self.n_corres = n_corres
        self.nneg = nneg
        assert (
                self.n_corres == 'all'
                or isinstance(self.n_corres, int)
                or (isinstance(self.n_corres, list) and len(self.n_corres) == len(self._num_views))
        ), f"Error, n_corres should either be 'all', a single integer or a list of length {len(self._num_views)}"
        assert self.nneg == 0 or self.n_corres != 'all'
        self.n_tentative_crops = n_tentative_crops

    def _swap_view_aug(self, views):
        self._rng.shuffle(views)

    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None):
        """ This function:
            - first downsizes the image with LANCZOS inteprolation,
                which is better than bilinear interpolation in
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        # First crop symmetrically around the principal point so the downstream
        # resize/crop path works from a centered camera window.
        crop_bbox = crop_bbox_around_principal_point(image.size, intrinsics)
        image, depthmap, intrinsics = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)

        # transpose the resolution if necessary
        W, H = image.size  # new size
        assert resolution[0] >= resolution[1]
        if H > 1.1 * W:
            # image is portrait mode
            resolution = resolution[::-1]
        elif 0.9 < H / W < 1.1 and resolution[0] != resolution[1]:
            # image is square, so we chose (portrait, landscape) randomly
            if rng.integers(2) and self.aug_portrait_or_landscape:
                resolution = resolution[::-1]

        # high-quality Lanczos down-scaling
        target_resolution = np.array(resolution)
        image, depthmap, intrinsics = cropping.rescale_image_depthmap(image, depthmap, intrinsics, target_resolution)

        # actual cropping (if necessary) with bilinear interpolation
        offset_factor = 0.5
        intrinsics2 = cropping.camera_matrix_of_crop(intrinsics, image.size, resolution, offset_factor=offset_factor)
        crop_bbox = cropping.bbox_from_intrinsics_in_out(intrinsics, intrinsics2, resolution)
        image, depthmap, intrinsics2 = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)

        return image, depthmap, intrinsics2

    def generate_crops_from_pair(self, views, resolution, aug_crop_arg, n_crops=4, rng=np.random, n_iters=100):
        if aug_crop_arg is False:
            # compatibility
            for i in range(len(views)):
                view = views[i]
                view['img'], view['depthmap'], view['camera_intrinsics'] = self._crop_resize_if_necessary(
                    view['img'], view['depthmap'], view['camera_intrinsics'], resolution, rng=rng,
                )
                view['pts3d'], view['valid_mask'] = depthmap_to_absolute_camera_coordinates(
                    view['depthmap'], view['camera_intrinsics'], view['camera_pose'],
                )
            return

        V = len(views)
        assert V >= 2
        assert n_crops >= 1
        assert n_iters >= 1

        # extract correspondences (all unordered pairs i<j)
        # dict[(i,j)] -> (pos_i, pos_j) where pos_* are (N,2) in xy pixel coords (unless ret_xy=False)
        pair_corres = extract_correspondences_from_pts3d_multiview(
            views, target_n_corres=None, rng=rng, ret_xy=True
        )

        # generate 4 random crops in each view
        view_crops = []
        crops_resolution = []
        for i in range(V):
            if aug_crop_arg == 'auto':
                S = min(views[i]['img'].size)
                R = min(resolution)
                aug_crop = S * (S - R) // R
                aug_crop = max(.1 * S, aug_crop)  # for cropping: augment scale of at least 10%, and more if possible
            else:
                aug_crop = aug_crop_arg

            # tranpose the target resolution if necessary
            assert resolution[0] >= resolution[1]
            W, H = imsize = views[i]['img'].size
            crop_resolution = resolution
            if H > 1.1 * W:
                # image is portrait mode
                crop_resolution = resolution[::-1]
            elif 0.9 < H / W < 1.1 and resolution[0] != resolution[1]:
                # image is square, so we chose (portrait, landscape) randomly
                if rng.integers(2):
                    crop_resolution = resolution[::-1]

            crops = gen_random_crops(imsize, n_crops, crop_resolution, aug_crop=aug_crop, rng=rng)
            view_crops.append(crops)
            crops_resolution.append(crop_resolution)

        # precompute per-pair crop->crop "intersection" scores: how many pairwise correspondences survive both crops
        pair_intersections = {}  # (i,j) -> (n_crops, n_crops) float32
        for (i, j), (pos_i, pos_j) in pair_corres.items():
            # in2d_rect expects points (N,2) and crops (n_crops,4) (or equivalent) -> mask (N,n_crops)
            mi = in2d_rect(pos_i, view_crops[i])
            mj = in2d_rect(pos_j, view_crops[j])
            # count how many corres are inside both crops for each crop-pair
            inter = (np.float32(mi).T @ np.float32(mj))  # (n_crops, n_crops)
            pair_intersections[(i, j)] = inter

        # greedy coordinate-ascent over crop indices c[i] to maximize sum_{i<j} inter_ij[c[i], c[j]]
        c = np.zeros((V,), dtype=np.int64)

        # optional: seed from the best pair that exists (more robust than hardcoding (0,1))
        if len(pair_intersections) > 0:
            best_pair = None
            best_val = -1.0
            best_ij = (0, 1)
            for (i, j), inter in pair_intersections.items():
                m = float(inter.max())
                if m > best_val:
                    best_val = m
                    best_pair = inter
                    best_ij = (i, j)
            if best_pair is not None:
                bi, bj = best_ij
                best = np.unravel_index(int(best_pair.argmax()), best_pair.shape)
                c[bi], c[bj] = int(best[0]), int(best[1])

        c_prev = np.full_like(c, -1)
        for _ in range(n_iters):
            if np.all(c == c_prev):
                break
            c_prev[:] = c

            for i in range(V):
                best_ci = int(c[i])
                best_score = -1.0

                for ci in range(n_crops):
                    score = 0.0
                    for j in range(V):
                        if j == i:
                            continue
                        a, b = (i, j) if i < j else (j, i)
                        inter = pair_intersections.get((a, b), None)
                        if inter is None:
                            continue
                        if i < j:
                            score += float(inter[ci, c[j]])
                        else:
                            score += float(inter[c[j], ci])

                    if score > best_score:
                        best_score = score
                        best_ci = int(ci)

                c[i] = best_ci

        crops = [view_crops[i][int(c[i])] for i in range(V)]

        originals = []
        for view in views:
            orig = {
                "img": view["img"].copy(),
                "depthmap": np.array(view["depthmap"], copy=True),
                "camera_intrinsics": np.array(view["camera_intrinsics"], copy=True),
                "camera_pose": np.array(view["camera_pose"], copy=True),
            }
            if "track_labels" in view:
                orig["track_labels"] = np.array(view["track_labels"], copy=True)
            originals.append(orig)

        # crop with the homography
        for i in range(V):
            view = views[i]
            imsize, K_new, R, H = crop_to_homography(view['camera_intrinsics'], crops[i], crops_resolution[i])
            # imsize, K_new, H = upscale_homography(imsize, resolution, K_new, H)

            # update camera params
            K_old = view['camera_intrinsics']
            view['camera_intrinsics'] = K_new
            view['camera_pose'] = view['camera_pose'].copy()
            view['camera_pose'][:3, :3] = view['camera_pose'][:3, :3] @ R

            # apply homography to image and depthmap
            homo8 = (H / H[2, 2]).ravel().tolist()[:8]
            view['img'] = view['img'].transform(imsize, Image.Transform.PERSPECTIVE,
                                                homo8,
                                                resample=Image.Resampling.BICUBIC)

            depthmap2 = depthmap_to_camera_coordinates(view['depthmap'], K_old)[0] @ R[:, 2]
            view['depthmap'] = np.array(Image.fromarray(depthmap2).transform(
                imsize, Image.Transform.PERSPECTIVE, homo8))

            if 'track_labels' in view:
                # convert from uint64 --> uint32, because PIL.Image cannot handle uint64
                mapping, track_labels = np.unique(view['track_labels'], return_inverse=True)
                track_labels = track_labels.astype(np.uint32).reshape(view['track_labels'].shape)

                # homography transformation
                res = np.array(Image.fromarray(track_labels).transform(imsize, Image.Transform.PERSPECTIVE, homo8))
                view['track_labels'] = mapping[res]  # mapping back to uint64

            # recompute 3d points from scratch
            view['pts3d'], view['valid_mask'] = depthmap_to_absolute_camera_coordinates(view['depthmap'],
                                                                                        view['camera_intrinsics'],
                                                                                        view['camera_pose'])

        if any(not np.any(view['valid_mask']) for view in views):
            idx_info = views[0].get("idx", None)
            print(f"WARNING:::crop produced empty valid_mask for idx {idx_info}; falling back to no-crop.", flush=True)
            if os.environ.get("DEBUG_CROP_FALLBACK", "0") == "1":
                dpi = 200
                figsize = (V * originals[i]["img"].size[0], 4 * originals[i]["img"].size[1])
                fig, axes = plt.subplots(4, V, figsize=(figsize[0] / dpi, figsize[1] / dpi), squeeze=False, dpi=dpi)
                for i in range(V):
                    axes[0, i].imshow(np.asarray(originals[i]["img"]))
                    axes[0, i].axis("off")
                    axes[1, i].imshow(np.asarray((originals[i]["depthmap"] > 0) * 1.0))
                    axes[1, i].axis("off")
                    axes[2, i].imshow(np.asarray(views[i]["img"]))
                    axes[2, i].axis("off")
                    axes[3, i].imshow(np.asarray((views[i]["depthmap"] > 0) * 1.0))
                    axes[3, i].axis("off")
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
                plt.show()
            for view, orig in zip(views, originals):
                view["img"] = orig["img"]
                view["depthmap"] = orig["depthmap"]
                view["camera_intrinsics"] = orig["camera_intrinsics"]
                view["camera_pose"] = orig["camera_pose"]
                if "track_labels" in orig:
                    view["track_labels"] = orig["track_labels"]
                elif "track_labels" in view:
                    del view["track_labels"]
                view['img'], view['depthmap'], view['camera_intrinsics'] = self._crop_resize_if_necessary(
                    view['img'], view['depthmap'], view['camera_intrinsics'], resolution, rng=rng,
                )
                view['pts3d'], view['valid_mask'] = depthmap_to_absolute_camera_coordinates(
                    view['depthmap'], view['camera_intrinsics'], view['camera_pose'],
                )
            if any(not np.any(view['valid_mask']) for view in views):
                raise RuntimeError(f"Empty valid_mask even without cropping for idx {idx_info}")

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            # the idx is specifying the aspect-ratio
            idx, ar_idx = idx
        else:
            assert len(self._resolution_num_views_pair) == 1
            ar_idx = 0

        # set-up the rng
        if self.seed:  # reseed for each __getitem__
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, '_rng'):
            seed = torch.initial_seed()  # this is different for each dataloader process
            self._rng = np.random.default_rng(seed=seed)

        # over-loaded code
        resolution, num_views = self._resolution_num_views_pair[ar_idx]  # DO NOT CHANGE (BatchedRandomSampler)
        views = self._get_views(idx, resolution, num_views, self._rng)
        assert len(views) == num_views

        for v, view in enumerate(views):
            assert 'pts3d' not in view, f"pts3d should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
            view['idx'] = (idx, ar_idx, v)
            view['is_metric_scale'] = self.is_metric_scale

            assert 'camera_intrinsics' in view
            if 'camera_pose' not in view:
                view['camera_pose'] = np.full((4, 4), np.nan, dtype=np.float32)
            else:
                assert np.isfinite(view['camera_pose']).all(), f'NaN in camera pose for view {view_name(view)}'
            assert 'pts3d' not in view
            assert 'valid_mask' not in view
            assert np.isfinite(view['depthmap']).all(), f'NaN in depthmap for view {view_name(view)}'

            pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)

            view['pts3d'] = pts3d
            view['valid_mask'] = valid_mask & np.isfinite(pts3d).all(axis=-1)

        if self.aug_swap:
            self._swap_view_aug(views)

        self.generate_crops_from_pair(
            views,
            resolution=resolution,
            aug_crop_arg=self.aug_crop,
            n_crops=self.n_tentative_crops,
            rng=self._rng,
        )

        for v, view in enumerate(views):
            # encode the image
            width, height = view['img'].size
            view['true_shape'] = np.int32((height, width))
            view['img'] = self.transform(view['img'])
            # Pixels for which depth is fundamentally undefined
            view['sky_mask'] = (view['depthmap'] < 0)

        if self.aug_monocular:
            if self._rng.random() < self.aug_monocular:
                # replicate a random view across all views; correspondences will be computed later
                src = int(self._rng.integers(len(views)))
                views = [copy.deepcopy(views[src]) for _ in range(len(views))]

        # automatic extraction of correspondences from pts3d + pose
        pair_corres = None
        if self.n_corres not in (0, None):
            assert self.n_corres != 'all', "pairwise correspondences collation currently expects fixed n_corres (int)"
            pair_corres = extract_correspondences_from_pts3d_multiview(
                views,
                target_n_corres=int(self.n_corres),
                rng=self._rng,
                ret_xy=True,
                nneg=self.nneg,
            )

        if self.aug_rot90 is False:
            pass
        elif self.aug_rot90 == 'same':
            rotate_90(views, pair_corres, k=self._rng.choice(4))
        elif self.aug_rot90 == 'diff':
            ks = [int(self._rng.choice(4)) for _ in range(len(views))]
            rotate_90(views, pair_corres, k=ks)
        else:
            raise ValueError(f'Bad value for {self.aug_rot90=}')

        # check data-types metric_scale
        for v, view in enumerate(views):
            # check all datatypes
            for key, val in view.items():
                res, err_msg = is_good_type(key, val)
                assert res, f"{err_msg} with {key}={val} for view {view_name(view)}"
            K = view['camera_intrinsics']

            # check shapes
            assert view['depthmap'].shape == view['img'].shape[1:]
            assert view['depthmap'].shape == view['pts3d'].shape[:2]
            assert view['depthmap'].shape == view['valid_mask'].shape

        if self.how_to_get_to_landscape == "rotate":
            rotate_to_landscape(views, pair_corres)
        elif self.how_to_get_to_landscape == "transpose":
            transpose_to_landscape(views, pair_corres)
        else:
            raise AssertionError(f"unsupported landscape mode: {self.how_to_get_to_landscape!r}")

        # this allows to check whether the RNG is is the same state each time
        for view in views:
            normalize_view_camera_intrinsics_to_opencv(view, name=view_name(view))
            assert_view_camera_intrinsics_centered(view, name=view_name(view))
            view['rng'] = int.from_bytes(self._rng.bytes(4), 'big')

        return views, pair_corres


def rotate_to_landscape(views, pair_corres):
    ks = []
    for view in views:
        height, width = view['true_shape']
        if width < height:
            ks.append(1)
        else:
            ks.append(0)

    if any(k != 0 for k in ks):
        rotate_90(views, pair_corres, k=ks)

    for view in views:
        height, width = view['true_shape']
        if width < height:
            raise AssertionError(
                f'portrait view stayed portrait after canonical rotation: {(height, width)}'
            )


def transpose_to_landscape(views, pair_corres, revert=False):
    for v, view in enumerate(views):
        height, width = view['true_shape']
        if width < height:
            if revert:
                height, width = width, height

            # rectify portrait to landscape
            assert view['img'].shape == (3, height, width)
            view['img'] = view['img'].swapaxes(1, 2)

            assert view['valid_mask'].shape == (height, width)
            view['valid_mask'] = view['valid_mask'].swapaxes(0, 1)

            assert view['sky_mask'].shape == (height, width)
            view['sky_mask'] = view['sky_mask'].swapaxes(0, 1)

            assert view['depthmap'].shape == (height, width)
            view['depthmap'] = view['depthmap'].swapaxes(0, 1)

            assert view['pts3d'].shape == (height, width, 3)
            view['pts3d'] = view['pts3d'].swapaxes(0, 1)

            # transpose x and y pixels
            view['camera_intrinsics'] = view['camera_intrinsics'][[1, 0, 2]]

            # transpose correspondences x and y
            if pair_corres is not None:
                for (i, j), corres in pair_corres.items():
                    if v not in (i, j):
                        continue
                    pair_idx = 0 if i == v else 1
                    corres[pair_idx][:, [0, 1]] = corres[pair_idx][:, [1, 0]]


def rotate_90(views, pair_corres, k=1):
    from scipy.spatial.transform import Rotation
    # print('rotation =', k)

    if isinstance(k, (list, tuple, np.ndarray)):
        ks = [int(x) for x in k]
        assert len(ks) == len(views)
    else:
        ks = [int(k)] * len(views)

    for v, view in enumerate(views):
        k_i = ks[v] % 4
        K_in = view['camera_intrinsics']
        offdiag01 = float(K_in[0, 1])
        offdiag10 = float(K_in[1, 0])
        if abs(offdiag01) > 1e-6 or abs(offdiag10) > 1e-6:
            raise AssertionError(
                "rotate_90 only supports diagonal intrinsics before rotation, "
                f"got K[0,1]={offdiag01} K[1,0]={offdiag10}"
            )

        RT = np.eye(4, dtype=np.float32)
        RT[:3, :3] = Rotation.from_euler('z', 90 * k_i, degrees=True).as_matrix()
        view['img'] = torch.rot90(view['img'], k=k_i, dims=(-2, -1))  # WARNING!! dims=(-1,-2) != dims=(-2,-1)
        view['depthmap'] = np.rot90(view['depthmap'], k=k_i).copy()
        view['camera_pose'] = view['camera_pose'] @ RT

        RT2 = np.eye(3, dtype=np.float32)
        RT2[:2, :2] = RT[:2, :2] * ((1, -1), (-1, 1))
        H, W = view['depthmap'].shape
        if k_i % 4 == 0:
            pass
        elif k_i % 4 == 1:
            # top-left (0,0) pixel becomes (0,H-1)
            RT2[:2, 2] = (0, H - 1)
        elif k_i % 4 == 2:
            # top-left (0,0) pixel becomes (W-1,H-1)
            RT2[:2, 2] = (W - 1, H - 1)
        elif k_i % 4 == 3:
            # top-left (0,0) pixel becomes (W-1,0)
            RT2[:2, 2] = (W - 1, 0)
        else:
            raise ValueError(f'Bad value for {k_i=}')

        view['camera_intrinsics'][:2, 2] = geotrf(RT2, view['camera_intrinsics'][:2, 2])
        if k_i % 2 == 1:
            K = view['camera_intrinsics']
            np.fill_diagonal(K, K.diagonal()[[1, 0, 2]])

        view['pts3d'] = np.rot90(view['pts3d'], k=k_i, axes=(0, 1)).copy()
        view['valid_mask'] = np.rot90(view['valid_mask'], k=k_i).copy()
        view['sky_mask'] = np.rot90(view['sky_mask'], k=k_i).copy()
        view['true_shape'] = np.int32((H, W))

        if pair_corres is not None:
            for (i, j), corres in pair_corres.items():
                if v not in (i, j):
                    continue
                pair_idx = 0 if i == v else 1
                pos = corres[pair_idx]
                pos[:, [0, 1]] = geotrf(RT2, pos[:, [0, 1]]).round().astype(pos.dtype)
