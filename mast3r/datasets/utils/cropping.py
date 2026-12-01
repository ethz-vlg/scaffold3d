# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# cropping/match extraction
# --------------------------------------------------------
import os
import time

import numpy as np

from dust3r.utils.camera_intrinsics import centered_principal_point
from dust3r.utils.device import to_numpy
from dust3r.utils.geometry import inv, geotrf
import itertools

_RR_EXTRACT_DEBUG_ENABLED = None
_RR_EXTRACT_DEBUG_READY = False
_RR_EXTRACT_DEBUG_COUNT = 0


def _env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    value = str(value).strip().lower()
    if value in ("1", "true", "yes", "on", "y"):
        return True
    if value in ("0", "false", "no", "off", "n", ""):
        return False
    raise ValueError(f"invalid boolean env {name}={value!r}")


def _ensure_extract_corres_rr_debug_ready():
    global _RR_EXTRACT_DEBUG_READY
    if bool(_RR_EXTRACT_DEBUG_READY):
        return

    import rerun as rr

    rr.init(
        "extract_correspondences_debug",
        recording_id="extract_correspondences_debug_v1",
        spawn=False,
    )
    rr.connect_tcp()
    rr.log("world", rr.ViewCoordinates.RDF, static=True)
    _RR_EXTRACT_DEBUG_READY = True


def _subsample_indices_spread(num_items, max_items):
    n = int(num_items)
    m = int(max_items)
    assert n >= 0, f"num_items must be >=0, got {n}"
    assert m >= 1, f"max_items must be >=1, got {m}"
    if n <= m:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, m, dtype=np.int64)


def _view_img_to_rgb_u8(view):
    img = view.get("img")
    if img is None:
        return None

    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None

    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
        if vmin >= -1.5 and vmax <= 1.5:
            arr = (arr * 0.5 + 0.5) * 255.0
        elif vmin >= 0.0 and vmax <= 1.0:
            arr = arr * 255.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return arr


def _maybe_log_extract_corres_debug(view1, view2, pos1_flat, pos2_flat, valid_flat, debug_pair=None):
    global _RR_EXTRACT_DEBUG_ENABLED
    global _RR_EXTRACT_DEBUG_COUNT

    if _RR_EXTRACT_DEBUG_ENABLED is None:
        _RR_EXTRACT_DEBUG_ENABLED = _env_flag("EXTRACT_CORRES_RERUN_DEBUG", default=False)
    if not bool(_RR_EXTRACT_DEBUG_ENABLED):
        return

    log_full_recip = _env_flag("EXTRACT_CORRES_RERUN_LOG_FULL_RECIP", default=False)
    if valid_flat is None and not bool(log_full_recip):
        return

    max_logs = int(os.environ.get("EXTRACT_CORRES_RERUN_MAX_LOGS", "0"))
    assert max_logs >= 0, f"EXTRACT_CORRES_RERUN_MAX_LOGS must be >=0, got {max_logs}"
    if int(max_logs) > 0 and int(_RR_EXTRACT_DEBUG_COUNT) >= int(max_logs):
        return

    _ensure_extract_corres_rr_debug_ready()
    import rerun as rr

    max_points = int(os.environ.get("EXTRACT_CORRES_RERUN_MAX_POINTS", "30000"))
    max_lines = int(os.environ.get("EXTRACT_CORRES_RERUN_MAX_LINES", "4096"))
    assert max_points >= 1, f"EXTRACT_CORRES_RERUN_MAX_POINTS must be >=1, got {max_points}"
    assert max_lines >= 1, f"EXTRACT_CORRES_RERUN_MAX_LINES must be >=1, got {max_lines}"

    pts1 = np.asarray(view1["pts3d"], dtype=np.float32).reshape(-1, 3)
    pts2 = np.asarray(view2["pts3d"], dtype=np.float32).reshape(-1, 3)
    valid_mask1 = np.asarray(view1["valid_mask"]).reshape(-1).astype(bool)
    valid_mask2 = np.asarray(view2["valid_mask"]).reshape(-1).astype(bool)
    finite1 = np.isfinite(pts1).all(axis=1)
    finite2 = np.isfinite(pts2).all(axis=1)
    keep_pc1 = valid_mask1 & finite1
    keep_pc2 = valid_mask2 & finite2

    idx_pc1 = np.flatnonzero(keep_pc1)
    idx_pc2 = np.flatnonzero(keep_pc2)
    if idx_pc1.size > int(max_points):
        idx_pc1 = idx_pc1[_subsample_indices_spread(idx_pc1.size, int(max_points))]
    if idx_pc2.size > int(max_points):
        idx_pc2 = idx_pc2[_subsample_indices_spread(idx_pc2.size, int(max_points))]

    pc1 = pts1[idx_pc1].astype(np.float32)
    pc2 = pts2[idx_pc2].astype(np.float32)
    col1 = np.zeros((pc1.shape[0], 3), dtype=np.uint8)
    col2 = np.zeros((pc2.shape[0], 3), dtype=np.uint8)

    rgb1 = _view_img_to_rgb_u8(view1)
    rgb2 = _view_img_to_rgb_u8(view2)
    if rgb1 is not None and rgb1.shape[:2] == view1["pts3d"].shape[:2]:
        col1 = rgb1.reshape(-1, 3)[idx_pc1].astype(np.uint8)
    else:
        col1[:, :] = np.array([0, 180, 255], dtype=np.uint8)
    if rgb2 is not None and rgb2.shape[:2] == view2["pts3d"].shape[:2]:
        col2 = rgb2.reshape(-1, 3)[idx_pc2].astype(np.uint8)
    else:
        col2[:, :] = np.array([255, 180, 0], dtype=np.uint8)

    pos1_flat = np.asarray(pos1_flat).astype(np.int64).reshape(-1)
    pos2_flat = np.asarray(pos2_flat).astype(np.int64).reshape(-1)
    assert pos1_flat.shape == pos2_flat.shape, (
        f"shape mismatch pos1/pos2: {pos1_flat.shape} vs {pos2_flat.shape}"
    )
    n_pairs = int(pos1_flat.shape[0])

    pair_valid = (
        (pos1_flat >= 0)
        & (pos1_flat < pts1.shape[0])
        & (pos2_flat >= 0)
        & (pos2_flat < pts2.shape[0])
    )
    if valid_flat is None:
        sel_good = pair_valid
        sel_bad = np.zeros((n_pairs,), dtype=bool)
    else:
        valid_flat = np.asarray(valid_flat).astype(bool).reshape(-1)
        assert valid_flat.shape[0] == n_pairs, (
            f"valid size mismatch: {valid_flat.shape[0]} vs {n_pairs}"
        )
        sel_good = pair_valid & valid_flat
        sel_bad = pair_valid & (~valid_flat)

    lines_good = np.zeros((0, 2, 3), dtype=np.float32)
    lines_bad = np.zeros((0, 2, 3), dtype=np.float32)
    if bool(sel_good.any()):
        w1 = pts1[pos1_flat[sel_good]]
        w2 = pts2[pos2_flat[sel_good]]
        finite = np.isfinite(w1).all(axis=1) & np.isfinite(w2).all(axis=1)
        if bool(finite.any()):
            lines_good = np.stack([w1[finite], w2[finite]], axis=1).astype(np.float32)
    if bool(sel_bad.any()):
        w1 = pts1[pos1_flat[sel_bad]]
        w2 = pts2[pos2_flat[sel_bad]]
        finite = np.isfinite(w1).all(axis=1) & np.isfinite(w2).all(axis=1)
        if bool(finite.any()):
            lines_bad = np.stack([w1[finite], w2[finite]], axis=1).astype(np.float32)

    if lines_good.shape[0] > int(max_lines):
        keep = _subsample_indices_spread(lines_good.shape[0], int(max_lines))
        lines_good = lines_good[keep]
    if lines_bad.shape[0] > int(max_lines):
        keep = _subsample_indices_spread(lines_bad.shape[0], int(max_lines))
        lines_bad = lines_bad[keep]

    colors_good = np.zeros((lines_good.shape[0], 3), dtype=np.uint8)
    colors_bad = np.zeros((lines_bad.shape[0], 3), dtype=np.uint8)
    if lines_good.shape[0] > 0:
        colors_good[:, :] = np.array([0, 255, 0], dtype=np.uint8)
    if lines_bad.shape[0] > 0:
        colors_bad[:, :] = np.array([255, 0, 0], dtype=np.uint8)

    rr.set_time_seconds("time", float(time.time()))
    rr.set_time_sequence("pair_step", int(_RR_EXTRACT_DEBUG_COUNT))
    rr.log("debug/meta/pair_index", rr.TextDocument(str(int(_RR_EXTRACT_DEBUG_COUNT))))
    if debug_pair is not None:
        rr.log("debug/meta/pair_ij", rr.TextDocument(str(tuple(int(x) for x in debug_pair))))
    rr.log(
        "debug/meta/stage",
        rr.TextDocument("sampled_with_valid_flag" if valid_flat is not None else "full_reciprocal"),
    )
    rr.log("points/view0", rr.Points3D(positions=pc1, colors=col1))
    rr.log("points/view1", rr.Points3D(positions=pc2, colors=col2))
    rr.log("lines/good", rr.LineStrips3D(lines_good, colors=colors_good))
    rr.log("lines/bad", rr.LineStrips3D(lines_bad, colors=colors_bad))

    _RR_EXTRACT_DEBUG_COUNT += 1


def _reciprocal_mask(forward, backward):
    forward = np.asarray(forward, dtype=np.int64).reshape(-1)
    backward = np.asarray(backward, dtype=np.int64).reshape(-1)
    idx = np.arange(forward.shape[0], dtype=np.int64)
    valid = (forward >= 0) & (forward < backward.shape[0])
    back = np.full((forward.shape[0],), -1, dtype=np.int64)
    if bool(valid.any()):
        back[valid] = backward[forward[valid]]
    return valid & (back == idx)


def reciprocal_1d(corres_1_to_2, corres_2_to_1, ret_recip=False):
    is_reciprocal1 = _reciprocal_mask(corres_1_to_2, corres_2_to_1)
    pos1 = is_reciprocal1.nonzero()[0]
    pos2 = corres_1_to_2[pos1]
    if ret_recip:
        return is_reciprocal1, pos1, pos2
    return pos1, pos2


def _keep_reciprocal_with_valid_depth(is_recip, forward, valid_src, valid_tgt):
    is_recip = np.asarray(is_recip, dtype=bool).reshape(-1)
    forward = np.asarray(forward, dtype=np.int64).reshape(-1)
    valid_src = np.asarray(valid_src, dtype=bool).reshape(-1)
    valid_tgt = np.asarray(valid_tgt, dtype=bool).reshape(-1)
    assert is_recip.shape == forward.shape, "reciprocal/forward shape mismatch"
    assert is_recip.shape == valid_src.shape, "reciprocal/src-valid shape mismatch"

    keep = is_recip & valid_src
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return keep

    mapped = forward[idx]
    in_bounds = (mapped >= 0) & (mapped < valid_tgt.shape[0])
    keep[idx[~in_bounds]] = False
    if bool(in_bounds.any()):
        idx_ok = idx[in_bounds]
        keep[idx_ok] &= valid_tgt[mapped[in_bounds]]
    return keep


def extract_correspondences_from_pts3d(
    view1, view2, target_n_corres, rng=np.random, ret_xy=True, nneg=0, debug_pair=None
):
    view1, view2 = to_numpy((view1, view2))
    # project pixels from image1 --> 3d points --> image2 pixels
    shape1, corres1_to_2 = reproject_view(view1['pts3d'], view2)
    shape2, corres2_to_1 = reproject_view(view2['pts3d'], view1)

    # compute reciprocal correspondences:
    # pos1 == valid pixels (correspondences) in image1
    is_reciprocal1 = _reciprocal_mask(corres1_to_2, corres2_to_1)
    is_reciprocal2 = _reciprocal_mask(corres2_to_1, corres1_to_2)

    valid_mask1 = np.asarray(view1["depthmap"], dtype=np.float32).reshape(-1) > 0.0
    valid_mask2 = np.asarray(view2["depthmap"], dtype=np.float32).reshape(-1) > 0.0
    assert valid_mask1.shape[0] == shape1[0] * shape1[1], "view1 depthmap size mismatch"
    assert valid_mask2.shape[0] == shape2[0] * shape2[1], "view2 depthmap size mismatch"

    is_reciprocal1 = _keep_reciprocal_with_valid_depth(
        is_reciprocal1, corres1_to_2, valid_mask1, valid_mask2
    )
    is_reciprocal2 = _keep_reciprocal_with_valid_depth(
        is_reciprocal2, corres2_to_1, valid_mask2, valid_mask1
    )
    pos1 = is_reciprocal1.nonzero()[0]
    pos2 = corres1_to_2[pos1]

    if target_n_corres is None:
        _maybe_log_extract_corres_debug(view1, view2, pos1, pos2, valid_flat=None, debug_pair=debug_pair)
        if ret_xy:
            pos1 = unravel_xy(pos1, shape1)
            pos2 = unravel_xy(pos2, shape2)
        return pos1, pos2

    available_negatives = min((~is_reciprocal1).sum(), (~is_reciprocal2).sum())
    target_n_positives = int(target_n_corres * (1 - nneg))
    n_positives = min(len(pos1), target_n_positives)
    n_negatives = min(target_n_corres - n_positives, available_negatives)

    if n_negatives + n_positives != target_n_corres:
        # should be really rare => when there are not enough negatives
        # in that case, break nneg and add a few more positives ?
        n_positives = target_n_corres - n_negatives
        assert n_positives <= len(pos1)

    assert n_positives <= len(pos1)
    assert n_positives <= len(pos2)
    assert n_negatives <= (~is_reciprocal1).sum()
    assert n_negatives <= (~is_reciprocal2).sum()
    assert n_positives + n_negatives == target_n_corres

    valid = np.ones(n_positives, dtype=bool)
    if n_positives < len(pos1):
        # random sub-sampling of valid correspondences
        perm = rng.permutation(len(pos1))[:n_positives]
        pos1 = pos1[perm]
        pos2 = pos2[perm]

    if n_negatives > 0:
        # add false correspondences if not enough
        def norm(p): return p / p.sum()

        pos1 = np.r_[pos1, rng.choice(shape1[0] * shape1[1], size=n_negatives, replace=False, p=norm(~is_reciprocal1))]
        pos2 = np.r_[pos2, rng.choice(shape2[0] * shape2[1], size=n_negatives, replace=False, p=norm(~is_reciprocal2))]
        valid = np.r_[valid, np.zeros(n_negatives, dtype=bool)]

    _maybe_log_extract_corres_debug(view1, view2, pos1, pos2, valid_flat=valid, debug_pair=debug_pair)

    # convert (x+W*y) back to 2d (x,y) coordinates
    if ret_xy:
        pos1 = unravel_xy(pos1, shape1)
        pos2 = unravel_xy(pos2, shape2)
    return pos1, pos2, valid

def extract_correspondences_from_pts3d_multiview(views, **kwargs):
    """
    Compute reciprocal correspondences for all unordered pairs (i,j), i<j.

    Returns:
        dict[(i,j)] = (pos_i, pos_j)                 if target_n_corres is None
        dict[(i,j)] = (pos_i, pos_j, valid_ij)       otherwise

    Notes:
        - No (j,i) entries are produced.
        - Uses the existing extract_correspondences_from_pts3d(view_i, view_j, ...).
        - Complexity is O(V^2) calls.
    """
    assert isinstance(views, (list, tuple)) and len(views) >= 2
    V = len(views)
    out = {}
    for i, j in itertools.combinations(range(V), 2):
        kwargs_ij = dict(kwargs)
        kwargs_ij["debug_pair"] = (int(i), int(j))
        res = extract_correspondences_from_pts3d(views[i], views[j], **kwargs_ij)
        out[(i, j)] = res
    return out

def reproject_view(pts3d, view2):
    shape = view2['pts3d'].shape[:2]
    return reproject(pts3d, view2['camera_intrinsics'], inv(view2['camera_pose']), shape)


def reproject(pts3d, K, world2cam, shape):
    H, W, THREE = pts3d.shape
    assert THREE == 3

    # world -> target camera coordinates
    pts_cam = geotrf(world2cam[:3], pts3d, norm=False, ncol=3)
    assert pts_cam.shape == (H, W, 3), f"unexpected camera-space shape: {pts_cam.shape}"

    # target camera -> target pixels
    with np.errstate(divide='ignore', invalid='ignore'):
        pos = geotrf(K, pts_cam, norm=1, ncol=2)

    flat = ravel_xy(pos, shape)

    # hard reject points behind the target camera
    z = np.asarray(pts_cam[..., 2], dtype=np.float32).reshape(-1)
    assert z.shape[0] == flat.shape[0], f"z/flat size mismatch: {z.shape[0]} vs {flat.shape[0]}"
    flat[z <= 1e-6] = -1

    # quantized pixel positions, invalid or behind-camera as -1
    return (H, W), flat


def ravel_xy(pos, shape):
    H, W = shape
    xy = np.asarray(pos, dtype=np.float32).reshape(-1, 2)
    n = xy.shape[0]
    out = np.full((n,), -1, dtype=np.int64)

    finite = np.isfinite(xy).all(axis=1)
    if not bool(finite.any()):
        return out

    with np.errstate(invalid='ignore'):
        qxy = np.rint(xy[finite]).astype(np.int64)
    qx = qxy[:, 0]
    qy = qxy[:, 1]
    in_bounds = (qx >= 0) & (qx < int(W)) & (qy >= 0) & (qy < int(H))
    if bool(in_bounds.any()):
        flat = qx[in_bounds] + np.int64(W) * qy[in_bounds]
        out_idx = np.flatnonzero(finite)[in_bounds]
        out[out_idx] = flat
    return out


def unravel_xy(pos, shape):
    # convert (x+W*y) back to 2d (x,y) coordinates
    pos = np.asarray(pos, dtype=np.int64).reshape(-1)
    assert np.all(pos >= 0), "unravel_xy received invalid flat indices (<0)"
    return np.unravel_index(pos, shape)[0].base[:, ::-1].copy()


def _rotation_origin_to_pt(target):
    """ Align the origin (0,0,1) with the target point (x,y,1) in projective space.
    Method: rotate z to put target on (x'+,0,1), then rotate on Y to get (0,0,1) and un-rotate z.
    """
    from scipy.spatial.transform import Rotation
    x, y = target
    rot_z = np.arctan2(y, x)
    rot_y = np.arctan(np.linalg.norm(target))
    R = Rotation.from_euler('ZYZ', [rot_z, rot_y, -rot_z]).as_matrix()
    return R


def _dotmv(Trf, pts, ncol=None, norm=False):
    assert Trf.ndim >= 2
    ncol = ncol or pts.shape[-1]

    # adapt shape if necessary
    output_reshape = pts.shape[:-1]
    if Trf.ndim >= 3:
        n = Trf.ndim - 2
        assert Trf.shape[:n] == pts.shape[:n], 'batch size does not match'
        Trf = Trf.reshape(-1, Trf.shape[-2], Trf.shape[-1])

        if pts.ndim > Trf.ndim:
            # Trf == (B,d,d) & pts == (B,H,W,d) --> (B, H*W, d)
            pts = pts.reshape(Trf.shape[0], -1, pts.shape[-1])
        elif pts.ndim == 2:
            # Trf == (B,d,d) & pts == (B,d) --> (B, 1, d)
            pts = pts[:, None, :]

    if pts.shape[-1] + 1 == Trf.shape[-1]:
        Trf = Trf.swapaxes(-1, -2)  # transpose Trf
        pts = pts @ Trf[..., :-1, :] + Trf[..., -1:, :]

    elif pts.shape[-1] == Trf.shape[-1]:
        Trf = Trf.swapaxes(-1, -2)  # transpose Trf
        pts = pts @ Trf
    else:
        pts = Trf @ pts.T
        if pts.ndim >= 2:
            pts = pts.swapaxes(-1, -2)

    if norm:
        pts = pts / pts[..., -1:]  # DONT DO /= BECAUSE OF WEIRD PYTORCH BUG
        if norm != 1:
            pts *= norm

    res = pts[..., :ncol].reshape(*output_reshape, ncol)
    return res


def crop_to_homography(K, crop, target_size=None):
    """ Given an image and its intrinsics, 
        we want to replicate a rectangular crop with an homography, 
        so that the principal point of the new 'crop' is centered.
    """
    # build intrinsics for the crop
    crop = np.round(crop)
    crop_size = crop[2:] - crop[:2]
    K2 = K.copy()  # same focal
    crop_w, crop_h = int(crop_size[0]), int(crop_size[1])
    K2[:2, 2] = centered_principal_point(crop_h, crop_w)  # new principal point is perfectly centered in OpenCV coords

    # find which corner is the most far-away from current principal point
    # so that the final homography does not go over the image borders
    corners = crop.reshape(-1, 2)
    corner_idx = np.abs(corners - K[:2, 2]).argmax(0)
    corner = corners[corner_idx, [0, 1]]
    # align with the corresponding corner from the target view
    corner2 = np.c_[[0, 0], crop_size][[0, 1], corner_idx]

    old_pt = _dotmv(np.linalg.inv(K), corner, norm=1)
    new_pt = _dotmv(np.linalg.inv(K2), corner2, norm=1)
    R = _rotation_origin_to_pt(old_pt) @ np.linalg.inv(_rotation_origin_to_pt(new_pt))

    if target_size is not None:
        imsize = target_size
        target_size = np.asarray(target_size)
        scaling = min(target_size / crop_size)
        K2[:2] *= scaling
        target_w, target_h = int(target_size[0]), int(target_size[1])
        K2[:2, 2] = centered_principal_point(target_h, target_w)
    else:
        imsize = tuple(np.int32(crop_size).tolist())

    return imsize, K2, R, K @ R @ np.linalg.inv(K2)


def gen_random_crops(imsize, n_crops, resolution, aug_crop, rng=np.random):
    """ Generate random crops of size=resolution, 
        for an input image upscaled to (imsize + randint(0 , aug_crop))
    """
    resolution_crop = np.array(resolution) * min(np.array(imsize) / resolution)

    # (virtually) upscale the input image
    # scaling = rng.uniform(1, 1+(aug_crop+1)/min(imsize))
    scaling = np.exp(rng.uniform(0, np.log(1 + aug_crop / min(imsize))))
    imsize2 = np.int32(np.array(imsize) * scaling)

    # generate some random crops
    topleft = rng.random((n_crops, 2)) * (imsize2 - resolution_crop)
    crops = np.c_[topleft, topleft + resolution_crop]
    # print(f"{scaling=}, {topleft=}")
    # reduce the resolution to come back to original size
    crops /= scaling
    return crops


def in2d_rect(corres, crops):
    # corres = (N,2)
    # crops = (M,4)
    # output = (N, M)
    is_sup = (corres[:, None] >= crops[None, :, 0:2])
    is_inf = (corres[:, None] < crops[None, :, 2:4])
    return (is_sup & is_inf).all(axis=-1)
