"""Depth and camera predictions for the MapAnything benchmark rows."""
import os

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from ggpt_evaluation.utils.scene_alignment import transform_scene, align_umeyama


def estimate_depth(
        cache_root,
        sequence_name,
        rgbs,
        depths=None,
        intrs=None,
        extrs=None,
        estimator_name="mapanything",
        conditioning_intrs=None,
        conditioning_extrs=None,
        conditioning_depths=None,
        conditioning_tag=None,
        conditioning_is_metric_scale=None,
):
    n_views, n_frames, h, w, _ = rgbs.shape
    assert type(rgbs) == np.ndarray
    assert rgbs.dtype == np.uint8
    assert rgbs.shape == (n_views, n_frames, h, w, 3)
    assert depths is None or (type(depths) == np.ndarray and depths.shape == (n_views, n_frames, h, w, 1))
    assert intrs is None or (type(intrs) == np.ndarray and intrs.shape == (n_views, n_frames, 3, 3))
    assert extrs is None or (type(extrs) == np.ndarray and extrs.shape == (n_views, n_frames, 3, 4))
    assert conditioning_intrs is None or (
        type(conditioning_intrs) == np.ndarray and conditioning_intrs.shape == (n_views, n_frames, 3, 3)
    )
    assert conditioning_extrs is None or (
        type(conditioning_extrs) == np.ndarray and conditioning_extrs.shape == (n_views, n_frames, 3, 4)
    )
    assert conditioning_depths is None or (
        type(conditioning_depths) == np.ndarray and conditioning_depths.shape == (n_views, n_frames, h, w, 1)
    )
    assert conditioning_is_metric_scale is None or isinstance(conditioning_is_metric_scale, (bool, np.bool_))

    cache_path = os.path.join(cache_root, f"{estimator_name}", f"{sequence_name}")
    os.makedirs(cache_path, exist_ok=True)

    results = {}
    if estimator_name not in ("mapanything", "mapanything_noposes"):
        raise ValueError(f"Unknown MapAnything mode: {estimator_name!r}")

    if conditioning_intrs is None and conditioning_extrs is None and conditioning_depths is None:
        if estimator_name != "mapanything_noposes":
            conditioning_intrs = intrs
            conditioning_extrs = extrs
            conditioning_tag = "with_known_poses"
            conditioning_is_metric_scale = True
        else:
            conditioning_tag = "without_known_poses"
    depths_t, confs_t, intrs_t, extrs_t, mask_valid_t, mask_nonamb_t = \
        _ensure_mapanything_cache_and_load(
            rgbs=torch.from_numpy(rgbs).permute(0, 1, 4, 2, 3).to(torch.uint8),
            cache_root=cache_path,
            skip_if_cached=True,
            intrs=None if intrs is None else torch.from_numpy(intrs).float(),
            extrs=None if extrs is None else torch.from_numpy(extrs).float(),
            conditioning_intrs=None if conditioning_intrs is None else torch.from_numpy(conditioning_intrs).float(),
            conditioning_extrs=None if conditioning_extrs is None else torch.from_numpy(conditioning_extrs).float(),
            conditioning_depths=None if conditioning_depths is None else torch.from_numpy(conditioning_depths).float(),
            conditioning_tag=conditioning_tag,
            conditioning_is_metric_scale=conditioning_is_metric_scale,
        )

    results["depths"] = depths_t.numpy()
    results["depth_confs"] = confs_t.numpy()
    results["intrs"] = intrs_t.numpy()
    results["extrs"] = extrs_t.numpy()
    results["depth_valid_mask"] = mask_valid_t.numpy()
    results["depth_nonamb_mask"] = mask_nonamb_t.numpy()

    assert intrs_t.shape == (n_views, n_frames, 3, 3)
    assert extrs_t.shape == (n_views, n_frames, 3, 4)
    assert depths_t.shape == (n_views, n_frames, h, w, 1)
    assert confs_t.shape == (n_views, n_frames, h, w, 1)
    assert mask_valid_t.shape == (n_views, n_frames, h, w, 1)
    assert mask_nonamb_t.shape == (n_views, n_frames, h, w, 1)

    return results


def _camera_center_from_affine_extr(extr):
    extr_sq = np.eye(4, dtype=np.float32)[None].repeat(extr.shape[0], 0)
    extr_sq[:, :3, :4] = extr
    extr_sq_inv = np.linalg.inv(extr_sq)
    return extr_sq_inv[:, :3, 3]


def _ensure_mapanything_cache_and_load(
        rgbs: torch.Tensor,  # uint8 [V,T,3,H,W]
        cache_root: str,
        skip_if_cached: bool,
        intrs: torch.Tensor | None,  # [V,T,3,3] or None
        extrs: torch.Tensor | None,  # [V,T,3,4] world->cam or None
        conditioning_intrs: torch.Tensor | None,
        conditioning_extrs: torch.Tensor | None,  # [V,T,3,4] world->cam or None
        conditioning_depths: torch.Tensor | None,  # [V,T,H,W,1] or None
        conditioning_tag: str | None = None,
        conditioning_is_metric_scale: bool | None = None,
):
    """
    Run MapAnything on a multi-view sequence with optional camera and dense-depth conditioning,
    and cache all outputs at full resolution.

    Inputs:
        rgbs:            uint8 tensor [V,T,3,H,W]
        cache_root:      cache root directory
        skip_if_cached:  if True, loads from cache when available
        intrs:           eval/reference intrinsics [V,T,3,3] float tensor or None
        extrs:           eval/reference extrinsics [V,T,3,4] world->cam or None
        conditioning_intrs:  conditioning intrinsics [V,T,3,3] or None
        conditioning_extrs:  conditioning extrinsics [V,T,3,4] world->cam or None
        conditioning_depths: conditioning depth_z maps [V,T,H,W,1] or None
        conditioning_tag:    explicit cache subdir tag; if None, derived from conditioning mode
        conditioning_is_metric_scale:
                           whether the conditioning cameras/depth should be advertised to
                           MapAnything as absolute-metric scale. Use False for self-consistent
                           but scale-ambiguous priors such as predicted DLT/pointmap outputs.

    Returns (CPU tensors):
        depths          [V,T,H,W,1]
        depth_confs     [V,T,H,W,1]
        intrs_out       [V,T,3,3]
        extrs_out       [V,T,3,4] (aligned to provided extrs)
        valid_mask      [V,T,H,W,1]
        nonamb_mask     [V,T,H,W,1]
    """
    assert rgbs.dtype == torch.uint8 and rgbs.ndim == 5 and rgbs.shape[2] == 3
    V, T, _, H, W = rgbs.shape

    use_condition_cams = (conditioning_intrs is not None) or (conditioning_extrs is not None)
    if use_condition_cams != ((conditioning_intrs is not None) and (conditioning_extrs is not None)):
        raise AssertionError("Pass both conditioning_intrs and conditioning_extrs, or neither.")
    if use_condition_cams:
        assert conditioning_intrs.shape == (V, T, 3, 3), "conditioning_intrs must be [V,T,3,3]"
        assert conditioning_extrs.shape == (V, T, 3, 4), "conditioning_extrs must be [V,T,3,4]"
    if conditioning_depths is not None:
        if not use_condition_cams:
            raise AssertionError("conditioning_depths requires conditioning cameras.")
        assert conditioning_depths.shape == (V, T, H, W, 1), "conditioning_depths must be [V,T,H,W,1]"
    if conditioning_is_metric_scale is None:
        conditioning_is_metric_scale = False
    if conditioning_tag is None:
        if conditioning_depths is not None:
            conditioning_tag = "with_condition_cams_and_points"
        elif use_condition_cams:
            conditioning_tag = "with_condition_cams"
        else:
            conditioning_tag = "without_known_poses"

    # Add mode-specific suffix to cache name
    cache_root = os.path.join(cache_root, str(conditioning_tag))
    os.makedirs(cache_root, exist_ok=True)

    # File paths
    f_depths = os.path.join(cache_root, "depths.npy")
    f_confs = os.path.join(cache_root, "confs.npy")
    f_intrs = os.path.join(cache_root, "intrs.npy")
    f_extrs = os.path.join(cache_root, "extrs.npy")
    f_masks = os.path.join(cache_root, "valid_masks.npy")
    f_nonamb = os.path.join(cache_root, "nonamb_masks.npy")

    # Try cache, otherwise run MapAnything
    all_cached = all(os.path.isfile(x) for x in [f_depths, f_confs, f_intrs, f_extrs, f_masks, f_nonamb])
    if skip_if_cached and all_cached:
        depths = torch.from_numpy(np.load(f_depths)).float()  # [V,T,1,H,W]
        depth_confs = torch.from_numpy(np.load(f_confs)).float()
        intrs_out = torch.from_numpy(np.load(f_intrs)).float()
        extrs_out = torch.from_numpy(np.load(f_extrs)).float()
        valid_mask = torch.from_numpy(np.load(f_masks)).float()
        nonamb_mask = torch.from_numpy(np.load(f_nonamb)).float()
        return depths, depth_confs, intrs_out, extrs_out, valid_mask, nonamb_mask

    # MapAnything installation (Sep 19, 2025):
    #   pip install --no-deps git+https://github.com/facebookresearch/map-anything.git
    #   pip install uniception
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MapAnything.from_pretrained(
        "facebook/map-anything", revision="a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa"
    ).to(device).eval()

    rgbs_t = rgbs.to(device)
    conditioning_intrs_t = None if conditioning_intrs is None else conditioning_intrs.to(device)
    conditioning_extrs_t = None if conditioning_extrs is None else conditioning_extrs.to(device)
    conditioning_depths_t = None if conditioning_depths is None else conditioning_depths.to(device)

    conditioning_extrs_inv = None
    if conditioning_extrs_t is not None:
        extrs_square = torch.eye(4, device=device)[None].repeat(V, T, 1, 1)
        extrs_square[:, :, :3, :] = conditioning_extrs_t
        conditioning_extrs_inv = torch.inverse(extrs_square.float()).type(torch.float32)

    new_intrs = torch.empty((V, T, 3, 3), dtype=torch.float32)
    new_extrs = torch.empty((V, T, 3, 4), dtype=torch.float32)
    new_depths = torch.empty((V, T, H, W, 1), dtype=torch.float32)
    new_confs = torch.empty((V, T, H, W, 1), dtype=torch.float32)
    new_masks = torch.empty((V, T, H, W, 1), dtype=torch.float32)
    new_nonamb = torch.empty((V, T, H, W, 1), dtype=torch.float32)

    for t in tqdm(range(T), desc=f"MapAnything"):
        input_views = []
        for v in range(V):
            img_np = rgbs_t[v, t].permute(1, 2, 0).cpu().numpy()
            view_dict = {"img": img_np}
            if conditioning_intrs_t is not None:
                view_dict["intrinsics"] = conditioning_intrs_t[v, t].cpu().numpy().astype(np.float32)
            if conditioning_extrs_inv is not None:
                view_dict["camera_poses"] = conditioning_extrs_inv[v, t].cpu().numpy().astype(np.float32)
                view_dict["is_metric_scale"] = torch.tensor([bool(conditioning_is_metric_scale)], device=device)
            if conditioning_depths_t is not None:
                # MapAnything inference accepts dense depth_z but no separate prior-depth mask.
                # We therefore render sparse world points into a dense depth image with invalid
                # pixels zeroed, which matches the explicit dense-depth contract of its API.
                view_dict["depth_z"] = conditioning_depths_t[v, t, :, :, 0].cpu().numpy().astype(np.float32)
            input_views.append(view_dict)
        views = preprocess_inputs(
            input_views,
            resize_mode="fixed_mapping",
            norm_type="dinov2",
            patch_size=14,
            resolution_set=518,
            verbose=True,
        )

        # Forward pass
        with torch.no_grad():
            preds = model.infer(
                views,  # Input views
                memory_efficient_inference=False,
                # Trades off speed for more views (up to 2000 views on 140 GB)
                use_amp=True,  # Use mixed precision inference (recommended)
                amp_dtype="bf16",  # bf16 inference (recommended; falls back to fp16 if bf16 not supported)
                apply_mask=True,  # Apply masking to dense geometry outputs
                mask_edges=True,  # Remove edge artifacts by using normals and depth
                apply_confidence_mask=False,  # Filter low-confidence regions
                confidence_percentile=10,  # Remove bottom 10 percentile confidence pixels
            )
        assert len(preds) == V, "MapAnything infer() returned unexpected number of views."

        # Postprocess per view
        for v, pred in enumerate(preds):
            # Predicted resolution
            img_pred = pred["img_no_norm"][0].cpu().numpy()
            Hp, Wp = img_pred.shape[:2]

            K = pred["intrinsics"][0].detach().cpu().float()
            c2w = pred["camera_poses"][0].detach().cpu().float()
            w2c = torch.linalg.inv(c2w)

            # Scale intrinsics to (H,W)
            if (Hp, Wp) != (H, W):
                sx = float(W) / float(Wp)
                sy = float(H) / float(Hp)
                K_scaled = K.clone()
                K_scaled[0, 0] *= sx
                K_scaled[1, 1] *= sy
                K_scaled[0, 2] *= sx
                K_scaled[1, 2] *= sy
            else:
                K_scaled = K

            new_intrs[v, t] = K_scaled
            new_extrs[v, t] = w2c[:3, :]

            # Depth-related outputs
            dz = pred["depth_z"][0, ..., 0].detach().cpu().float()
            conf = pred["conf"][0].detach().cpu().float()
            mask = pred["mask"][0, ..., 0].detach().cpu().float()
            nonamb = pred["non_ambiguous_mask"][0].detach().cpu().float()

            if (Hp, Wp) != (H, W):
                dz = F.interpolate(dz[None, None], size=(H, W), mode="bilinear", align_corners=False)[0]
                conf = F.interpolate(conf[None, None], size=(H, W), mode="bilinear", align_corners=False)[0]
                mask = F.interpolate(mask[None, None], size=(H, W), mode="nearest")[0]
                nonamb = F.interpolate(nonamb[None, None], size=(H, W), mode="nearest")[0]

            new_depths[v, t, ..., 0] = dz
            new_confs[v, t, ..., 0] = conf
            new_masks[v, t, ..., 0] = mask
            new_nonamb[v, t, ..., 0] = nonamb

    # Always align the predicted extrinsics to the provided ones (if any)
    if extrs is not None:
        new_extrs_alinged = new_extrs.clone()
        new_depths_aligned = new_depths.clone()
        for t in range(T):
            gt_w2c = extrs[:, t]  # [V,3,4]
            pred_w2c = new_extrs[:, t].numpy()  # [V,3,4]
            s, R_align, t_align = align_umeyama(
                _camera_center_from_affine_extr(gt_w2c),
                _camera_center_from_affine_extr(pred_w2c),
            )
            depths_aln_t, extrs_trans_t, _ = transform_scene(
                transformation_scale=float(s),
                transformation_rotation=torch.from_numpy(R_align).to(dtype=torch.float64),
                transformation_translation=torch.from_numpy(t_align).to(dtype=torch.float64),
                depth=new_depths[:, t:t + 1].to(dtype=torch.float64),
                extrs=new_extrs[:, t:t + 1].to(dtype=torch.float64),
            )
            new_depths_aligned[:, t] = depths_aln_t[:, 0].cpu().float()
            new_extrs_alinged[:, t] = extrs_trans_t[:, 0].cpu().float()
        new_extrs = new_extrs_alinged
        new_depths = new_depths_aligned

    # Save full cache
    np.save(f_depths, new_depths.numpy())
    np.save(f_confs, new_confs.numpy())
    np.save(f_intrs, new_intrs.numpy())
    np.save(f_extrs, new_extrs.numpy())
    np.save(f_masks, new_masks.numpy())
    np.save(f_nonamb, new_nonamb.numpy())

    return new_depths, new_confs, new_intrs, new_extrs, new_masks, new_nonamb
