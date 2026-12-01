"""Reconstruct one scene from photographs using the original Scaffold3D predictor."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_scaffold3d import ROOT, TABLE, native_command, native_env


def validate_native_options(args):
    """The image-only route is the standard, uncalibrated predictor, not an ablation."""
    expected = dict(dataset="photos", methods_csv="ours_h10dga_11__ggpt_dlt_h10dga_11",
                    gtpts_at_dlt=False, gt_sfm_geo_input=False, freecam=False, anchor_weight=3.,
                    sfm_points_n=131072, dga_niter=300, dlt_reproj=6, match_cycle=7, match_score=7,
                    eval_preprocess="mast3r_512x384", protocol_variant="sc_sp", runner_cache_root="",
                    scene_ordinals="", scaffold_score_variant_override="", pi3x_ckpt="", pi3x_ckpt_tag="")
    if (any(getattr(args,k) != v for k,v in expected.items()) or
            args.ba_camera_type not in (None, "SIMPLE_PINHOLE") or args.ba_shared_camera not in (None, 1)):
        raise ValueError("Use scripts/reconstruct_scaffold3d.py for the standard photo configuration")
    paths = [p.resolve() for p in args.photos]
    if len(paths) < 2 or len(set(paths)) != len(paths) or any(not p.is_file() for p in paths):
        raise ValueError("Provide at least two distinct, existing photo files")


def photo_batch(paths):
    import cv2
    import numpy as np
    import torch
    from ggpt_evaluation.ggpt_eval import _resize_and_center_crop_to_fixed

    rgb = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        # Use the benchmark's RGB interpolation/crop, also for differently sized originals.
        cropped, _, _ = _resize_and_center_crop_to_fixed(img, np.zeros((h, w), np.float32),
                                                          np.eye(3, dtype=np.float32))
        rgb.append(cropped)
    images = torch.from_numpy(np.stack(rgb)).float() / 255
    # Cache and alignment seeds identify the ordered, preprocessed RGBs, not their filenames.
    digest = hashlib.sha256()
    for img in rgb:
        digest.update(img.tobytes())
    scene = digest.hexdigest()
    v, h, w = images.shape[:3]
    # The shared runner also handles scored datasets. Supply empty diagnostic fields;
    # the SfM initializer estimates the cameras, and GT correspondence building is off.
    intr = torch.tensor([[float(w), 0., (w-1)/2], [0., float(w), (h-1)/2], [0., 0., 1.]])
    return dict(images=images, depths=torch.zeros(v, h, w), point_masks=torch.zeros(v, h, w, dtype=torch.bool),
                intrinsics=intr.repeat(v, 1, 1), extrinsics=torch.eye(4).repeat(v, 1, 1),
                dataset_name="photos", seq_name=scene, scene_name=scene, intr_convention="opencv",
                img_names=[p.name for p in paths])


def predict_photos(runner, paths, output):
    import numpy as np

    batch = photo_batch(paths)
    pred = runner.predict(batch)
    keys = ("points", "mask", "camera_intrinsics", "camera_extrinsics", "dlt_points", "dlt_mask")
    result = {k: pred[k].detach().cpu().numpy() for k in keys}
    xyz, mask = result["points"], result["mask"].astype(bool)
    if xyz.shape != (*batch["images"].shape[:3], 3) or xyz.shape[:-1] != mask.shape:
        raise ValueError("Predicted pointmap does not match the input canvas")
    if not mask.any() or not np.isfinite(xyz[mask]).all():
        raise ValueError("The reconstruction contains no valid points or contains nonfinite valid points")
    dmask = result["dlt_mask"].astype(bool)
    if dmask.shape != mask.shape or result["dlt_points"].shape != xyz.shape:
        raise ValueError("Scaffold and predicted pointmaps must use the same raster")
    if not dmask.any():
        raise ValueError("No scaffold points survived; try photos with more overlap and texture")
    if not np.isfinite(result["dlt_points"][dmask]).all():
        raise ValueError("Nonfinite scaffold points at supported pixels")
    k, e = result["camera_intrinsics"], result["camera_extrinsics"]
    if (k.shape != (len(paths), 3, 3) or e.shape not in ((len(paths), 3, 4), (len(paths), 4, 4))
            or not np.isfinite(k).all() or not np.isfinite(e).all()):
        raise ValueError("Invalid per-view cameras")
    result["rgb"] = (batch["images"].numpy() * 255).round().astype(np.uint8)
    result["images"] = np.array([p.name for p in paths])
    result.update(camera_convention=np.array("OpenCV world-to-camera"),
                  coordinate_scale=np.array("arbitrary scene units"))
    dst = output / "reconstruction.npz"
    with dst.open("xb") as f:
        np.savez_compressed(f, **result)
    # Stream one view at a time rather than holding another copy of the point cloud.
    with (output / "scene.ply").open("xb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {int(mask.sum())}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode("ascii"))
        for im_xyz, im_rgb, valid in zip(xyz, result["rgb"], mask):
            vertices = np.empty(int(valid.sum()), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
            vertices["xyz"], vertices["rgb"] = im_xyz[valid], im_rgb[valid]
            vertices.tofile(f)
    print(f"Saved {int(mask.sum()):,} valid points from {len(paths)} photos to {dst}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Scaffold3D weights (.safetensors or a training .pth)")
    p.add_argument("--output", type=Path, required=True, help="New directory for scene.ply, reconstruction.npz and caches")
    p.add_argument("images", type=Path, nargs="+", help="Two or more overlapping photos, in view order")
    args = p.parse_args(argv)
    paths = [path.resolve() for path in args.images]
    if len(set(paths)) != len(paths) or len(paths) < 2 or any(not path.is_file() for path in paths):
        p.error("Provide two or more distinct, existing photos")
    out = args.output.resolve()
    if out.exists():
        p.error("Choose a new output directory to avoid overwriting results or reusing another scene's cache")
    ckpt = args.checkpoint.resolve()
    if not ckpt.is_file():
        p.error(f"Checkpoint not found: {ckpt}")
    # Use the standard benchmark configuration, not a reimplementation of the model or alignment.
    row = TABLE["rows"]["scaffold3d"]["eth3d_4"][0]
    cmd = native_command(row, "photos", None, out, ckpt)
    env = native_env()
    subprocess.run([*cmd, "--photos", *map(str, paths)], check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    main()
