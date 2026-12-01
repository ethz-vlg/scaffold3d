"""Single-sample probe/eval utilities for the Pi3X trainer.

Home of the pieces the trainer's RRD probes need: the Sample/Conditions
containers, one-off forward + loss/metric computation, and precomputed-sample
loading with payload conditioning. Moved here from the (dropped) overfit
scripts once those became deprecated debug tools.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "third_party/pi3")

from pi3.utils.geometry import depth_edge

from scripts.pi3x.conditioning import scaffold_from_ggpt_payload
from scripts.pi3x.geometry import depth_to_local_points, homogenize, resize_intrinsics, target_hw
from scripts.pi3x.loss import Pi3XLoss
from scripts.pi3x.model_patch import strict_fp32_matmul
from scripts.pi3x.viz import ScaffoldViz, metric_points_and_poses


@dataclass
class Sample:
    """Loaded one-scene training sample.

    Attributes:
        images: (V, 3, H, W) RGB images in [0, 1].
        depths: (V, H, W) metric depth in meters; invalid pixels are zero.
        intrinsics: (V, 3, 3) Pi3X-frame intrinsics after resize/conversion.
        c2w: (V, 4, 4) OpenCV camera-to-world poses.
        gt_local: (V, H, W, 3) GT points in each camera frame.
        gt_world: (V, H, W, 3) GT points transformed by c2w.
        valid: (V, H, W) positive-depth supervision mask.
        src_hw: Original image shape as (H, W).
        dst_hw: Resized image shape as (H, W).
    """

    images: torch.Tensor
    depths: torch.Tensor
    intrinsics: torch.Tensor
    c2w: torch.Tensor
    gt_local: torch.Tensor
    gt_world: torch.Tensor
    valid: torch.Tensor
    src_hw: tuple[int, int]
    dst_hw: tuple[int, int]

    def cuda(self) -> "Sample":
        return Sample(
            images=self.images.cuda(),
            depths=self.depths.cuda(),
            intrinsics=self.intrinsics.cuda(),
            c2w=self.c2w.cuda(),
            gt_local=self.gt_local.cuda(),
            gt_world=self.gt_world.cuda(),
            valid=self.valid.cuda(),
            src_hw=self.src_hw,
            dst_hw=self.dst_hw,
        )


@dataclass
class Conditions:
    """Pi3X multimodal conditioning tensors.

    `full` uses SfM-like depth, rays/intrinsics, and pose conditioning; all
    None runs the unconditioned Pi3X path.
    """

    depths: torch.Tensor | None
    intrinsics: torch.Tensor | None
    poses: torch.Tensor | None
    mask_depth: torch.Tensor | None
    mask_ray: torch.Tensor | None
    mask_pose: torch.Tensor | None
    depth_support: torch.Tensor | None

    @property
    def enabled(self) -> bool:
        return not (self.depths is None and self.intrinsics is None and self.poses is None)


def dilate_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Dilate a boolean `(V,H,W)` mask with a square image-space window."""
    if radius <= 0:
        return mask
    kernel_size = 2 * radius + 1
    return (
        torch.nn.functional.max_pool2d(
            mask.float()[:, None],
            kernel_size=kernel_size,
            stride=1,
            padding=radius,
        )[:, 0]
        > 0
    )


def loss_edge_masks(sample: Sample) -> dict[str, torch.Tensor]:
    """Return edge masks in the same pixel frame as Pi3X supervision."""
    edge = depth_edge(sample.depths, rtol=0.03) & sample.valid
    edge2 = dilate_mask(edge, radius=2) & sample.valid
    return {
        "edge": edge,
        "edge2": edge2,
        "noedge2": sample.valid & ~edge2,
    }


def forward_pi3x(model: torch.nn.Module, sample: Sample, conditions: Conditions) -> dict[str, torch.Tensor]:
    """Run the official Pi3X forward contract on the loaded sample."""
    return model(
        sample.images[None],
        depths=conditions.depths,
        intrinsics=conditions.intrinsics,
        poses=conditions.poses,
        with_prior=conditions.enabled,
        mask_add_depth=conditions.mask_depth,
        mask_add_ray=conditions.mask_ray,
        mask_add_pose=conditions.mask_pose,
    )


def compute_loss_and_metrics(
        pred: dict[str, torch.Tensor],
        sample: Sample,
        conditions: Conditions,
        gt_views: list[dict[str, torch.Tensor]],
        criterion: Pi3XLoss,
        experiment: str,
        supervision_valid: torch.Tensor,
        edge_masks: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict, dict[str, object]]:
    """Compute the Pi3X loss and the metrics used by probes/diagnostics."""
    loss_pred = {
        "local_points": pred["local_points"],
        # Upstream Pi3XLoss normalizes camera translations in-place. Cloning here
        # preserves gradient flow while keeping `pred` valid for diagnostics.
        "camera_poses": pred["camera_poses"].clone(),
        "metric": pred["metric"],
        "conf": pred["conf"],
        "xy": pred["xy"],
        "use_depth_mask": conditions.mask_depth,
        "use_pose_mask": conditions.mask_pose,
    }
    with strict_fp32_matmul():
        gt = criterion.prepare_gt(gt_views)
        loss_pred = criterion.normalize_pred(loss_pred, gt)
        point_loss, point_details, scale = criterion.point_loss(loss_pred, gt, criterion)
        camera_loss, camera_details = criterion.camera_loss(loss_pred, gt, scale)

    if experiment == "camera_only":
        loss = camera_loss
    elif experiment in {"point_head_only", "point_head_frozen", "point_only_all_pixels", "point_only_no_edges"}:
        loss = point_loss
    elif experiment in {"full", "full_loss_no_edges"}:
        loss = point_loss + camera_loss
    else:
        raise ValueError(f"unknown experiment: {experiment}")

    with torch.no_grad(), strict_fp32_matmul():
        pred_local = pred["local_points"][0] * pred["metric"][0]
        pred_world_native, pred_c2w = metric_points_and_poses(pred)
        pred_world_native = pred_world_native[0]
        pred_c2w = pred_c2w[0]
        # Remove only the arbitrary global gauge by matching camera 0. Relative
        # camera errors remain in the world-space point diagnostics.
        pred_to_gt_world = sample.c2w[0] @ torch.linalg.inv(pred_c2w[0])
        pred_world = torch.einsum(
            "ij,vhwj->vhwi",
            pred_to_gt_world,
            homogenize(pred_world_native),
        )[..., :3]
    eval_valid = (
        sample.valid
        & torch.isfinite(pred_local).all(dim=-1)
        & torch.isfinite(sample.gt_local).all(dim=-1)
        & torch.isfinite(pred_world).all(dim=-1)
        & torch.isfinite(sample.gt_world).all(dim=-1)
    )
    if not bool(eval_valid.any()):
        raise RuntimeError("no valid pixels for probe metrics")
    local_pred = pred_local[eval_valid]
    local_gt = sample.gt_local[eval_valid]
    world_pred = pred_world[eval_valid]
    world_gt = sample.gt_world[eval_valid]

    local_abs = (local_pred - local_gt).abs()
    world_abs = (world_pred - world_gt).abs()
    world_mse = (world_pred - world_gt).square().mean()
    metrics = {
        "loss": float(loss.detach().cpu()),
        "local_l1_m": float(local_abs.mean().detach().cpu()),
        "local_l1_x_m": float(local_abs[:, 0].mean().detach().cpu()),
        "local_l1_y_m": float(local_abs[:, 1].mean().detach().cpu()),
        "local_l1_z_m": float(local_abs[:, 2].mean().detach().cpu()),
        "world_l1_m": float(world_abs.mean().detach().cpu()),
        "world_l1_x_m": float(world_abs[:, 0].mean().detach().cpu()),
        "world_l1_y_m": float(world_abs[:, 1].mean().detach().cpu()),
        "world_l1_z_m": float(world_abs[:, 2].mean().detach().cpu()),
        "local_rmse_m": float(torch.sqrt((local_pred - local_gt).square().mean().detach()).cpu()),
        "world_rmse_m": float(torch.sqrt(world_mse.detach()).cpu()),
    }
    for key, value in {
        **point_details,
        **camera_details,
        "selected_point_loss": point_loss,
        "selected_camera_loss": camera_loss,
    }.items():
        metrics[f"pi3x_{key}"] = float(value.detach().cpu()) if isinstance(value, torch.Tensor) else float(value)

    loss_space_pred = loss_pred["aligned_local_points"][0]
    loss_space_gt = gt["local_points"][0]
    # sigmoid(conf) is the model's estimate of target_conf = exp(-50*err);
    # >0.5 is the natural "keep" threshold (predicted loss-space err < ln2/50).
    conf_prob = torch.sigmoid(pred["conf"][0, ..., 0].detach().float())
    for prefix, mask in {
        "loss_space_supervised": supervision_valid,
        "loss_space_all_valid": sample.valid,
        "loss_space_edge2": edge_masks["edge2"],
        "loss_space_noedge2": edge_masks["noedge2"],
    }.items():
        valid = mask & torch.isfinite(loss_space_pred).all(dim=-1) & torch.isfinite(loss_space_gt).all(dim=-1)
        if bool(valid.any()):
            diff = loss_space_pred[valid] - loss_space_gt[valid]
            metrics[f"{prefix}_count"] = float(valid.sum().detach().cpu())
            metrics[f"{prefix}_l1_m"] = float(diff.abs().mean().detach().cpu())
            metrics[f"{prefix}_rmse_m"] = float(torch.sqrt(diff.square().mean()).detach().cpu())
            metrics[f"{prefix}_conf_mean"] = float(conf_prob[valid].mean().detach().cpu())
            metrics[f"{prefix}_conf_keep_frac"] = float((conf_prob[valid] > 0.5).float().mean().detach().cpu())
        else:
            metrics[f"{prefix}_count"] = 0.0
            metrics[f"{prefix}_l1_m"] = float("nan")
            metrics[f"{prefix}_rmse_m"] = float("nan")
            metrics[f"{prefix}_conf_mean"] = float("nan")
            metrics[f"{prefix}_conf_keep_frac"] = float("nan")

    parts = {"loss_pred": loss_pred, "gt": gt}
    return loss, metrics, parts


def load_precomputed_sample(precomp_root: Path, sample_idx: int) -> tuple[Sample, dict, str]:
    """Load one precomputed multi-view sample into the Pi3X training frame.

    Returns the Sample, the raw per-view dicts (for conditioning adapters that
    need source-frame metadata), and the sample id_str (payload key).
    """
    records = [json.loads(line) for line in (precomp_root / "index.jsonl").open()]
    rec = records[sample_idx]
    raw = torch.load(precomp_root / rec["sample_path"], map_location="cpu", weights_only=False)
    views = raw["views"]

    src_h, src_w = int(views[0]["depthmap"].shape[0]), int(views[0]["depthmap"].shape[1])
    dst_h, dst_w = target_hw(src_h, src_w)

    intrinsics_src = np.stack([v["camera_intrinsics"].numpy() for v in views])
    intrinsics = torch.from_numpy(
        resize_intrinsics(intrinsics_src, (src_h, src_w), (dst_h, dst_w))
    ).contiguous()

    images, depths, valids = [], [], []
    for v in views:
        if tuple(v["depthmap"].shape) != (src_h, src_w):
            raise ValueError(f"mixed view shapes in sample {raw['id_str']}")
        img01 = (v["img"].float() * 0.5 + 0.5).clamp(0, 1)
        img_r = F.interpolate(img01[None], size=(dst_h, dst_w), mode="bicubic", antialias=True)[0].clamp(0, 1)
        depth_r = F.interpolate(v["depthmap"][None, None].float(), size=(dst_h, dst_w), mode="nearest")[0, 0]
        valid_r = F.interpolate(
            v["valid_mask"][None, None].float(), size=(dst_h, dst_w), mode="nearest"
        )[0, 0] > 0.5
        images.append(img_r)
        depths.append(torch.where(torch.isfinite(depth_r) & (depth_r > 0.0), depth_r, torch.zeros_like(depth_r)))
        valids.append(valid_r)

    images_t = torch.stack(images).contiguous()
    depths_t = torch.stack(depths).contiguous()
    c2w_t = torch.stack([v["camera_pose"].float() for v in views]).contiguous()
    valid_t = torch.stack(valids) & (depths_t > 0.0)

    gt_local = depth_to_local_points(depths_t, intrinsics)
    gt_world = torch.einsum("vij,vhwj->vhwi", c2w_t, homogenize(gt_local))[..., :3]
    sample = Sample(
        images=images_t,
        depths=depths_t,
        intrinsics=intrinsics,
        c2w=c2w_t,
        gt_local=gt_local,
        gt_world=gt_world,
        valid=valid_t,
        src_hw=(src_h, src_w),
        dst_hw=(dst_h, dst_w),
    )
    return sample, raw, str(raw["id_str"])


def make_payload_conditions(
        sample: Sample,
        blob: dict,
) -> tuple[Conditions, ScaffoldViz]:
    """Clariden ffgt payload (`sfm_dlt_outputs.bin`) -> Pi3X conditioning.

    Payload pointmaps are already at the Pi3X grid (verified pixel-identical),
    so support pixels come straight from `point_masks` and depth from the
    payload camera frame.
    """
    num_views = int(sample.images.shape[0])
    scaffold = scaffold_from_ggpt_payload(blob, sample.dst_hw)
    if scaffold is None:
        raise ValueError("payload has no usable scaffold (success flags false or empty support)")
    sparse_depths, support, c2w_sfm = scaffold

    pts_viz, rows_viz, cols_viz = [], [], []
    points, masks = blob["points"].float(), blob["point_masks"].bool()
    for v in range(num_views):
        rows, cols = torch.nonzero(masks[v], as_tuple=True)
        pts_viz.append(points[v][masks[v]])
        rows_viz.append(rows)
        cols_viz.append(cols)

    device = sample.images.device
    conditions = Conditions(
        depths=sparse_depths[None].to(device),
        intrinsics=sample.intrinsics[None],
        poses=c2w_sfm[None].to(device),
        mask_depth=torch.ones((1, num_views), dtype=torch.bool, device=device),
        mask_ray=torch.ones((1, num_views), dtype=torch.bool, device=device),
        mask_pose=torch.ones((1, num_views), dtype=torch.bool, device=device),
        depth_support=support.to(device),
    )
    return conditions, ScaffoldViz(pts_viz, rows_viz, cols_viz, c2w_sfm)
