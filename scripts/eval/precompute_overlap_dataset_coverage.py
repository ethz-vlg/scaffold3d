#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ggpt_evaluation.dataloader.extracted import ExtractedDataset
from ggpt_evaluation.dataset_specs import DATASETS
from ggpt_evaluation.ggpt_eval import (
    _compute_gt_overlap_counts,
    _resize_and_center_crop_to_fixed,
)
from ggpt_evaluation.metrics import _OVERLAP_BIN_SPECS
from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from scripts.slurm.H.H16.h16_protocol import H16_DEFAULT_DATASETS, H16_REPORT_EXTRA_DATASETS


DEFAULT_DATASETS = list(H16_DEFAULT_DATASETS) + list(H16_REPORT_EXTRA_DATASETS)


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def _preprocess_batch_use_mast3r_res(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    images_np = (batch["images"].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    depths_np = batch["depths"].cpu().numpy()
    intrs_np = batch["intrinsics"].cpu().numpy()

    proc_images = []
    proc_depths = []
    proc_intrs = []
    for v in range(images_np.shape[0]):
        img_v, dep_v, K_v = _resize_and_center_crop_to_fixed(
            img=images_np[v],
            depth=depths_np[v],
            K=intrs_np[v].copy(),
            target_w=512,
            target_h=384,
        )
        proc_images.append(img_v)
        proc_depths.append(dep_v)
        proc_intrs.append(K_v)

    out = dict(batch)
    out["images"] = torch.from_numpy(np.stack(proc_images)).float() / 255.0
    out["depths"] = torch.from_numpy(np.stack(proc_depths)).float()
    out["intrinsics"] = torch.from_numpy(np.stack(proc_intrs)).float()
    out["point_masks"] = out["depths"] > 1e-5
    return out


def _compute_dataset_coverage(dataset_name: str, root_base: Path) -> dict[str, float | int | str]:
    spec = DATASETS[dataset_name]
    dataset = ExtractedDataset(
        name=dataset_name,
        root=str((root_base / spec.rel_root).resolve()),
        sample_extracted=True,
        img_size=None,
        load_depths=True,
        use_hash=False,
    )

    total_eval_pixels = 0
    total_valid_pixels = 0
    total_views = 0
    bin_pixels = {tag: 0 for tag, _ in _OVERLAP_BIN_SPECS}

    pbar = tqdm(dataset, desc=f"coverage {dataset_name}")
    for batch in pbar:
        batch = _preprocess_batch_use_mast3r_res(batch)
        depths = batch["depths"].float()
        intrs = batch["intrinsics"].float()
        extr4 = batch["extrinsics"].float()
        extr = extr4[:, :3, :]
        valid_mask = batch["point_masks"].bool()
        gt_points = unproject_depth_map_to_point_map_torch(depths, extr, intrs)
        overlap_counts = _compute_gt_overlap_counts(
            gt_points_world=gt_points,
            gt_depths=depths,
            gt_intrinsics=intrs,
            gt_extrinsics_w2c=extr4,
            valid_mask=valid_mask,
        )

        total_eval_pixels += int(valid_mask.numel())
        total_valid_pixels += int(valid_mask.sum().item())
        total_views += int(valid_mask.shape[0])
        for bin_tag, _ in _OVERLAP_BIN_SPECS:
            if bin_tag == "1":
                mask = overlap_counts == 1
            elif bin_tag == "2p":
                mask = overlap_counts >= 2
            elif bin_tag == "2":
                mask = overlap_counts == 2
            elif bin_tag == "3":
                mask = overlap_counts == 3
            elif bin_tag == "4":
                mask = overlap_counts == 4
            elif bin_tag == "4p":
                mask = overlap_counts >= 4
            else:
                raise ValueError(bin_tag)
            bin_pixels[bin_tag] += int((valid_mask & mask).sum().item())

    if total_eval_pixels <= 0:
        raise ValueError(f"dataset {dataset_name} has no eval pixels")
    if total_valid_pixels <= 0:
        raise ValueError(f"dataset {dataset_name} has no valid GT pixels")

    out: dict[str, float | int | str] = {
        "dataset": dataset_name,
        "scene_count": int(len(dataset)),
        "view_count": int(total_views),
        "eval_pixel_count": int(total_eval_pixels),
        "valid_pixel_count": int(total_valid_pixels),
        "valid": round(100.0 * float(total_valid_pixels) / float(total_eval_pixels), 4),
        "all": 100.0,
    }
    for bin_tag, bin_label in _OVERLAP_BIN_SPECS:
        out[bin_label] = round(100.0 * float(bin_pixels[bin_tag]) / float(total_valid_pixels), 4)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute GT overlap coverage ratios per dataset.")
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated dataset names.",
    )
    parser.add_argument(
        "--root_base",
        default="datasets/ggpt_datasets",
        help="Base path containing ggpt eval datasets.",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).with_name("overlap_dataset_coverage_use_mast3r_res1.json")),
        help="Output JSON path.",
    )
    args = parser.parse_args()

    datasets = _split_csv(args.datasets)
    root_base = (REPO_ROOT / args.root_base).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "protocol": (
            "mast3r_512x384 center crop; "
            "'valid' as % of eval pixels; overlap bins as % of valid GT pixels"
        ),
        "datasets": {},
    }
    for dataset_name in datasets:
        payload["datasets"][dataset_name] = _compute_dataset_coverage(dataset_name, root_base)

    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
