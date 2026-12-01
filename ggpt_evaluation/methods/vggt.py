from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict

import torch

from dust3r.utils.geometry import normalize_centered_intrinsics_to_opencv
from ggpt_evaluation.utils.benchmark_weights import VGGT_REVISION
from ggpt_evaluation.utils.geometry import unproject_depth_map_to_point_map_torch
from .abstract import ModelRunner


class VggtRunner(ModelRunner):
    def __init__(self, device: torch.device, use_depth_head: bool):
        source = Path(__file__).resolve().parents[2] / "third_party/GGPT/vggt"
        if not (source / "vggt/models/vggt.py").is_file():
            raise FileNotFoundError("Install the pinned VGGT source with scripts/release/dependencies/install.py --scaffold3d")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from vggt.models.vggt import VGGT

        self.name = "vggt_depthhead" if use_depth_head else "vggt"
        self.device = device
        self.use_depth_head = use_depth_head
        self.model = VGGT.from_pretrained("facebook/VGGT-1B", revision=VGGT_REVISION).to(device).eval()

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        images = batch["images"].to(self.device)
        images = images.permute(0, 3, 1, 2)
        orig_h = images.shape[2]
        orig_w = images.shape[3]
        pad_h = (14 - (orig_h % 14)) % 14
        pad_w = (14 - (orig_w % 14)) % 14
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        if pad_h or pad_w:
            images = torch.nn.functional.pad(
                images,
                (pad_left, pad_right, pad_top, pad_bottom),
                value=1.0,
            )
        images = images.unsqueeze(0)
        preds = self.model(images)
        pose_enc = preds.get("pose_enc")
        if pose_enc is None:
            raise RuntimeError("VGGT output is missing pose_enc; cannot evaluate camera metrics.")
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        extr, intr = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        if pad_h or pad_w:
            intr = intr.clone()
            intr[..., 0, 2] -= float(pad_left)
            intr[..., 1, 2] -= float(pad_top)
        intr_native = intr.clone()
        intr = normalize_centered_intrinsics_to_opencv(intr_native, orig_h, orig_w)

        if self.use_depth_head:
            depth = preds["depth"]
            if depth.ndim == 5 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            points = unproject_depth_map_to_point_map_torch(depth[0], extr[0], intr_native[0])
        else:
            points = preds["world_points"][0]
        if pad_h or pad_w:
            points = points[:, pad_top:pad_top + orig_h, pad_left:pad_left + orig_w]
        return {
            "points": points.detach().cpu(),
            "camera_extrinsics": extr[0].detach().cpu(),
            "camera_intrinsics": intr[0].detach().cpu(),
        }
