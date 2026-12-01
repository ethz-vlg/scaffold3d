from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import DDIMScheduler
from PIL import Image


def _rgb_chw_to_pil(rgb_chw: torch.Tensor) -> Image.Image:
    rgb = torch.as_tensor(rgb_chw).detach().cpu().float()
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise AssertionError(f"Expected RGB tensor [3,H,W], got {tuple(rgb.shape)}")
    rgb_hwc = rgb.permute(1, 2, 0).contiguous().numpy()
    if float(rgb_hwc.max(initial=0.0)) <= 1.5:
        rgb_hwc = rgb_hwc * 255.0
    rgb_u8 = np.clip(np.round(rgb_hwc), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(rgb_u8, mode="RGB")


def main() -> int:
    parser = argparse.ArgumentParser("Run Marigold-DC on a serialized scene payload.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if repo_root.is_dir() is False:
        raise FileNotFoundError(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from marigold_dc import MarigoldDepthCompletionPipeline  # type: ignore

    payload = torch.load(str(args.input), map_location="cpu", weights_only=False)
    rgb = torch.as_tensor(payload["rgb_nv3hw"]).float()
    depth_condition = torch.as_tensor(payload["depth_condition_nvhw"]).float()
    mask_condition = torch.as_tensor(payload["mask_condition_nvhw"]).bool()
    checkpoint = str(payload.get("checkpoint", "prs-eth/marigold-depth-v1-0"))
    num_inference_steps = int(payload.get("num_inference_steps", 50))
    ensemble_size = int(payload.get("ensemble_size", 1))
    processing_resolution = int(payload.get("processing_resolution", 768))
    use_full_precision = bool(payload.get("use_full_precision", False))
    use_tiny_vae = bool(payload.get("use_tiny_vae", False))
    if rgb.ndim != 4 or depth_condition.ndim != 3:
        raise AssertionError(
            f"unexpected Marigold-DC payload shapes rgb={tuple(rgb.shape)} depth={tuple(depth_condition.shape)}"
        )

    device = torch.device(args.device)
    torch_dtype = torch.float32 if use_full_precision else torch.bfloat16
    pipe = MarigoldDepthCompletionPipeline.from_pretrained(
        checkpoint,
        revision=payload.get("revision"),
        prediction_type="depth",
    ).to(device, dtype=torch_dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    if use_tiny_vae:
        del pipe.vae
        pipe.vae = diffusers.AutoencoderTiny.from_pretrained("madebyollin/taesd").to(device, dtype=torch_dtype)
    pipe.set_progress_bar_config(disable=True)

    pred_views: list[torch.Tensor] = []
    for view_idx in range(rgb.shape[0]):
        if bool(mask_condition[view_idx].any()) is False:
            # Marigold-DC needs at least one support pixel to derive the metric
            # scale/range. With zero support, return an empty prediction for this
            # view instead of crashing the whole scene.
            pred_views.append(torch.zeros_like(depth_condition[view_idx]))
            continue
        rgb_pil = _rgb_chw_to_pil(rgb[view_idx])
        sparse_depth = torch.where(
            mask_condition[view_idx],
            depth_condition[view_idx],
            torch.zeros_like(depth_condition[view_idx]),
        ).cpu().numpy()
        with torch.enable_grad():
            pred_view = pipe(
                image=rgb_pil,
                sparse_depth=sparse_depth,
                num_inference_steps=num_inference_steps,
                ensemble_size=ensemble_size,
                processing_resolution=processing_resolution,
            )
        pred_views.append(torch.from_numpy(np.asarray(pred_view)).detach().cpu().float())
        del pred_view, sparse_depth, rgb_pil
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pred = torch.stack(pred_views, dim=0).contiguous()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"depth_pred_nhw": pred}, str(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
