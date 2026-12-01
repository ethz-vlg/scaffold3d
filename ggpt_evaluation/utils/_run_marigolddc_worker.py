from __future__ import annotations

import argparse
import gc
import json
import sys
import traceback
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


def _predict_views(
        *,
        pipe,
        rgb: torch.Tensor,
        depth_condition: torch.Tensor,
        mask_condition: torch.Tensor,
        num_inference_steps: int,
        ensemble_size: int,
        processing_resolution: int,
) -> torch.Tensor:
    pred_views: list[torch.Tensor] = []
    for view_idx in range(rgb.shape[0]):
        if bool(mask_condition[view_idx].any()) is False:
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
    return torch.stack(pred_views, dim=0).contiguous()


def main() -> int:
    parser = argparse.ArgumentParser("Persistent Marigold-DC worker.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", default="prs-eth/marigold-depth-v1-0")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--ensemble_size", type=int, default=1)
    parser.add_argument("--processing_resolution", type=int, default=768)
    parser.add_argument("--use_full_precision", action="store_true")
    parser.add_argument("--use_tiny_vae", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if repo_root.is_dir() is False:
        raise FileNotFoundError(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from marigold_dc import MarigoldDepthCompletionPipeline  # type: ignore

    device = torch.device(args.device)
    torch_dtype = torch.float32 if args.use_full_precision else torch.bfloat16
    pipe = MarigoldDepthCompletionPipeline.from_pretrained(
        str(args.checkpoint),
        revision=args.revision,
        prediction_type="depth",
    ).to(device, dtype=torch_dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    if bool(args.use_tiny_vae):
        del pipe.vae
        pipe.vae = diffusers.AutoencoderTiny.from_pretrained("madebyollin/taesd").to(device, dtype=torch_dtype)
    pipe.set_progress_bar_config(disable=True)

    for line in sys.stdin:
        line = str(line).strip()
        if line == "":
            continue
        try:
            req = json.loads(line)
            input_path = Path(str(req["input"]))
            output_path = Path(str(req["output"]))
            payload = torch.load(str(input_path), map_location="cpu", weights_only=False)
            rgb = torch.as_tensor(payload["rgb_nv3hw"]).float()
            depth_condition = torch.as_tensor(payload["depth_condition_nvhw"]).float()
            mask_condition = torch.as_tensor(payload["mask_condition_nvhw"]).bool()
            pred = _predict_views(
                pipe=pipe,
                rgb=rgb,
                depth_condition=depth_condition,
                mask_condition=mask_condition,
                num_inference_steps=int(payload.get("num_inference_steps", args.num_inference_steps)),
                ensemble_size=int(payload.get("ensemble_size", args.ensemble_size)),
                processing_resolution=int(payload.get("processing_resolution", args.processing_resolution)),
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"depth_pred_nhw": pred}, str(output_path))
            sys.stdout.write(json.dumps({"ok": True, "output": str(output_path)}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            sys.stdout.write(json.dumps({"ok": False, "error": repr(exc)}) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
