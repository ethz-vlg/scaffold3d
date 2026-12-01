from __future__ import annotations

import argparse
import logging
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from huggingface_hub import hf_hub_download


def _install_mmseg_logger_shim() -> None:
    mmseg_mod = types.ModuleType("mmseg")
    mmseg_utils_mod = types.ModuleType("mmseg.utils")

    def _get_root_logger():
        logger = logging.getLogger("mmseg")
        if len(logger.handlers) == 0:
            logger.addHandler(logging.StreamHandler())
        return logger

    mmseg_utils_mod.get_root_logger = _get_root_logger
    mmseg_mod.utils = mmseg_utils_mod
    sys.modules.setdefault("mmseg", mmseg_mod)
    sys.modules["mmseg.utils"] = mmseg_utils_mod


def _install_mmcv_runner_shim() -> None:
    from mmengine.runner.checkpoint import load_checkpoint

    mmcv_mod = sys.modules.get("mmcv")
    if mmcv_mod is None:
        mmcv_mod = types.ModuleType("mmcv")
        sys.modules["mmcv"] = mmcv_mod
    runner_mod = types.ModuleType("mmcv.runner")
    runner_mod.load_checkpoint = load_checkpoint
    mmcv_mod.runner = runner_mod
    sys.modules["mmcv.runner"] = runner_mod


def _ensure_omnidc_local_weights(repo_root: Path, *, load_dav2: bool) -> None:
    pretrained_dir = repo_root / "src" / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    resnet34_path = pretrained_dir / "resnet34.pth"
    if resnet34_path.is_file() is False:
        model = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        torch.save(model.state_dict(), str(resnet34_path))
    if load_dav2:
        ckpt_dir = repo_root / "src" / "depth_models" / "depth_anything_v2" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        dav2_path = ckpt_dir / "depth_anything_v2_vitl.pth"
        if dav2_path.is_file() is False:
            downloaded = hf_hub_download(
                repo_id="depth-anything/Depth-Anything-V2-Large",
                filename="depth_anything_v2_vitl.pth",
                revision="cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9",
            )
            dav2_path.write_bytes(Path(downloaded).read_bytes())


def _load_omnidc_args(repo_root: Path):
    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    saved_argv = list(sys.argv)
    try:
        sys.argv = [saved_argv[0]]
        import config  # type: ignore
    finally:
        sys.argv = saved_argv
    return config.args


def main() -> int:
    parser = argparse.ArgumentParser("Run OMNI-DC on a serialized scene payload.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if repo_root.is_dir() is False:
        raise FileNotFoundError(repo_root)

    payload = torch.load(str(args.input), map_location="cpu", weights_only=False)
    rgb = torch.as_tensor(payload["rgb_nv3hw"]).float()
    depth_condition = torch.as_tensor(payload["depth_condition_nvhw"]).float()
    mask_condition = torch.as_tensor(payload["mask_condition_nvhw"]).bool()
    load_dav2 = bool(payload.get("load_dav2", True))
    if rgb.ndim != 4 or depth_condition.ndim != 3:
        raise AssertionError(
            f"unexpected OMNI-DC payload shapes rgb={tuple(rgb.shape)} depth={tuple(depth_condition.shape)}"
        )

    _install_mmseg_logger_shim()
    _install_mmcv_runner_shim()
    _ensure_omnidc_local_weights(repo_root, load_dav2=load_dav2)

    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    import os
    os.chdir(str(src_root))

    omnidc_args = _load_omnidc_args(repo_root)
    omnidc_args.load_dav2 = bool(load_dav2)
    omnidc_args.test_only = True
    omnidc_args.pretrain = None
    omnidc_args.resume = False
    omnidc_args.num_resolution = 3
    omnidc_args.multi_resolution_learnable_gradients_weights = "uniform"
    omnidc_args.pred_confidence_input = 1
    omnidc_args.GRU_iters = 1
    omnidc_args.optim_layer_input_clamp = 1.0
    omnidc_args.depth_activation_format = "exp"
    omnidc_args.whiten_sparse_depths = 1
    omnidc_args.gru_internal_whiten_method = "median"
    omnidc_args.backbone_mode = "rgbd"
    omnidc_args.max_depth = 300.0

    from model.ognidc import OGNIDC

    device = torch.device(args.device)
    # Upstream publishes weights but no config.json; load the cached snapshot
    # directly so a fully downloaded checkpoint also works without the network.
    weights = hf_hub_download(
        repo_id="zuoym15/OMNI-DC", filename="model.safetensors",
        revision="9ec01f0a9c3060579d26dd9327abd4e07e4abcf0",
    )
    net = OGNIDC.from_pretrained(str(Path(weights).parent), args=omnidc_args).to(device)
    net.eval()

    rgb = rgb.to(device)
    sparse_depth = torch.where(mask_condition, depth_condition, torch.zeros_like(depth_condition)).unsqueeze(1).to(device)
    normalize = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    pred_views = []
    for view_idx in range(rgb.shape[0]):
        rgb_view = normalize(rgb[view_idx:view_idx + 1])
        dep_view = sparse_depth[view_idx:view_idx + 1]
        sample = {
            "rgb": rgb_view,
            "dep": dep_view,
            "K": torch.eye(3, device=device, dtype=rgb.dtype).unsqueeze(0),
            "pattern": torch.zeros((1,), device=device, dtype=torch.long),
        }

        _, _, H, W = rgb_view.shape
        diviser = int(4 * 2 ** (int(omnidc_args.num_resolution) - 1))
        H_new = ((H + diviser - 1) // diviser) * diviser
        W_new = ((W + diviser - 1) // diviser) * diviser
        H_pad = H_new - H
        W_pad = W_new - W
        if H_pad > 0 or W_pad > 0:
            sample["rgb"] = F.pad(sample["rgb"], (0, W_pad, 0, H_pad))
            sample["dep"] = F.pad(sample["dep"], (0, W_pad, 0, H_pad))

        with torch.no_grad():
            output = net(sample)
        pred_view = output["pred"][..., :H, :W][:, 0]
        pred_views.append(pred_view.detach().cpu().float())

    pred = torch.cat(pred_views, dim=0).contiguous()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"depth_pred_nhw": pred}, str(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
