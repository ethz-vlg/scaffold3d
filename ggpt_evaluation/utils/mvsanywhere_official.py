from __future__ import annotations

import hashlib
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn


_MVSANYWHERE_SHARED: Dict[Tuple[str, str, bool, str], "OfficialMVSAnywhereModel"] = {}
_HERO_SHA256 = "00878bab903b1d384cd6bb9ea092e247a9036d429cb8bcc3d6dcbb81f67e556d"


def _noscript(fn=None, *args, **kwargs):
    if fn is None:
        def wrap(f):
            return f
        return wrap
    return fn


@contextmanager
def _torch_jit_compat():
    script_prev = torch.jit.script
    script_method_prev = torch.jit.script_method
    script_module_prev = torch.jit.ScriptModule
    torch.jit.script = _noscript
    torch.jit.script_method = _noscript
    torch.jit.ScriptModule = nn.Module
    try:
        yield
    finally:
        torch.jit.script = script_prev
        torch.jit.script_method = script_method_prev
        torch.jit.ScriptModule = script_module_prev


def _download_checkpoint(cache_dir: Path, *, dot_model: bool) -> Path:
    ckpt_name = "mvsanywhere_dot.ckpt" if dot_model else "mvsanywhere_hero.ckpt"
    ckpt_path = cache_dir / "checkpoints" / ckpt_name
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_path.is_file():
        if not dot_model:  # Table 1 uses Hero, not Dot.
            digest = hashlib.sha256()
            with ckpt_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != _HERO_SHA256:
                raise ValueError(f"MVSAnywhere Hero checkpoint does not match the paper baseline: {ckpt_path}")
        return ckpt_path
    torch.hub.download_url_to_file(
        f"https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/{ckpt_name}",
        str(ckpt_path),
        hash_prefix=None if dot_model else _HERO_SHA256,
    )
    if ckpt_path.is_file() is False:
        raise FileNotFoundError(f"Failed to download MVSAnywhere checkpoint to {ckpt_path}")
    return ckpt_path


def _import_official_modules(repo_root: Path):
    src_root = repo_root / "src"
    if src_root.is_dir() is False:
        raise FileNotFoundError(f"MVSAnywhere src root not found at {src_root}")
    src_root_str = str(src_root)
    if src_root_str not in sys.path:
        sys.path.insert(0, src_root_str)
    with _torch_jit_compat():
        options_mod = importlib.import_module("mvsanywhere.options")
        model_utils_mod = importlib.import_module("mvsanywhere.utils.model_utils")
    return options_mod, model_utils_mod


class OfficialMVSAnywhereModel(nn.Module):
    def __init__(
            self,
            *,
            repo_root: str | Path,
            cache_dir: str | Path,
            device: torch.device,
            dot_model: bool = False,
    ):
        super().__init__()
        self.repo_root = Path(repo_root).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        self.device = torch.device(device)
        self.dot_model = bool(dot_model)

        options_mod, model_utils_mod = _import_official_modules(self.repo_root)
        config_name = "mvsanywhere_dot_model.yaml" if self.dot_model else "mvsanywhere_model.yaml"
        config_path = self.repo_root / "configs" / "models" / config_name
        if config_path.is_file() is False:
            raise FileNotFoundError(f"MVSAnywhere config not found: {config_path}")

        option_handler = options_mod.OptionsHandler()
        argv_prev = list(sys.argv)
        try:
            sys.argv = [argv_prev[0] if len(argv_prev) > 0 else "mvsanywhere"]
            option_handler.parse_and_merge_options(config_filepaths=str(config_path))
        finally:
            sys.argv = argv_prev
        opts = option_handler.options
        opts.load_weights_from_checkpoint = str(_download_checkpoint(self.cache_dir, dot_model=self.dot_model))

        with _torch_jit_compat():
            model_class_to_use = model_utils_mod.get_model_class(opts)
            model = model_class_to_use(opts)

        ckpt = torch.load(opts.load_weights_from_checkpoint, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if isinstance(state_dict, dict) is False:
            raise TypeError(f"Unexpected MVSAnywhere checkpoint type: {type(state_dict)}")
        state_dict = dict(state_dict)
        state_dict.pop("compute_normals.backproject.pix_coords_13N", None)
        state_dict.pop("mv_depth_loss.backproject.pix_coords_13N", None)
        incompatible = model.load_state_dict(state_dict, strict=False)
        allowed_missing = {
            "compute_normals.backproject.pix_coords_13N",
            "mv_depth_loss.backproject.pix_coords_13N",
        }
        missing = sorted(set(incompatible.missing_keys) - allowed_missing)
        unexpected = sorted(set(incompatible.unexpected_keys))
        if missing:
            raise RuntimeError(f"MVSAnywhere checkpoint missing unexpected keys: {missing}")
        if unexpected:
            raise RuntimeError(f"MVSAnywhere checkpoint has unexpected keys: {unexpected}")
        model.depth_decoder.set_prediction_scale(opts.prediction_scale)
        self.model = nn.DataParallel(model).to(self.device).eval()

    @torch.no_grad()
    def forward(
            self,
            *,
            cur_image: torch.Tensor,
            src_image: torch.Tensor,
            cur_pose: torch.Tensor,
            src_pose: torch.Tensor,
            cur_intrinsics: torch.Tensor,
            src_intrinsics: torch.Tensor,
            depth_range: torch.Tensor | None = None,
            num_refinement_steps: int = 1,
    ) -> Dict[str, torch.Tensor]:
        if cur_image.ndim != 4 or cur_image.shape[1] != 3:
            raise ValueError(f"cur_image must be [B,3,H,W], got {tuple(cur_image.shape)}")
        if src_image.ndim != 5 or src_image.shape[2] != 3:
            raise ValueError(f"src_image must be [B,N,3,H,W], got {tuple(src_image.shape)}")
        if cur_pose.shape[-2:] != (4, 4):
            raise ValueError(f"cur_pose must end with (4,4), got {tuple(cur_pose.shape)}")
        if src_pose.shape[-2:] != (4, 4):
            raise ValueError(f"src_pose must end with (4,4), got {tuple(src_pose.shape)}")
        if cur_intrinsics.shape[-2:] != (4, 4):
            raise ValueError(f"cur_intrinsics must end with (4,4), got {tuple(cur_intrinsics.shape)}")
        if src_intrinsics.shape[-2:] != (4, 4):
            raise ValueError(f"src_intrinsics must end with (4,4), got {tuple(src_intrinsics.shape)}")

        cur_image = cur_image.to(self.device, dtype=torch.float32)
        src_image = src_image.to(self.device, dtype=torch.float32)
        cur_pose = cur_pose.to(self.device, dtype=torch.float32)
        src_pose = src_pose.to(self.device, dtype=torch.float32)
        cur_intrinsics = cur_intrinsics.to(self.device, dtype=torch.float32)
        src_intrinsics = src_intrinsics.to(self.device, dtype=torch.float32)
        depth_range = None if depth_range is None else depth_range.to(self.device, dtype=torch.float32)

        cur_k_matching = cur_intrinsics.clone()
        cur_k_matching[:, :2] /= 4.0
        src_k_matching = src_intrinsics.clone()
        src_k_matching[:, :, :2] /= 4.0

        cur_data = {
            "image_b3hw": cur_image,
            "cam_T_world_b44": torch.linalg.inv(cur_pose),
            "world_T_cam_b44": cur_pose,
            "K_matching_b44": cur_k_matching,
            "invK_matching_b44": torch.linalg.inv(cur_k_matching),
        }
        src_data = {
            "image_b3hw": src_image,
            "cam_T_world_b44": torch.linalg.inv(src_pose),
            "world_T_cam_b44": src_pose,
            "K_matching_b44": src_k_matching,
            "invK_matching_b44": torch.linalg.inv(src_k_matching),
        }
        if depth_range is not None:
            cur_data["min_depth"] = depth_range[:, 0]
            cur_data["max_depth"] = depth_range[:, 1]

        outputs = self.model(
            phase="test",
            cur_data=cur_data,
            src_data=src_data,
            return_mask=True,
            num_refinement_steps=int(num_refinement_steps),
            estimate_depth_range=depth_range is None,
        )
        return outputs


def get_shared_mvsanywhere_model(
        *,
        repo_root: str | Path,
        cache_dir: str | Path,
        device: torch.device,
        dot_model: bool = False,
) -> OfficialMVSAnywhereModel:
    key = (
        str(Path(repo_root).resolve()),
        str(Path(cache_dir).resolve()),
        bool(dot_model),
        str(torch.device(device)),
    )
    model = _MVSANYWHERE_SHARED.get(key)
    if model is None:
        model = OfficialMVSAnywhereModel(
            repo_root=repo_root,
            cache_dir=cache_dir,
            device=device,
            dot_model=dot_model,
        )
        _MVSANYWHERE_SHARED[key] = model
    return model
